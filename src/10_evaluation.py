"""
10_evaluation.py

Evaluates the saved test predictions from 09_test_inference.py.
Does NOT load the model, so it runs in seconds on any machine.

Part 1  Overall results: metrics, classification report, confusion matrix
Part 2  Per political bloc and per party (incl. ROC-AUC), plus one pooled
        within-party AUC (same-party comparisons only)

ROC-AUC is calculated from P(female). Confidence intervals come from a
cluster bootstrap that resamples SPEAKERS (not speeches), because speeches
by the same speaker are not independent.

Outputs:
    Results/Test evaluation/ModernBERT_gender/
        test_metrics.json
        test_classification_report.txt
        test_confusion_matrix.npy
        group_analysis/bloc_metrics.csv
        group_analysis/party_metrics.csv
    Plots/test_confusion_matrix_final.png
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)


# -------------------- HOUSE KEEPING --------------------

ROOT = Path(__file__).resolve().parents[1]

METADATA_PATH = ROOT / "Data" / "test_data.csv"

RESULTS_PATH = ROOT / "Results" / "Test evaluation" / "ModernBERT_gender"
PREDICTIONS_PATH = RESULTS_PATH / "test_predictions.npz"
GROUP_PATH = RESULTS_PATH / "group_analysis"
PLOT_PATH = ROOT / "Plots"

GROUP_PATH.mkdir(parents=True, exist_ok=True)
PLOT_PATH.mkdir(parents=True, exist_ok=True)

GENDER_COL = "gender"
PARTY_COL = "group"
BLOC_COL = "bloc"
SPEAKER_COL = "speaker_id"

LABEL_NAMES = ["dreng", "pige"]      # 0 = male, 1 = female
PLOT_NAMES = ["Male", "Female"]

N_BOOT = 1000                # speaker-level bootstrap resamples
MIN_SPEAKERS_FOR_CI = 5      # fewer speakers -> CI is not meaningful
SEED = 2003


# ------------------ LOAD DATA ----------------------

print("Loading test metadata and predictions...")

metadata = pd.read_csv(METADATA_PATH)
saved = np.load(PREDICTIONS_PATH)

y_true = saved["y_true"]
y_pred = saved["y_pred"]
p_female = saved["probabilities"][:, 1]


# ---------------------- CHECK ALIGNMENT ----------------------------

assert len(metadata) == len(y_true) == len(y_pred) == len(p_female), (
    f"Row counts differ: metadata={len(metadata)}, "
    f"predictions={len(y_true)}"
)

metadata[GENDER_COL] = (
    metadata[GENDER_COL].astype(str).str.strip().str.lower()
)
metadata["y_true"] = metadata[GENDER_COL].map({"dreng": 0, "pige": 1})

assert metadata["y_true"].notna().all(), (
    "Unexpected or missing gender labels in metadata."
)
assert np.array_equal(metadata["y_true"].to_numpy().astype(int), y_true), (
    "Metadata labels do not match prediction labels. "
    "Check the row order and the test split."
)

for col in [PARTY_COL, BLOC_COL, SPEAKER_COL]:
    if col not in metadata.columns:
        raise ValueError(
            f"Missing column '{col}'. "
            f"Available columns: {metadata.columns.tolist()}"
        )
    if metadata[col].isna().any():
        raise ValueError(f"Missing values found in '{col}'.")

for col in [PARTY_COL, BLOC_COL]:
    metadata[col] = metadata[col].astype("string").str.strip()

metadata["y_true"] = metadata["y_true"].astype(int)
metadata["y_pred"] = y_pred
metadata["p_female"] = p_female

print("Metadata and predictions are aligned.")


# ------------------ HELPERS --------------------------------

def cluster_bootstrap_auc(y, p, speakers, n_boot, seed):
    """95% CI for ROC-AUC, resampling speakers with replacement."""
    rng = np.random.default_rng(seed)

    _, inverse = np.unique(speakers, return_inverse=True)
    n_speakers = inverse.max() + 1
    rows_by_speaker = [np.flatnonzero(inverse == i) for i in range(n_speakers)]

    aucs = []
    for _ in range(n_boot):
        draw = rng.integers(0, n_speakers, n_speakers)
        idx = np.concatenate([rows_by_speaker[i] for i in draw])
        yb = y[idx]
        if yb.min() == yb.max():      # resample contains only one gender
            continue
        aucs.append(roc_auc_score(yb, p[idx]))

    if not aucs:
        return np.nan, np.nan
    low, high = np.percentile(aucs, [2.5, 97.5])
    return low, high


def pooled_within_group_auc(y, p, groups):
    """
    ROC-AUC using only comparisons between speeches from the SAME group:
    the probability that a female speech gets a higher P(female) than a
    male speech from the same party. Per-party AUCs are combined with
    weights n_female * n_male (the number of male-female pairs), so
    large parties count more. Groups with one gender only are skipped.
    """
    num = den = 0.0
    for group in np.unique(groups):
        m = groups == group
        yy = y[m]
        n_female = yy.sum()
        n_male = len(yy) - n_female
        if n_female == 0 or n_male == 0:
            continue
        weight = n_female * n_male
        num += weight * roc_auc_score(yy, p[m])
        den += weight
    return num / den if den > 0 else np.nan


def cluster_bootstrap_pooled_auc(y, p, groups, speakers, n_boot, seed):
    """95% CI for the pooled within-group AUC, resampling speakers."""
    rng = np.random.default_rng(seed)

    _, inverse = np.unique(speakers, return_inverse=True)
    n_speakers = inverse.max() + 1
    rows_by_speaker = [np.flatnonzero(inverse == i) for i in range(n_speakers)]

    values = []
    for _ in range(n_boot):
        draw = rng.integers(0, n_speakers, n_speakers)
        idx = np.concatenate([rows_by_speaker[i] for i in draw])
        value = pooled_within_group_auc(y[idx], p[idx], groups[idx])
        if not np.isnan(value):
            values.append(value)

    if not values:
        return np.nan, np.nan
    low, high = np.percentile(values, [2.5, 97.5])
    return low, high


def evaluate_group(data, group_type, group_name):
    """All metrics for one subset of the test set."""
    y = data["y_true"].to_numpy()
    pred = data["y_pred"].to_numpy()
    p = data["p_female"].to_numpy()
    speakers = data[SPEAKER_COL].to_numpy()

    n_speakers = len(np.unique(speakers))
    share_female = y.mean()
    has_both_classes = 0 < share_female < 1

    report = classification_report(
        y, pred,
        labels=[0, 1],
        target_names=LABEL_NAMES,
        output_dict=True,
        zero_division=0,
    )
    cm = confusion_matrix(y, pred, labels=[0, 1])

    row = {
        "group_type": group_type,
        "group": group_name,
        "n_speeches": len(data),
        "n_speakers": n_speakers,
        "n_dreng": int((y == 0).sum()),
        "n_pige": int((y == 1).sum()),
        "share_female": share_female,
        "predicted_share_female": pred.mean(),
        "majority_baseline_acc": max(share_female, 1 - share_female),

        "accuracy": report["accuracy"],
        "precision_macro": report["macro avg"]["precision"],
        "recall_macro": report["macro avg"]["recall"],
        "f1_macro": report["macro avg"]["f1-score"],

        "dreng_precision": report["dreng"]["precision"],
        "dreng_recall": report["dreng"]["recall"],
        "dreng_f1": report["dreng"]["f1-score"],
        "pige_precision": report["pige"]["precision"],
        "pige_recall": report["pige"]["recall"],
        "pige_f1": report["pige"]["f1-score"],

        "true_dreng_pred_dreng": cm[0, 0],
        "true_dreng_pred_pige": cm[0, 1],
        "true_pige_pred_dreng": cm[1, 0],
        "true_pige_pred_pige": cm[1, 1],
    }

    # Metrics that are undefined when a group contains only one gender
    if has_both_classes:
        row["balanced_accuracy"] = balanced_accuracy_score(y, pred)
        row["mcc"] = matthews_corrcoef(y, pred)
        row["roc_auc"] = roc_auc_score(y, p)
        row["mean_p_female"] = p.mean()
    else:
        row["balanced_accuracy"] = np.nan
        row["mcc"] = np.nan
        row["roc_auc"] = np.nan
        row["mean_p_female"] = p.mean()

    if has_both_classes and n_speakers >= MIN_SPEAKERS_FOR_CI:
        low, high = cluster_bootstrap_auc(y, p, speakers, N_BOOT, SEED)
    else:
        low, high = np.nan, np.nan
    row["roc_auc_ci_low"] = low
    row["roc_auc_ci_high"] = high

    return row


def evaluate_by(column, group_type):
    rows = [
        evaluate_group(group, group_type, name)
        for name, group in metadata.groupby(column)
    ]
    return pd.DataFrame(rows).sort_values("n_speeches", ascending=False)


# ================== PART 1: OVERALL RESULTS ==================

print("\n" + "=" * 60)
print("OVERALL TEST RESULTS")
print("=" * 60)

overall = evaluate_group(metadata, "overall", "ALL")

# Speaker-level AUC: average P(female) per speaker, then rank speakers
speaker_df = metadata.groupby(SPEAKER_COL).agg(
    y=("y_true", "first"),
    p=("p_female", "mean"),
)
speaker_auc = roc_auc_score(speaker_df["y"], speaker_df["p"])

metrics = {
    "test_samples": int(len(y_true)),
    "test_speakers": int(overall["n_speakers"]),
    "accuracy": float(accuracy_score(y_true, y_pred)),
    "majority_baseline_accuracy": float(overall["majority_baseline_acc"]),
    "balanced_accuracy": float(overall["balanced_accuracy"]),
    "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
    "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
    "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
    "f1_weighted": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
    "mcc": float(overall["mcc"]),
    "roc_auc": float(overall["roc_auc"]),
    "roc_auc_ci_low": float(overall["roc_auc_ci_low"]),
    "roc_auc_ci_high": float(overall["roc_auc_ci_high"]),
    "average_precision_female": float(average_precision_score(y_true, p_female)),
    "female_share_baseline_for_ap": float(y_true.mean()),
    "speaker_level_roc_auc": float(speaker_auc),
    "share_female_true": float(y_true.mean()),
    "share_female_predicted": float(y_pred.mean()),
}

for name, value in metrics.items():
    if isinstance(value, int):
        print(f"{name:32s} {value:,}")
    else:
        print(f"{name:32s} {value:.4f}")

with open(RESULTS_PATH / "test_metrics.json", "w", encoding="utf-8") as f:
    json.dump(metrics, f, indent=4)

# Classification report
report_text = classification_report(
    y_true, y_pred,
    labels=[0, 1],
    target_names=LABEL_NAMES,
    digits=4,
    zero_division=0,
)
print("\nClassification report:")
print(report_text)

with open(RESULTS_PATH / "test_classification_report.txt", "w", encoding="utf-8") as f:
    f.write(report_text)

# Confusion matrix (counts + row-normalised percentages)
cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
np.save(RESULTS_PATH / "test_confusion_matrix.npy", cm)

cm_percent = cm.astype(float) / cm.sum(axis=1, keepdims=True) * 100

fig, ax = plt.subplots(figsize=(8, 6))
im = ax.imshow(cm_percent, cmap="Blues", vmin=0, vmax=100)

ax.set_xticks([0, 1])
ax.set_yticks([0, 1])
ax.set_xticklabels(PLOT_NAMES, fontsize=12)
ax.set_yticklabels(PLOT_NAMES, fontsize=12)
ax.set_xlabel("Predicted gender", fontsize=13, labelpad=10)
ax.set_ylabel("Actual gender", fontsize=13, labelpad=10)
ax.set_title("ModernBERT Gender Classification", fontsize=15, pad=15)

for i in range(2):
    for j in range(2):
        ax.text(
            j, i,
            f"{cm[i, j]:,}\n({cm_percent[i, j]:.1f}%)",
            ha="center", va="center", fontsize=13, fontweight="bold",
            color="white" if cm_percent[i, j] > 50 else "black",
        )

cbar = fig.colorbar(im, ax=ax)
cbar.set_label("Percentage of actual class (%)", fontsize=11)

plt.tight_layout()
plt.savefig(PLOT_PATH / "test_confusion_matrix_final.png", dpi=300, bbox_inches="tight")
plt.close()


# ================== PART 2: BLOC AND PARTY ==================

SUMMARY_COLS = [
    "group", "n_speeches", "n_speakers", "share_female",
    "predicted_share_female", "majority_baseline_acc", "accuracy",
    "balanced_accuracy", "f1_macro", "roc_auc",
    "roc_auc_ci_low", "roc_auc_ci_high",
]

print("\n" + "=" * 60)
print("POLITICAL BLOCS")
print("=" * 60)

bloc_results = evaluate_by(BLOC_COL, "bloc")
print(bloc_results[SUMMARY_COLS].round(3).to_string(index=False))
bloc_results.to_csv(GROUP_PATH / "bloc_metrics.csv", index=False)

print("\n" + "=" * 60)
print("PARTIES")
print("=" * 60)

party_results = evaluate_by(PARTY_COL, "party")
print(party_results[SUMMARY_COLS].round(3).to_string(index=False))
party_results.to_csv(GROUP_PATH / "party_metrics.csv", index=False)

print("\n" + "=" * 60)
print("POOLED WITHIN-PARTY AUC")
print("=" * 60)

party_array = metadata[PARTY_COL].astype(str).to_numpy()

pooled_auc = pooled_within_group_auc(y_true, p_female, party_array)
pooled_low, pooled_high = cluster_bootstrap_pooled_auc(
    y_true, p_female, party_array,
    metadata[SPEAKER_COL].to_numpy(), N_BOOT, SEED,
)

print(
    f"Pooled within-party ROC-AUC: {pooled_auc:.3f} "
    f"[95% CI {pooled_low:.3f}, {pooled_high:.3f}]"
)
print(
    "(only comparisons between speeches from the same party; weighted by "
    "number of male-female pairs per party; speaker-clustered bootstrap)"
)

with open(GROUP_PATH / "pooled_within_party_auc.json", "w", encoding="utf-8") as f:
    json.dump(
        {
            "pooled_within_party_auc": float(pooled_auc),
            "ci_low": float(pooled_low),
            "ci_high": float(pooled_high),
            "n_boot": N_BOOT,
        },
        f,
        indent=4,
    )

print(
    f"\nNote: ROC-AUC is undefined for groups with one gender only, and "
    f"confidence intervals are only given for groups with at least "
    f"{MIN_SPEAKERS_FOR_CI} test speakers."
)
print(f"\nAll results saved to: {RESULTS_PATH}")
