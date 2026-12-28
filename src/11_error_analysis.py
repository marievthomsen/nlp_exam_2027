"""
11_error_analysis.py

Error analysis of the saved test predictions (from 09_test_inference.py).

Part 1  Errors by speaker
        Is the model separating genders, or separating individual speakers
        (topic / speaking style)? Needs no text.

Part 2  Masking leakage check
        Do gendered cues that were NOT masked (address terms such as
        "hr." and "fru", gendered nouns, residual pronouns) drive the
        predictions? Needs the speech text, read from the TEXT_COL column
        of test_data.csv. Skipped with a message if that column is missing.

Outputs (Results/Test evaluation/ModernBERT_gender/error_analysis):
    speaker_table.csv, speaker_summary.json, speaker_auc_by_party.csv,
    leak_cue_terms.csv, leak_subset_performance.csv, masking_token_rates.csv
    Plots/speaker_mean_p_female.png
"""

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import balanced_accuracy_score, roc_auc_score


# -------------------- HOUSE KEEPING --------------------

ROOT = Path(__file__).resolve().parents[1]

METADATA_PATH = ROOT / "Data" / "test_data.csv"

# Name of the column in test_data.csv that holds the speech text.
# Change this if your column is called something else.
TEXT_COL = "speech_masked"

RESULTS_PATH = ROOT / "Results" / "Test evaluation" / "ModernBERT_gender"
PREDICTIONS_PATH = RESULTS_PATH / "test_predictions.npz"
OUTPUT_PATH = RESULTS_PATH / "error_analysis"
PLOT_PATH = ROOT / "Plots"

OUTPUT_PATH.mkdir(parents=True, exist_ok=True)
PLOT_PATH.mkdir(parents=True, exist_ok=True)

GENDER_COL = "gender"
PARTY_COL = "group"
SPEAKER_COL = "speaker_id"
SPEAKER_NAME_COL = "speaker"
DATE_COL = "date"              # day/month/year
WORDCOUNT_COL = "parawordcount"

MIN_PER_GENDER = 3             # speakers of each gender needed for a party AUC
MIN_CUE_SPEECHES = 20          # min. speeches with/without a cue to compare
N_BOOT = 500                   # speaker-level bootstrap resamples (Part 2)
SEED = 2003


# ------------------ LOAD AND ALIGN ----------------------

print("Loading test metadata and predictions...")

metadata = pd.read_csv(METADATA_PATH)
FILE_COLUMNS = metadata.columns.tolist()     # columns as they are in the file
saved = np.load(PREDICTIONS_PATH)

y_true = saved["y_true"]
y_pred = saved["y_pred"]
p_female = saved["probabilities"][:, 1]

assert len(metadata) == len(y_true) == len(y_pred) == len(p_female), (
    "Row counts of metadata and predictions differ."
)

metadata[GENDER_COL] = metadata[GENDER_COL].astype(str).str.strip().str.lower()
labels_from_meta = metadata[GENDER_COL].map({"dreng": 0, "pige": 1})

assert labels_from_meta.notna().all(), "Unexpected gender labels in metadata."
assert np.array_equal(labels_from_meta.to_numpy().astype(int), y_true), (
    "Metadata labels do not match prediction labels. Check the row order."
)

metadata["y_true"] = y_true
metadata["y_pred"] = y_pred
metadata["p_female"] = p_female
metadata["correct"] = (y_true == y_pred)

metadata["year"] = pd.to_datetime(
    metadata[DATE_COL], format="%d/%m/%Y", errors="coerce"
).dt.year

# log-odds of P(female): closer to normal than the probability itself
_p = np.clip(p_female, 1e-6, 1 - 1e-6)
metadata["logit_female"] = np.log(_p / (1 - _p))

print("Metadata and predictions are aligned.")


def cluster_bootstrap_auc(y, p, speakers, n_boot, seed):
    """95% CI for ROC-AUC, resampling speakers with replacement."""
    rng = np.random.default_rng(seed)
    _, inverse = np.unique(speakers, return_inverse=True)
    n_spk = inverse.max() + 1
    rows = [np.flatnonzero(inverse == i) for i in range(n_spk)]
    aucs = []
    for _ in range(n_boot):
        draw = rng.integers(0, n_spk, n_spk)
        idx = np.concatenate([rows[i] for i in draw])
        if y[idx].min() == y[idx].max():
            continue
        aucs.append(roc_auc_score(y[idx], p[idx]))
    if not aucs:
        return np.nan, np.nan
    return tuple(np.percentile(aucs, [2.5, 97.5]))


# ===========================================================
# PART 1: ERRORS BY SPEAKER
# ===========================================================

print("\n" + "=" * 60)
print("PART 1: ERRORS BY SPEAKER")
print("=" * 60)

speakers = metadata.groupby(SPEAKER_COL).agg(
    speaker=(SPEAKER_NAME_COL, "first"),
    party=(PARTY_COL, lambda s: s.mode().iloc[0]),   # most frequent party
    gender=("y_true", "first"),
    n_speeches=("y_true", "size"),
    mean_p_female=("p_female", "mean"),
    median_p_female=("p_female", "median"),
    sd_p_female=("p_female", "std"),
    share_predicted_female=("y_pred", "mean"),
    accuracy=("correct", "mean"),
    first_year=("year", "min"),
    last_year=("year", "max"),
).reset_index()

speakers["n_errors"] = (speakers["n_speeches"] * (1 - speakers["accuracy"])).round().astype(int)
speakers["mostly_misclassified"] = speakers["accuracy"] < 0.5
speakers = speakers.sort_values("n_errors", ascending=False)
speakers.to_csv(OUTPUT_PATH / "speaker_table.csv", index=False)

summary = {}

# 1a. How are the errors distributed over speakers?
print("\n1a. Speaker-level accuracy by gender")
rows = []
for g, name in [(0, "male"), (1, "female")]:
    s = speakers[speakers["gender"] == g]
    rows.append({
        "gender": name,
        "n_speakers": len(s),
        "median_speaker_accuracy": s["accuracy"].median(),
        "n_mostly_misclassified": int(s["mostly_misclassified"].sum()),
        "share_mostly_misclassified": s["mostly_misclassified"].mean(),
        "mean_of_speaker_mean_p_female": s["mean_p_female"].mean(),
    })
by_gender = pd.DataFrame(rows)
print(by_gender.round(3).to_string(index=False))
summary["speaker_accuracy_by_gender"] = by_gender.to_dict(orient="records")

# Concentration of errors
total_errors = speakers["n_errors"].sum()
top10_share = speakers["n_errors"].head(10).sum() / total_errors
top10pct_n = max(1, int(round(0.10 * len(speakers))))
top10pct_share = speakers["n_errors"].head(top10pct_n).sum() / total_errors
print(
    f"\nThe 10 speakers with most errors account for {top10_share:.1%} of all "
    f"errors ({total_errors:,} errors, {len(speakers)} speakers)."
)
summary["error_share_top10_speakers"] = float(top10_share)
summary["error_share_top10pct_speakers"] = float(top10pct_share)

print("\nTen speakers with most errors:")
print(
    speakers.head(10)[
        ["speaker", "party", "gender", "n_speeches", "accuracy", "mean_p_female"]
    ].round(3).to_string(index=False)
)

# 1b. Do speakers cluster? Variance of logit(P(female)) explained by
#     party, gender and speaker. Test speakers are never in training (the
#     split is by speaker), so clustering reflects stable topic/style per
#     speaker, not memorised identity.
def r2_between(values, groups):
    means = values.groupby(groups).transform("mean")
    ss_between = ((means - values.mean()) ** 2).sum()
    ss_total = ((values - values.mean()) ** 2).sum()
    return float(ss_between / ss_total)

r2_party = r2_between(metadata["logit_female"], metadata[PARTY_COL])
r2_gender = r2_between(metadata["logit_female"], metadata["y_true"])
r2_speaker = r2_between(metadata["logit_female"], metadata[SPEAKER_COL])

print("\n1b. Share of variance in logit(P(female)) explained by:")
print(f"    gender   {r2_gender:6.1%}")
print(f"    party    {r2_party:6.1%}")
print(f"    speaker  {r2_speaker:6.1%}")
print(
    f"    -> {1 - r2_gender / r2_speaker:.0%} of the between-speaker variance "
    f"is NOT explained by gender."
)
summary["r2_gender"] = r2_gender
summary["r2_party"] = r2_party
summary["r2_speaker"] = r2_speaker

# 1c. Speaker-level AUC: do speakers of one gender get higher mean P(female)?
auc_speakers = roc_auc_score(speakers["gender"], speakers["mean_p_female"])
print(
    f"\n1c. Speaker-level ROC-AUC (mean P(female) per speaker): "
    f"{auc_speakers:.3f} "
    f"({int((speakers['gender'] == 1).sum())} female, "
    f"{int((speakers['gender'] == 0).sum())} male speakers)"
)
summary["speaker_level_auc"] = float(auc_speakers)

rows = []
for party, s in speakers.groupby("party"):
    n_f = int((s["gender"] == 1).sum())
    n_m = int((s["gender"] == 0).sum())
    auc = (
        roc_auc_score(s["gender"], s["mean_p_female"])
        if min(n_f, n_m) >= MIN_PER_GENDER else np.nan
    )
    rows.append({
        "party": party, "n_female_speakers": n_f, "n_male_speakers": n_m,
        "speaker_level_auc": auc,
    })
party_speaker_auc = pd.DataFrame(rows).sort_values(
    ["n_female_speakers", "n_male_speakers"], ascending=False
)
party_speaker_auc.to_csv(OUTPUT_PATH / "speaker_auc_by_party.csv", index=False)

print(
    f"\n    Within party (only parties with >= {MIN_PER_GENDER} speakers of "
    f"each gender; descriptive, very few speakers):"
)
print(party_speaker_auc.dropna().round(3).to_string(index=False))
print(
    "    Note: speakers are assigned to the party they spoke for most often."
)

with open(OUTPUT_PATH / "speaker_summary.json", "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=4, default=float)

# 1d. Figure: one dot per speaker
MALE_COLOUR = "#257de0"     # categorical slot 1
FEMALE_COLOUR = "#f47230"   # categorical slot 2
TEXT_COLOUR = "#191919"
MUTED_COLOUR = "#666666"

rng = np.random.default_rng(SEED)
fig, ax = plt.subplots(figsize=(6.5, 5.5))

for g, colour, label in [(0, MALE_COLOUR, "Male"), (1, FEMALE_COLOUR, "Female")]:
    s = speakers[speakers["gender"] == g]
    x = g + rng.uniform(-0.18, 0.18, len(s))
    ax.scatter(
        x, s["mean_p_female"],
        s=20 + 1.5 * np.sqrt(s["n_speeches"]),
        color=colour, alpha=0.85, edgecolor="white", linewidth=1.2,
        zorder=3,
    )
    ax.hlines(
        s["mean_p_female"].median(), g - 0.3, g + 0.3,
        color=TEXT_COLOUR, linewidth=2, zorder=4,
    )

ax.axhline(0.5, color=MUTED_COLOUR, linestyle=":", linewidth=1, zorder=1)
ax.text(1.42, 0.5, "threshold 0.5", color=MUTED_COLOUR, fontsize=9,
        va="bottom", ha="right")

ax.set_xticks([0, 1])
ax.set_xticklabels(
    [f"Male speakers (n = {int((speakers['gender'] == 0).sum())})",
     f"Female speakers (n = {int((speakers['gender'] == 1).sum())})"],
    fontsize=11, color=TEXT_COLOUR,
)
ax.set_xlim(-0.5, 1.5)
ax.set_ylabel("Mean predicted P(female) per speaker", fontsize=11, color=TEXT_COLOUR)
ax.set_title(
    "Test speakers: mean predicted P(female)\n"
    "(dot size = number of speeches, black line = median)",
    fontsize=12, color=TEXT_COLOUR,
)
ax.grid(axis="y", color="#e6e6e6", linewidth=0.8, zorder=0)
ax.set_axisbelow(True)
for side in ["top", "right"]:
    ax.spines[side].set_visible(False)

plt.tight_layout()
plt.savefig(PLOT_PATH / "speaker_mean_p_female.png", dpi=300, bbox_inches="tight")
plt.close()


# ===========================================================
# PART 2: MASKING LEAKAGE CHECK
# ===========================================================

print("\n" + "=" * 60)
print("PART 2: MASKING LEAKAGE CHECK")
print("=" * 60)

CUE_GROUPS = {
    "address": ["hr", "fru", "frk"],
    "gendered noun": [
        "mand", "mænd", "kvinde", "kvinder", "dreng", "drenge", "pige",
        "piger", "mor", "mødre", "far", "fædre", "dame", "damer",
        "herre", "herrer", "mandlig", "mandlige", "kvindelig",
        "kvindelige", "søn", "sønner", "datter", "døtre",
    ],
    # should be ~0 after masking; anything left is leakage
    "residual pronoun": ["han", "hun", "ham", "hende", "hans", "hendes"],
}
MASK_TOKENS = ["vedkommende", "NAVN", "PARTI"]


def has_word(series, word):
    return series.str.contains(rf"\b{re.escape(word)}\b", regex=True)


if TEXT_COL not in FILE_COLUMNS:
    print(
        f"\nColumn '{TEXT_COL}' not found in {METADATA_PATH.name}.\n"
        f"Columns found: {FILE_COLUMNS}\n"
        f"Part 2 needs the speech text. Set TEXT_COL at the top of the script "
        f"to the name of the text column and run again. Part 1 is done."
    )
    raise SystemExit

print(f"\nUsing speech text from column '{TEXT_COL}' in {METADATA_PATH.name}...")
text = metadata[TEXT_COL].fillna("").astype(str)

# Sanity check: word counts should match parawordcount
word_counts = text.str.split().str.len()
exact = (word_counts.to_numpy() == metadata[WORDCOUNT_COL].to_numpy()).mean()
corr = np.corrcoef(word_counts, metadata[WORDCOUNT_COL])[0, 1]
print(f"Word count vs parawordcount: exact match {exact:.1%}, correlation {corr:.3f}")
if corr < 0.95:
    raise ValueError(
        f"The word counts in '{TEXT_COL}' do not match '{WORDCOUNT_COL}'. "
        f"Check that this column holds the speech text."
    )

text_lower = text.str.lower()
is_female = metadata["y_true"].to_numpy() == 1
p = metadata["p_female"].to_numpy()

# 2a. Masking tokens: rate per 1,000 words by speaker gender
rows = []
for token in MASK_TOKENS:
    count = text.str.count(rf"\b{re.escape(token)}\b")
    per_1000 = lambda m: 1000 * count[m].sum() / word_counts[m].sum()
    rows.append({
        "token": token,
        "per_1000_words_male_speakers": per_1000(~is_female),
        "per_1000_words_female_speakers": per_1000(is_female),
    })
mask_rates = pd.DataFrame(rows)
mask_rates.to_csv(OUTPUT_PATH / "masking_token_rates.csv", index=False)
print("\n2a. Masking tokens per 1,000 words, by speaker gender")
print(mask_rates.round(3).to_string(index=False))

# 2b. Cue terms: how common, and does P(female) differ with vs without?
print("\n2b. Gendered cue terms")
flags = {}
rows = []
for category, terms in CUE_GROUPS.items():
    for term in terms:
        has = has_word(text_lower, term).to_numpy()
        flags[term] = has
        row = {
            "term": term,
            "category": category,
            "n_speeches": int(has.sum()),
            "pct_of_male_speeches": 100 * has[~is_female].mean(),
            "pct_of_female_speeches": 100 * has[is_female].mean(),
        }
        for g, name in [(False, "male"), (True, "female")]:
            m = is_female == g
            with_cue, without_cue = m & has, m & ~has
            if with_cue.sum() >= MIN_CUE_SPEECHES and without_cue.sum() >= MIN_CUE_SPEECHES:
                row[f"mean_p_with_{name}_speakers"] = p[with_cue].mean()
                row[f"mean_p_without_{name}_speakers"] = p[without_cue].mean()
                row[f"diff_{name}_speakers"] = p[with_cue].mean() - p[without_cue].mean()
            else:
                row[f"mean_p_with_{name}_speakers"] = np.nan
                row[f"mean_p_without_{name}_speakers"] = np.nan
                row[f"diff_{name}_speakers"] = np.nan
        rows.append(row)

cue_terms = pd.DataFrame(rows)
cue_terms["pct_ratio_female_over_male"] = (
    cue_terms["pct_of_female_speeches"] / cue_terms["pct_of_male_speeches"]
)
cue_terms.to_csv(OUTPUT_PATH / "leak_cue_terms.csv", index=False)

show = cue_terms[cue_terms["n_speeches"] > 0].sort_values(
    "n_speeches", ascending=False
)[[
    "term", "category", "n_speeches", "pct_of_male_speeches",
    "pct_of_female_speeches", "diff_male_speakers", "diff_female_speakers",
]]
print(show.round(3).to_string(index=False))
print(
    "\n    diff_* = mean P(female) in speeches WITH the term minus WITHOUT it,\n"
    "    separately for male and female speakers. Large positive/negative\n"
    "    values suggest the model uses the term."
)

# 2c. The decisive test: performance on speeches WITHOUT any cue
any_address = np.any([flags[t] for t in CUE_GROUPS["address"]], axis=0)
any_noun = np.any([flags[t] for t in CUE_GROUPS["gendered noun"]], axis=0)
any_pronoun = np.any([flags[t] for t in CUE_GROUPS["residual pronoun"]], axis=0)
any_cue = any_address | any_noun | any_pronoun

subsets = {
    "All speeches": np.ones(len(metadata), dtype=bool),
    "No address terms (hr./fru)": ~any_address,
    "No gendered cue at all": ~any_cue,
    "With address terms": any_address,
    "With any gendered cue": any_cue,
}

rows = []
y_all = metadata["y_true"].to_numpy()
pred_all = metadata["y_pred"].to_numpy()
spk_all = metadata[SPEAKER_COL].to_numpy()
for name, mask in subsets.items():
    y, pr, pp, sp = y_all[mask], pred_all[mask], p[mask], spk_all[mask]
    both = 0 < y.mean() < 1
    low, high = (
        cluster_bootstrap_auc(y, pp, sp, N_BOOT, SEED) if both else (np.nan, np.nan)
    )
    rows.append({
        "subset": name,
        "n_speeches": int(mask.sum()),
        "pct_of_test_set": 100 * mask.mean(),
        "share_female": y.mean(),
        "roc_auc": roc_auc_score(y, pp) if both else np.nan,
        "roc_auc_ci_low": low,
        "roc_auc_ci_high": high,
        "balanced_accuracy": balanced_accuracy_score(y, pr) if both else np.nan,
    })

subset_perf = pd.DataFrame(rows)
subset_perf.to_csv(OUTPUT_PATH / "leak_subset_performance.csv", index=False)
print("\n2c. Performance with vs without gendered cues")
print(subset_perf.round(3).to_string(index=False))
print(
    "\n    If ROC-AUC on 'No gendered cue at all' is about the same as on\n"
    "    'All speeches', unmasked cues are not what drives the signal."
)

print(f"\nAll results saved to: {OUTPUT_PATH}")