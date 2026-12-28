
import json
from pathlib import Path

import numpy as np
import torch
import matplotlib.pyplot as plt

from datasets import load_from_disk
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
)

from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
    set_seed,
)


# -------------------------- CONFIGURATION ---------------------------

ROOT = Path(__file__).resolve().parents[1]

set_seed(2003)

MODEL_PATH = ROOT / "models" / "ModernBERT_gender_finetuned"
DATA_PATH = ROOT / "Data" / "tokenized"

OUTPUT_PATH = ROOT / "Results"/ "evaluation" / "ModernBERT_gender"
OUTPUT_PATH.mkdir(parents=True, exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print(f"Using device: {device}")


# -------------------------- LOAD DATA ---------------------------

print("\nLoading validation data...")

tokenized = load_from_disk(str(DATA_PATH))

val_data = tokenized["validation"]

print(f"Validation examples: {len(val_data):,}")
print(f"Dataset columns: {val_data.column_names}")


# -------------------------- LOAD MODEL ---------------------------

print("\nLoading fine-tuned model...")

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_PATH
)

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_PATH
)

model.to(device)

print(f"Model loaded from: {MODEL_PATH}")
print(f"Number of labels: {model.config.num_labels}")


# -------------------------- TRAINER ---------------------------

data_collator = DataCollatorWithPadding(
    tokenizer=tokenizer
)

args = TrainingArguments(
    output_dir=str(OUTPUT_PATH / "trainer"),
    per_device_eval_batch_size=4,
    bf16=torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
    report_to="none",
)

trainer = Trainer(
    model=model,
    args=args,
    processing_class=tokenizer,
    data_collator=data_collator,
)


# -------------------------- PREDICTIONS ---------------------------

print("\nGenerating validation predictions...")

predictions = trainer.predict(val_data)

y_true = predictions.label_ids
logits = predictions.predictions
y_pred = np.argmax(logits, axis=-1)

print("Predictions completed.")


# -------------------------- METRICS ---------------------------

metrics = {
    "accuracy": accuracy_score(y_true, y_pred),

    "precision_macro": precision_score(
        y_true, y_pred,
        average="macro",
        zero_division=0
    ),

    "recall_macro": recall_score(
        y_true, y_pred,
        average="macro",
        zero_division=0
    ),

    "f1_macro": f1_score(
        y_true, y_pred,
        average="macro",
        zero_division=0
    ),
}

print("\nValidation metrics:")
for metric, value in metrics.items():
    print(f"{metric}: {value:.4f}")


# -------------------------- CLASSIFICATION REPORT ---------------------------

report = classification_report(
    y_true,
    y_pred,
    labels=[0, 1],
    target_names=["dreng", "pige"],
    digits=4,
    zero_division=0,
)

print("\nClassification report:")
print(report)


# -------------------------- CONFUSION MATRIX ---------------------------

cm = confusion_matrix(
    y_true,
    y_pred,
    labels=[0, 1]
)

print("\nConfusion matrix:")
print(cm)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["dreng", "pige"]
)

fig, ax = plt.subplots(figsize=(7, 6))

disp.plot(
    ax=ax,
    cmap="Blues",
    values_format="d",
    colorbar=False,
)

ax.set_title("Confusion Matrix - Validation Set")

plt.tight_layout()

confusion_path = OUTPUT_PATH / "confusion_matrix.png"

plt.savefig(
    confusion_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

print(f"\nConfusion matrix saved to: {confusion_path}")


# -------------------------- SAVE RESULTS ---------------------------

with open(OUTPUT_PATH / "validation_metrics.json", "w") as f:
    json.dump(metrics, f, indent=2)

with open(OUTPUT_PATH / "classification_report.txt", "w") as f:
    f.write(report)

np.save(OUTPUT_PATH / "confusion_matrix.npy", cm)

np.savez_compressed(
    OUTPUT_PATH / "validation_predictions.npz",
    y_true=y_true,
    y_pred=y_pred,
    logits=logits,
)

print("\nEvaluation completed.")
print(f"Results saved in: {OUTPUT_PATH}")
