
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt

from datasets import load_from_disk
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)


# ---------------- HOUSE KEEPING :) ---------------------

ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "Data" / "tokenized"
MODEL_PATH = ROOT / "models" / "ModernBERT_gender_finetuned"
OUTPUT_PATH = ROOT / "Results" / "Test evaluation" / "ModernBERT_gender"

OUTPUT_PATH.mkdir(parents=True, exist_ok=True)

LABEL_NAMES = ["dreng", "pige"]
LABEL_IDS = [0, 1]

BATCH_SIZE = 2
SEED = 2003


# ------------------ DEVICE ----------------------

torch.manual_seed(SEED)
np.random.seed(SEED)

if torch.cuda.is_available():
    device = "cuda"
    print(f"Using GPU: {torch.cuda.get_device_name(0)}")
else:
    device = "cpu"
    print("Using CPU")

bf16_supported = (
    torch.cuda.is_available()
    and torch.cuda.is_bf16_supported()
)

print(f"BF16 supported: {bf16_supported}")

# ---------------- LOAD TOKENIZER AND MODEL ---------------

print("\nLoading tokenizer and fine-tuned model...")

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_PATH
)

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_PATH
)

model.eval()

print("Model loaded successfully.")
print(f"Model: {MODEL_PATH}")


# -------------- LOAD TEST DATA ------------------

print("\nLoading tokenized dataset...")

dataset = load_from_disk(str(DATA_PATH))
test_dataset = dataset["test"]

# --------------- PADDING --------------------

data_collator = DataCollatorWithPadding(
    tokenizer=tokenizer,
    pad_to_multiple_of=8,
)


# ------------------ EVALUATION CONFIG -------------------

training_args = TrainingArguments(
    output_dir=str(OUTPUT_PATH / "trainer_tmp"),
    per_device_eval_batch_size=BATCH_SIZE,
    dataloader_num_workers=0,
    bf16=bf16_supported,
    fp16=False,
    report_to="none",
    seed=SEED,
    remove_unused_columns=True,
)


# ------------------- INITIALISING TRAINER ---------------------

trainer = Trainer(
    model=model,
    args=training_args,
    data_collator=data_collator,
    processing_class=tokenizer,
)

print("\nRunning predictions on the test set...")

predictions = trainer.predict(test_dataset)

logits = predictions.predictions

if isinstance(logits, tuple):
    logits = logits[0]

y_true = predictions.label_ids

# Convert logits into probabilities using softmax
logits = np.asarray(logits)

exp_logits = np.exp(
    logits - np.max(logits, axis=1, keepdims=True)
)

probabilities = exp_logits / exp_logits.sum(
    axis=1, keepdims=True
)

# Predicted class
y_pred = np.argmax(probabilities, axis=1)

print("Predictions completed.")

# ------------------- SAVE ----------------------

print("\nSaving predictions...")

prediction_df = pd.DataFrame({
    "test_index": np.arange(len(y_true)),
    "true_label": y_true,
    "predicted_label": y_pred,
    "true_gender": [LABEL_NAMES[i] for i in y_true],
    "predicted_gender": [LABEL_NAMES[i] for i in y_pred],
    "prob_dreng": probabilities[:, 0],
    "prob_pige": probabilities[:, 1],
    "correct": y_true == y_pred,
})

# Include speech text and available metadata if retained
metadata_columns = [
    "text",
    "speaker_id",
    "party",
    "date",
]

for column in metadata_columns:
    if column in test_dataset.column_names:
        prediction_df[column] = test_dataset[column]

prediction_df.to_csv(
    OUTPUT_PATH / "test_predictions.csv",
    index=False,
    encoding="utf-8-sig",
)

# Also save compact NumPy output
np.savez_compressed(
    OUTPUT_PATH / "test_predictions.npz",
    y_true=y_true,
    y_pred=y_pred,
    probabilities=probabilities,
)


# ------------ SAVE MISCLASSIFIED SPEECHES FOR POTENTIAL ERROR ANALYSIS --------------

errors = prediction_df[
    prediction_df["correct"] == False
].copy()

errors.to_csv(
    OUTPUT_PATH / "test_misclassified.csv",
    index=False,
    encoding="utf-8-sig",
)

print(f"\nMisclassified speeches: {len(errors):,}")
print(
    f"Error rate: "
    f"{len(errors) / len(prediction_df) * 100:.2f}%"
)

