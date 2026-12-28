from pathlib import Path
from datasets import load_dataset, ClassLabel, DatasetDict, Dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification, DataCollatorWithPadding
from transformers import TrainingArguments, Trainer
import torch
import evaluate
import numpy as np
import pandas as pd

train = pd.read_csv("../Data/training_data.csv")
val = pd.read_csv("../Data/validation_data.csv")
test = pd.read_csv("../Data/test_data.csv")

# ----------------- PREPARING DATA ----------------
# Define label mapping
label_mapping = {
    "dreng": 0,
    "pige": 1
}

# Process all three subsets
for name, df in {
    "train": train,
    "validation": val,
    "test": test
}.items():

    # Rename gender and speech column
    df = df.rename(columns={"gender": "label"})
    df = df.rename(columns={"speech_masked": "text"})

    # Convert gender labels to numeric
    df["label"] = df["label"].map(label_mapping)

    # Keep only text and label
    df = df[["text", "label"]]

    # Update original dataframe variables
    if name == "train":
        train = df
    elif name == "validation":
        val = df
    else:
        test = df


# ----------------- CONVERTING DATASETS TO HUGGINGFACE ----------------
dataset = DatasetDict({
    "train": Dataset.from_pandas(train, preserve_index=False),
    "validation": Dataset.from_pandas(val, preserve_index=False),
    "test": Dataset.from_pandas(test, preserve_index=False),
})

# ----------------- LOADING MODEL AND TOKENIZER ----------------

num_classes=2
path = Path.cwd()

# define model + where to cache it (downloaded automatically on first run)
model_path = path.parents[0] / "models" / "hf"
model_id = "AI-Sweden-Models/ModernBERT-large"

tokenizer = AutoTokenizer.from_pretrained(model_id, cache_dir=model_path)

# --------------------- TOKENIZING ------------------------
def tokenize(batch):
    return tokenizer(batch["text"], truncation=True, max_length=8192)

tokenized = dataset.map(tokenize, batched=True, remove_columns=["text"])

# --------------------- SAVING TOKENIZED ------------------------
data_path = path.parents[0] / "Data"

tokenized.save_to_disk(str(data_path / "tokenized"))
print(tokenized)
