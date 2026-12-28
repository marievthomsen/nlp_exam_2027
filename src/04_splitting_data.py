from pathlib import Path
from datasets import load_dataset, ClassLabel
from sklearn.model_selection import StratifiedGroupKFold
from transformers import AutoTokenizer, AutoModelForSequenceClassification, DataCollatorWithPadding
from transformers import TrainingArguments, Trainer
import torch
import evaluate
import numpy as np
import pandas as pd

df = pd.read_csv("../Data/speeches_with_masking.csv")

# ------------------ CREATING STRATIFICATION VARIABLE -----------------
# Combine gender and political party
df["stratification"] = (
    df["gender"].astype(str) + "_" +
    df["bloc"].astype(str))

print(df["stratification"].value_counts())

# ------------------ SPLITTING THE DATA -----------------
# Splitting into train (80), val (10), and test (10) stratifying by speaker
# First split: 80% train, 20% temporary
sgkf_1 = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=2003
)

train_idx, temp_idx = next(
    sgkf_1.split(
        df,
        y=df["stratification"],
        groups=df["speaker_id"]
    )
)

train = df.iloc[train_idx].copy()
temp = df.iloc[temp_idx].copy()


# Second split: 50% validation, 50% test
sgkf_2 = StratifiedGroupKFold(
    n_splits=2,
    shuffle=True,
    random_state=2003
)

val_idx, test_idx = next(
    sgkf_2.split(
        temp,
        y=temp["stratification"],
        groups=temp["speaker_id"]
    )
)

val = temp.iloc[val_idx].copy()
test = temp.iloc[test_idx].copy()

# ------------------------- EVALUATING SPLITS --------------------------

splits = {
    "Train": train,
    "Validation": val,
    "Test": test
}

category_order = [
    "dreng_blue", "pige_blue",
    "dreng_red", "pige_red",
    "dreng_others", "pige_others"
]

split_order = ["Train", "Validation", "Test"]

total_speeches = sum(len(df) for df in splits.values())
rows = []

for split in split_order:
    df = splits[split]

    for category in category_order:
        group = df[df["stratification"] == category]

        rows.append({
            "Subset": split,
            "Gender × Bloc": category,
            "Speeches (n)": len(group),
            "Speeches (%)": len(group) / len(df) * 100,
            "Unique speakers": group["speaker_id"].nunique(),
            "Total words": group["parawordcount"].sum(),
            "Mean words/speech": group["parawordcount"].mean()
        })

    rows.append({
        "Subset": split,
        "Gender × Bloc": "TOTAL",
        "Speeches (n)": len(df),
        "Speeches (%)": len(df) / total_speeches * 100,
        "Unique speakers": df["speaker_id"].nunique(),
        "Total words": df["parawordcount"].sum(),
        "Mean words/speech": df["parawordcount"].mean()
    })

final_table = pd.DataFrame(rows)

# Format numbers
final_table["Speeches (%)"] = final_table["Speeches (%)"].map(lambda x: f"{x:.2f}")
final_table["Total words"] = final_table["Total words"].map(lambda x: f"{x:,.0f}")
final_table["Mean words/speech"] = final_table["Mean words/speech"].map(lambda x: f"{x:.2f}")

# Export to Excel
final_table.to_excel("../Results/data_split_distribution.xlsx", index=False)

# ------------------------ SAVING THE SPLITS --------------------------
train.to_csv("../Data/training_data.csv", index=False, encoding="utf-8-sig")
val.to_csv("../Data/validation_data.csv", index=False, encoding="utf-8-sig")
test.to_csv("../Data/test_data.csv", index=False, encoding="utf-8-sig")