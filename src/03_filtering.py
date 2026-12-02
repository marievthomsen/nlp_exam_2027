import pandas as pd
import re

df = pd.read_csv("../Data/raw_text_data.csv")

# ----------------- FILTERING OUT SPEECH FROM "FORMAND" ----------------
chair_roles = ["formand", "midlertidig formand", "aldersformand"]

is_chair = df["role"].str.strip().str.lower().isin(chair_roles)
print(is_chair.sum(), "chair speeches removed")

df = df[~is_chair].copy()

print(len(df), "speeches remain")
print(df["gender"].value_counts(normalize=True))

# ----------------- SPLITTING LONG SPEECHES FOR BERT ----------------



df.to_csv("../Data/speeches_filtered.csv", index=False, encoding="utf-8-sig")