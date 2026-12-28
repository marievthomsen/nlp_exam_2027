import pandas as pd
import re

df = pd.read_csv("../Data/speeches.csv")

# ----------------- FILTERING OUT SPEECH FROM "FORMAND" ----------------
before = len(df)
df = df[~df["chair"]].reset_index(drop=True)

print(f"Removed {before - len(df)} chair rows, {len(df)} remaining")
print("Any chair=True left:", df["chair"].any())


# ---------------- ORGANISING NAMES --------------------
# Clean up extra spaces
df["speaker"] = df["speaker"].str.split().str.join(" ")

parts = df["speaker"].str.split()

df["first_name"] = parts.str[0].fillna("")
df["last_name"] = parts.apply(lambda p: p[-1] if len(p) > 1 else "")
df["middle_name"] = parts.apply(lambda p: " ".join(p[1:-1]))

# Check the result on unique speakers
names = df[["speaker", "first_name", "middle_name", "last_name"]].drop_duplicates()
print(names.head(10).to_string(index=False))


# ----------------- CREATING SPEAKER ID ----------------
# Assign a unique integer ID to each full name
df["speaker_id"] = pd.factorize(df["speaker"])[0] + 1

# Check unique speakers
print("Number of unique speakers:", df["speaker_id"].nunique())


# ------------- CLEANING "STATSMINISTEREN" IN PARTY --------------
# Extract date from parid
df["date"] = pd.to_datetime(
    df["parid"].astype(str).str[:10],
    format="%Y-%m-%d"
)

# Assign Statsministeren to the PM's party at the time
pm_periods = [
    ("1997-01-01", "2001-11-27", "S"),
    ("2001-11-27", "2009-04-05", "V"),
    ("2009-04-05", "2011-10-03", "V"),
    ("2011-10-03", "2015-06-28", "S"),
    ("2015-06-28", "2019-06-27", "V"),
    ("2019-06-27", None, "S"),
]

for start, end, party in pm_periods:
    mask = (
        (df["group"] == "Statsministeren") &
        (df["date"] >= start)
    )

    if end is not None:
        mask &= df["date"] < end

    df.loc[mask, "group"] = party

# Check remaining Statsministeren observations
print("Remaining Statsministeren:",
      (df["group"] == "Statsministeren").sum())

# Check party distribution
print(df["group"].value_counts(dropna=False))


# ----------------- CREATING RØD/BLÅ BLOK ----------------

red_bloc = [
    "S",       # Socialdemokratiet
    "SF",      # Socialistisk Folkeparti
    "EL",      # Enhedslisten
    "RV",      # Radikale Venstre
    "ALT",     # Alternativet
    "FG"       # Frie Grønne
]

blue_bloc = [
    "V",       # Venstre
    "KF",      # Det Konservative Folkeparti
    "DF",      # Dansk Folkeparti
    "LA",      # Liberal Alliance
    "DD",      # Danmarksdemokraterne
    "NB",      # Nye Borgerlige
    "BP",      # Borgernes Parti
    "NY",      # Ny Alliance
    "FP",      # Fremskridtspartiet
    "FRI"      # Frihed 2000
]

df["bloc"] = df["group"].apply(
    lambda x: (
        "red" if x in red_bloc
        else "blue" if x in blue_bloc
        else "others"
    )
)

print(df["bloc"].value_counts(dropna=False))

print(
    df[df["bloc"] == "others"]["group"]
    .value_counts(dropna=False)
)

# ----------------- FILTERING TO ONLY INCLUDE DATA FROM API ----------------


# ----------------- SAVING TO CSV ----------------
df.to_csv("../Data/speeches_filtered.csv", index=False, encoding="utf-8-sig")