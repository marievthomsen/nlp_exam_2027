import pandas as pd

names = pd.read_excel("../Data/alle_navne.xlsx")
speeches = pd.read_csv("../Data/speeches_filtered.csv")

# ----------------- Cleaning the names dataset ------------------
# Clean the name list
names["first_name"] = names["Navn"].str.strip().str.lower()
names["gender"] = names["Køn"].str.strip().str.lower()

# Names listed with more than one gender become "unisex"
names = (names.groupby("first_name", as_index=False)["gender"]
              .agg(lambda g: g.iloc[0] if len(g) == 1 else "unisex"))


# ----------------- Cleaning the Folketinget dataset ------------------
speeches["first_name"] = speeches["first_name"].str.strip().str.lower()
speeches["middle_name"] = speeches["middle_name"].str.strip().str.lower()
speeches["last_name"] = speeches["last_name"].str.strip().str.lower()
speeches["speaker"] = speeches["speaker"].str.strip().str.lower()

# Exclude speeches without a speaker name
n_before = len(speeches)
speeches = speeches.dropna(subset=["first_name"]).copy()
print(n_before - len(speeches), "rows without a first name removed")


# ----------------- Merging ------------------
speeches = speeches.merge(names, on="first_name", how="left", validate="many_to_one")


# ----------------- Handling missing names in name list ------------------
# Remove artifact rows
speeches = speeches[~speeches["first_name"].isin(["mødeslut", "pause"])].copy()

# Add gender for the missing names
missing = {
    "sólbjørg": "pige",
    "aki-matilda": "pige",
    "stén": "dreng",
    "johs.": "dreng", 
    "lars-emil": "dreng",
    "hp":"dreng",
    "inge-lene":"pige",
    "inga-britt": "pige",
    "kuupik": "dreng",
    "hans-pavia": "dreng",
    "anfinn": "dreng",
    "nils-ole": "dreng",
    "lorentzen": "pige",
    "lillelund": "pige",
    "hjermind": "pige",
    "bech": "pige",
    "kristensen": "dreng",
    "olsen": "pige",
    "trane": "pige",
    "vigsø": "pige"
}

speeches["gender"] = speeches["gender"].fillna(speeches["first_name"].map(missing))

# ----------------- Handling unisex names ------------------
women = [
    "sascha faxe", "lykke friis", "marion pedersen", "pil christensen", 
    "sandy brinck", "joan erlandsen"
]

men = [
    "benny engelbrecht", "kim andersen", "alex ahrendtsen",
    "rené christensen", "alex vanopslagh", "dan jørgensen", "kim valentin",
    "kim christiansen", "orla hav", "rené gade", "manu sareen",
    "nadeem farooq", "orla østerby", "kris skriver",
    "kim mortensen", "kim aas", "rené björnsson", "noah sturis",
    "danny malkowski", "rené skau björnsson", "danny k. malkowski",
    "kim edberg andersen", "kris jensen skriver", "kim behnke",  "kim nøhr skibsted", 
    "kai dige bach", "kim mouritsen", "gert petersen", "rené skau johansen",
    "freddie h. madsen", "kim sejr"
]

manual = {**{n: "pige" for n in women}, **{n: "dreng" for n in men}}

speeches["gender"] = speeches["speaker"].map(manual).fillna(speeches["gender"])


# ----------------- Checks ------------------
print(speeches["gender"].value_counts(dropna=False))
print("Still unisex:", speeches.loc[speeches["gender"] == "unisex", "speaker"].unique())

unmatched = speeches[speeches["gender"].isna()]

print(unmatched["first_name"].nunique(), "unique first names without gender")
print(unmatched.groupby(["first_name", "speaker"]).size()
      .sort_values(ascending=False).to_string())

# ----------------- Saving as csv ------------------
speeches.to_csv("../Data/speeches_with_gender.csv", index=False, encoding="utf-8-sig")