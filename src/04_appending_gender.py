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
parts = speeches["first_name"].str.strip().str.lower().str.split(n=1)
speeches["first_name"] = parts.str[0]
speeches["middle_name"] = parts.str[1]
speeches["last_name"] = speeches["last_name"].str.strip().str.lower()

# Exclude speeches without a speaker name
n_before = len(speeches)
speeches = speeches.dropna(subset=["first_name"]).copy()
print(n_before - len(speeches), "rows without a first name removed")

# Full name 
speeches["full_name"] = (
    speeches["first_name"] + " "
    + speeches["middle_name"].fillna("") + " "
    + speeches["last_name"].fillna("")
).str.split().str.join(" ").str.title()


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
    "hp":"dreng"
}
speeches["gender"] = speeches["gender"].fillna(speeches["first_name"].map(missing))


# ----------------- Handling unisex names ------------------
women = [
    "Anne Baastrup", "Mai Mercado", "Marie Krarup", "Mai Villadsen",
    "Maria Gjerding", "Marie Bjerre", "Sascha Faxe", "Anne Berthelsen",
    "Lykke Friis", "Anne Paulin", "Mai Henriksen", "Maria Durhuus",
    "Anne Østergaard", "Anne Hegelund", "Anne Andersen", "Anne Holmsgaard",
    "Anne Callesen", "Marion Pedersen", "Anne Rasmussen", "Marie Brixtofte",
    "Anne Sina", "Pil Christensen", "Maria Sloth", "Maria Gudme",
    "Anne Marie Geisler Andersen", "Anne Grete Holmsgaard",
    "Maria Reumert Gjerding", "Anne Valentina Berthelsen",
    "Anne Honoré Østergaard", "Anne Sophie Callesen",
    "Maria Georgi Sloth",
]

men = [
    "Benny Engelbrecht", "Kim Andersen", "Alex Ahrendtsen", "Jan Jørgensen",
    "René Christensen", "Alex Vanopslagh", "Dan Jørgensen", "Kim Valentin",
    "Kim Christiansen", "Orla Hav", "René Gade", "Manu Sareen",
    "Nadeem Farooq", "Jan Johansen", "Orla Østerby", "Kris Skriver",
    "Kim Mortensen", "Kim Aas", "Jan Messmann", "René Björnsson",
    "Noah Sturis", "Jan Larsen", "Jan Carlsen", "Jan Callesen",
    "Danny Malkowski", "Jan Herskov",
    "René Skau Björnsson", "Jan E. Jørgensen", "Jan Erik Messmann",
    "Jan Rytkjær Callesen", "Danny K. Malkowski", "Jan Bjergskov Larsen",
    "Kim Edberg Andersen", "Kris Jensen Skriver",
]

manual = {**{n: "pige" for n in women}, **{n: "dreng" for n in men}}

speeches["gender"] = speeches["full_name"].map(manual).fillna(speeches["gender"])


# ----------------- Checks ------------------
print(speeches["gender"].value_counts(dropna=False))
print("Still unisex:", speeches.loc[speeches["gender"] == "unisex", "full_name"].unique())


# ----------------- Saving as csv ------------------
speeches.to_csv("../Data/speeches_with_gender.csv", index=False, encoding="utf-8-sig")