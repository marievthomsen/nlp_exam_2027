import pandas as pd
import re

df = pd.read_csv("../Data/speeches_with_gender.csv")

# ------------------ MASKING GENDERED WORDS -----------------
replacements = {
    "han": "vedkommende",
    "hun": "vedkommende",
    "ham": "vedkommende",
    "hende": "vedkommende",
    "hans": "vedkommendes",
    "hendes": "vedkommendes",
}

pronouns = re.compile(r"\b(?:han|hun|ham|hende|hans|hendes)\b", flags=re.IGNORECASE)
titles = re.compile(r"\b(?:(?:hr|frk)\b\.?|(?:fru|frøken)\b)\s*", flags=re.IGNORECASE)

def replace_pronoun(match):
    word = match.group()
    # Keep the name "Hans"
    if word == "Hans" and re.match(r"\s+[A-ZÆØÅ]", match.string[match.end():]):
        return word
    new = replacements[word.lower()]
    return new.capitalize() if word[0].isupper() else new

def neutralise(text):
    if not isinstance(text, str):
        return text
    text = titles.sub("", text)
    return pronouns.sub(replace_pronoun, text)

df["speech_masked"] = df["text"].apply(neutralise)


# ------------------ MASKING NAMES -----------------
# Collect all first, middle and last names
name_parts = set()
for col in ["first_name", "middle_name", "last_name"]:
    for value in df[col].dropna().unique():
        name_parts.update(value.lower().split())

# Skip initials, and names that are also ordinary words
name_parts = {n for n in name_parts if len(n.rstrip(".")) > 1}
not_names = {"lykke", "pil", "rune", "liv", "bjørn", "vind", "hav", 
            "sten", "sand", "møller", "helle", "lund", "bonde", "birk"}
name_parts -= not_names

capitalised = re.compile(r"\b[A-ZÆØÅÄÖÜÉ]\w*(?:-\w+)*")

def replace_name(match):
    word = match.group()
    lower = word.lower()
    if lower in name_parts:
        return "NAVN"
    if lower.endswith("s") and lower[:-1] in name_parts:   # "Jensens"
        return "NAVNs"
    return word

# Merge full names into one token, also with initials ("Jan E. Jørgensen")
merge_names = re.compile(r"\bNAVN(?:\s+(?:[A-ZÆØÅ]\.\s*)?NAVN)+")

def mask_names(text):
    if not isinstance(text, str):
        return text
    text = capitalised.sub(replace_name, text)
    return merge_names.sub("NAVN", text)

df["speech_masked"] = df["speech_masked"].apply(mask_names)


# ------------------ MASKING POLITICAL PARTY -----------------
party_names = [
    "Det Radikale Venstre", "Radikale Venstre",
    "Det Konservative Folkeparti", "Konservative Folkeparti",
    "Dansk Folkeparti", "Socialistisk Folkeparti", "Liberal Alliance",
    "Enhedslisten", "Nye Borgerlige", "Danmarksdemokraterne",
    "Kristendemokraterne", "Kristeligt Folkeparti", "Kristelige Folkeparti",
    "Fremskridtspartiet", "Centrum-Demokraterne", "Centrum Demokraterne",
    "Centrumdemokraterne", "Retsforbundet", "Socialdemokratiet",
    "Socialdemokraterne", "Frie Grønne", "Borgernes Parti",
    # Older parties
    
    "Ny Alliance", "Frihed 2000", "Demokratisk Fornyelse", "Borgerligt Centrum",
    
    # Greenland and the Faroe Islands
    "Inuit Ataqatigiit", "Siumut", "Atassut", "Demokraatit", "Naleraq",
    "Kattusseqatigiit", "Tjóðveldisflokkurin", "Tjóðveldi",
    "Javnaðarflokkurin", "Sambandsflokkurin", "Fólkaflokkurin",
    "Sjálvstýrisflokkurin", "Miðflokkurin",

    "De Radikale", "Radikale", "Konservative", "Venstre", "Alternativet",
    "Moderaterne", "SF", "DF", "LA", "KF", "KD", "KrF", "KRF", "CD",
]

party_names = sorted(party_names, key=len, reverse=True)

party_pattern = re.compile(
    # Exact names (case-sensitive), optionally with a possessive "s"
    r"(?<!\w)(?:" + "|".join(map(re.escape, party_names)) + r")s?(?!\w)"
    # Members and adjectives (case-insensitive), e.g. "socialdemokraterne"
    r"|(?<!\w)(?i:socialdemokrat\w*|venstresocialist\w*)"
    # Party letters in brackets, e.g. "(V)" or "(Ø)"
    r"|\([A-ZÆØÅ]\)"
)

df["speech_masked"] = df["speech_masked"].str.replace(
    party_pattern, "PARTI", regex=True
)


# ------------------- CHECKS ---------------------------
# Check the name masking
print(df["speech_masked"].str.contains(r"\bNAVN\s+NAVN\b").sum())

# Check what party masked
print(df["text"].str.findall(party_pattern).explode().value_counts().head(40))


# ------------------- SAVING DATASET ---------------------------
df = df.drop(columns=["text"])

df.to_csv("../Data/speeches_with_masking.csv", index=False, encoding="utf-8-sig")