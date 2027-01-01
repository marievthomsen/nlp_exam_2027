# Data

The data is not pushed to GitHub. Download the three files below and place them in this folder with **exactly these file names**.

| File | Source |
|---|---|
| `paradf-v3.rds` | *Danish Legislative Speech Corpus* by Frederik Hjorth, Harvard Dataverse, version 3. https://doi.org/10.7910/DVN/PNCBKF.|
| `alle_navne.xlsx` | Approved first names from [Familieretshuset](https://familieretshuset.dk/navne/navne/navnelister). Needs the columns `Navn` and `Køn`.|

Before running any code, the folder should look like this:

```
Data
├── README.md
├── paradf-v3.rds
├── alle_navne.xlsx
└── Danish-NRC-VAD-Lexicon.txt
```

## Files created by the pipeline

| File | Created by | Description |
|---|---|---|
| `speeches.csv` | `00_loading_rds.py` | Raw corpus converted to CSV |
| `speeches_filtered.csv` | `01_cleaning.py` | Chair speeches removed, party and bloc cleaned |
| `speeches_with_gender.csv` | `02_appending_gender.py` | Speaker gender added |
| `speeches_with_masking.csv` | `03_masking.py` | Names, pronouns, titles, and parties masked |
| `training_data.csv`, `validation_data.csv`, `test_data.csv` | `04_splitting_data.py` | 80/10/10 split with no speaker overlap |
| `tokenized/` | `05_tokenisation.py` | Tokenised Hugging Face dataset |

Gender is coded as in the name list: `dreng` = male (label 0) and `pige` = female (label 1).
