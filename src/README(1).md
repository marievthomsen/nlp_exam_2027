# Source code

Scripts are numbered in the order they should be run. Run them from inside this folder.

| Script | Description | GPU |
|---|---|---|
| **Preprocessing** | | |
| `00_loading_rds.py` | Converts the corpus from `.rds` to `.csv` | |
| `01_cleaning.py` | Removes chair speeches, creates speaker IDs, and cleans party and bloc | |
| `02_appending_gender.py` | Adds speaker gender from the name list, with manual handling of missing and unisex names | |
| `03_masking.py` | Masks names, pronouns, and parties, and removes titles such as "hr." and "fru" | |
| `04_splitting_data.py` | Splits the data 80/10/10 by speaker, stratified by gender and bloc | |
| `05_tokenisation.py` | Tokenises the text for ModernBERT | |
| **Classification** | | |
| `06_hyperparameter_optimisation.py` | Searches for hyperparameters with Optuna | Yes |
| `07_finetuning_BERT.py` | Fine-tunes ModernBERT-large | Yes |
| `08_evaluating_model.py` | Evaluates the model on the validation set | Yes |
| `09_testing.py` | Generates and saves predictions for the test set | Yes |
| `10_evaluation.py` | Calculates test metrics overall, per bloc, and per party | |
| `11_error_analysis.py` | Examines errors by speaker and checks for masking leakage | |
| `12_gender_distributions.py` | Calculates the gender distribution per party | |
| **Linguistic features** | | |
| `13_elfen_analysis.py` | Extracts dominance, arousal, and lexical diversity (MTLD) | |
| `14_elfen_plotting.py` | Plots the features over time by gender | |
| `15_elfen_stats.py` | Fits the linear mixed-effects models | |
