# Results

| Folder/File | Created by | Description |
|---|---|---|
| `evaluation/` | `08_evaluating_model.py` | Results on the validation set |
| `Test evaluation/ModernBERT_gender/` | `09_testing.py`, `10_evaluation.py` | Test predictions, metrics, classification report, and confusion matrix |
| `Test evaluation/ModernBERT_gender/group_analysis/` | `10_evaluation.py` | Metrics per political bloc and per party |
| `Test evaluation/ModernBERT_gender/error_analysis/` | `11_error_analysis.py` | Errors by speaker and checks for masking leakage (not used for the paper)|
| `ELFEN/full_mixed_model.csv` | `15_elfen_stats.py` | Mixed-effects model results for dominance, arousal, and MTLD |
| `data_split_distribution.xlsx` | `04_splitting_data.py` | Distribution of the data across the three splits |
| `full_gender_distribution.csv`, `test_gender_distribution.csv` | `12_gender_distributions.py` | Gender distribution per party |

`ELFEN/full_results.csv`, which has feature scores for every speech, is not pushed. It is created by `13_elfen_analysis.py`.
