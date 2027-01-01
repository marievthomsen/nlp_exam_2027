# Gender Differences in Danish Parliamentary Speech

Exam project for the Natural Language Processing course, MSc in Cognitive Science, 2026.

## 📖 About

This repository contains the code for a study of whether speaker gender can be predicted from speeches in the Danish Parliament (1997–2026). The project addresses three research questions:

1. Can female and male speakers be differentiated in political speech using classification?
2. Can female and male speakers *within the same party* be differentiated?
3. Do dominance, emotional arousal, and lexical diversity differ between men and women in a political context?

A Scandinavian [ModernBERT-large](https://huggingface.co/AI-Sweden-Models/ModernBERT-large) is fine-tuned to classify speaker gender, with names, pronouns, and party names masked. Linguistic features are extracted with ELFEN and compared using linear mixed-effects models.

<p align="center">
  <img src="Plots/Gender_classification_pipeline.png" alt="Project pipeline" width="450">
</p>
### Main results

| Metric (test set: 176,453 speeches, 95 speakers) | Score |
|---|---|
| Accuracy | 0.672 (majority baseline: 0.651) |
| Macro F1 | 0.600 |
| ROC-AUC | 0.666, 95% CI [0.614, 0.728] |

### Project overview

| Folder/File | Description |
|---|---|
| `Data/` | Instructions for obtaining the data. The data itself is not pushed. |
| `Plots/` | Figures used in the paper. |
| `Results/` | Evaluation results, error analysis, and mixed-model output. |
| `Retrieving API data/` | Scripts that download transcripts directly from the Danish Parliament. Not used by the pipeline in `src/`. |
| `output/` | Optuna study and the best hyperparameters. |
| `src/` | All code for the analysis, numbered in the order it should be run. |
| `requirements.txt` | Python packages. |
| `setup.sh` | Creates a virtual environment and installs the packages. |

For details on each script, see [src/README.md](src/README.md).

## 💻 Technical Requirements

The code was run on UCloud using Python version 1.14.00. Hyperparameter optimisation and fine-tuning were run on 1/7 GPU model.

- Python 3.11 or 3.12 is recommended. `transformers` 5.27.1 requires at least 3.11.
- A GPU is recommended for scripts `06`–`09`.
- Script `13` uses 32 CPU cores by default. Change `CPUS` at the top of the script to match your machine.

## 🛠️ Setup

**1. Clone the repository**

```bash
git clone https://github.com/marievthomsen/nlp_exam_2027.git
cd nlp_exam_2027
```

**2. Create the virtual environment and install packages**

```bash
bash setup.sh
```

**3. Download the data**

Follow the instructions in [Data/README.md](Data/README.md).

## 🚀 Usage

Run all scripts **from inside the `src` folder**, as several of them use relative paths:

```bash
# activate the environment
source .venv/bin/activate

# run a script
cd src
python 00_loading_rds.py

# quit the environment
deactivate
```

### Reproducibility notes

- The seed is set to `2003` for data splitting, hyperparameter optimisation, and fine-tuning.
- The hyperparameter search used a random subset of 100,000 training and 15,000 validation speeches. Of the 10 trials, 3 were completed and 7 were pruned.
- The fine-tuned model weights are not included because of their size. Small differences may occur when retraining on other hardware.

## 💬 Contact

Created by [marievthomsen](https://github.com/marievthomsen).
Email: 202208819@post.au.dk
