import json
from pathlib import Path

import optuna
from optuna.trial import TrialState
import torch
from datasets import load_from_disk
from sklearn.metrics import accuracy_score, f1_score
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          DataCollatorWithPadding, Trainer, TrainingArguments, set_seed, TrainerCallback)


SMOKE_TEST = False       # True = tiny run to check it works
TRAIN_SUBSET = 100_000
VAL_SUBSET = 15_000

ROOT = Path(__file__).resolve().parents[1]
model_id = "AI-Sweden-Models/ModernBERT-large"
model_path = ROOT / "models" / "hf"
out_dir = ROOT / "output"
out_dir.mkdir(exist_ok=True)
set_seed(2003)

tokenized = load_from_disk(str(ROOT / "Data" / "tokenized"))
n_train, n_val = (200, 100) if SMOKE_TEST else (TRAIN_SUBSET, VAL_SUBSET)
train_data = tokenized["train"].shuffle(seed=2003).select(range(n_train))
val_data = tokenized["validation"].shuffle(seed=2003).select(range(n_val))

tokenizer = AutoTokenizer.from_pretrained(model_id, cache_dir=model_path)

def model_init():   # gives every trial a fresh model
    return AutoModelForSequenceClassification.from_pretrained(
        model_id, num_labels=2, cache_dir=model_path)

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = logits.argmax(axis=-1)
    return {"accuracy": accuracy_score(labels, preds),
            "f1": f1_score(labels, preds, average="macro")}

args = TrainingArguments(
    output_dir=str(ROOT / "output" / "tuning"),
    eval_strategy="epoch",
    save_strategy="no",
    per_device_train_batch_size=2,
    per_device_eval_batch_size=4,
    gradient_accumulation_steps=16,
    warmup_steps=100,
    bf16=torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
    report_to="none",
)

trainer = Trainer(
    model_init=model_init,
    args=args,
    train_dataset=train_data,
    eval_dataset=val_data,
    processing_class=tokenizer,
    data_collator=DataCollatorWithPadding(tokenizer),
    compute_metrics=compute_metrics,
)

def search_space(trial):
    return {
        "learning_rate": trial.suggest_float("learning_rate", 1e-5, 5e-5, log=True),
        "weight_decay": trial.suggest_float("weight_decay", 0.0, 0.3),
        "num_train_epochs": trial.suggest_int("num_train_epochs", 1, 3),
    }

# Configure pruning
pruner = optuna.pruners.MedianPruner(
    n_startup_trials=3,
    n_warmup_steps=0
)

# Separate smoke-test and real optimisation databases
study_name = (
    "modernbert_smoke"
    if SMOKE_TEST
    else "modernbert_optimization"
)

storage_path = ROOT / "output" / f"{study_name}.db"
storage_url = f"sqlite:///{storage_path}"

# Load existing study, if available, to count completed trials
try:
    existing_study = optuna.load_study(
        study_name=study_name,
        storage=storage_url
    )
    completed = sum(
        t.state == TrialState.COMPLETE
        for t in existing_study.trials
    )
except KeyError:
    completed = 0

# Maximum number of completed trials
max_trials = 2 if SMOKE_TEST else 10
remaining = max(0, max_trials - completed)

print(f"Previously completed trials: {completed}")
print(f"Remaining trials: {remaining}")

# Run optimisation
if remaining > 0:

    best = trainer.hyperparameter_search(
        hp_space=search_space,
        compute_objective=lambda metrics: metrics["eval_f1"],
        direction="maximize",
        backend="optuna",
        n_trials=remaining,
        study_name=study_name,
        storage=storage_url,
        load_if_exists=True,
        pruner=pruner
    )

    print("Best result:", best)

else:
    print("Maximum number of completed trials reached.")

# Retrieve best result from persistent storage
study = optuna.load_study(
    study_name=study_name,
    storage=storage_url
)

if any(t.state == TrialState.COMPLETE for t in study.trials):

    print("Best F1:", study.best_value)
    print("Best hyperparameters:", study.best_params)

    if not SMOKE_TEST:
        (ROOT / "output" / "best_params.json").write_text(
            json.dumps(study.best_params, indent=2)
        )

else:
    print("No completed trials available.")