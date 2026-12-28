import json
from pathlib import Path
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

import torch
from datasets import load_from_disk
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          DataCollatorWithPadding, Trainer, TrainingArguments, set_seed)

# -------------------------- MODEL ---------------------------
ROOT = Path(__file__).resolve().parents[1]

# Set seed for reproducibility
set_seed(2003)

model_id = "AI-Sweden-Models/ModernBERT-large"
model_path = ROOT / "models" / "hf"

# GPU or CPU? Default to CPU if no GPU available
device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
print(f"Using device: {device}")

# ------------------------ LOADING MODEL AND TOKENIZER ----------------
tokenizer = AutoTokenizer.from_pretrained(
    model_id,
    cache_dir=model_path
)

model = AutoModelForSequenceClassification.from_pretrained(
    model_id,
    num_labels=2,
    cache_dir=model_path
)
# ------------------------- LOADING DATA -----------------------
tokenized = load_from_disk(str(ROOT / "Data" / "tokenized"))
train_data = tokenized["train"]
val_data = tokenized["validation"]

# ------------------------- TRAINING ARGS ---------------------------

# From hyperparameter optimisation
n_epochs = 1 
learning_rate = 1.384484791344367e-05
weight_decay = 0.17016

output_dir = ROOT / "training" / "ModernBERT_gender"
output_dir.mkdir(parents=True, exist_ok=True)

training_args = TrainingArguments(
   output_dir=output_dir,
   learning_rate=learning_rate,
   per_device_train_batch_size=4,
   per_device_eval_batch_size=4,
   gradient_accumulation_steps=16,
   num_train_epochs=n_epochs,
   weight_decay=weight_decay,
   load_best_model_at_end=False,
   save_strategy="steps",
   save_steps=500,
   save_total_limit=2,
   eval_strategy="epoch",
   report_to="none",
   gradient_checkpointing=True  # NEW

)

# ------------------------- PADDING --------------------------
data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

# ------------------------- DEFINING EVALUATION METRICS -----------------------
def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)

    return {
        "accuracy": accuracy_score(labels, predictions),

        "precision_macro": precision_score(
            labels, predictions,
            average="macro",
            zero_division=0
        ),

        "recall_macro": recall_score(
            labels, predictions,
            average="macro",
            zero_division=0
        ),

        "f1": f1_score(
            labels, predictions,
            average="macro",
            zero_division=0
        )
    }

# ---------------------- TRAINING -----------------------
trainer = Trainer(
   model=model,
   args=training_args,
   train_dataset=train_data,
   eval_dataset=val_data,
   processing_class=tokenizer,
   data_collator=data_collator,
   compute_metrics=compute_metrics,
)

from transformers.trainer_utils import get_last_checkpoint

# Check whether a previous checkpoint exists
last_checkpoint = get_last_checkpoint(str(output_dir))

if last_checkpoint is not None:
    print(f"Resuming training from: {last_checkpoint}")
else:
    print("No checkpoint found. Starting training from scratch.")

trainer.train(
    resume_from_checkpoint=last_checkpoint
)

# --------------------- EVALUATE ----------------------
metrics = trainer.evaluate()

print("Validation metrics:")
print(metrics)

output_dir.mkdir(parents=True, exist_ok=True)

with open(output_dir / "validation_metrics.json", "w") as f:
    json.dump(metrics, f, indent=2)

# ------------------- SAVE FINETUNED MODEL ---------------
final_model_path = ROOT / "models" / "ModernBERT_gender_finetuned"
final_model_path.mkdir(parents=True, exist_ok=True)

trainer.save_model(str(final_model_path))
tokenizer.save_pretrained(str(final_model_path))

print(f"Fine-tuned model saved to: {final_model_path}")