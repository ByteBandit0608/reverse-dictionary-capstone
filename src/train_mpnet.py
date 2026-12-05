"""
Reproducible MPNet fine-tuning for the Reverse Dictionary project.
"""

from pathlib import Path
import argparse

import pandas as pd
from datasets import Dataset
from sentence_transformers import (
    SentenceTransformer,
    SentenceTransformerTrainer,
    SentenceTransformerTrainingArguments,
    losses,
)
from sentence_transformers.training_args import BatchSamplers


ROOT = Path(__file__).resolve().parents[1]

TRAIN_FILE = ROOT / "results" / "stage6_finetuning" / "training_triplets.csv"
VAL_FILE = ROOT / "results" / "stage6_finetuning" / "validation_triplets.csv"

MODEL_NAME = "sentence-transformers/all-mpnet-base-v2"


def load_dataset(path):
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    df = pd.read_csv(path)

    required = ["anchor", "positive", "negative"]
    missing = [col for col in required if col not in df.columns]

    if missing:
        raise ValueError(f"Missing columns in {path.name}: {missing}")

    df = df[required].dropna().reset_index(drop=True)

    return Dataset.from_pandas(df, preserve_index=False)


def train(output_dir):
    print("Loading training data...")
    train_dataset = load_dataset(TRAIN_FILE)

    print("Loading validation data...")
    val_dataset = load_dataset(VAL_FILE)

    print("Training examples:", len(train_dataset))
    print("Validation examples:", len(val_dataset))

    print("Loading base model:", MODEL_NAME)
    model = SentenceTransformer(MODEL_NAME)
    model.max_seq_length = 128

    train_loss = losses.MultipleNegativesRankingLoss(
        model=model,
        scale=20.0,
        hardness_mode="hard_negatives",
        hardness_strength=5.0,
    )

    training_args = SentenceTransformerTrainingArguments(
        output_dir=str(output_dir),

        num_train_epochs=2,
        per_device_train_batch_size=8,
        gradient_accumulation_steps=2,
        learning_rate=2e-5,
        warmup_steps=0.1,
        weight_decay=0.01,

        fp16=True,
        bf16=False,

        batch_sampler=BatchSamplers.NO_DUPLICATES,

        eval_strategy="epoch",
        per_device_eval_batch_size=8,

        save_strategy="epoch",
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,

        logging_steps=100,
        logging_first_step=True,
        seed=2026,
        data_seed=2026,
        report_to="none",
    )

    trainer = SentenceTransformerTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        loss=train_loss,
    )

    print("Starting fine-tuning...")
    train_result = trainer.train()

    final_dir = output_dir.parent / "mpnet_finetuned_final"
    final_dir.mkdir(parents=True, exist_ok=True)

    trainer.model.save(str(final_dir))

    print("\nFine-tuning complete.")
    print("Final model:", final_dir)
    print("Training metrics:", train_result.metrics)
    print("Best checkpoint:", trainer.state.best_model_checkpoint)
    print("Best validation loss:", trainer.state.best_metric)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "artifacts" / "mpnet_finetuned",
    )
    args = parser.parse_args()

    train(args.output_dir)
