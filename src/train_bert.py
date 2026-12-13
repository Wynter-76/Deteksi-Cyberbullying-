import argparse
import os
import random
import sys

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("PYTHONUNBUFFERED", "1")

import numpy as np
import pandas as pd
import torch
from datasets import Dataset
from sklearn.metrics import accuracy_score, classification_report, f1_score
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
    set_seed,
)

UAS_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if UAS_ROOT not in sys.path:
    sys.path.insert(0, UAS_ROOT)

from src.preprocess import clean_text

SEED = 42
MODEL_NAME = "indobenchmark/indobert-base-p1"
PROCESSED_DIR = os.path.join(UAS_ROOT, "data", "processed")
OUTPUT_DIR = os.path.join(UAS_ROOT, "models", "indobert")
LABEL2ID = {"aman": 0, "bullying": 1}
ID2LABEL = {0: "aman", 1: "bullying"}


def set_all_seeds(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    set_seed(seed)


def compute_metrics(eval_pred) -> dict:
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {
        "accuracy": float(accuracy_score(labels, preds)),
        "f1_macro": float(f1_score(labels, preds, average="macro")),
    }


def prepare_hf_dataset(csv_path: str, tokenizer, max_length: int = 96) -> Dataset:
    df = pd.read_csv(csv_path)
    records = {
        "text": df["text"].astype(str).map(clean_text).tolist(),
        "label": df["label"].astype(str).map(LABEL2ID).tolist(),
    }
    ds = Dataset.from_dict(records)
    return ds.map(
        lambda batch: tokenizer(batch["text"], truncation=True, max_length=max_length),
        batched=True,
        remove_columns=["text"],
    )


def train_and_save(epochs: int = 3, batch_size: int = 16, max_length: int = 96) -> None:
    set_all_seeds(SEED)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    tmp_ckpt_dir = os.path.join(UAS_ROOT, "models", "_indobert_checkpoints")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    train_ds = prepare_hf_dataset(os.path.join(PROCESSED_DIR, "train.csv"), tokenizer, max_length)
    valid_ds = prepare_hf_dataset(os.path.join(PROCESSED_DIR, "valid.csv"), tokenizer, max_length)

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=2,
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    )

    training_args = TrainingArguments(
        output_dir=tmp_ckpt_dir,
        eval_strategy="epoch",
        save_strategy="epoch",
        learning_rate=2e-5,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=32,
        num_train_epochs=epochs,
        weight_decay=0.01,
        load_best_model_at_end=True,
        metric_for_best_model="f1_macro",
        greater_is_better=True,
        save_total_limit=1,
        logging_steps=25,
        seed=SEED,
        data_seed=SEED,
        use_cpu=not torch.cuda.is_available(),
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=valid_ds,
        processing_class=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
        compute_metrics=compute_metrics,
    )

    trainer.train()
    eval_res = trainer.evaluate()
    print("Valid evaluation:", eval_res)

    pred_out = trainer.predict(valid_ds)
    y_true = pred_out.label_ids
    y_pred = np.argmax(pred_out.predictions, axis=-1)
    print(classification_report(y_true, y_pred, target_names=["aman", "bullying"], digits=4))

    trainer.save_model(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    print(f"IndoBERT tersimpan di: {OUTPUT_DIR}")


def load_bert(model_dir: str = OUTPUT_DIR):
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir)
    model.eval()
    return tokenizer, model


def predict_one(text: str, bundle=None) -> dict:
    """Prediksi label dan confidence untuk satu komentar menggunakan IndoBERT."""
    if bundle is None:
        bundle = load_bert()
    tokenizer, model = bundle
    cleaned = clean_text(text)
    if not cleaned:
        return {"label": "aman", "confidence": 0.0, "probs": {"aman": 0.0, "bullying": 0.0}, "cleaned": ""}

    inputs = tokenizer(cleaned, return_tensors="pt", truncation=True, max_length=96)
    with torch.no_grad():
        logits = model(**inputs).logits
        probs = torch.softmax(logits, dim=-1)[0].cpu().numpy()

    best_idx = int(np.argmax(probs))
    return {
        "label": ID2LABEL[best_idx],
        "confidence": float(probs[best_idx]),
        "probs": {ID2LABEL[i]: float(probs[i]) for i in range(len(ID2LABEL))},
        "cleaned": cleaned,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fine-tune dan uji IndoBERT cyberbullying classifier")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--predict", type=str, default="", help="Uji prediksi satu komentar")
    args = parser.parse_args()

    if args.predict:
        print(predict_one(args.predict))
    else:
        train_and_save(epochs=args.epochs, batch_size=args.batch_size)
        sample = "Woyyyy muka lu kayak ampela, jelek bgt!!"
        print("Tes prediksi 1 kalimat:", sample)
        print("Hasil:", predict_one(sample))
