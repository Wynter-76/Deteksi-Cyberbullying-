import argparse
import os
import sys

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.pipeline import FeatureUnion, Pipeline

UAS_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if UAS_ROOT not in sys.path:
    sys.path.insert(0, UAS_ROOT)

from src.preprocess import clean_text

SEED = 42
PROCESSED_DIR = os.path.join(UAS_ROOT, "data", "processed")
MODEL_DIR = os.path.join(UAS_ROOT, "models")
MODEL_PATH = os.path.join(MODEL_DIR, "baseline_tfidf_logreg.joblib")


def build_pipeline() -> Pipeline:
    """Bangun pipeline TF-IDF (word + char_wb n-gram) dan Logistic Regression seimbang."""
    features = FeatureUnion([
        (
            "word",
            TfidfVectorizer(
                ngram_range=(1, 2),
                min_df=2,
                sublinear_tf=True,
                token_pattern=r"(?u)\b\w+\b|<[a-z]+>|[!?]",
            ),
        ),
        (
            "char",
            TfidfVectorizer(
                analyzer="char_wb",
                ngram_range=(3, 5),
                min_df=3,
                sublinear_tf=True,
            ),
        ),
    ])
    clf = LogisticRegression(
        class_weight="balanced",
        max_iter=1000,
        C=1.5,
        random_state=SEED,
    )
    return Pipeline([("features", features), ("clf", clf)])


def train_and_save() -> Pipeline:
    import pandas as pd

    os.makedirs(MODEL_DIR, exist_ok=True)
    df_train = pd.read_csv(os.path.join(PROCESSED_DIR, "train.csv"))
    df_valid = pd.read_csv(os.path.join(PROCESSED_DIR, "valid.csv"))

    x_train = df_train["text"].astype(str).map(clean_text)
    y_train = df_train["label"].astype(str)
    x_valid = df_valid["text"].astype(str).map(clean_text)
    y_valid = df_valid["label"].astype(str)

    pipeline = build_pipeline()
    pipeline.fit(x_train, y_train)
    joblib.dump(pipeline, MODEL_PATH)

    preds = pipeline.predict(x_valid)
    acc = accuracy_score(y_valid, preds)
    f1_macro = f1_score(y_valid, preds, average="macro")
    print(f"Baseline tersimpan di: {MODEL_PATH}")
    print(f"Valid Accuracy : {acc:.4f}")
    print(f"Valid F1-Macro : {f1_macro:.4f}")
    print(classification_report(y_valid, preds, digits=4))
    return pipeline


def predict_one(text: str, model: Pipeline | None = None) -> dict:
    """Prediksi label dan confidence untuk satu komentar."""
    if model is None:
        model = joblib.load(MODEL_PATH)
    cleaned = clean_text(text)
    if not cleaned:
        return {"label": "aman", "confidence": 0.0, "probs": {"aman": 0.0, "bullying": 0.0}, "cleaned": ""}
    probs = model.predict_proba([cleaned])[0]
    classes = list(model.classes_)
    best_idx = int(np.argmax(probs))
    return {
        "label": classes[best_idx],
        "confidence": float(probs[best_idx]),
        "probs": {cls: float(probs[i]) for i, cls in enumerate(classes)},
        "cleaned": cleaned,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Latih dan uji model baseline TF-IDF + LogReg")
    parser.add_argument("--predict", type=str, default="", help="Uji prediksi satu kalimat")
    args = parser.parse_args()

    if args.predict:
        res = predict_one(args.predict)
        print(res)
    else:
        train_and_save()
        sample = "Woyyyy muka lu kayak ampela, jelek bgt!!"
        print("Tes prediksi 1 kalimat:", sample)
        print("Hasil:", predict_one(sample))

