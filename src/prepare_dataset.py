import os
import re

import pandas as pd
from sklearn.model_selection import train_test_split

SEED = 42
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DIR = os.path.join(BASE_DIR, "data", "raw")
PROCESSED_DIR = os.path.join(BASE_DIR, "data", "processed")
RESULTS_DIR = os.path.join(BASE_DIR, "results")

TIKTOK_CSV = os.path.join(RAW_DIR, "tiktok_cyberbullying.csv")
IG_CSV = os.path.join(RAW_DIR, "instagram_cyberbullying.csv")

TIKTOK_LABEL_MAP = {-1: "bullying", 1: "aman"}
IG_LABEL_MAP = {"negative": "bullying", "positive": "aman"}
MENTION_RE = re.compile(r"@[A-Za-z0-9_.]+")


def mask_mentions(text: str) -> str:
    """Samarkan mention @username menjadi <USERNAME> agar selaras dengan privasi dataset."""
    return MENTION_RE.sub("<USERNAME>", str(text).strip())


def normalize_for_dedup(text: str) -> str:
    """Samakan spasi dan huruf kecil khusus untuk pengecekan duplikat."""
    return " ".join(str(text).strip().lower().split())


def load_tiktok(path: str = TIKTOK_CSV) -> pd.DataFrame:
    """Muat dataset komentar TikTok (rhiosutoyo) dan petakan label ke aman/bullying."""
    df = pd.read_csv(path)
    if list(df.columns[:2]) != ["sentiment", "comment"]:
        raise ValueError(f"Kolom TikTok tidak sesuai: {df.columns.tolist()}")

    out = pd.DataFrame({
        "text": df["comment"].astype(str).map(mask_mentions),
        "label": df["sentiment"].map(TIKTOK_LABEL_MAP),
        "sumber": "tiktok_rhiosutoyo",
    })
    if out["label"].isna().any():
        raise ValueError("Ditemukan label TikTok di luar {-1, 1}.")
    return out


def load_instagram(path: str = IG_CSV) -> pd.DataFrame:
    """Muat dataset komentar Instagram (rizalespe) dan petakan label ke aman/bullying."""
    df = pd.read_csv(path)
    expected = {"Sentiment", "Instagram Comment Text"}
    if not expected.issubset(set(df.columns)):
        raise ValueError(f"Kolom Instagram tidak sesuai: {df.columns.tolist()}")

    out = pd.DataFrame({
        "text": df["Instagram Comment Text"].astype(str).map(mask_mentions),
        "label": df["Sentiment"].astype(str).str.strip().str.lower().map(IG_LABEL_MAP),
        "sumber": "instagram_rizalespe",
    })
    if out["label"].isna().any():
        raise ValueError("Ditemukan label Instagram di luar {positive, negative}.")
    return out


def dedup_dataframe(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Buang komentar duplikat berdasarkan teks yang dinormalisasi."""
    work = df.copy()
    work["_dedup_key"] = work["text"].map(normalize_for_dedup)
    before = len(work)
    work = work[work["_dedup_key"] != ""]
    work = work.drop_duplicates(subset=["_dedup_key"], keep="first").drop(columns=["_dedup_key"])
    return work.reset_index(drop=True), before - len(work)


def summarize_split(name: str, df: pd.DataFrame) -> str:
    """Buat ringkasan jumlah per kelas, panjang teks (karakter & kata), dan contoh data."""
    char_len = df["text"].str.len()
    word_len = df["text"].str.split().str.len()
    counts = df["label"].value_counts().to_dict()

    lines = [
        f"### {name} (Total: {len(df)})",
        f"- Distribusi kelas: aman={counts.get('aman', 0)}, bullying={counts.get('bullying', 0)}",
        (
            f"- Panjang karakter: min={int(char_len.min())}, median={char_len.median():.1f}, "
            f"mean={char_len.mean():.1f}, max={int(char_len.max())}"
        ),
        (
            f"- Panjang kata: min={int(word_len.min())}, median={word_len.median():.1f}, "
            f"mean={word_len.mean():.1f}, max={int(word_len.max())}"
        ),
        "- Contoh data per kelas:",
    ]
    for lbl in ["aman", "bullying"]:
        sub = df[df["label"] == lbl]
        if len(sub) > 0:
            sample = " ".join(sub.iloc[0]["text"].split())[:140]
            lines.append(f'  - `{lbl}`: "{sample}"')
    return "\n".join(lines)


def run_pipeline() -> None:
    os.makedirs(PROCESSED_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    df_tiktok_raw = load_tiktok()
    df_ig_raw = load_instagram()

    df_tiktok, dup_tiktok = dedup_dataframe(df_tiktok_raw)
    df_ig, dup_ig = dedup_dataframe(df_ig_raw)

    # Pisahkan 30% komentar Instagram secara stratified sebagai holdout lintas platform (test_ig.csv)
    df_ig_pool, df_test_ig = train_test_split(
        df_ig,
        test_size=0.30,
        random_state=SEED,
        stratify=df_ig["label"],
    )

    # Gabungkan TikTok bersih + 70% Instagram, lalu buang duplikat & overlap dengan test_ig
    combined = pd.concat([df_tiktok, df_ig_pool], ignore_index=True)
    combined_clean, dup_cross = dedup_dataframe(combined)

    holdout_keys = set(df_test_ig["text"].map(normalize_for_dedup))
    overlap_mask = combined_clean["text"].map(normalize_for_dedup).isin(holdout_keys)
    overlap_removed = int(overlap_mask.sum())
    combined_clean = combined_clean[~overlap_mask].reset_index(drop=True)

    # Split 70 / 15 / 15 stratified (seed=42)
    df_train, df_temp = train_test_split(
        combined_clean,
        test_size=0.30,
        random_state=SEED,
        stratify=combined_clean["label"],
    )
    df_valid, df_test = train_test_split(
        df_temp,
        test_size=0.50,
        random_state=SEED,
        stratify=df_temp["label"],
    )

    cols = ["text", "label", "sumber"]
    df_train[cols].to_csv(os.path.join(PROCESSED_DIR, "train.csv"), index=False)
    df_valid[cols].to_csv(os.path.join(PROCESSED_DIR, "valid.csv"), index=False)
    df_test[cols].to_csv(os.path.join(PROCESSED_DIR, "test.csv"), index=False)
    df_test_ig[cols].to_csv(os.path.join(PROCESSED_DIR, "test_ig.csv"), index=False)

    sections = [
        "# Ringkasan Dataset Fase 1 — Deteksi Cyberbullying Medsos",
        (
            f"- TikTok mentah: {len(df_tiktok_raw)} baris (duplikat internal dibuang: {dup_tiktok} -> {len(df_tiktok)})\n"
            f"- Instagram mentah: {len(df_ig_raw)} baris (duplikat internal dibuang: {dup_ig} -> {len(df_ig)})\n"
            f"- Duplikat lintas sumber dibuang: {dup_cross}, overlap holdout `test_ig` dibuang: {overlap_removed}"
        ),
        summarize_split("Dataset TikTok Bersih", df_tiktok),
        summarize_split("Dataset Instagram Bersih", df_ig),
        summarize_split("Split train (70%)", df_train),
        summarize_split("Split valid (15%)", df_valid),
        summarize_split("Split test (15%)", df_test),
        summarize_split("Split test_ig (30% Instagram holdout lintas platform)", df_test_ig),
    ]

    summary = "\n\n".join(sections)
    out_md = os.path.join(RESULTS_DIR, "fase1_dataset_summary.md")
    with open(out_md, "w", encoding="utf-8") as f:
        f.write(summary + "\n")

    print(summary)
    print(f"\nRingkasan tersimpan di: {out_md}")


if __name__ == "__main__":
    run_pipeline()
