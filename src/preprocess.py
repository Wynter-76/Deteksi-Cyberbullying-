import re
from typing import List

PLACEHOLDER_PATTERN = re.compile(r"(<user>|<url>|<hp>|<angka>)")
MENTION_PATTERN = re.compile(r"<username>|@[A-Za-z0-9_.]+", re.IGNORECASE)
URL_PATTERN = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
PHONE_PATTERN = re.compile(r"(?<!\w)(?:\+?62|0)8\d{7,12}(?!\w)")
NUMBER_PATTERN = re.compile(r"\b\d+\b")
REPEATED_CHAR_PATTERN = re.compile(r"(.)\1{2,}")
PUNCT_CLEAN_PATTERN = re.compile(r"[^\w\s<>!?]")
MULTI_SPACE_PATTERN = re.compile(r"\s+")

LEET_MAP = str.maketrans({
    "0": "o",
    "1": "i",
    "3": "e",
    "4": "a",
    "5": "s",
    "6": "g",
    "7": "t",
    "8": "b",
    "9": "g",
})

# Kata negasi WAJIB dipertahankan (tidak dihapus) dan dinormalisasi konsisten
NEGATION_WORDS = {"tidak", "bukan", "jangan", "gak", "nggak", "belum", "tak", "tanpa"}

SLANG_MAP = {
    "yg": "yang",
    "dgn": "dengan",
    "krn": "karena",
    "karna": "karena",
    "tp": "tapi",
    "sdh": "sudah",
    "udh": "sudah",
    "udah": "sudah",
    "blm": "belum",
    "bgt": "banget",
    "bkn": "bukan",
    "jgn": "jangan",
    "tdk": "tidak",
    "gk": "gak",
    "ga": "gak",
    "gx": "gak",
    "kaga": "gak",
    "kagak": "gak",
    "ngga": "nggak",
    "gausah": "gak usah",
    "gkush": "gak usah",
    "lu": "kamu",
    "lo": "kamu",
    "loe": "kamu",
    "km": "kamu",
    "kmu": "kamu",
    "gw": "aku",
    "gue": "aku",
    "gua": "aku",
    "sy": "saya",
    "org": "orang",
    "dpt": "dapat",
    "jd": "jadi",
    "skrg": "sekarang",
    "skr": "sekarang",
    "kmrn": "kemarin",
    "bnyk": "banyak",
    "sm": "sama",
    "utk": "untuk",
    "klo": "kalau",
    "kl": "kalau",
    "emg": "memang",
    "aja": "saja",
    "aj": "saja",
    "ajah": "saja",
    "bener": "benar",
    "pny": "punya",
    "ky": "kayak",
    "kya": "kayak",
    "kyk": "kayak",
    "msh": "masih",
    "trs": "terus",
    "dr": "dari",
    "pd": "pada",
    "dlm": "dalam",
    "pake": "pakai",
    "pakek": "pakai",
    "bgtu": "begitu",
    "bgini": "begini",
    "gblk": "goblok",
    "tll": "tolol",
    "bgst": "bangsat",
    "anj": "anjing",
    "anying": "anjing",
    "anyienngg": "anjing",
    "njir": "anjir",
    "bego": "bego",
    "tolol": "tolol",
    "goblog": "goblok",
}


def _normalize_leet_token(token: str) -> str:
    """Ubah angka-huruf (misal b3g0, gobl0k) hanya jika token mengandung huruf dan angka."""
    if PLACEHOLDER_PATTERN.fullmatch(token):
        return token
    has_alpha = any(ch.isalpha() for ch in token)
    has_digit = any(ch.isdigit() for ch in token)
    if has_alpha and has_digit:
        return token.translate(LEET_MAP)
    return token


def clean_text(text: str) -> str:
    """Bersihkan komentar medsos: samarkan user/url/hp, normalisasi leetspeak & slang tanpa hapus negasi."""
    if text is None:
        return ""

    s = str(text).strip().lower()
    s = MENTION_PATTERN.sub(" <user> ", s)
    s = URL_PATTERN.sub(" <url> ", s)
    s = PHONE_PATTERN.sub(" <hp> ", s)
    s = NUMBER_PATTERN.sub(" <angka> ", s)

    # Pisahkan tanda baca ringan dan hapus simbol berisik selain placeholder <>
    s = re.sub(r"([!?.,/()])", r" \1 ", s)
    s = PUNCT_CLEAN_PATTERN.sub(" ", s)
    # Rapatkan kembali spasi yang tak sengaja memisahkan huruf di luar <>
    s = re.sub(r"[.,/()]+", " ", s)

    normalized_tokens: List[str] = []
    for raw_tok in MULTI_SPACE_PATTERN.sub(" ", s).strip().split():
        if PLACEHOLDER_PATTERN.fullmatch(raw_tok):
            normalized_tokens.append(raw_tok)
            continue

        # Ringkas karakter berulang >=3 (contoh: woyyyy -> woy, tolollll -> tolol)
        tok = REPEATED_CHAR_PATTERN.sub(r"\1", raw_tok)
        tok = _normalize_leet_token(tok)
        tok = REPEATED_CHAR_PATTERN.sub(r"\1", tok)

        # Normalisasi slang (bisa menghasilkan 2 kata seperti gausah -> gak usah)
        mapped = SLANG_MAP.get(tok, tok)
        normalized_tokens.extend(mapped.split())

    return " ".join(normalized_tokens)


def tokenize(text: str) -> List[str]:
    """Tokenisasi teks hasil preprocessing menjadi daftar token bersih."""
    cleaned = clean_text(text)
    if not cleaned:
        return []
    return cleaned.split()


if __name__ == "__main__":
    import os
    import pandas as pd

    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    train_path = os.path.join(base_dir, "data", "processed", "train.csv")
    out_path = os.path.join(base_dir, "results", "fase2_preprocess_examples.md")

    samples = [
        "<USERNAME> TOLOL!! Gak ada hubungan nya woyyyy cek https://contoh.test 081234567890",
        "Woyyyy dsr b3g0 lu gobl0k bgt jgn sok suci!!",
        "Video ini tidak jelek, bukan bullying, gak usah tersinggung ya",
    ]
    if os.path.exists(train_path):
        df = pd.read_csv(train_path)
        for lbl in ["aman", "bullying"]:
            subset = df[df["label"] == lbl]
            samples.append(subset.iloc[0]["text"])
            if len(subset) > 5:
                samples.append(subset.iloc[5]["text"])

    lines = ["# Contoh Sebelum & Sesudah Preprocessing (Fase 2)", ""]
    for idx, s in enumerate(samples, 1):
        lines.extend([
            f"### Contoh {idx}",
            f"- **Sebelum:** `{s}`",
            f"- **Sesudah:** `{clean_text(s)}`",
            f"- **Token  :** `{tokenize(s)}`",
            "",
        ])

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("\n".join(lines))
