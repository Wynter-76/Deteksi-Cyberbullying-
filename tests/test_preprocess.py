import os
import sys

UAS_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if UAS_ROOT not in sys.path:
    sys.path.insert(0, UAS_ROOT)

from src.preprocess import clean_text, tokenize


def test_masking_user_url_phone():
    raw = "<USERNAME> cek https://contoh.example/promo hubungi 081234567890 ya @teman_1"
    cleaned = clean_text(raw)
    assert "<user>" in cleaned
    assert "<url>" in cleaned
    assert "<hp>" in cleaned
    assert "@teman_1" not in cleaned
    assert "081234567890" not in cleaned


def test_leetspeak_and_slang_normalization():
    raw = "Woyyyy dsr b3g0 lu gobl0k bgt jgn sok suci!!"
    cleaned = clean_text(raw)
    assert "woy" in cleaned
    assert "bego" in cleaned
    assert "goblok" in cleaned
    assert "kamu" in cleaned
    assert "banget" in cleaned
    assert "jangan" in cleaned


def test_negation_preserved():
    raw = "Video ini tidak jelek, bukan penipuan, gak usah dihina dan jangan dibully"
    tokens = tokenize(raw)
    assert "tidak" in tokens
    assert "bukan" in tokens
    assert "gak" in tokens
    assert "jangan" in tokens


def test_empty_and_none_input():
    assert clean_text("") == ""
    assert clean_text("   ") == ""
    assert clean_text(None) == ""
    assert tokenize("") == []

