import os
import sys

UAS_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if UAS_ROOT not in sys.path:
    sys.path.insert(0, UAS_ROOT)

from app.app import MAX_TEXT_LENGTH, app


def test_get_home():
    client = app.test_client()
    resp = client.get("/")
    assert resp.status_code == 200
    assert b"Deteksi" in resp.data


def test_empty_input():
    client = app.test_client()
    resp = client.post("/", data={"comment": "   ", "model_choice": "baseline"})
    assert resp.status_code == 200
    assert b"Silakan tempel atau ketik komentar" in resp.data


def test_new_text_with_local_fallback(monkeypatch):
    def fake_fail(*args, **kwargs):
        return {
            "ok": False,
            "label": None,
            "kategori": "-",
            "frasa_ofensif": [],
            "alasan": "Simulasi LLM gagal",
            "saran_moderasi": "Gunakan hasil lokal",
            "alternatif_sopan": "-",
        }

    monkeypatch.setattr("app.app.analyze_comment", fake_fail)
    client = app.test_client()
    resp = client.post(
        "/",
        data={
            "comment": "Muka lu kayak keset jelek banget",
            "model_choice": "baseline",
            "prompt_type": "P3",
            "use_llm": "on",
        },
    )
    assert resp.status_code == 200
    assert b"CYBERBULLYING" in resp.data
    assert b"Mode cadangan lokal aktif" in resp.data


def test_very_long_text():
    client = app.test_client()
    long_text = "komentar sangat bagus dan keren " * 100
    assert len(long_text) > MAX_TEXT_LENGTH
    resp = client.post(
        "/",
        data={"comment": long_text, "model_choice": "baseline"},
    )
    assert resp.status_code == 200
    assert b"dipotong menjadi" in resp.data


def test_indobert_prediction_and_highlight(monkeypatch):
    def fake_llm(*args, **kwargs):
        return {
            "ok": True,
            "label": "bullying",
            "kategori": "body_shaming",
            "frasa_ofensif": ["muka kayak keset"],
            "alasan": "Menghina penampilan fisik seseorang.",
            "saran_moderasi": "Sembunyikan komentar.",
            "alternatif_sopan": "Sampaikan masukan dengan sopan.",
        }

    monkeypatch.setattr("app.app.analyze_comment", fake_llm)
    client = app.test_client()
    resp = client.post(
        "/",
        data={
            "comment": "Muka kayak keset aja berani nongol di FYP",
            "model_choice": "indobert",
            "prompt_type": "P3",
            "use_llm": "on",
        },
    )
    assert resp.status_code == 200
    assert b"IndoBERT" in resp.data
    assert b"CYBERBULLYING" in resp.data
    assert b"<mark class='hl-danger'>Muka kayak keset</mark>" in resp.data


def test_vercel_entrypoint_and_static_css():
    from api.index import app as vercel_app

    client = vercel_app.test_client()
    css_resp = client.get("/static/style.css")
    assert css_resp.status_code == 200
    assert b"background" in css_resp.data

