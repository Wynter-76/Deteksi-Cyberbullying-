import html
import os
import re
import sys

import joblib
from flask import Flask, render_template, request

UAS_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if UAS_ROOT not in sys.path:
    sys.path.insert(0, UAS_ROOT)

from src.llm import analyze_comment
from src.train_baseline import MODEL_PATH as BASELINE_PATH, predict_one as predict_baseline_one

try:
    from src.train_bert import OUTPUT_DIR as BERT_DIR, load_bert, predict_one as predict_bert_one
    BERT_AVAILABLE = True
except ImportError:
    BERT_DIR = ""
    load_bert = None
    predict_bert_one = None
    BERT_AVAILABLE = False

MAX_TEXT_LENGTH = 2000

app = Flask(
    __name__,
    template_folder=os.path.join(UAS_ROOT, "app", "templates"),
    static_folder=os.path.join(UAS_ROOT, "app", "static"),
)

_BASELINE_MODEL = None
_BERT_BUNDLE = None


def get_baseline_model():
    global _BASELINE_MODEL
    if _BASELINE_MODEL is None and os.path.exists(BASELINE_PATH):
        _BASELINE_MODEL = joblib.load(BASELINE_PATH)
    return _BASELINE_MODEL


def get_bert_bundle():
    global _BERT_BUNDLE
    if not BERT_AVAILABLE:
        return None
    if _BERT_BUNDLE is None and os.path.exists(os.path.join(BERT_DIR, "config.json")):
        _BERT_BUNDLE = load_bert(BERT_DIR)
    return _BERT_BUNDLE


def highlight_phrases(raw_text: str, phrases: list[str]) -> str:
    """Escape HTML teks mentah terlebih dahulu, lalu sorot frasa ofensif dengan <mark>."""
    escaped = html.escape(raw_text)
    if not phrases:
        return escaped

    clean_phrases = sorted({p.strip() for p in phrases if p and p.strip()}, key=len, reverse=True)
    for phrase in clean_phrases:
        escaped_phrase = html.escape(phrase)
        pattern = re.compile(re.escape(escaped_phrase), flags=re.IGNORECASE)
        escaped = pattern.sub(lambda m: f"<mark class='hl-danger'>{m.group(0)}</mark>", escaped)
    return escaped


@app.route("/", methods=["GET", "POST"])
@app.route("/api/index", methods=["GET", "POST"])
def index():
    context = {
        "comment": "",
        "prompt_type": "P3",
        "model_choice": "indobert",
        "use_llm": True,
        "error_msg": "",
        "warning_msg": "",
        "result": None,
    }

    if request.method == "POST":
        comment = request.form.get("comment", "").strip()
        prompt_type = request.form.get("prompt_type", "P3").upper()
        model_choice = request.form.get("model_choice", "indobert").lower()
        use_llm = request.form.get("use_llm") == "on"

        context.update({
            "comment": comment,
            "prompt_type": prompt_type if prompt_type in {"P1", "P2", "P3"} else "P3",
            "model_choice": model_choice if model_choice in {"indobert", "baseline"} else "indobert",
            "use_llm": use_llm,
        })

        if not comment:
            context["error_msg"] = "Silakan tempel atau ketik komentar terlebih dahulu sebelum menganalisis."
            return render_template("index.html", **context)

        analyzed_text = comment
        if len(comment) > MAX_TEXT_LENGTH:
            analyzed_text = comment[:MAX_TEXT_LENGTH]
            context["warning_msg"] = (
                f"Komentar sangat panjang ({len(comment)} karakter). "
                f"Untuk efisiensi analisis, teks dipotong menjadi {MAX_TEXT_LENGTH} karakter pertama."
            )

        # Prediksi model lokal (IndoBERT atau Baseline TF-IDF)
        baseline_model = get_baseline_model()
        baseline_pred = (
            predict_baseline_one(analyzed_text, baseline_model)
            if baseline_model is not None
            else {"label": "-", "confidence": 0.0}
        )

        bert_bundle = get_bert_bundle()
        bert_pred = (
            predict_bert_one(analyzed_text, bert_bundle)
            if bert_bundle is not None
            else None
        )

        if context["model_choice"] == "indobert" and bert_pred is not None:
            local_pred = bert_pred
            local_name = "IndoBERT"
        else:
            local_pred = baseline_pred
            local_name = "Baseline TF-IDF + LogReg"

        llm_res = None
        if use_llm:
            llm_res = analyze_comment(analyzed_text, prompt_type=context["prompt_type"])
        else:
            llm_res = {
                "ok": False,
                "label": None,
                "kategori": "-",
                "frasa_ofensif": [],
                "alasan": "Analisis LLM dinonaktifkan oleh pengguna; menampilkan hasil model lokal saja.",
                "saran_moderasi": (
                    "Tinjau/sembunyikan komentar." if local_pred["label"] == "bullying" else "Biarkan komentar tampil."
                ),
                "alternatif_sopan": "-",
            }

        phrases = llm_res.get("frasa_ofensif", []) if llm_res and llm_res.get("ok") else []
        highlighted_html = highlight_phrases(analyzed_text, phrases)

        context["result"] = {
            "label": local_pred["label"],
            "confidence_pct": round(local_pred["confidence"] * 100, 1),
            "local_model_name": local_name,
            "baseline_label": baseline_pred["label"],
            "baseline_conf_pct": round(baseline_pred["confidence"] * 100, 1),
            "bert_label": bert_pred["label"] if bert_pred else "-",
            "bert_conf_pct": round(bert_pred["confidence"] * 100, 1) if bert_pred else 0.0,
            "cleaned": local_pred.get("cleaned", ""),
            "highlighted_html": highlighted_html,
            "llm": llm_res,
        }

    return render_template("index.html", **context)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)

