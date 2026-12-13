# Deteksi Cyberbullying & Moderasi Komentar Media Sosial (NLP + LLM)

Proyek UAS Kecerdasan Buatan (Topik 4: **NLP dan LLM**) berupa aplikasi web **Flask** yang memadukan **model klasifikasi lokal** (`TF-IDF + Logistic Regression` & `IndoBERT` *fine-tuned*) dengan **3 variasi prompt LLM** (*Gemini*) untuk mendeteksi komentar *cyberbullying* berbahasa Indonesia, menyorot frasa ofensif, mengelompokkan kategori serangan (*body shaming*, penghinaan, ancaman, sarkasme), menjelaskan alasan, serta memberi saran moderasi dan alternatif kalimat sopan.

---

## 1. Sumber & Karakteristik Dataset
1. **Indonesian TikTok Cyberbullying Comments Dataset (`1.508` baris mentah)**
   - **Sumber:** https://github.com/rhiosutoyo/Indonesian-TikTok-Cyberbullying-Comments-Dataset
   - **Publikasi:** *Building Prediction Model for Detecting Cyberbullying using TikTok Comments* (IEEE DOI: `10.1109/ICRAIE59459.2023.10468424`)
   - **Lisensi:** MIT License ([`data/raw/TIKTOK_LICENSE.txt`](data/raw/TIKTOK_LICENSE.txt))
   - **Label Asli:** `-1` (*Cyberbullying*, 676) -> `bullying`, `1` (*Non-Cyberbullying*, 832) -> `aman`.
2. **Indonesian Instagram Cyberbullying Comments Dataset (`400` baris mentah)**
   - **Sumber:** https://github.com/rizalespe/Dataset-Sentimen-Analisis-Bahasa-Indonesia (`dataset_komentar_instagram_cyberbullying.csv`)
   - **Label Asli:** `negative` (200) -> `bullying`, `positive` (200) -> `aman`.

### Pembagian Data (`seed = 42`, setelah pembersihan duplikat & penyamaran `@username`)
Ringkasan lengkap tersedia di [`results/fase1_dataset_summary.md`](results/fase1_dataset_summary.md):
- **`train.csv` (70%):** `1.243` komentar (`aman=675`, `bullying=568`)
- **`valid.csv` (15%):** `266` komentar (`aman=145`, `bullying=121`)
- **`test.csv` (15%):** `267` komentar (`aman=145`, `bullying=122`)
- **`test_ig.csv` (30% *holdout* murni Instagram, uji lintas platform):** `120` komentar (`aman=60`, `bullying=60`)

---

## 2. Arsitektur & Pipeline
1. **Preprocessing (`src/preprocess.py`):** lowercase, penyamaran `@username`/`<USERNAME>` -> `<user>`, URL -> `<url>`, nomor HP -> `<hp>`, normalisasi angka-huruf (*leetspeak*, misal `b3g0` -> `bego`, `gobl0k` -> `goblok`), pemangkasan huruf berulang, normalisasi slang Indonesia, dan **mempertahankan kata negasi** (`tidak`, `bukan`, `jangan`, `gak`, `nggak`).
2. **Model Lokal (`src/train_baseline.py` & `src/train_bert.py`):**
   - **Baseline:** `TF-IDF` (word 1–2 gram + char_wb 3–5 gram) + `LogisticRegression(class_weight="balanced")`.
   - **Utama:** Fine-tuning `indobenchmark/indobert-base-p1` (3 epoch, `lr=2e-5`, `max_length=96`, `seed=42`). Notebook Colab cadangan tersedia di [`notebooks/train_indobert_colab.ipynb`](notebooks/train_indobert_colab.ipynb).
3. **LLM 3 Variasi Prompt (`src/llm.py`):**
   - **P1 (`Zero-Shot`):** klasifikasi langsung ke JSON terstruktur tanpa contoh.
   - **P2 (`Few-Shot`):** menyertakan 4 contoh terverifikasi dari `train.csv` (2 `aman`, 2 `bullying`).
   - **P3 (`Checklist`):** memeriksa 4 kriteria (*body shaming*, penghinaan/kata kasar, ancaman, sarkasme merendahkan).
   - Dilengkapi delimiter anti-*prompt-injection* (`<komentar_data>...</komentar_data>`), caching ke `results/llm_cache.jsonl`, fallback model, serta mode cadangan lokal otomatis bila LLM gagal/offline.
4. **Aplikasi Web Flask (`app/app.py`):** textarea input, contoh cepat, pilihan model lokal (`IndoBERT` / `Baseline`) dan prompt (`P1`/`P2`/`P3`), badge hasil berwarna + confidence lokal, sorotan (`<mark>`) frasa ofensif aman-XSS, kategori, alasan, dan saran moderasi.

---

## 3. Hasil Evaluasi (`results/fase5_evaluation_report.md`)

| Split | Model | N | Accuracy | Precision Macro | Recall Macro | F1 Macro | Recall Bullying |
|---|---|---:|---:|---:|---:|---:|---:|
| `test` | Baseline TF-IDF | 267 | 0.6929 | 0.6907 | 0.6880 | 0.6887 | 0.6311 |
| `test` | **IndoBERT** | 267 | **0.7603** | **0.7649** | **0.7520** | **0.7539** | 0.6557 |
| `test` | LLM P1 (Zero-Shot) | 30 | 0.7333 | 0.7333 | 0.7333 | 0.7333 | **0.7333** |
| `test` | LLM P2 (Few-Shot) | 30 | 0.7333 | 0.7333 | 0.7333 | 0.7333 | **0.7333** |
| `test` | LLM P3 (Checklist) | 30 | 0.7333 | 0.7376 | 0.7333 | 0.7321 | 0.6667 |
| `test_ig` | Baseline TF-IDF | 120 | 0.8000 | 0.8003 | 0.8000 | 0.7999 | 0.7833 |
| `test_ig` | IndoBERT | 120 | 0.9000 | 0.9018 | 0.9000 | 0.8999 | 0.8667 |
| `test_ig` | LLM P1 (Zero-Shot) | 30 | 0.9333 | 0.9333 | 0.9333 | 0.9333 | 0.9333 |
| `test_ig` | **LLM P2 (Few-Shot)** | 30 | **0.9667** | **0.9688** | **0.9667** | **0.9666** | **1.0000** |
| `test_ig` | LLM P3 (Checklist) | 30 | 0.9000 | 0.9018 | 0.9000 | 0.8999 | 0.8667 |

![Perbandingan Model](results/model_comparison.png)
![Confusion Matrix](results/confusion_matrices.png)

> Template rubrik penilaian kualitas alasan LLM pada 20 sampel (skor 1–5 untuk *benar*, *jelas*, *tidak mengarang*) tersedia di [`results/llm_rubric_20_samples.csv`](results/llm_rubric_20_samples.csv) untuk diisi penilai manusia.

---

## 4. Cara Menjalankan Lokal
```powershell
# 1. Instal dependensi (disarankan Python 3.10+)
pip install -r requirements.txt

# 2. Siapkan .env dari .env.example dan isi GEMINI_API_KEY
copy .env.example .env

# 3. Jalankan unit test (11 pengujian: preprocessing, LLM, dan Flask)
pytest tests -v

# 4. Jalankan aplikasi web Flask
python app/app.py
# Lalu buka http://127.0.0.1:5000 di browser
```

*(Jika ingin melatih ulang dari awal: jalankan `src/prepare_dataset.py` -> `src/train_baseline.py` -> `src/train_bert.py` -> `src/evaluate.py`.)*

---

## 5. Tautan Luaran & Deploy Web
- **Repository GitHub:** `<isi tautan repo GitHub kelompok setelah push>`
- **Aplikasi Web (Deploy):** `<isi tautan deploy Render / Railway / HF Spaces; demo lokal siap sebagai cadangan>`
- **Slide Presentasi:** [`results/slide_presentasi.md`](results/slide_presentasi.md)
