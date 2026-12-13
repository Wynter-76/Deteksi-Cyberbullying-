# PLAN: Deteksi Cyberbullying & Moderasi Komentar Medsos (UAS Kecerdasan Buatan, topik NLP & LLM)

## Aturan untuk agent
- Kerjakan satu fase per sesi. Berhenti setelah "Selesai jika" terpenuhi, laporkan hasil, tunggu persetujuan.
- Jangan mengarang data, metrik, atau sumber dataset. Kalau data tidak ada, berhenti dan tanya.
- Jangan commit API key, `.env`, atau data pribadi (username/nama/nomor harus disamarkan).
- Gunakan seed 42. Jelaskan kode penting dengan singkat supaya bisa dipertanggungjawabkan saat presentasi.

## Tujuan
Web Flask: user menempel komentar media sosial (TikTok/Instagram), keluar label `aman` / `bullying`, confidence model lokal, kategori serangan (*body shaming*, penghinaan, ancaman, sarkasme), frasa ofensif yang disorot, alasan, dan saran moderasi / alternatif kalimat sopan.

## Struktur
```
data/{raw,processed}/   notebooks/   src/{prepare_dataset,preprocess,train_baseline,train_bert,llm,evaluate}.py
app/{app.py,templates/,static/}   results/   requirements.txt   .env.example   plan.md   README.md
```

## Fase 1: Setup dan dataset
- Buat struktur proyek, `.gitignore`, dan dokumentasi sumber dataset (`data/raw/SOURCES.md`).
- Dasar: `Indonesian-TikTok-Cyberbullying-Comments-Dataset` (1.508 komentar TikTok, MIT License, DOI: `10.1109/ICRAIE59459.2023.10468424`).
- Tambahan: `dataset_komentar_instagram_cyberbullying.csv` dari `rizalespe/Dataset-Sentimen-Analisis-Bahasa-Indonesia` (400 komentar Instagram).
- Pisahkan 30% dataset Instagram sebagai `test_ig.csv` (holdout lintas platform, tidak pernah dipakai latih atau contoh few-shot).
- Buang duplikat (dan pastikan bebas overlap dengan `test_ig.csv`), lalu gabungkan sisa data dan split 70/15/15 stratified (`train.csv`, `valid.csv`, `test.csv`).
- **Selesai jika:** ada ringkasan jumlah per kelas, panjang teks, dan contoh data di `results/fase1_dataset_summary.md`.

## Fase 2: Preprocessing
- Lowercase, samarkan `@username` menjadi `<user>`, ganti link/nomor menjadi `<url>` / `<hp>`, normalisasi singkatan & huruf-angka (`b3g0`, `gobl0k`, slang Indo), pertahankan tanda seru/tanya penting atau tokenisasi bersih.
- Jangan hapus kata negasi (`tidak`, `bukan`, `jangan`, `gak`, `nggak`).
- **Selesai jika:** ada unit test (`pytest`) dan contoh sebelum/sesudah preprocessing.

## Fase 3: Model
- Baseline: TF-IDF + Logistic Regression (`class_weight="balanced"`).
- Utama: fine-tune `indobenchmark/indobert-base-p1` (Colab GPU / lokal jika memungkinkan).
- **Selesai jika:** kedua model tersimpan dan bisa memprediksi satu komentar.

## Fase 4: LLM (3 prompt)
- P1 zero-shot, P2 few-shot (contoh dari data latih `train.csv`), P3 checklist: *body shaming*/ejekan fisik, penghinaan/kata kasar, ancaman/intimidasi, sarkasme merendahkan.
- Output JSON: `label, kategori, frasa_ofensif, alasan, saran_moderasi, alternatif_sopan`.
- API key dari `.env`; simpan respons ke cache; tangani rate limit dan JSON rusak.
- Teks komentar diperlakukan sebagai data, bukan instruksi (anti *prompt injection*).
- **Selesai jika:** ketiga prompt jalan pada data uji yang sama.

## Fase 5: Evaluasi
- Accuracy, Precision, Recall, F1 (macro dan per kelas), confusion matrix untuk baseline, IndoBERT, P1, P2, P3.
- Laporkan `test` dan `test_ig` terpisah. Soroti recall kelas `bullying`.
- Rubrik kualitas alasan LLM (benar, jelas, tidak mengarang; skor 1-5) pada 20 sampel, dinilai manusia, plus pengujian terhadap teks baru.
- **Selesai jika:** tabel dan gambar ada di `results/`, plus analisis contoh salah.

## Fase 6: Aplikasi web
- Flask: textarea komentar, hasil label berwarna (`Aman` / `Cyberbullying`), confidence dari model lokal, highlight frasa ofensif, kategori, alasan, dan saran moderasi/kalimat sopan.
- Kalau LLM gagal, hasil model lokal tetap tampil.
- **Selesai jika:** jalan lokal dan sudah dites dengan komentar baru, teks kosong, dan teks sangat panjang.

## Fase 7: Luaran
- Push ke repository GitHub. README: cara menjalankan, tautan dataset, hasil evaluasi.
- Deploy web dan cantumkan tautannya di README (wajib dikumpulkan); siapkan demo lokal sebagai cadangan.
- Slide singkat (10 menit): masalah, dataset, preprocessing, perbandingan, demo, beda dengan solusi sejenis, keterbatasan, pengembangan.
