# Materi & Alur Presentasi UAS (Durasi 10 Menit)

## Slide 1 — Judul & Masalah Nyata (~1 menit)
- **Judul:** Sistem Deteksi *Cyberbullying* & Moderasi Komentar Media Sosial Berbasis Hybrid IndoBERT + LLM.
- **Masalah:** Komentar TikTok/Instagram berbahasa Indonesia sarat bahasa gaul, singkatan, *leetspeak* (`b3g0`, `gobl0k`), *body shaming*, dan sarkasme sehingga filter daftar kata kasar statis (*keyword blacklist*) sering kecolongan atau salah memblokir komentar pembelaan.

## Slide 2 — Sumber & Karakteristik Dataset (~1 menit)
- **TikTok (`1.508` mentah -> `1.499` bersih):** dataset penelitian resmi berlisensi MIT (`rhiosutoyo`, IEEE 2023). Panjang pendek (~5 kata median), banyak bahasa gaul/singkatan.
- **Instagram (`400` mentah -> `397` bersih):** komentar Instagram (`rizalespe`), teks lebih panjang (~23 kata median) dan konteks lebih jelas.
- **Split anti-kebocoran (`seed=42`):** `test_ig.csv` (`120` komentar IG, 30% *holdout* lintas platform) dipisahkan sebelum penggabungan; sisanya dibagi `70/15/15` *stratified* -> `train=1.243`, `valid=266`, `test=267`.

## Slide 3 — Preprocessing Teks (~1 menit)
- Samarkan `@username` -> `<user>`, link -> `<url>`, nomor -> `<hp>` (privasi + mencegah bias nama akun).
- Normalisasi *leetspeak* (`b3g0` -> `bego`), pengulangan huruf (`woyyyy` -> `woy`), dan kamus slang (`lu` -> `kamu`, `bgt` -> `banget`).
- **Keputusan penting:** kata negasi (`tidak`, `bukan`, `jangan`, `gak`) **tidak dihapus** karena *"video ini gak jelek"* bermakna aman.

## Slide 4 — Arsitektur Model & 3 Variasi Prompt LLM (~1,5 menit)
- **Model Lokal:**
  1. Baseline: `TF-IDF` (word 1–2 gram + char 3–5 gram) + `Logistic Regression (balanced)`.
  2. Utama: *Fine-tuned* `indobenchmark/indobert-base-p1` (3 epoch).
- **LLM (Gemini) — 3 Prompt dibandingkan:**
  - **P1 Zero-Shot** vs **P2 Few-Shot** (4 contoh dari `train.csv`) vs **P3 Checklist 4 Kriteria** (*body shaming*, penghinaan, ancaman, sarkasme).
  - Komentar dibungkus `<komentar_data>` agar kebal *prompt injection*.

## Slide 5 — Hasil Evaluasi & Perbandingan (~1,5 menit)
- Tampilkan grafik `results/model_comparison.png` & `results/confusion_matrices.png`:
  - **Split `test` (267 campuran TikTok+IG):** IndoBERT mengungguli Baseline (`Accuracy 76.03%` vs `69.29%`, `F1-Macro 75.39%` vs `68.87%`).
  - **Split `test_ig` (120 *holdout* Instagram):** IndoBERT mencapai `90.00%`, sedangkan **LLM P2 (Few-Shot)** mencapai **`96.67%` akurasi dan `100%` recall kelas `bullying`** (`n=30`).
- **Analisis Error:** Komentar TikTok super pendek tanpa konteks video (mis. *"paling ga bisa soal Buzz Lightyear"*) sulit ditebak; komentar panjang yang membela korban (*"...malah mba nya yg d bully..."*) kadang salah ditebak `bullying` oleh model lokal karena muncul kata `"bully"`.

## Slide 6 — Live Demo Aplikasi Web Flask (~2 menit)
- Demo di `http://127.0.0.1:5000`:
  1. Uji komentar *body shaming* -> status merah `CYBERBULLYING`, confidence IndoBERT, sorotan frasa ofensif, kategori, alasan, serta alternatif sopan.
  2. Uji komentar kritik sopan (*"audionya pelan tapi penjelasannya bagus"*) -> status hijau `AMAN`.
  3. Uji fallback lokal saat fitur LLM dimatikan -> prediksi & confidence lokal tetap tampil.

## Slide 7 — Inovasi & Perbedaan dengan Solusi Sejenis (~1 menit)
- Filter kata kasar biasa (*regex/blacklist*) hanya mengecek kata kotor per kata tanpa konteks, sedangkan sistem ini **hybrid**:
  - **Cepat & offline** dengan IndoBERT lokal untuk skor prediksi.
  - **Transparan & edukatif** dengan LLM: bukan hanya label, melainkan **highlight frasa**, **kategori serangan**, **alasan kontekstual**, **saran tindakan admin**, dan **alternatif kalimat sopan**.

## Slide 8 — Keterbatasan & Rencana Pengembangan (~1 menit)
- **Keterbatasan:** Tanpa konteks visual/video TikTok, komentar sindiran 2–4 kata masih ambigu; panggilan API LLM bergantung kuota/koneksi (diatasi dengan fallback lokal & cache).
- **Pengembangan:** Menambahkan dukungan multimodal (caption/transkrip video + komentar) serta fitur moderasi batch CSV/API webhook untuk admin kreator.
