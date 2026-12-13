# Sumber dan Lisensi Dataset (Fase 1)

1. **Dataset Utama — Indonesian TikTok Cyberbullying Comments Dataset**
   - **Repositori:** https://github.com/rhiosutoyo/Indonesian-TikTok-Cyberbullying-Comments-Dataset
   - **File lokal:** `data/raw/tiktok_cyberbullying.csv` (`Dataset-Research.csv`)
   - **Lisensi:** MIT License (`data/raw/TIKTOK_LICENSE.txt`)
   - **Publikasi:** *Building Prediction Model for Detecting Cyberbullying using TikTok Comments* (IEEE, DOI: `10.1109/ICRAIE59459.2023.10468424`)
   - **Jumlah & Label Asli:** `1.508` komentar TikTok (dikumpulkan Maret–Juni 2023):
     - `-1` = *Cyberbullying* (`676` baris) -> dipetakan ke `bullying`
     - `1` = *Non-Cyberbullying* (`832` baris) -> dipetakan ke `aman`

2. **Dataset Tambahan — Indonesian Instagram Cyberbullying Comments Dataset**
   - **Repositori:** https://github.com/rizalespe/Dataset-Sentimen-Analisis-Bahasa-Indonesia
   - **File lokal:** `data/raw/instagram_cyberbullying.csv` (`dataset_komentar_instagram_cyberbullying.csv`)
   - **Publikasi:** Luqyana, W., Cholissodin, I., & Perdana, R.S. (2018), *Analisis Sentimen Cyberbullying pada Komentar Instagram dengan Metode Klasifikasi Support Vector Machine*, J-PTIIK UB, 2(11), 4704–4713 (`http://j-ptiik.ub.ac.id/index.php/j-ptiik/article/view/3051`)
   - **Izin Penggunaan:** Dibagikan terbuka di repositori GitHub penulis untuk keperluan penggunaan pribadi / riset dengan mencantumkan kutipan publikasi ilmiah penulis.
   - **Jumlah & Label Asli:** `400` komentar Instagram (`<USERNAME>` sudah disamarkan pada sumber):
     - `negative` = *Cyberbullying* (`200` baris) -> dipetakan ke `bullying`
     - `positive` = *Non-Cyberbullying* (`200` baris) -> dipetakan ke `aman`
