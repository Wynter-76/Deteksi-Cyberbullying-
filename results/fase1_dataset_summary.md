# Ringkasan Dataset Fase 1 — Deteksi Cyberbullying Medsos

- TikTok mentah: 1508 baris (duplikat internal dibuang: 9 -> 1499)
- Instagram mentah: 400 baris (duplikat internal dibuang: 3 -> 397)
- Duplikat lintas sumber dibuang: 0, overlap holdout `test_ig` dibuang: 0

### Dataset TikTok Bersih (Total: 1499)
- Distribusi kelas: aman=825, bullying=674
- Panjang karakter: min=2, median=30.0, mean=39.2, max=161
- Panjang kata: min=1, median=5.0, mean=6.7, max=28
- Contoh data per kelas:
  - `aman`: "manusia kocak ini nih"
  - `bullying`: "makannya segentong buset"

### Dataset Instagram Bersih (Total: 397)
- Distribusi kelas: aman=200, bullying=197
- Panjang karakter: min=20, median=121.0, mean=147.7, max=888
- Panjang kata: min=2, median=19.0, mean=23.9, max=152
- Contoh data per kelas:
  - `aman`: "yang sabar yaa.. insya Allah menjadi pembuka pintu syurga dan penghalang api neraka bagi kedua orang tuanya"
  - `bullying`: "<USERNAME> TOLOL!! Gak ada hubungan nya keguguran dgn pake hijab syar'i yg lo bilang bayi nya kepanasan didalem gak ada hubungan nya woyyyy!"

### Split train (70%) (Total: 1243)
- Distribusi kelas: aman=675, bullying=568
- Panjang karakter: min=2, median=35.0, mean=54.8, max=888
- Panjang kata: min=1, median=6.0, mean=9.2, max=152
- Contoh data per kelas:
  - `aman`: "Sekarang seseorang adalah pelacur jika mereka memposting gambar toilet apa yang terjadi pada negara ini"
  - `bullying`: "<USERNAME>: Paling ga bisa soal kutu air??"

### Split valid (15%) (Total: 266)
- Distribusi kelas: aman=145, bullying=121
- Panjang karakter: min=3, median=34.0, mean=58.4, max=415
- Panjang kata: min=1, median=6.0, mean=9.7, max=65
- Contoh data per kelas:
  - `aman`: "<USERNAME>: Bayu anj"
  - `bullying`: "mirm The sulap"

### Split test (15%) (Total: 267)
- Distribusi kelas: aman=145, bullying=122
- Panjang karakter: min=2, median=35.0, mean=53.7, max=457
- Panjang kata: min=1, median=6.0, mean=8.9, max=68
- Contoh data per kelas:
  - `aman`: "I liked a video Aku tanya pak Jokowi pakai bahasa JAWA"
  - `bullying`: "gak pernah mandi dari kecil"

### Split test_ig (30% Instagram holdout lintas platform) (Total: 120)
- Distribusi kelas: aman=60, bullying=60
- Panjang karakter: min=20, median=136.5, mean=161.5, max=467
- Panjang kata: min=2, median=23.0, mean=26.1, max=73
- Contoh data per kelas:
  - `aman`: "Wahhh Kerenn..... dan saat ini tempatnya semakin bagus Ibu. Kapan kapan Bernostalgia di sana lagi bersmaa keluarga ??????"
  - `bullying`: "<USERNAME> sini gua jawab currr ya bunmai sdh pernah nikah Tp sekarang janda dia janda karena suami nya di rampas Mulan jameela,menjijikkan "
