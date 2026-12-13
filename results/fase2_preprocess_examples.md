# Contoh Sebelum & Sesudah Preprocessing (Fase 2)

### Contoh 1
- **Sebelum:** `<USERNAME> TOLOL!! Gak ada hubungan nya woyyyy cek https://contoh.test 081234567890`
- **Sesudah:** `<user> tolol ! ! gak ada hubungan nya woy cek <url> <hp>`
- **Token  :** `['<user>', 'tolol', '!', '!', 'gak', 'ada', 'hubungan', 'nya', 'woy', 'cek', '<url>', '<hp>']`

### Contoh 2
- **Sebelum:** `Woyyyy dsr b3g0 lu gobl0k bgt jgn sok suci!!`
- **Sesudah:** `woy dsr bego kamu goblok banget jangan sok suci ! !`
- **Token  :** `['woy', 'dsr', 'bego', 'kamu', 'goblok', 'banget', 'jangan', 'sok', 'suci', '!', '!']`

### Contoh 3
- **Sebelum:** `Video ini tidak jelek, bukan bullying, gak usah tersinggung ya`
- **Sesudah:** `video ini tidak jelek bukan bullying gak usah tersinggung ya`
- **Token  :** `['video', 'ini', 'tidak', 'jelek', 'bukan', 'bullying', 'gak', 'usah', 'tersinggung', 'ya']`

### Contoh 4
- **Sebelum:** `Sekarang seseorang adalah pelacur jika mereka memposting gambar toilet apa yang terjadi pada negara ini`
- **Sesudah:** `sekarang seseorang adalah pelacur jika mereka memposting gambar toilet apa yang terjadi pada negara ini`
- **Token  :** `['sekarang', 'seseorang', 'adalah', 'pelacur', 'jika', 'mereka', 'memposting', 'gambar', 'toilet', 'apa', 'yang', 'terjadi', 'pada', 'negara', 'ini']`

### Contoh 5
- **Sebelum:** `paling gk bisa soal salah bantal??????`
- **Sesudah:** `paling gak bisa soal salah bantal ? ? ? ? ? ?`
- **Token  :** `['paling', 'gak', 'bisa', 'soal', 'salah', 'bantal', '?', '?', '?', '?', '?', '?']`

### Contoh 6
- **Sebelum:** `<USERNAME>: Paling ga bisa soal kutu air??`
- **Sesudah:** `<user> paling gak bisa soal kutu air ? ?`
- **Token  :** `['<user>', 'paling', 'gak', 'bisa', 'soal', 'kutu', 'air', '?', '?']`

### Contoh 7
- **Sebelum:** `Alisnya tasyi tinggi sebelah`
- **Sesudah:** `alisnya tasyi tinggi sebelah`
- **Token  :** `['alisnya', 'tasyi', 'tinggi', 'sebelah']`
