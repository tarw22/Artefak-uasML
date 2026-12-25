# UAS Pembelajaran Mesin: Deteksi Dini Pengantaran Lambat (Zomato)

**Nita Yunita** · NIM 241730049 · 5 INF B · UIN Sultan Maulana Hasanuddin Banten
Mata kuliah Pembelajaran Mesin · Dosen: Ahmad Tabrani

## 1. Ringkasan
Proyek ini membangun skor risiko untuk menandai pesanan makanan yang berisiko **lambat** (lebih dari 32 menit) pada saat pesanan diambil, agar tim operasi dapat memprioritaskan sekitar 20% pesanan untuk tindak lanjut. Satu baseline dan empat model (regresi logistik, decision tree, gradient boosting, MLP) dibandingkan dengan split, preprocessing, validasi, dan metrik yang sama.

**Hasil utama** (satu kali eksekusi notebook, Google Colab, 16 Desember 2026, seed 42; **[PERIKSA]** samakan dengan notebook UAS yang dikumpulkan):
- Model terpilih: gradient boosting. PR-AUC validasi 0,9077 ± 0,0131 setelah tuning.
- PR-AUC test (dipakai satu kali): **0,9225** (CI 95% 0,9145–0,9311) vs baseline **0,246**.
- Pada threshold 0,695 (menandai 20,6% pesanan): precision 0,886, recall 0,743.
- Tuning hanya menambah 0,0025 (di bawah 1 galat baku); kelemahan terbesar ada pada pesanan dengan data lalu lintas atau cuaca kosong (recall 0,222).

## 2. Isi paket
```
241730049_NitaYunita_UAS_Pembelajaran_Mesin.zip
├── README.md              <- petunjuk ini
├── requirements.txt       <- kebutuhan lingkungan dan versi yang dipakai
├── Dataset/               <- tautan resmi dan cara memperoleh data (data tidak disertakan)
├── Notebook/              <- notebook UAS yang sudah dijalankan (.ipynb)
├── Model_Card/            <- model_card.md
├── Output/                <- tabel CSV, grafik PNG, versions.json dari hasil notebook
└── Bukti_Submission/
    ├── Bukti_Submit.pdf   <- bukti submission asli dari OJS
    └── Link_Jurnal.txt    <- tautan jurnal dan submission
```
Artikel (DOCX dan PDF) dan notebook juga diunggah terpisah sesuai ketentuan pengumpulan.

## 3. Menjalankan ulang
Butuh internet (untuk mengunduh data). Tanpa token, kata sandi, atau kredensial.

**Google Colab (disarankan):** unggah `Notebook/241730049_NitaYunita_UAS_Pembelajaran_Mesin.ipynb` ke colab.research.google.com, pilih *Runtime → Run all*, lalu *File → Download → Download .ipynb* untuk menyimpan hasil. Sel terakhir mengunduh artefak hasil.

**Lokal:**
```bash
pip install -r requirements.txt
jupyter notebook Notebook/241730049_NitaYunita_UAS_Pembelajaran_Mesin.ipynb
```
Data diunduh otomatis lewat `kagglehub` (cadangan: Hugging Face). Cara manual ada di `Dataset/README_Data.md`.

## 4. Desain eksperimen singkat
- **Unit analisis:** satu pesanan. **Target:** lambat = durasi > persentil ke-75 data pengembangan (32 menit; asumsi penulis). **Fitur:** 17 atribut pra-pengiriman; durasi dan ID tidak dipakai.
- **Split:** kronologis 80/20 (pengembangan 36.467, test 9.117 pesanan). Test dikunci dan dipakai satu kali.
- **Validasi:** `TimeSeriesSplit` 5 lipatan pada data pengembangan; metrik utama PR-AUC; skor tiap lipatan dan mean ± sd dilaporkan.
- **Pencegahan data leakage:** preprocessing di dalam `Pipeline`; ambang label dan threshold T* dari data pengembangan (skor out-of-fold); target dan ID dicek tidak masuk fitur.
- **Seleksi dan tuning:** model paling sederhana dalam 1 galat baku dari yang terbaik; tuning (`GridSearchCV`) hanya pada model terpilih.
- **Analisis kesalahan:** segmen minimal 50 pesanan dan 10 kasus lambat, ditambah pergeseran periode.

## 5. Keterbatasan
Ambang lambat dan kapasitas 20% adalah asumsi; data satu negara dan sekitar delapan minggu; lipatan berurutan saling tumpang tindih sehingga galat baku cenderung optimistis; segmen kecil tidak dapat dinilai; lisensi dataset perlu dicek di halaman Kaggle. Batas penggunaan dan etika ada di `Model_Card/model_card.md`.

## 6. Status artikel
**[ISI sesuai kenyataan]** Contoh: "Siap submit, belum disubmit" atau "Disubmit pada [tanggal] ke [nama jurnal], ID submission [nomor], status: dalam proses review." Bukti asli ada di `Bukti_Submission/`. Tidak ada bukti yang dibuat-buat.

## 7. Pernyataan kontribusi individual
Nita Yunita mengerjakan proyek ini secara individu: perumusan masalah, audit dan preprocessing data, pemodelan dan validasi, analisis hasil dan kesalahan, serta penulisan artikel. Ahmad Tabrani (UIN Sultan Maulana Hasanuddin Banten) dicantumkan sebagai penulis sesuai kontribusi akademik dan kesepakatan authorship; **[PERIKSA]** rincian kontribusi dan urutan penulis, dan pastikan seluruh penulis menyetujui versi final sebelum disubmit.

## 8. Penggunaan AI
Alat: Claude (Anthropic). Dipakai untuk menyusun kerangka kode notebook dan pipeline, templat dokumen, draf teks artikel dan slide, serta mengemas artefak. **Tidak** dipakai untuk menghasilkan angka: seluruh tabel, grafik, dan metrik berasal dari eksekusi notebook. Penulis membaca ulang, menjalankan notebook dengan data asli, dan bertanggung jawab atas kebenaran angka, sitasi, dan klaim. Asumsi yang disarankan AI dan perlu dikonfirmasi: persentil ke-75 sebagai ambang lambat, kapasitas 20%, dan aturan pemilihan 1 galat baku.

## 9. Sumber dan referensi
- Badole, S. *Zomato Delivery Operations Analytics Dataset*. Kaggle (tautan di `Dataset/Link_Dataset.txt`).
- Pedregosa, F. dkk. (2011). Scikit-learn: Machine Learning in Python. *JMLR*, 12, 2825–2830.
- Saito, T. & Rehmsmeier, M. (2015). The Precision-Recall Plot Is More Informative than the ROC Plot When Evaluating Binary Classifiers on Imbalanced Datasets. *PLoS ONE*, 10(3), e0118432.
- Bergmeir, C. & Benítez, J. M. (2012). On the use of cross-validation for time series predictor evaluation. *Information Sciences*, 191, 192–213.
- Mitchell, M. dkk. (2019). Model Cards for Model Reporting. *FAT\* '19*.
- Daftar pustaka lengkap ada pada artikel; **[PERIKSA]** penulis dan judul referensi Garg dkk. (arXiv:2503.15177) dan Putrada dkk. (JITEKI 2023) ke sumber aslinya.
