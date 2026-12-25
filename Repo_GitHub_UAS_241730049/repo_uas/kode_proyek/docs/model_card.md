# Kartu Model (Model Card)

## 1. Ringkasan
Model klasifikasi biner yang menandai pesanan makanan yang berisiko **lambat** (durasi pengiriman melebihi [[ambang]] menit) sehingga tim operasional dapat memprioritaskan tindak lanjut. Model terpilih: **[[terpilih]]**. Dikembangkan oleh Nita Yunita (NIM 241730049, 5 INF B, UIN Sultan Maulana Hasanuddin Banten) untuk tugas P14/UAS Pembelajaran Mesin. Versi proyek 1.0.0.

## 2. Tujuan dan pengguna
- Keputusan yang didukung: pesanan mana yang diprioritaskan untuk tindak lanjut (misalnya pemberitahuan pelanggan atau penugasan ulang kurir) bila kapasitas hanya 20% pesanan.
- Pengguna: tim operasi pengiriman. Bukan untuk menilai atau menghukum kurir secara individual.
- Di luar cakupan: keputusan otomatis tanpa peninjauan manusia, evaluasi kinerja individu kurir, kota atau periode di luar data latih.

## 5. Data
- Sumber: Zomato Delivery Operations Analytics Dataset (Badole, Kaggle), diunduh otomatis; data tidak disertakan. Lisensi: periksa halaman dataset.
- [[n_bersih]] pesanan bersih; pengembangan [[n_dev]] ([[tgl_awal]] sampai [[tgl_dev_akhir]]), test [[n_test]] ([[tgl_test_awal]] sampai [[tgl_akhir]]).
- Label: durasi > [[ambang]] menit (persentil ke-75 data pengembangan; asumsi). Proporsi lambat [[prev_dev]] (pengembangan) dan [[prev_test]] (test).
- Fitur: [[n_fitur]] atribut pra-pengiriman (usia dan rating kurir, koordinat, jarak, kondisi kendaraan, pengiriman ganda, jam pengambilan, hari, kepadatan lalu lintas, cuaca, jenis pesanan, jenis kendaraan, festival, kota). Identitas dan durasi tidak dipakai. Data pribadi tidak disertakan.

## 6. Model dan pelatihan
Pipeline scikit-learn (imputasi, penskalaan, encoding, estimator) dengan seed 42. Parameter terbaik: [[best_params]]. Pemilihan memakai aturan 1 SE pada `TimeSeriesSplit` (5 lipatan); baseline dan tiga model lain diperlakukan identik.

## 7. Kinerja
| Ukuran | Nilai |
|---|---|
| PR-AUC validasi (rata-rata) | [[tune_pr]] (sd [[tune_sd]]) |
| PR-AUC test (satu kali) | [[t_pr]] (CI 95% [[t_ci_lo]]-[[t_ci_hi]]) |
| PR-AUC baseline (prevalensi) | [[t_pr_base]] |
| ROC-AUC test | [[t_roc]] |
| Brier test | [[t_brier]] |
| Threshold T* (kapasitas 20%) | [[T]]; presisi [[thd_prec]], recall [[thd_rec]], F1 [[thd_f1]] |

Bukti: outputs/tables/cv_ringkasan.csv, test_threshold.csv; Gambar 1 dan 2.

## 8. Analisis kesalahan dan segmen
[[e1_temuan]]: [[e1_bukti]].
[[e2_temuan]]: [[e2_bukti]].
[[e3_temuan]]: [[e3_bukti]].
Pergeseran periode: [[e5_bukti]].
Bukti lengkap: outputs/tables/analisis_kesalahan.csv, analisis_segmen.csv, Gambar 3.

## 9. Hasil yang tidak mendukung hipotesis awal
- H1: [[h1_status]]. [[h1_pelajaran]]
- H2: [[h2_status]]. [[h2_pelajaran]]
- H3: [[h3_status]]. [[h3_pelajaran]]
- H4: [[h4_status]]. [[h4_pelajaran]]

## 10. Batasan, risiko, dan etika
- Label dan kapasitas adalah asumsi; satu periode pendek; satu sumber data publik.
- Risiko: false negative (pesanan lambat tidak ditandai) dan false positive (tindak lanjut sia-sia); segmen kecil tidak dapat dinilai.
- Tidak ada data pribadi langsung; ID kurir tidak dipakai. Skor tidak boleh dipakai untuk menghukum kurir.

## 11. Pemantauan dan pemeliharaan
Pantau proporsi pesanan lambat, proporsi yang ditandai, PR-AUC bulanan, dan recall per segmen; latih ulang bila prevalensi atau PR-AUC bergeser melebihi 1 sd lipatan.

## 12. Reproduksibilitas dan lingkungan
Python [[py]], scikit-learn [[v_sklearn]], pandas [[v_pandas]], numpy [[v_numpy]], matplotlib [[v_matplotlib]]; seed 42. Jalankan ulang: `python run_pipeline.py` (lihat README). Uji ulang pipeline: prediksi [[repro_pred]], skor CV [[repro_cv]].

## 13. Penggunaan AI dan sumber
Kerangka kode dan draf dokumen dibantu Claude (Anthropic); seluruh angka berasal dari eksekusi pipeline, bukan dari AI. Lihat docs/penggunaan_ai.md dan docs/referensi.md.
