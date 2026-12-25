# Model Card: Deteksi Dini Pengantaran Lambat (Zomato)

> Angka bersumber dari satu kali eksekusi notebook di Google Colab pada 16 Desember 2026 (seed 42). **[PERIKSA]** samakan dengan notebook UAS yang dikumpulkan.

## 1. Ringkasan
Model klasifikasi biner yang menandai pesanan makanan yang berisiko **lambat** (durasi pengiriman lebih dari 32 menit) agar tim operasi dapat memprioritaskan tindak lanjut. Model terpilih: **gradient boosting** (`HistGradientBoostingClassifier`) di dalam `Pipeline` scikit-learn. Pengembang: Nita Yunita (NIM 241730049, 5 INF B), UIN Sultan Maulana Hasanuddin Banten, mata kuliah Pembelajaran Mesin.

## 2. Tujuan, pengguna, dan di luar cakupan
- **Keputusan yang dibantu:** pesanan mana yang ditindaklanjuti lebih dulu (misalnya pemberitahuan pelanggan atau penugasan ulang kurir) bila kapasitas sekitar 20% pesanan.
- **Pengguna:** tim operasi pengiriman, dengan peninjauan manusia.
- **Di luar cakupan:** keputusan otomatis tanpa peninjauan, menilai, menggaji, atau menghukum kurir, serta penggunaan di kota atau periode lain tanpa validasi ulang.

## 3. Data
- **Sumber:** Zomato Delivery Operations Analytics Dataset (Badole, Kaggle). Lisensi: **[PERIKSA]**.
- **Unit analisis:** satu pesanan; 45.584 pesanan, 11 Februari – 6 April 2022.
- **Pembagian kronologis:** pengembangan 36.467 pesanan (11 Feb – 29 Mar 2022), test 9.117 pesanan (29 Mar – 6 Apr 2022).
- **Label:** lambat = durasi > 32 menit (persentil ke-75 data pengembangan; *asumsi penulis*). Proporsi lambat 0,247 (pengembangan) dan 0,246 (test).
- **Fitur:** 17 atribut yang diketahui sebelum pengiriman selesai (umur dan rating kurir, koordinat dan jarak, kondisi dan jenis kendaraan, pengantaran beruntun, jam dan hari pengambilan, kepadatan lalu lintas, cuaca, jenis pesanan, festival, kota). Durasi, ID pesanan, dan ID kurir tidak dipakai.

## 4. Pelatihan dan validasi
- Preprocessing di dalam pipeline (imputasi, penskalaan, encoding), dipelajari ulang pada tiap lipatan.
- Validasi `TimeSeriesSplit` 5 lipatan pada data pengembangan; metrik utama PR-AUC.
- Pemilihan model: paling sederhana dalam 1 galat baku dari yang terbaik (aturan dibekukan sebelum hasil dilihat). Tuning hanya pada model terpilih (8 kandidat; learning_rate 0,05, max_depth None, min_samples_leaf 20).
- Data test dipakai satu kali. Threshold operasional T* = 0,695 dari skor out-of-fold, menandai 20% pesanan teratas.

## 5. Kinerja
| Ukuran | Nilai |
|---|---|
| PR-AUC validasi, sebelum tuning | 0,9052 ± 0,0163 |
| PR-AUC validasi, sesudah tuning | 0,9077 ± 0,0131 |
| **PR-AUC test (satu kali)** | **0,9225** (CI 95% bootstrap 0,9145–0,9311) |
| PR-AUC baseline (prevalensi) | 0,246 |
| ROC-AUC test | 0,9724 |

Perbandingan model (PR-AUC validasi, rata-rata ± sd, 5 lipatan): baseline 0,2476 ± 0,0104; regresi logistik 0,7924 ± 0,0044; decision tree 0,7670 ± 0,0160; **gradient boosting 0,9052 ± 0,0163**; MLP 0,8645 ± 0,0126. Satu galat baku model terbaik 0,0073. Tuning menambah 0,0025, tidak melampaui 1 SE.

Kinerja pada data test per threshold:
| Threshold | Ditandai (%) | Precision | Recall |
|---|---|---|---|
| 0,3 | 28,9 | 0,774 | 0,909 |
| 0,5 | 24,6 | 0,840 | 0,838 |
| 0,7 | 20,5 | 0,889 | 0,739 |
| T* = 0,695 | 20,6 | 0,886 | 0,743 |

## 6. Analisis kesalahan dan kelompok penting (data test)
- Lalu lintas dan cuaca kosong (n = 124): recall **0,222**, precision 0,750.
- Lalu lintas High (n = 870): recall **0,419**, precision 0,790.
- Pengantaran beruntun kosong (n = 197): recall 0,600, precision **0,714** (terendah).
- Pada T*, 578 dari 2.245 pesanan lambat (25,7%) terlewat dan 215 tindak lanjut sia-sia.
- Tidak ada pergeseran periode: proporsi lambat 0,247 vs 0,246; T* menandai 20,6% pesanan test.
- *Dugaan penyebab (belum diuji):* nilai kosong diimputasi dengan modus sehingga sinyal lalu lintas dan cuaca hilang.

## 7. Hasil yang tidak mendukung hipotesis awal
- Tuning tidak berarti (+0,0025 vs 1 SE 0,0059).
- PR-AUC test justru 1,13 simpangan baku lebih tinggi daripada validasi (+0,0148), bukan sama atau lebih rendah.

## 8. Keterbatasan, risiko, dan etika
- Ambang lambat dan kapasitas 20% adalah asumsi yang belum dikonfirmasi pengguna.
- Satu negara, satu periode pendek (sekitar delapan minggu), satu split kronologis; lipatan berurutan saling tumpang tindih sehingga galat baku cenderung optimistis.
- Gradient boosting punya selisih latih–validasi 0,072 (regresi logistik 0,013): pantau kecenderungan overfit.
- Segmen berukuran kecil (kurang dari 50 pesanan atau 10 kasus lambat) tidak dinilai. Kota dan jenis kendaraan hanya segmen analisis, bukan kesimpulan keadilan.
- ID kurir tidak dipakai; tidak ada data pribadi dalam paket ini. Skor tidak boleh dipakai menilai atau menghukum kurir.

## 9. Pemantauan dan pemeliharaan
Pantau PR-AUC bulanan, proporsi pesanan tertandai, proporsi lambat, dan recall per segmen. Latih ulang atau tinjau bila PR-AUC keluar dari rentang validasi (sekitar 0,881–0,934) atau proporsi lambat bergeser jauh dari 0,25.

## 10. Reproduksibilitas
Python 3.13.18, numpy 2.4.6, pandas 2.2.3, scikit-learn 1.6.1, matplotlib 3.10.0; seed 42. Langkah menjalankan ulang ada di `README.md`.

## 11. Penggunaan AI dan sumber
Kerangka kode dan draf teks dibantu Claude (Anthropic); seluruh angka berasal dari eksekusi notebook, bukan dari AI. Rincian di `README.md`.
