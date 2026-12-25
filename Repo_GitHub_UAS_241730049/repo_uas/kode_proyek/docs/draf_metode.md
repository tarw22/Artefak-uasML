# 3. Metode

## 3.1 Data
Penelitian memakai Zomato Delivery Operations Analytics Dataset (Badole, Kaggle; lihat referensi). Berkas mentah memuat [[n_mentah]] pesanan. Data diunduh otomatis dari Kaggle melalui `kagglehub` tanpa token dan tidak disertakan dalam repositori; sumber cadangan adalah salinan di Hugging Face. Lisensi dataset harus diperiksa pada halaman Kaggle sebelum data dipakai atau disebarkan ulang.

## 3.2 Pembersihan data dan definisi label
Pembersihan hanya memakai aturan deterministik per baris (tidak ada statistik yang dipelajari dari data): spasi dibuang, teks pada kolom numerik diubah menjadi angka, nilai di luar rentang wajar dijadikan nilai hilang (usia 18-65, rating 1-5, pengiriman ganda 0-3, koordinat dalam kotak lintang 6-38 dan bujur 68-98), tanda negatif koordinat dianggap salah input (asumsi), dan jarak restoran-tujuan dihitung dengan rumus haversine. Sebanyak [[n_dup]] baris duplikat dan [[n_target]] baris dengan durasi di luar 1-180 menit dibuang, sehingga tersisa [[n_bersih]] pesanan. Data diurutkan menurut tanggal pesanan dan jam pengambilan.

Unit analisis adalah satu pesanan. Target biner `lambat` bernilai 1 bila durasi pengiriman melebihi persentil ke-75 data pengembangan (ambang [[ambang]] menit; asumsi proyek, bukan standar layanan). Fitur adalah [[n_fitur]] atribut yang diketahui sebelum pengiriman selesai; durasi, identitas pesanan, dan identitas kurir tidak dipakai sebagai fitur.

## 3.3 Skema validasi
Data dibagi secara kronologis: 80% pertama ([[n_dev]] pesanan, [[tgl_awal]] sampai [[tgl_dev_akhir]]) menjadi data pengembangan dan 20% terakhir ([[n_test]] pesanan, [[tgl_test_awal]] sampai [[tgl_akhir]]) menjadi data test yang dikunci dan dipakai satu kali. Pemilihan model dan tuning memakai `TimeSeriesSplit` dengan 5 lipatan pada data pengembangan saja, sehingga lipatan validasi selalu lebih baru daripada lipatan latih. Pengacakan stratified tidak dipakai karena akan membocorkan informasi masa depan.

## 3.4 Pipeline dan model
Semua tahap preprocessing berada di dalam satu `Pipeline` scikit-learn: imputasi median dan `RobustScaler` untuk fitur numerik, imputasi modus dan `OrdinalEncoder` berurutan (Low < Medium < High < Jam) untuk kepadatan lalu lintas, serta imputasi modus dan `OneHotEncoder` untuk fitur nominal. Parameter preprocessing dipelajari ulang pada data latih di setiap lipatan. Baseline adalah `DummyClassifier` (prevalensi). Kandidat model adalah regresi logistik, decision tree, gradient boosting (`HistGradientBoostingClassifier`), dan MLP satu lapis tersembunyi. Semua model memakai split, preprocessing, lipatan, dan metrik yang sama; seed acak ditetapkan 42.

## 3.5 Pemilihan model dan tuning
Metrik utama adalah PR-AUC (`average_precision`) karena kelas lambat adalah minoritas, dilengkapi ROC-AUC dan Brier score. Aturan pemilihan dibekukan sebelum hasil dilihat: dipilih model paling sederhana (urutan regresi logistik, decision tree, gradient boosting, MLP) yang rata-rata PR-AUC validasinya berada dalam satu galat baku (1 SE = sd lipatan / akar 5) dari rata-rata terbaik. Hanya model terpilih yang dituning dengan `GridSearchCV` pada lipatan yang sama ([[n_kand]] kandidat, [[n_fit]] pelatihan termasuk refit).

## 3.6 Threshold operasional
Diasumsikan tim hanya mampu menindaklanjuti 20% pesanan. Threshold T* ditetapkan dari persentil skor out-of-fold data pengembangan yang menandai 20% pesanan teratas, tanpa memakai data test. Threshold 0,3, 0,5, dan 0,7 dilaporkan sebagai pembanding.

## 3.7 Evaluasi dan analisis kesalahan
Model final dievaluasi satu kali pada data test dengan PR-AUC beserta selang kepercayaan bootstrap 95% (500 pengambilan ulang), ROC-AUC, Brier score, serta presisi, recall, spesifisitas, dan F1 pada tiap threshold. Analisis kesalahan menelaah segmen (kepadatan lalu lintas, cuaca, pengiriman ganda, kota, kendaraan, festival, jenis pesanan) yang memiliki sedikitnya 50 pesanan dan 10 kasus lambat, ditambah pergeseran periode antara data pengembangan dan test.

## 3.8 Reproduksibilitas
Pipeline final dibangun ulang dari definisi dan `best_params_` pada data pengembangan dan dibandingkan dengan pipeline asli tanpa memakai data test: prediksi [[repro_pred]], skor validasi silang [[repro_cv]] ([[repro_cv_val]]). Lingkungan: Python [[py]], scikit-learn [[v_sklearn]], pandas [[v_pandas]], numpy [[v_numpy]].
