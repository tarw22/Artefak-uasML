# 4. Hasil dan Pembahasan

## 4.1 Data dan label
Setelah pembersihan tersisa [[n_bersih]] pesanan; [[n_dev]] pesanan menjadi data pengembangan dan [[n_test]] pesanan data test. Ambang lambat adalah [[ambang]] menit sehingga proporsi pesanan lambat adalah [[prev_dev]] pada data pengembangan dan [[prev_test]] pada data test. [Bukti: outputs/results.json]

## 4.2 Perbandingan baseline dan model
Tabel 1 membandingkan baseline dan keempat model dengan split, preprocessing, lipatan, dan metrik yang sama (rata-rata dan simpangan baku PR-AUC pada 5 lipatan).

| Model | PR-AUC (rata-rata) | sd | ROC-AUC | Brier | Gap latih-validasi | Lipatan menang vs baseline | Waktu fit (s) |
|---|---|---|---|---|---|---|---|
| Baseline (prevalensi) | [[pr_baseline]] | [[sd_baseline]] | [[roc_baseline]] | [[brier_baseline]] | [[gap_baseline]] | [[menang_baseline]] | [[fit_baseline]] |
| Regresi logistik | [[pr_logistic_regression]] | [[sd_logistic_regression]] | [[roc_logistic_regression]] | [[brier_logistic_regression]] | [[gap_logistic_regression]] | [[menang_logistic_regression]] | [[fit_logistic_regression]] |
| Decision tree | [[pr_decision_tree]] | [[sd_decision_tree]] | [[roc_decision_tree]] | [[brier_decision_tree]] | [[gap_decision_tree]] | [[menang_decision_tree]] | [[fit_decision_tree]] |
| Gradient boosting | [[pr_gradient_boosting]] | [[sd_gradient_boosting]] | [[roc_gradient_boosting]] | [[brier_gradient_boosting]] | [[gap_gradient_boosting]] | [[menang_gradient_boosting]] | [[fit_gradient_boosting]] |
| MLP | [[pr_mlp]] | [[sd_mlp]] | [[roc_mlp]] | [[brier_mlp]] | [[gap_mlp]] | [[menang_mlp]] | [[fit_mlp]] |

*Tabel 1. Perbandingan baseline dan model pada validasi berbasis waktu (sumber: outputs/tables/cv_ringkasan.csv; Gambar 1).*

![Gambar 1](../outputs/figures/gambar1_cv_per_lipatan.png)

Model terbaik menurut rata-rata adalah [[terbaik]] (1 SE = [[se]]). Dengan aturan 1 SE yang dibekukan, model yang layak adalah [[layak]], dan model terpilih adalah **[[terpilih]]**. [Bukti: Tabel 1, Gambar 1]

## 4.3 Tuning model terpilih
Tuning [[n_kand]] kandidat ([[n_fit]] pelatihan) memberi parameter terbaik [[best_params]] dengan PR-AUC validasi [[tune_pr]] (sd [[tune_sd]]); selisih terhadap sebelum tuning adalah [[tune_selisih]]. Skor ini optimistis karena dipilih dari skor validasi yang sama dan tidak dipakai sebagai perkiraan kinerja akhir. [Bukti: Tabel 2]

| Keadaan | PR-AUC validasi (rata-rata) | sd |
|---|---|---|
| [[terpilih]] sebelum tuning | [[pr_terpilih]] | [[sd_terpilih]] |
| [[terpilih]] sesudah tuning ([[best_params]]) | [[tune_pr]] | [[tune_sd]] |

*Tabel 2. Pengaruh tuning (sumber: outputs/tables/tuning_top5.csv).*

## 4.4 Evaluasi pada data test
Pada data test yang hanya dipakai satu kali, model final memperoleh PR-AUC [[t_pr]] (CI 95% bootstrap [[t_ci_lo]]-[[t_ci_hi]]), dibanding baseline [[t_pr_base]]; ROC-AUC [[t_roc]]; Brier [[t_brier]]. Threshold T* = [[T]] menandai [[tertandai_pct]]% pesanan test (target 20%). [Bukti: Tabel 3, Gambar 2]

| Threshold | Nilai | Presisi | Recall | Spesifisitas | F1 | Ditandai (%) |
|---|---|---|---|---|---|---|
| 0,3 | [[tha_t]] | [[tha_prec]] | [[tha_rec]] | [[tha_spec]] | [[tha_f1]] | [[tha_pct]] |
| 0,5 | [[thb_t]] | [[thb_prec]] | [[thb_rec]] | [[thb_spec]] | [[thb_f1]] | [[thb_pct]] |
| 0,7 | [[thc_t]] | [[thc_prec]] | [[thc_rec]] | [[thc_spec]] | [[thc_f1]] | [[thc_pct]] |
| T* (kapasitas) | [[thd_t]] | [[thd_prec]] | [[thd_rec]] | [[thd_spec]] | [[thd_f1]] | [[thd_pct]] |

*Tabel 3. Kinerja data test pada beberapa threshold (sumber: outputs/tables/test_threshold.csv).*

![Gambar 2](../outputs/figures/gambar2_test_pr_dan_kebingungan.png)

## 4.5 Analisis kesalahan dan segmen
Tabel 4 merangkum temuan kesalahan beserta bukti angkanya; penyebab yang tertulis adalah dugaan yang belum diuji.

| Temuan | Bukti | Dugaan penyebab | Usulan uji |
|---|---|---|---|
| [[e1_temuan]] | [[e1_bukti]] | [[e1_penyebab]] | [[e1_uji]] |
| [[e2_temuan]] | [[e2_bukti]] | [[e2_penyebab]] | [[e2_uji]] |
| [[e3_temuan]] | [[e3_bukti]] | [[e3_penyebab]] | [[e3_uji]] |
| [[e4_temuan]] | [[e4_bukti]] | [[e4_penyebab]] | [[e4_uji]] |
| [[e5_temuan]] | [[e5_bukti]] | [[e5_penyebab]] | [[e5_uji]] |

*Tabel 4. Analisis kesalahan (sumber: outputs/tables/analisis_kesalahan.csv, analisis_segmen.csv; Gambar 3).*

![Gambar 3](../outputs/figures/gambar3_recall_per_segmen.png)

## 4.6 Hipotesis awal, hasil yang tidak mendukung, dan pelajaran
Hipotesis ditetapkan sebelum model dijalankan (docs/log_eksperimen.md) dan dievaluasi otomatis terhadap hasil.

| Hipotesis | Status | Bukti | Pelajaran |
|---|---|---|---|
| H1. Model kompleks mengungguli model sederhana lebih dari 1 SE | [[h1_status]] | [[h1_bukti]] | [[h1_pelajaran]] |
| H2. Tuning menaikkan PR-AUC validasi lebih dari 1 SE | [[h2_status]] | [[h2_bukti]] | [[h2_pelajaran]] |
| H3. PR-AUC test berada dalam 1 sd dari PR-AUC validasi | [[h3_status]] | [[h3_bukti]] | [[h3_pelajaran]] |
| H4. Recall antar-segmen berbeda lebih dari 0,10 | [[h4_status]] | [[h4_bukti]] | [[h4_pelajaran]] |

*Tabel 5. Evaluasi hipotesis.*

## 4.7 Keterbatasan
Label lambat didefinisikan dari persentil data pengembangan dan kapasitas tindak lanjut 20% adalah asumsi; keduanya perlu dikonfirmasi dengan pemangku kepentingan. Data berasal dari satu periode pendek sehingga generalisasi ke periode lain belum teruji, dan analisis segmen hanya mencakup segmen dengan data cukup.
