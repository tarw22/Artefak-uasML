# Isi folder Output

Berkas ini diambil dari output yang tersimpan di notebook `241730049_NitaYunita_P14_TugasML.ipynb` setelah dijalankan di Google Colab (data diakses 16 Desember 2026, seed 42). Tabel disalin dari tampilan hasil di notebook, sehingga nilainya dibulatkan seperti yang tampil di layar (4 desimal pada sebagian besar tabel).

| Berkas | Isi |
|---|---|
| `hasil_cv_per_lipatan.csv` | PR-AUC per lipatan untuk lima model (format lebar) |
| `ringkasan_cv.csv` | rata-rata dan sd PR-AUC, ROC-AUC, Brier, selisih latih-validasi, waktu fit |
| `tuning_top5.csv` | lima konfigurasi teratas hasil tuning |
| `hasil_test.csv`, `test_per_threshold.csv` | hasil data test (sekali pakai) dan per threshold |
| `analisis_kesalahan_segmen.csv`, `analisis_kesalahan_temuan.csv` | kinerja per segmen dan temuan kesalahan |
| `tabel_artikel_1_validasi.csv`, `tabel_artikel_2_test.csv` | tabel siap artikel |
| `pemetaan_bukti_artikel.csv` | peta klaim artikel ke bukti notebook |
| `protokol_beku.csv`, `versions.json` | protokol dan versi lingkungan |
| `log_keluaran_notebook.txt` | seluruh teks keluaran notebook |
| `gambar/` | dua grafik hasil notebook |

Catatan: berkas ini rekonstruksi dari output notebook, bukan unduhan `artefak_*.zip` asli. Bila ingin versi asli, jalankan sel terakhir notebook di Colab dan ganti isi folder ini.
