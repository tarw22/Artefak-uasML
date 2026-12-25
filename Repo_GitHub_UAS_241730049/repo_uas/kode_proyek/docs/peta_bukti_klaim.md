# Peta Bukti: setiap klaim → bukti

| Klaim di draf/kartu model | Bukti (setelah dijalankan) | Bagian data |
|---|---|---|
| Semua model dibandingkan secara adil dan lebih baik/tidak lebih baik dari baseline | `outputs/tables/cv_ringkasan.csv` (Tabel 1), `cv_per_lipatan.csv`, Gambar 1 | pengembangan (validasi berbasis waktu) |
| Model dipilih dengan aturan 1-SE | Tabel 1; `results.json` → `seleksi` | pengembangan |
| Tuning memengaruhi skor | `tuning_top5.csv` (Tabel 2); `results.json` → `tuning` | pengembangan |
| Kinerja akhir dan selang kepercayaan | `test_threshold.csv` (Tabel 3); `results.json` → `test`; Gambar 2 | test (sekali) |
| Pilihan threshold sesuai kapasitas | Tabel 3 baris T*; `results.json` → `threshold_T` | threshold dari OOF pengembangan; dilaporkan pada test |
| Ada segmen yang buruk dan dugaan penyebabnya | `analisis_segmen.csv`, `analisis_kesalahan.csv` (Tabel 4), Gambar 3 | test |
| Hipotesis didukung/tidak | `evaluasi_hipotesis.csv` (Tabel 5) | pengembangan dan test |
| Hasil dapat direproduksi | `results.json` → `reproduksi`; `tests/test_smoke.py`; `versions.json` | pengembangan |
