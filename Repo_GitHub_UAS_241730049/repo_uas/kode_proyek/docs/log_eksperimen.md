# Log Eksperimen dan Hipotesis (dibekukan sebelum model dijalankan)

## Protokol beku
Split kronologis 80/20; `TimeSeriesSplit(5)` pada data pengembangan; PR-AUC sebagai metrik utama; seed 42; aturan pemilihan 1-SE (urutan: regresi logistik < decision tree < gradient boosting < MLP); hanya model terpilih yang dituning; threshold T* dari persentil skor out-of-fold; data test dipakai sekali. Tidak ada keputusan yang diubah setelah melihat hasil test.

## Hipotesis awal
- **H1.** Model kompleks (gradient boosting/MLP) mengungguli model sederhana (regresi logistik/decision tree) lebih dari 1 SE pada PR-AUC validasi.
- **H2.** Tuning menaikkan PR-AUC validasi model terpilih lebih dari 1 SE.
- **H3.** PR-AUC test berada dalam satu simpangan baku lipatan dari PR-AUC validasi.
- **H4.** Recall antar-segmen berbeda lebih dari 0,10.

## Hasil dan pelajaran
Dievaluasi otomatis oleh `run_pipeline.py` → `outputs/tables/evaluasi_hipotesis.csv` dan Tabel 5 pada `outputs/draf_metode_hasil_terisi.md`. Hipotesis yang **tidak didukung** dilaporkan apa adanya beserta pelajarannya; tidak ada hipotesis yang diubah setelah hasil terlihat.

## Catatan manual penulis (isi setelah menjalankan)
- Hal yang mengejutkan: …
- Perubahan yang akan dicoba berikutnya (di luar protokol beku): …
