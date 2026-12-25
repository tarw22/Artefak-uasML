# Penggunaan AI

- **Alat:** Claude (Anthropic).
- **Dipakai untuk:** menyusun kerangka kode (modul `src/zomato_ml`, uji), templat dokumen (README, model card, draf Metode/Hasil, log), notebook, dan draf teks berbahasa Indonesia.
- **Tidak dipakai untuk:** menghasilkan angka hasil. Seluruh angka berasal dari eksekusi `run_pipeline.py` pada data asli.
- **Pengujian:** kode diuji otomatis hanya dengan data sintetis (tidak ada akses internet saat pengembangan); data sintetis tidak pernah dilaporkan sebagai hasil.
- **Tanggung jawab penulis:** membaca ulang, menjalankan ulang dengan data asli, memeriksa asumsi (ambang lambat, kapasitas 20%), lisensi data, dan menyesuaikan teks sebelum dikumpulkan.
- **Asumsi dari AI yang perlu ditinjau:** persentil ke-75 sebagai ambang lambat; kapasitas tindak lanjut 20%; aturan pemilihan 1-SE; tanda negatif koordinat dianggap salah input.
