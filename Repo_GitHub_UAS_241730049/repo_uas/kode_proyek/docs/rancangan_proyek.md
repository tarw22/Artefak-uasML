# Rancangan Proyek (Langkah 1)

- **Tujuan (ditulis ulang):** memprediksi apakah sebuah pesanan akan lambat sebelum selesai, untuk memprioritaskan tindak lanjut operasi. Bukan untuk menilai kurir.
- **Unit analisis:** satu pesanan pada dataset Zomato Delivery Operations Analytics.
- **Target:** `lambat` = durasi (`Time_taken(min)`) > persentil ke-75 data pengembangan. *Asumsi:* ambang bukan standar layanan; perlu dikonfirmasi pemangku kepentingan.
- **Fitur:** usia dan rating kurir, koordinat restoran dan tujuan, jarak haversine, kondisi kendaraan, pengiriman ganda, jam pengambilan, hari dalam minggu, kepadatan lalu lintas (ordinal), cuaca, jenis pesanan, jenis kendaraan, festival, kota. **Dikecualikan:** durasi (target), ID pesanan, ID kurir.
- **Pengguna:** tim operasi pengiriman.
- **Keputusan yang didukung:** pesanan teratas menurut skor (20% sesuai kapasitas, asumsi) ditindaklanjuti lebih dulu.
- **Metrik:** PR-AUC (utama), ROC-AUC, Brier; presisi, recall, spesifisitas, F1 pada threshold 0,3/0,5/0,7 dan T*.
- **Bukan tujuan:** keputusan otomatis, penilaian individu kurir, generalisasi ke kota atau periode lain.
