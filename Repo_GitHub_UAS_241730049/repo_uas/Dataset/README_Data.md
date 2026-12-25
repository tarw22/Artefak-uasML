# Dataset

Berkas data **tidak disertakan** dalam paket ini. Alasannya: lisensi dataset harus dicek dari halaman resminya dan tidak ada data yang perlu disebarkan ulang.

## Sumber
Zomato Delivery Operations Analytics Dataset (Saurabh Badole, Kaggle). Tautan resmi ada di `Link_Dataset.txt`.

## Cara memperoleh (tanpa token atau kata sandi)
1. **Otomatis (dipakai notebook):** notebook mengunduh data lewat `kagglehub`. Cukup jalankan *Run all* dengan internet aktif.
2. **Cadangan otomatis:** bila Kaggle gagal, notebook memakai salinan di Hugging Face.
3. **Manual:** unduh CSV dari halaman Kaggle, letakkan di folder ini atau di folder notebook, lalu jalankan ulang.

## Ringkasan karakteristik (dari audit di notebook)
- Satu baris = satu pesanan; 45.584 baris, 20 kolom; periode 11 Februari – 6 April 2022 (India).
- Tanpa baris duplikat. Nilai kosong terbanyak: rating kurir 4,19%, umur kurir 4,07%, jam pesan 3,80%, kota 2,63%.
- 4.071 lintang dan 3.802 bujur restoran bernilai 0 (dijadikan kosong; jarak kosong pada 3.640 pesanan).
- ID pesanan dan ID kurir tidak dipakai sebagai fitur; tidak ada data pribadi lain yang ditambahkan.
