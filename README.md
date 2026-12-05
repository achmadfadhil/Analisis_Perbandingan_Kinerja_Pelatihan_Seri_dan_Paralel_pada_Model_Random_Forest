# Analisis Perbandingan Kinerja Pelatihan Seri dan Paralel pada Model Random Forest Menggunakan Dataset UCI HIGGS

Eksperimen komputasi untuk mengevaluasi percepatan waktu pelatihan (training speedup), efisiensi paralel, batas Hukum Amdahl (Amdahl's Law), penggunaan memori puncak (peak memory usage), serta konsistensi prediksi antara metode pelatihan Serial dan Paralel menggunakan algoritma Random Forest Classifier pada dataset berskala besar.




## Sumber Dataset

Karena ukuran file dataset UCI HIGGS melebihi batas ukuran file maksimum GitHub (100 MB), dataset mentah tidak disertakan langsung di dalam repositori ini.

Silakan unduh dataset melalui tautan resmi berikut:

**[Unduh Dataset UCI HIGGS (UCI Machine Learning Repository)](https://archive.ics.uci.edu/dataset/280/higgs)**

Spesifikasi Data:

Jumlah Sampel: 11.000.000 baris data simulasi fisika partikel.

Fitur: 28 fitur numerik (21 fitur kinematik tingkat rendah dan 7 fitur tingkat tinggi).

Target: Klasifikasi biner (1 = sinyal proses Higgs, 0 = background).

Penempatan Dataset

Setelah mengunduh dan mengekstrak file HIGGS.csv, letakkan file tersebut di dalam folder Data/ sebelum menjalankan skrip:

Data/HIGGS.csv


## Prasyarat & Instalasi

Pastikan Python (versi 3.8 atau lebih baru) sudah terpasang, lalu instal dependensi yang dibutuhkan:

pip install numpy pandas scikit-learn matplotlib seaborn psutil

## Kode Pemograman
* [Kode Serial (`Code/rf_serial.py`)](Code/rf_serial.py)
* [Kode Paralel (`Code/rf_parallel.py`)](Code/rf_parallel.py)


## Cara Menjalankan

Pastikan file HIGGS.csv sudah berada di dalam folder Data/HIGGS.csv.

Sesuaikan konfigurasi path input/output atau jumlah worker (n_jobs) pada skrip di dalam folder Code/ jika diperlukan.

Jalankan skrip pelatihan serial dan paralel dari direktori utama proyek:

py -m Code.<nama_skrip_serial>
py -m Code.<nama_skrip_paralel>


## Hasil evaluasi performa 
![Grafik Waktu,Speedup,dan Efisiensi Untuk 1 juta pertama](Output/1jt_data/analysis/comparison_chart.png)
