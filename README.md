# 🌴 Optimasi Hyperparameter YOLOv4-tiny dengan Algoritma Genetika untuk Deteksi Kematangan Kelapa Sawit

Repositori ini berisi implementasi kode untuk melatih model *Computer Vision* berbasis **YOLOv4-tiny** dalam mendeteksi tingkat kematangan Tandan Buah Segar (TBS) kelapa sawit. Proyek ini mengintegrasikan **Algoritma Genetika (Genetic Algorithm / GA)** untuk pencarian *learning rate* paling optimal serta mekanisme **Early Stopping** untuk mencegah *overfitting*.

Penelitian dalam repositori ini merupakan adaptasi dan pengembangan dari studi yang dilakukan oleh Salim & Suharjito (2023), diaplikasikan pada dataset yang berbeda secara *real-time* melalui API.

---

## ✨ Fitur Utama
* **Arsitektur YOLOv4-tiny:** Menggunakan kerangka kerja Darknet yang ringan dan cepat untuk deteksi objek.
* **Optimasi Algoritma Genetika (PyGAD):** Pencarian *hyperparameter* (khususnya *learning rate*) secara otomatis menggunakan prinsip evolusi (populasi, seleksi, *crossover*, dan mutasi) untuk memaksimalkan nilai mAP.
* **Early Stopping:** Skrip kustom yang membaca log Darknet secara langsung untuk menghentikan pelatihan jika metrik evaluasi mengalami stagnasi, guna menghemat waktu komputasi dan mencegah *overfitting*.
* **Otomatisasi Penuh (No Dummy Data):** Sistem dirancang untuk menarik dataset asli langsung dari Roboflow API, mendeteksi jumlah kelas, dan mengonfigurasi arsitektur `.cfg` YOLOv4-tiny secara dinamis.

---

## 📊 Dataset
Dataset yang digunakan ditarik secara langsung (*direct pull*) menggunakan Roboflow API dari *environment* [tugas-akhir-pybma / palm-ripeness-detection](https://universe.roboflow.com/tugas-akhir-pybma/palm-ripeness-detection). 

Terdapat **6 kelas kematangan** yang dideteksi oleh model ini:
1. `abnormal`
2. `janjang kosong`
3. `kurang masak`
4. `masak`
5. `mentah`
6. `terlalu masak`

---

## 🚀 Persiapan Lingkungan (Google Colab)

Karena pelatihan YOLOv4 (Darknet) memerlukan kompilasi C++ berbasis GPU (CUDA), disarankan untuk menjalankan proyek ini melalui **Google Colab**.

### 1. Prasyarat
Pastikan Anda memiliki:
* Akun Google Drive (untuk penyimpanan *checkpoint* model dan dataset).
* **Private API Key** dari akun Roboflow Anda.

### 2. Struktur Proyek di Google Drive
Skrip inisialisasi akan secara otomatis membuat direktori kerja `Proyek_YOLO_Sawit` di Google Drive Anda yang berisi:
* `/darknet/` - Repositori *framework* YOLO yang sudah dikompilasi.
* `/palm-ripeness-detection/` - Dataset asli beserta file konfigurasi `train.txt`, `valid.txt`, dan `obj.data`.

### 3. Cara Menjalankan
1. Kloning repositori ini (atau jalankan skrip *setup* Python yang tersedia di *notebook* utama).
2. Masukkan *Private API Key* Roboflow Anda ketika diminta oleh skrip.
3. Skrip akan secara otomatis mengkompilasi Darknet, mengunduh dataset, menyesuaikan filter konvolusi menjadi `filters=33` (berdasarkan 6 kelas), dan merakit ekosistem pelatihan.
4. Jalankan skrip `main_ga.py` (atau sel Colab terkait) untuk memulai siklus Algoritma Genetika.

---

## 📈 Metrik Evaluasi

Kinerja model dievaluasi dan dibandingkan (antara model YOLOv4-tiny standar vs model yang dioptimasi dengan GA + Early Stopping) menggunakan metrik deteksi objek standar:
* **mAP (mean Average Precision)** *(Digunakan sebagai fungsi fitness GA)*
* **Precision**
* **Recall**
* **F1 Score**
* **IoU (Intersection over Union)**

### Hasil Perbandingan (Placeholder)
*(Ganti bagian ini dengan hasil akhir setelah pelatihan selesai)*

| Model | Learning Rate | mAP | Precision | Recall | F1 Score |
| :--- | :---: | :---: | :---: | :---: | :---: |
| YOLOv4-tiny (Standard) | 0.00261 | ... % | ... % | ... % | ... % |
| YOLOv4-tiny (ES + GA) | **[Hasil GA]** | **... %** | **... %** | **... %** | **... %** |

---

## 📚 Referensi
* Salim, & Suharjito. (2023). *(Judul penelitian referensi mengenai optimasi YOLOv4-tiny dengan GA pada kelapa sawit)*.
* Kerangka kerja Darknet oleh [AlexeyAB](https://github.com/AlexeyAB/darknet).
