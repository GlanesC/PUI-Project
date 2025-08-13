# 👥 Sistem Pengenalan Wajah Pegawai (YOLOv8 + ArcFace + SVM)

Aplikasi berbasis **Python** dan **Streamlit** untuk mendeteksi serta mengenali wajah pegawai dari video menggunakan:

- **YOLOv8** → Deteksi wajah
- **ArcFace** → Ekstraksi fitur wajah
- **SVM** → Klasifikasi identitas pegawai
- **Augmentasi Data** → Memperkuat database wajah pegawai

## ✨ Fitur Utama
- Upload video (MP4) untuk mendeteksi dan mengenali wajah
- Menampilkan bounding box & label pada video hasil deteksi
- Menyimpan wajah yang dikenali dan tidak dikenali secara terpisah
- Visualisasi metrik performa (Precision, Recall, F1 Score, dsb.)
- Histogram kemiripan wajah dan pie chart pengenalan
- Sistem database pegawai dengan augmentasi gambar otomatis

## 📂 Struktur Folder
├── iiiidentify_app.py # Modul utama (deteksi & pengenalan wajah)
├── streamlit4_app.py # Aplikasi Streamlit
├── database2/ # Database wajah pegawai
├── embeddings/ # Embedding wajah
├── known/ # Wajah yang dikenali
├── unknown/ # Wajah yang tidak dikenali
├── augmented/ # Hasil augmentasi gambar
├── models/ # Model SVM yang sudah dilatih

## Buat Virtual Environment
python -m venv venv
source venv/bin/activate  # Linux/Mac
venv\Scripts\activate     # Windows

## Install Dependencies
pip install -r requirements.txt

## Siapkan Model YOLOv8 Face
Unduh file yolov8m-face.pt dan letakkan di root folder proyek.
Model ini dapat diunduh dari YOLOv8 Face Model.

## Menjalankan Aplikasi
streamlit run streamlit4_app.py
