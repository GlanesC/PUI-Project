# streamlit4_app.py
import numpy as np
import streamlit as st
import tempfile
import os
import time
from PIL import Image
import matplotlib.pyplot as plt
from iiiidentify_app import FaceRecognitionSystem

# Konfigurasi halaman
st.set_page_config(
    page_title="Sistem Pengenalan Wajah",
    page_icon="👥",
    layout="wide",
    initial_sidebar_state="expanded"
)

def show_sidebar_controls():
    """Menampilkan kontrol di sidebar"""
    with st.sidebar:
        st.title("⚙️ Pengaturan Sistem")
        
        # Slider untuk parameter
        frame_interval = st.slider(
            "Interval Frame",
            1, 30, 5,
            help="Proses setiap N frame (nilai lebih tinggi = proses lebih cepat)"
        )
        
        similarity_th = st.slider(
            "Ambang Similarity",
            0.3, 0.95, 0.65, 0.05,
            help="Nilai minimum kemiripan untuk menganggap wajah dikenali"
        )
        
        # Tombol reset
        # Tombol reset
        if st.button("🔄 Reset Sistem", help="Reset hasil deteksi saat ini"):
            st.session_state.system.reset()
            st.success("Sistem berhasil direset! Database tetap tersimpan.")
            st.rerun()  # Changed from st.experimental_rerun()
        
        st.markdown("---")
        st.markdown("**Pengaturan Tambahan:**")
        
        # Opsi tampilan
        show_processed_video = st.checkbox(
            "Tampilkan Video Hasil",
            value=True,
            help="Tampilkan video dengan bounding box deteksi wajah"
        )
        
        show_metrics = st.checkbox(
            "Tampilkan Metrik Detail",
            value=True,
            help="Tampilkan semua metrik performa sistem"
        )

        return {
            'frame_interval': frame_interval,
            'similarity_th': similarity_th,
            'show_processed_video': show_processed_video,
            'show_metrics': show_metrics
        }

def show_recognition_results(system, processing_time, show_metrics=True):
    """Menampilkan hasil pengenalan wajah"""
    st.header("🔍 Hasil Pengenalan Wajah")
    
    total_faces = system.total_known + system.total_unknown
    if total_faces == 0:
        st.warning("Tidak terdeteksi wajah dalam video")
        return
    
    # Tampilkan metrik performa jika diminta
    if show_metrics:
        show_performance_metrics(system, processing_time)
    
    # Tampilkan visualisasi
    show_visualizations(system)
    
    # Tampilkan wajah yang dikenali
    known_names = system.get_known_names()
    if known_names:
        st.subheader(f"✅ Wajah Dikenali ({len(known_names)} orang)")
        cols = st.columns(4)
        
        for idx, name in enumerate(known_names):
            matches = [f for f in os.listdir("./known") 
                     if f.startswith(name) and not f.endswith("_db.jpg")]
            if matches:
                matches.sort(key=lambda x: float(x.rsplit("_",1)[1].replace(".jpg","")), reverse=True)
                best_match = matches[0]
                similarity = best_match.rsplit("_",1)[1].replace(".jpg","")
                
                with cols[idx % 4]:
                    # Tampilkan gambar dengan similarity tertinggi
                    img = Image.open(f"./known/{best_match}")
                    st.image(img, 
                           caption=f"{name.split('_')[0]} (Akurasi: {float(similarity):.2%})",
                           use_container_width=True)
                    
                    # Progress bar untuk visualisasi similarity
                    st.progress(float(similarity))
                    
                    # Tombol untuk lihat semua kemunculan
                    if st.button(f"Lihat semua kemunculan {name.split('_')[0]}", key=f"btn_{name}"):
                        show_all_appearances(name)

    # Tampilkan wajah tidak dikenali
    unknown_files = [f for f in os.listdir("./unknown") if f.endswith(".jpg")]
    if unknown_files:
        st.subheader(f"❌ Wajah Tidak Dikenali ({len(unknown_files)} wajah)")
        cols = st.columns(4)
        for idx, file in enumerate(unknown_files):
            with cols[idx % 4]:
                img = Image.open(f"./unknown/{file}")
                st.image(img, 
                       caption=f"Tidak Dikenali {idx+1}",
                       use_container_width=True)

def show_all_appearances(name):
    """Menampilkan semua kemunculan seorang individu"""
    st.subheader(f"Semua Kemunculan {name.split('_')[0]}")
    
    matches = [f for f in os.listdir("./known") 
              if f.startswith(name) and not f.endswith("_db.jpg")]
    
    if matches:
        # Kelompokkan berdasarkan similarity
        matches.sort(key=lambda x: float(x.rsplit("_",1)[1].replace(".jpg","")), reverse=True)
        
        cols = st.columns(4)
        for idx, match in enumerate(matches):
            similarity = match.rsplit("_",1)[1].replace(".jpg","")
            
            with cols[idx % 4]:
                img = Image.open(f"./known/{match}")
                st.image(img, 
                       caption=f"Kemunculan {idx+1} (Akurasi: {float(similarity):.2%})",
                       use_container_width=True)
                st.progress(float(similarity))
    else:
        st.warning("Tidak ditemukan kemunculan lainnya")

def show_performance_metrics(system, processing_time):
    """Menampilkan metrik performa sistem"""
    st.header("📊 Metrik Performa Sistem")
    
    # Metrik Deteksi Wajah (YOLO)
    with st.expander("🔎 Metrik Deteksi Wajah (YOLOv8)"):
        yolo_metrics = system.get_yolo_metrics()
        
        col1, col2, col3 = st.columns(3)
        col1.metric(
            "Akurasi Deteksi", 
            f"{yolo_metrics['accuracy']:.2%}",
            help="Persentase deteksi wajah yang valid"
        )
        col2.metric(
            "Waktu Deteksi Rata-rata", 
            f"{yolo_metrics['avg_detection_time']:.4f} detik",
            help="Waktu yang dibutuhkan untuk mendeteksi wajah per frame"
        )
        col3.metric(
            "Deteksi Valid", 
            f"{yolo_metrics['valid_detections']}/{yolo_metrics['total_detections']}",
            help="Jumlah wajah yang terdeteksi dengan benar"
        )
    
    # Metrik Pengenalan Wajah (ArcFace)
    with st.expander("👤 Metrik Pengenalan Wajah (ArcFace + SVM)"):
        arcface_metrics = system.get_arcface_metrics()
        
        col1, col2, col3, col4 = st.columns(4)
        col1.metric(
            "Similarity Rata-rata", 
            f"{arcface_metrics['avg_similarity']:.2%}",
            help="Kemiripan rata-rata wajah dengan database"
        )
        col2.metric(
            "Presisi", 
            f"{arcface_metrics['precision']:.2%}",
            help="Ketepatan identifikasi"
        )
        col3.metric(
            "Recall", 
            f"{arcface_metrics['recall']:.2%}",
            help="Kemampuan mengenali wajah yang seharusnya dikenali"
        )
        col4.metric(
            "F1 Score", 
            f"{arcface_metrics['f1_score']:.2%}",
            help="Rata-rata harmonik dari Precision dan Recall"
        )
        
        col5, col6, col7 = st.columns(3)
        col5.metric(
            "Waktu Inferensi Rata-rata", 
            f"{arcface_metrics['avg_inference_time']:.4f} detik",
            help="Waktu yang dibutuhkan untuk mengenali satu wajah"
        )
        col6.metric(
            "True Positives", 
            arcface_metrics['true_positives'],
            help="Wajah yang benar dikenali"
        )
        col7.metric(
            "False Positives", 
            arcface_metrics['false_positives'],
            help="Wajah yang salah dikenali"
        )
    
    # Metrik Sistem
    with st.expander("⚙️ Metrik Keseluruhan Sistem"):
        total_faces = system.total_known + system.total_unknown
        
        col1, col2, col3 = st.columns(3)
        col1.metric(
            "Total Waktu Proses", 
            f"{processing_time:.2f} detik",
            help="Total waktu yang dibutuhkan untuk memproses video"
        )
        col2.metric(
            "Total Wajah Diproses", 
            total_faces,
            help="Jumlah wajah yang terdeteksi dalam video"
        )
        col3.metric(
            "Tingkat Pengenalan", 
            f"{system.total_known/total_faces:.2%}" if total_faces > 0 else "0%",
            help="Persentase wajah yang berhasil dikenali"
        )

def show_visualizations(system):
    """Menampilkan visualisasi data hasil pengenalan"""
    st.header("📈 Visualisasi Data")
    
    # Data untuk visualisasi
    known_files = [f for f in os.listdir("./known") if f.endswith(".jpg") and not f.endswith("_db.jpg")]
    similarity_scores = []
    
    for file in known_files:
        try:
            similarity = float(file.rsplit("_", 1)[1].replace(".jpg", ""))
            similarity_scores.append(similarity)
        except:
            continue
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Histogram similarity scores yang lebih jelas
        st.subheader("Distribusi Tingkat Kemiripan")
        if similarity_scores:
            # Hitung rata-rata
            avg_similarity = np.mean(similarity_scores)
            
            fig, ax = plt.subplots(figsize=(8, 4))
            n, bins, patches = ax.hist(
                similarity_scores, 
                bins=10, 
                range=(0, 1), 
                color='#4C72B0', 
                edgecolor='white',
                alpha=0.8
            )
            
            # Tambahkan garis rata-rata
            ax.axvline(avg_similarity, color='#C44E52', linestyle='dashed', linewidth=2)
            ax.text(
                avg_similarity + 0.01, 
                max(n)*0.9, 
                f'Rata-rata: {avg_similarity:.2f}', 
                color='#C44E52',
                fontsize=10
            )
            
            # Format label
            ax.set_xlabel('Tingkat Kemiripan', fontsize=10)
            ax.set_ylabel('Jumlah Wajah', fontsize=10)
            ax.set_title('Distribusi Hasil Pengenalan Wajah', fontsize=12)
            ax.grid(axis='y', alpha=0.3)
            ax.set_axisbelow(True)
            
            # Tambahkan anotasi jumlah pada setiap bar
            for i in range(len(patches)):
                height = patches[i].get_height()
                if height > 0:
                    ax.text(
                        patches[i].get_x() + patches[i].get_width()/2., 
                        height + 0.5, 
                        f'{int(height)}', 
                        ha='center', 
                        va='bottom',
                        fontsize=8
                    )
            
            st.pyplot(fig)
        else:
            st.warning("Tidak ada data similarity yang tersedia")
    
    with col2:
        # Pie chart recognition results yang lebih informatif
        st.subheader("Hasil Pengenalan")
        if system.total_known + system.total_unknown > 0:
            labels = ['Dikenali', 'Tidak Dikenali']
            sizes = [system.total_known, system.total_unknown]
            colors = ['#55A868', '#DD8452']
            
            # Hitung persentase
            total = sum(sizes)
            percentages = [f'{s/total:.1%}' for s in sizes]
            explode = (0.05, 0)  # Menonjolkan bagian "Dikenali"
            
            fig, ax = plt.subplots(figsize=(6, 6))
            wedges, texts, autotexts = ax.pie(
                sizes, 
                explode=explode, 
                labels=labels, 
                autopct='%1.1f%%',
                shadow=False, 
                startangle=90, 
                colors=colors,
                textprops={'fontsize': 10},
                wedgeprops={'edgecolor': 'w', 'linewidth': 1}
            )
            
            # Buat bingkai legenda
            ax.legend(
                wedges,
                [f'{l}: {s} ({p})' for l, s, p in zip(labels, sizes, percentages)],
                loc="center left",
                bbox_to_anchor=(1, 0, 0.5, 1),
                fontsize=10
            )
            
            ax.set_title('Persentase Pengenalan Wajah', fontsize=12)
            st.pyplot(fig)
        else:
            st.warning("Belum ada hasil pengenalan")

def main():
    """Fungsi utama aplikasi"""
    st.title("👥 Sistem Pengenalan Wajah Pegawai")
    st.markdown("""
    Aplikasi ini menggunakan model YOLOv8 untuk deteksi wajah dan ArcFace untuk pengenalan wajah.
    Upload video untuk memulai proses pengenalan wajah.
    """)
    
    # Inisialisasi sistem
    if 'system' not in st.session_state:
        st.session_state.system = FaceRecognitionSystem()
    
    # Tampilkan kontrol sidebar
    params = show_sidebar_controls()
    
    # Upload video
    uploaded_file = st.file_uploader(
        "📤 Upload Video (Format MP4)", 
        type=["mp4"],
        help="Upload video yang berisi wajah-wajah yang ingin dikenali"
    )
    
    if uploaded_file:
        # Simpan file sementara
        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp_file:
            tmp_file.write(uploaded_file.getvalue())
            video_path = tmp_file.name
        
        # Tampilkan video asli
        st.subheader("Video Input")
        st.video(uploaded_file)
        
        # Proses video
        with st.spinner("⏳ Sedang memproses video..."):
            try:
                start_time = time.time()
                total_faces = st.session_state.system.process_video(
                    video_path=video_path,
                    frame_interval=params['frame_interval'],
                    similarity_threshold=params['similarity_th']
                )
                processing_time = time.time() - start_time
                
                if total_faces > 0:
                    st.success(f"""
                    ✅ Proses selesai!
                    - Terdeteksi {total_faces} wajah
                    - Waktu proses: {processing_time:.2f} detik
                    """)
                    
                    # Tampilkan hasil
                    show_recognition_results(
                        st.session_state.system, 
                        processing_time,
                        params['show_metrics']
                    )
                    
                    # Tampilkan video hasil jika diminta
                    if params['show_processed_video']:
                        processed_video_path = st.session_state.system.processed_video_path
                        if os.path.exists(processed_video_path):
                            st.subheader("🎬 Video Hasil Deteksi")
                            st.video(processed_video_path)
                else:
                    st.warning("⚠️ Tidak terdeteksi wajah dalam video")
                    
            except Exception as e:
                st.error(f"❌ Gagal memproses video: {str(e)}")
            finally:
                # Bersihkan file temporary
                if os.path.exists(video_path):
                    os.unlink(video_path)
                if hasattr(st.session_state.system, 'processed_video_path') and os.path.exists(st.session_state.system.processed_video_path):
                    os.unlink(st.session_state.system.processed_video_path)

if __name__ == "__main__":
    main()