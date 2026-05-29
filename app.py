import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import math

st.set_page_config(page_title="Analisis Kemiripan Dokumen", layout="wide")

st.title(" Sistem Analisis Kemiripan Dokumen")
st.write("Aplikasi ini menggunakan 5 Konsep Matematika Terapan: Kombinatorika, Himpunan, Matriks, Vektor, dan Logika Boolean.")

# ==========================================
# BAGIAN INPUT (BISA TEKS / UPLOAD FILE)
# ==========================================
st.sidebar.header("Input Dokumen Uji")
st.sidebar.write("Pilih metode untuk memasukkan dokumen:")

# Tombol pilihan metode input
metode_input = st.sidebar.radio("Metode Input:", ("Ketik Teks Manual", "Upload File (.txt)"))

doc1 = ""
doc2 = ""

if metode_input == "Ketik Teks Manual":
    doc1 = st.sidebar.text_area("Dokumen 1:", "Namaku kevin aku suka olahraga, menggambar dan bermain game.")
    doc2 = st.sidebar.text_area("Dokumen 2:", "Nama saya kevin saya suka berolahraga, melukis dan bermain game.")
else:
    st.sidebar.info("siapkan file berformat .txt terus upload ya bro")
    file1 = st.sidebar.file_uploader("Upload Dokumen 1 (.txt)", type=["txt"])
    file2 = st.sidebar.file_uploader("Upload Dokumen 2 (.txt)", type=["txt"])
    
    if file1 is not None:
        doc1 = file1.read().decode("utf-8") # Membaca isi file menjadi teks
        st.sidebar.success("File 1 berhasil dibaca!")
    if file2 is not None:
        doc2 = file2.read().decode("utf-8")
        st.sidebar.success("File 2 berhasil dibaca!")

st.divider()

# Cek apakah dokumen sudah terisi
if not doc1 or not doc2:
    st.warning(" Silakan lengkapi input Dokumen 1 dan Dokumen 2 di panel sebelah kiri terlebih dahulu untuk melihat hasil analisis.")
else:
    # Menampilkan cuplikan teks yang sedang dianalisis
    with st.expander("Tampilkan Isi Teks Asli yang Dianalisis"):
        st.write("**Teks Dokumen 1:**", doc1)
        st.write("**Teks Dokumen 2:**", doc2)

    # Membersihkan dan memecah teks menjadi array kata dasar (lowecase)
    words1 = doc1.lower().replace(".", "").replace(",", "").replace("\n", " ").split()
    words2 = doc2.lower().replace(".", "").replace(",", "").replace("\n", " ").split()

    # ==========================================
    # 1. KONSEP KOMBINATORIKA
    # ==========================================
    st.header("1. Kombinasi Perbandingan (Kombinatorika)")
    st.write("Jika sistem ini digunakan untuk mengecek banyak dokumen di kelas, berapa banyak pasangan pengecekan yang terjadi?")
    st.latex(r"C(n, r) = \frac{n!}{r!(n-r)!}")

    n_docs = st.number_input("Misalkan ada jumlah dokumen sebanyak (n):", min_value=2, value=5)
    kombinasi = math.comb(n_docs, 2)
    st.info(f"Jika ada **{n_docs} dokumen**, maka sistem harus melakukan **{kombinasi} kali** komputasi pengecekan pasangan.")


    # ==========================================
    # 2. KONSEP HIMPUNAN (Jaccard Similarity)
    # ==========================================
    st.header("2. Analisis Himpunan Kata (Irisan & Gabungan)")
    st.write("Mengubah dokumen menjadi Himpunan (Set) kata unik, lalu membandingkannya menggunakan *Jaccard Similarity*.")
    st.latex(r"J(A,B) = \frac{|A \cap B|}{|A \cup B|}")

    set_A = set(words1)
    set_B = set(words2)

    irisan = set_A.intersection(set_B)
    gabungan = set_A.union(set_B)
    jaccard_sim = len(irisan) / len(gabungan) if len(gabungan) > 0 else 0

    col1, col2 = st.columns(2)
    with col1:
        with st.expander("Lihat Himpunan Kata Dokumen 1 (A)"):
            st.write(set_A)
        with st.expander("Lihat Himpunan Kata Dokumen 2 (B)"):
            st.write(set_B)
    with col2:
        with st.expander("Lihat Kata yang Beririsan"):
            st.write(irisan)
        st.success(f"**Skor Jaccard Similarity:** {jaccard_sim:.4f} ({jaccard_sim*100:.1f}%)")


    # ==========================================
    # 3. KONSEP MATRIKS (Term-Document Matrix)
    # ==========================================
    st.header("3. Representasi Matriks (Term-Document)")
    st.write("Menggabungkan semua kata unik, lalu membuat matriks frekuensi kemunculan kata per dokumen.")

    semua_kata_unik = list(gabungan)
    vektor_A = [words1.count(kata) for kata in semua_kata_unik]
    vektor_B = [words2.count(kata) for kata in semua_kata_unik]

    matriks_td = np.array([vektor_A, vektor_B])
    
    with st.expander("Tampilkan Matriks Frekuensi (Baris = Dokumen, Kolom = Kata)"):
        st.code(str(matriks_td))


    # ==========================================
    # 4. KONSEP VEKTOR (Cosine Similarity)
    # ==========================================
    st.header("4. Analisis Kemiripan Vektor (Cosine Similarity)")
    st.write("Membaca baris matriks sebagai Vektor, lalu mengukur sudut kemiripannya.")
    st.latex(r"\cos(\theta) = \frac{\mathbf{A} \cdot \mathbf{B}}{\|\mathbf{A}\| \|\mathbf{B}\|}")

    vA = np.array(vektor_A)
    vB = np.array(vektor_B)

    # Menghindari pembagian dengan nol jika dokumen kosong
    dot_product = np.dot(vA, vB)
    norm_a = np.linalg.norm(vA)
    norm_b = np.linalg.norm(vB)

    cosine_sim = dot_product / (norm_a * norm_b) if (norm_a * norm_b) > 0 else 0

    with st.expander("Tampilkan Vektor A dan Vektor B"):
        st.write(f"- Vektor A: {vA}")
        st.write(f"- Vektor B: {vB}")
        
    st.success(f"**Skor Cosine Similarity:** {cosine_sim:.4f} ({cosine_sim*100:.1f}%)")

    # VISUALISASI GRAFIK
    st.write("### Grafik Perbandingan Similarity")
    fig, ax = plt.subplots(figsize=(5, 3))
    metode = ['Jaccard (Himpunan)', 'Cosine (Vektor)']
    nilai = [jaccard_sim, cosine_sim]

    ax.bar(metode, nilai, color=['#FF9999', '#66B2FF'])
    ax.set_ylim(0, 1.1)
    ax.set_ylabel('Nilai Kemiripan (0 - 1)')
    ax.set_title('Perbandingan Algoritma Matematika')
    for i, v in enumerate(nilai):
        ax.text(i, v + 0.05, f"{v:.2f}", ha='center')

    st.pyplot(fig)


    # ==========================================
    # 5. KONSEP LOGIKA BOOLEAN (Aturan Keputusan)
    # ==========================================
    st.header("5. Keputusan Plagiarisme (Logika Boolean)")
    st.write("Menentukan hasil akhir dengan kombinasi gerbang logika AND / OR dari skor metrik sebelumnya.")

    st.code("""
    if (cosine_sim > 0.8 AND jaccard_sim > 0.6) OR (irisan == gabungan):
        status = "PLAGIAT KELAS BERAT"
    elif cosine_sim > 0.5 OR jaccard_sim > 0.4:
        status = "TERINDIKASI PARAFRASE / MIRIP"
    else:
        status = "DOKUMEN AMAN (TIDAK MIRIP)"
    """, language="python")

    # Evaluasi logika akhir
    if (cosine_sim > 0.8 and jaccard_sim > 0.6) or (set_A == set_B):
        status = ":red[WAH GAWAT...!! COPY PASTE INIMAH!]"
    elif (cosine_sim > 0.5) or (jaccard_sim > 0.4):
        status = ":orange[SUS....! (MIRIP!)]"
    else:
        status = ":green[DOKUMEN AMAN (TIDAK MIRIP)]"

    st.markdown(f"### **KESIMPULAN AKHIR SISTEM:** {status}")