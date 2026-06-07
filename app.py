import streamlit as st
import pandas as pd
import os
import pdfplumber
import re
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer, util
import numpy as np

st.set_page_config(page_title="AI Paper Machine", layout="wide")
st.title("AI Paper Reading Machine")
st.caption("Sistem Ekstraksi Literatur")

# Setup Folder & File
if not os.path.exists("koleksi_pdf"): os.makedirs("koleksi_pdf")
if not os.path.exists("history_matrix.csv"):
    pd.DataFrame(columns=["Judul", "Paper", "Theory", "Method", "Findings", "Contribution", "Gap"]).to_csv("history_matrix.csv", index=False)
if not os.path.exists("database_pdf.csv"):
    pd.DataFrame(columns=["judul", "abstrak", "file_name"]).to_csv("database_pdf.csv", index=False)

@st.cache_resource
def load_models():
    return SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")

bert_model = load_models()

@st.dialog("Detail Ekstraksi")
def popup_detail(row):
    st.write(f"**Dokumen:** {row['Paper']}")
    st.divider()
    for col in ["Theory", "Method", "Findings", "Contribution", "Gap"]:
        st.markdown(f"**{col}:**")
        st.info(row[col])

tab_matrix, tab_cari, tab_tambah = st.tabs(["Literature Matrix", "Pencarian AI", "Tambah Data PDF"])

# ==========================================
# MENU 1: LITERATURE MATRIX (FITUR ANTI-DUPLIKASI)
# ==========================================
with tab_matrix:
    with st.form("matrix_form", clear_on_submit=True):
        uploaded_files = st.file_uploader("Upload Paper", type="pdf", accept_multiple_files=True)
        submit_matrix = st.form_submit_button("Generate Matrix")
    
    if submit_matrix:
        if not uploaded_files:
            st.warning("Upload PDF dulu!")
        else:
            with st.status("Tunggu sebentar, sistem sedang memproses dokumen...", expanded=True) as status:
                matrix_data = []
                for file in uploaded_files:
                    st.write(f"Membaca file: {file.name}...")
                    
                    with pdfplumber.open(file) as pdf:
                        full_text = " ".join([p.extract_text(x_tolerance=1) for p in pdf.pages if p.extract_text(x_tolerance=1)])
                    
                    full_text = full_text.replace("\n", " ").replace(".", ". ")
                    full_text = re.sub(r'\s+', ' ', full_text)
                    
                    st.write(f"Mengekstrak matriks literatur dari: {file.name}...")
                    
                    def get_summary(keywords, text, exclude_texts=[]):
                        sentences = text.split(". ")
                        for i, sentence in enumerate(sentences):
                            sentence_lower = sentence.lower()
                            for kw in keywords:
                                if re.search(r'\b' + kw + r'\b', sentence_lower):
                                    extracted = ". ".join(sentences[i : i+3])
                                    
                                    if len(extracted) > 80:
                                        extracted = extracted.strip()
                                        hasil_final = extracted[:800] + "..." if len(extracted) > 800 else extracted + "."
                                        
                                        is_duplicate = False
                                        for exc in exclude_texts:
                                            if exc != "Tidak ditemukan informasi eksplisit mengenai hal ini." and (exc[:50] in hasil_final or hasil_final[:50] in exc):
                                                is_duplicate = True
                                                break
                                        
                                        if not is_duplicate:
                                            return hasil_final
                                            
                        return "Tidak ditemukan informasi eksplisit mengenai hal ini."

                    t_text = get_summary(["theory", "theoretical", "framework", "teori", "conceptual"], full_text, [])
                    m_text = get_summary(["methodology", "method", "metode", "procedure", "approach"], full_text, [t_text])
                    f_text = get_summary(["result", "finding", "hasil", "showed that", "conclude"], full_text, [t_text, m_text])
                    c_text = get_summary(["contribut", "novelty", "significance", "propose"], full_text, [t_text, m_text, f_text])
                    g_text = get_summary(["future work", "limitation", "gap", "kelemahan", "further research"], full_text, [t_text, m_text, f_text, c_text])

                    matrix_data.append({
                        "Judul": file.name.replace(".pdf", "").replace("_", " "),
                        "Paper": file.name,
                        "Theory": t_text,
                        "Method": m_text,
                        "Findings": f_text,
                        "Contribution": c_text,
                        "Gap": g_text
                    })
                
                df_new = pd.DataFrame(matrix_data)
                df_old = pd.read_csv("history_matrix.csv")
                pd.concat([df_old, df_new], ignore_index=True).drop_duplicates(subset=['Paper'], keep='last').to_csv("history_matrix.csv", index=False)
                
                status.update(label="Proses Selesai!", state="complete", expanded=False)

    # Tampilkan History
    st.divider()
    df_history = pd.read_csv("history_matrix.csv")
    if not df_history.empty:
        st.subheader("Riwayat Ekstraksi")
        
        df_history = df_history.iloc[::-1].reset_index(drop=True)
        
        cols_header = st.columns([4, 2, 1])
        cols_header[0].write("**Judul Paper**")
        cols_header[1].write("**Nama File**")
        cols_header[2].write("**Aksi**")
        
        for idx, row in df_history.iterrows():
            c1, c2, c3 = st.columns([4, 2, 1])
            c1.write(row['Judul'])
            c2.write(row['Paper'])
            if c3.button("Detail", key=f"btn_matrix_{idx}"):
                popup_detail(row)

# ==========================================
# MENU 2: PENCARIAN
# ==========================================
with tab_cari:
    st.subheader("Pencarian Literatur Ilmiah")
    try:
        df = pd.read_csv("database_pdf.csv").fillna("") 
    except:
        df = pd.DataFrame()
    
    if not df.empty:
        # Tanpa menggunakan form, langsung otomatis merespon saat di-Enter
        query = st.text_input("Ketik topik paper lalu tekan Enter:")
        
        if query:
            corpus_texts = (df['judul'] + ". " + df['abstrak'].astype(str)).tolist()
            corpus_embeddings = bert_model.encode(corpus_texts, convert_to_tensor=True)
            query_words = query.lower().split()
            
            search_limit = min(10, len(df))
            
            if len(query_words) < 3:
                st.info("Metode Pencarian: BM25 (Kueri Pendek)")
                tokenized_corpus = [str(doc).lower().split() for doc in corpus_texts]
                bm25 = BM25Okapi(tokenized_corpus)
                scores = bm25.get_scores(query_words)
                top_n = np.argsort(scores)[::-1][:search_limit]
                top_n = [idx for idx in top_n if scores[idx] > 0]
            else:
                st.info("Metode Pencarian: BERT (Kueri Panjang / Semantik)")
                query_embedding = bert_model.encode(query, convert_to_tensor=True)
                hits = util.semantic_search(query_embedding, corpus_embeddings, top_k=search_limit)[0]
                top_n = [hit['corpus_id'] for hit in hits]
            
            if not top_n:
                st.warning("Tidak ada paper yang cocok dengan pencarian ini.")
            else:
                st.success(f"Menampilkan {len(top_n)} hasil pencarian teratas:")
                st.divider()
                
                for idx in top_n:
                    st.markdown(f"### {df.iloc[idx]['judul']}")
                    st.write(str(df.iloc[idx]['abstrak'])[:500] + "...")
                    
                    file_name = str(df.iloc[idx].get('file_name', ''))
                    if file_name and file_name.strip() != "":
                        file_path = os.path.join("koleksi_pdf", file_name)
                        if os.path.exists(file_path):
                            with open(file_path, "rb") as f:
                                st.download_button(
                                    label="Unduh File PDF",
                                    data=f,
                                    file_name=file_name,
                                    mime="application/pdf",
                                    key=f"dl_{idx}_{query}"
                                )
                    st.divider()
    else:
        st.warning("Database kosong. Silakan tambah data di tab sebelah.")

# ==========================================
# MENU 3: TAMBAH DATA
# ==========================================
with tab_tambah:
    st.subheader("Unggah Paper Baru ke Database")
    with st.form("upload", clear_on_submit=True):
        j = st.text_input("Judul:")
        f = st.file_uploader("PDF:", type=["pdf"])
        if st.form_submit_button("Simpan"):
            with st.status("Menyimpan ke database...", expanded=True) as status:
                st.write("Menyalin file PDF...")
                file_path = os.path.join("koleksi_pdf", f.name)
                with open(file_path, "wb") as f_out:
                    f_out.write(f.getbuffer())
                
                st.write("Mengekstrak abstrak...")
                teks_abstrak = ""
                try:
                    with pdfplumber.open(file_path) as pdf:
                        full_text_list = []
                        for page in pdf.pages:
                            text = page.extract_text(x_tolerance=1)
                            if text:
                                full_text_list.append(text)
                                
                        full_text = " ".join(full_text_list)
                        teks_bersih = " ".join(full_text.split())
                        
                        posisi = teks_bersih.lower().find("abstract")
                        if posisi == -1: 
                            posisi = teks_bersih.lower().find("abstrak")
                            
                        if posisi != -1:
                            teks_abstrak = teks_bersih[posisi : posisi + 2500]
                        else:
                            teks_abstrak = teks_bersih[:1500]
                except Exception:
                    pass
                
                df_baru = pd.DataFrame({"judul": [j], "abstrak": [teks_abstrak], "file_name": [f.name]})
                try:
                    df_lama = pd.read_csv("database_pdf.csv")
                except FileNotFoundError:
                    df_lama = pd.DataFrame(columns=["judul", "abstrak", "file_name"])
                    
                pd.concat([df_lama, df_baru], ignore_index=True).to_csv("database_pdf.csv", index=False)
                status.update(label="Data Berhasil Tersimpan!", state="complete", expanded=False)