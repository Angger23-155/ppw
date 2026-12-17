from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from textrank_analyzer import (
    LSASentenceEmbedder,
    analyze_document_textrank,
    build_textrank_visjs,
)

APP_DIR = Path(__file__).resolve().parent
DATA_PATH = APP_DIR / "data_berita_sport_finance.csv"

try:
    st.set_page_config(
        page_title="TextRank Ekstraksi & Graf Kalimat Berita Detik.com",
        page_icon="📰",
        layout="wide",
        initial_sidebar_state="expanded",
    )
except Exception:
    pass

# Custom Styling CSS (adaptif Dark Mode & Light Mode)
st.markdown("""
<style>
    .main-title {
        font-size: 2.15rem;
        font-weight: 800;
        color: inherit;
        margin-bottom: 0.2rem;
    }
    .sub-title {
        font-size: 1.03rem;
        opacity: 0.85;
        margin-bottom: 1.4rem;
    }
    .author-badge {
        display: inline-block;
        background-color: rgba(37, 99, 235, 0.16);
        color: inherit;
        padding: 6px 14px;
        border-radius: 20px;
        font-size: 0.9rem;
        font-weight: 600;
        border: 1px solid rgba(59, 130, 246, 0.45);
        margin-bottom: 12px;
    }
    .summary-box {
        background-color: rgba(245, 158, 11, 0.15);
        color: inherit;
        border-left: 5px solid #F59E0B;
        padding: 14px 18px;
        border-radius: 8px;
        margin-bottom: 14px;
    }
    .info-box {
        background-color: rgba(37, 99, 235, 0.14);
        color: inherit;
        border-left: 5px solid #3B82F6;
        padding: 12px 16px;
        border-radius: 8px;
        margin-bottom: 14px;
    }
</style>
""", unsafe_allow_html=True)

# Header Aplikasi
st.markdown(
    '<div class="main-title">TextRank Ekstraksi & Graf Antar-Kalimat Dokumen Berita</div>',
    unsafe_allow_html=True,
)
st.markdown(
    '<div class="author-badge">Angger Maulana Effendi (NIM: 230411100155) • Teknik Informatika • Pencarian & Penambangan Web</div>',
    unsafe_allow_html=True,
)
st.markdown(
    '<div class="sub-title">Dataset Berita Detik.com (<code>data_berita_sport_finance.csv</code>) — Pemecahan kalimat dokumen, Sentence Embedding (TF-IDF + LSA), matriks <b>Cosine Similarity</b>, filterisasi graf antar-kalimat (<b>similarity &lt; 0,5 dihilangkan</b>), dan perankingan <b>TextRank</b>.</div>',
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner="Memuat 200 artikel berita Detik.com...")
def load_news_data() -> pd.DataFrame:
    if not DATA_PATH.exists():
        return pd.DataFrame()
    df = pd.read_csv(DATA_PATH)
    df = df.dropna(subset=["Isi Berita"]).reset_index(drop=True)
    return df


@st.cache_resource(show_spinner="Melatih model LSA Sentence Embedding pada 200 dokumen berita...")
def get_lsa_embedder(n_components: int, _corpus_texts: tuple) -> LSASentenceEmbedder:
    embedder = LSASentenceEmbedder(n_components=n_components, min_df=2, seed=42)
    embedder.fit(list(_corpus_texts))
    return embedder


df_news = load_news_data()
if df_news.empty:
    st.error("File `data_berita_sport_finance.csv` tidak ditemukan di direktori aplikasi.")
    st.stop()

# ================= SIDEBAR KONFIGURASI =================
with st.sidebar:
    st.header("Pengaturan Dokumen & TextRank")

    input_mode = st.radio(
        "Sumber Dokumen Berita:",
        options=["dataset", "custom"],
        format_func=lambda x: "Pilih dari Dataset Detik.com (200 Berita)" if x == "dataset" else "Input Teks Berita Manual",
    )

    selected_title = "Dokumen Berita Custom"
    selected_category = "CUSTOM"
    selected_text = ""

    if input_mode == "dataset":
        cat_filter = st.selectbox("Filter Kategori Berita:", ["Semua", "SPORT", "FINANCE"])
        df_filt = df_news if cat_filter == "Semua" else df_news[df_news["Label Kategori"] == cat_filter]

        options = df_filt.index.tolist()
        chosen_idx = st.selectbox(
            "Pilih Judul Artikel Berita:",
            options=options,
            format_func=lambda i: f"#{i + 1} [{df_news.loc[i, 'Label Kategori']}] {str(df_news.loc[i, 'Judul Berita'])[:68]}",
        )
        selected_title = str(df_news.loc[chosen_idx, "Judul Berita"])
        selected_category = str(df_news.loc[chosen_idx, "Label Kategori"])
        selected_text = str(df_news.loc[chosen_idx, "Isi Berita"])
    else:
        default_sample = str(df_news.loc[0, "Isi Berita"])
        selected_title = st.text_input("Judul Berita (Opsional):", value=str(df_news.loc[0, "Judul Berita"]))
        selected_text = st.text_area("Tempel Isi Teks Berita:", value=default_sample, height=220)

    st.markdown("---")
    st.subheader("Parameter Embedding & Graf")
    lsa_dim = st.slider(
        "Dimensi LSA Sentence Embedding:",
        min_value=20,
        max_value=100,
        value=50,
        step=10,
        help="Jumlah dimensi vektor laten hasil reduksi SVD atas TF-IDF kalimat.",
    )
    sim_threshold = st.slider(
        "Ambang Filter Cosine Similarity:",
        min_value=0.0,
        max_value=0.95,
        value=0.50,
        step=0.05,
        help="Edge dengan skor cosine similarity di bawah nilai ini (< 0.50) akan dihilangkan dari graf.",
    )
    damping_factor = st.slider(
        "Damping Factor TextRank (d):",
        min_value=0.50,
        max_value=0.95,
        value=0.85,
        step=0.05,
    )
    top_k_summary = st.slider(
        "Jumlah Kalimat Ringkasan (Top-K):",
        min_value=1,
        max_value=7,
        value=3,
    )
    physics_on = st.checkbox("Aktifkan Animasi Fisika Graf", value=True)

corpus_tuple = tuple(df_news["Isi Berita"].tolist())
embedder = get_lsa_embedder(lsa_dim, corpus_tuple)

try:
    result = analyze_document_textrank(
        text=selected_text,
        embedder=embedder,
        threshold=sim_threshold,
        damping=damping_factor,
        top_k=top_k_summary,
    )
except ValueError as e:
    st.warning(str(e))
    st.stop()

# ================= METRIK RINGKASAN =================
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Jumlah Kalimat (Node)", len(result["sentences"]), delta=f"Kategori: {selected_category}")
c2.metric("Dimensi Embedding (LSA)", f"{embedder.actual_dim}D", delta=f"{len(embedder.vocab)} vocab korpus")
c3.metric("Total Pasangan Kalimat", result["total_pairs"], delta=f"Density awal: {result['density_before']:.3f}")
c4.metric(f"Edge Lolos (sim ≥ {sim_threshold:.2f})", result["kept_edges_count"], delta=f"Density akhir: {result['density_after']:.3f}")
c5.metric(f"Edge Dihilangkan (< {sim_threshold:.2f})", result["removed_edges_count"], delta=f"{result['isolated_nodes']} node terisolasi")

st.markdown(f"""
<div class="summary-box">
    <b>📰 Ringkasan Ekstraktif Top-{min(top_k_summary, len(result['sentences']))} ({selected_title}):</b><br><br>
    {result['summary_text']}
</div>
""", unsafe_allow_html=True)

# ================= TAB NAVIGASI =================
tab_split, tab_sim, tab_graph, tab_math = st.tabs([
    "1. Pemecahan Kalimat & Embedding",
    f"2. Cosine Similarity & Filter (< {sim_threshold:.2f})",
    "3. Graf Antar-Kalimat & TextRank",
    "4. Landasan Matematis & Ekspor CSV",
])

# TAB 1: PEMECAHAN KALIMAT & EMBEDDING
with tab_split:
    st.subheader("Tahap 1 & 2: Pemecahan Kalimat dan Vektor Sentence Embedding (LSA)")

    col_t1, col_t2 = st.columns([1, 1.3])
    with col_t1:
        st.markdown("#### Teks Berita Asli")
        st.caption(f"**Judul:** {selected_title}")
        st.text_area("Isi Berita:", value=selected_text, height=340, disabled=True)

    with col_t2:
        st.markdown(f"#### Daftar Kalimat Hasil Pemecahan ({len(result['sentences'])} Kalimat)")
        st.dataframe(
            result["df_sentences"][["ID", "Urutan", "Jumlah_Kata", "Kalimat", "Token_Bersih"]],
            use_container_width=True,
            height=360,
            hide_index=True,
        )

    st.markdown("---")
    st.markdown(f"#### Representasi Vektor Embedding Kalimat (`{result['embeddings'].shape[0]} × {result['embeddings'].shape[1]}`)")
    st.caption("Menampilkan 8 dimensi laten pertama dari vektor LSA ternormalisasi L2 untuk masing-masing kalimat.")
    n_preview_dims = min(8, result["embeddings"].shape[1])
    df_emb = pd.DataFrame(
        np.round(result["embeddings"][:, :n_preview_dims], 4),
        columns=[f"Dim_{d + 1}" for d in range(n_preview_dims)],
    )
    df_emb.insert(0, "ID", [f"S{i + 1}" for i in range(len(result["sentences"]))])
    st.dataframe(df_emb, use_container_width=True, height=300, hide_index=True)

# TAB 2: MATRIKS COSINE SIMILARITY & FILTER
with tab_sim:
    st.subheader(f"Tahap 3 & 4: Matriks Cosine Similarity dan Filterisasi Skor < {sim_threshold:.2f}")
    st.markdown(
        f"Skor kesamaan antar-kalimat dihitung dengan **Cosine Similarity**, lalu setiap pasangan dengan skor **di bawah `{sim_threshold:.2f}` dihilangkan** (di-nol-kan) sebelum membentuk graf."
    )

    sents = result["sentences"]
    labels = [f"S{i + 1}" for i in range(len(sents))]

    col_h1, col_h2 = st.columns(2)
    with col_h1:
        st.markdown("#### Matriks Cosine Similarity Penuh (Sebelum Filter)")
        fig1, ax1 = plt.subplots(figsize=(6.2, 5.2))
        im1 = ax1.imshow(result["sim_matrix"], cmap="YlGnBu", vmin=0, vmax=1)
        ax1.set_xticks(range(len(labels)))
        ax1.set_yticks(range(len(labels)))
        ax1.set_xticklabels(labels, fontsize=8, rotation=45)
        ax1.set_yticklabels(labels, fontsize=8)
        plt.colorbar(im1, ax=ax1, shrink=0.8)
        plt.tight_layout()
        st.pyplot(fig1)

    with col_h2:
        st.markdown(f"#### Matriks Terfilter (Skor < {sim_threshold:.2f} Dihilangkan)")
        fig2, ax2 = plt.subplots(figsize=(6.2, 5.2))
        im2 = ax2.imshow(result["filtered_sim_matrix"], cmap="YlGnBu", vmin=0, vmax=1)
        ax2.set_xticks(range(len(labels)))
        ax2.set_yticks(range(len(labels)))
        ax2.set_xticklabels(labels, fontsize=8, rotation=45)
        ax2.set_yticklabels(labels, fontsize=8)
        plt.colorbar(im2, ax=ax2, shrink=0.8)
        plt.tight_layout()
        st.pyplot(fig2)

    col_e1, col_e2 = st.columns(2)
    with col_e1:
        st.markdown(f"#### Edge Dipertahankan (≥ {sim_threshold:.2f}) — {len(result['df_edges_kept'])} Pasangan")
        st.dataframe(result["df_edges_kept"], use_container_width=True, height=320, hide_index=True)
    with col_e2:
        st.markdown(f"#### Edge Dihilangkan (< {sim_threshold:.2f}) — {len(result['df_edges_removed'])} Pasangan")
        st.dataframe(result["df_edges_removed"], use_container_width=True, height=320, hide_index=True)

# TAB 3: GRAF ANTAR-KALIMAT & SKOR TEXTRANK
with tab_graph:
    st.subheader(f"Tahap 5: Graf Antar-Kalimat Terfilter (Similarity ≥ {sim_threshold:.2f}) & Skor TextRank")
    st.markdown(
        f"""
        <div class="info-box">
            <b>Legenda Graf:</b> Node <b>Oranye</b> = Kalimat Ringkasan Utama (Top-{min(top_k_summary, len(sents))} TextRank) |
            Node <b>Biru</b> = Kalimat Terhubung (memiliki relasi ≥ {sim_threshold:.2f}) |
            Node <b>Abu-abu</b> = Kalimat Terisolasi (semua similarity &lt; {sim_threshold:.2f} sehingga edge-nya dihilangkan).
        </div>
        """,
        unsafe_allow_html=True,
    )

    if result["kept_edges_count"] == 0:
        st.warning(
            f"Seluruh pasangan kalimat pada dokumen ini memiliki cosine similarity < {sim_threshold:.2f}, "
            "sehingga seluruh edge dihilangkan (graf hanya berisi node terisolasi dan skor TextRank seragam). "
            "Coba turunkan ambang filter di sidebar atau pilih artikel lain untuk melihat edge terbentuk."
        )

    vis_html = build_textrank_visjs(result, physics=physics_on)
    components.html(vis_html, height=580, scrolling=False)

    st.markdown("#### Peringkat Kalimat Berdasarkan Skor TextRank")
    df_rank = result["df_ranked"]
    max_tr = float(df_rank["Skor_TextRank"].max()) if not df_rank.empty and df_rank["Skor_TextRank"].max() > 0 else 1.0
    st.dataframe(
        df_rank[["Peringkat", "ID", "Urutan", "Degree_Terfilter", "Bobot_Total_Sim", "Skor_TextRank", "Masuk_Ringkasan", "Kalimat"]],
        column_config={
            "Skor_TextRank": st.column_config.ProgressColumn(
                "Skor TextRank", format="%.6f", min_value=0.0, max_value=max_tr
            ),
        },
        use_container_width=True,
        height=360,
        hide_index=True,
    )

# TAB 4: LANDASAN MATEMATIS & EKSPOR
with tab_math:
    st.subheader("Landasan Matematis & Unduh Hasil TextRank")
    st.markdown(rf"""
    1. **Sentence Embedding (TF-IDF + LSA):** Setiap kalimat berita diproyeksikan menjadi vektor dense bernorma satuan $E_i \in \mathbb{{R}}^{{{embedder.actual_dim}}}$ menggunakan dekomposisi nilai singular (*Truncated SVD*).
    2. **Cosine Similarity:**
       $$\text{{sim}}(E_i, E_j) = \frac{{E_i \cdot E_j}}{{\|E_i\| \, \|E_j\|}}$$
    3. **Filterisasi Graf ($< {sim_threshold:.2f}$ Dihilangkan):**
       $$W_{{ij}} = \begin{{cases}} \text{{sim}}(E_i, E_j), & \text{{jika }} i \neq j \text{{ dan }} \text{{sim}}(E_i, E_j) \ge {sim_threshold:.2f} \\ 0, & \text{{jika }} \text{{sim}}(E_i, E_j) < {sim_threshold:.2f} \end{{cases}}$$
    4. **Skor TextRank (Weighted PageRank):**
       $$TR(S_i) = \frac{{1 - d}}{{N}} + d \sum_{{S_j \in \mathcal{{N}}(S_i)}} \frac{{W_{{ji}}}}{{\sum_{{S_k \in \mathcal{{N}}(S_j)}} W_{{jk}}}} \, TR(S_j)$$
    """)

    col_d1, col_d2 = st.columns(2)
    with col_d1:
        st.download_button(
            "Unduh Peringkat Kalimat TextRank (CSV)",
            data=df_rank.to_csv(index=False).encode("utf-8-sig"),
            file_name="textrank_kalimat_peringkat.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with col_d2:
        st.download_button(
            f"Unduh Edge Graf Terfilter >= {sim_threshold:.2f} (CSV)",
            data=result["df_edges_kept"].to_csv(index=False).encode("utf-8-sig"),
            file_name="textrank_edges_terfilter.csv",
            mime="text/csv",
            use_container_width=True,
        )
