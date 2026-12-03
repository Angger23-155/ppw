import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from slr_analyzer import (
    build_journal_visjs,
    build_paper_relationship_graph,
    build_paper_visjs,
    compute_cocitation_from_refs,
    extract_references_from_pdf_stream,
)

APP_DIR = Path(__file__).resolve().parent
HASIL_DIR = APP_DIR / "hasil_slr"
PDF_DIR = APP_DIR / "pdf_downloads"

st.set_page_config(
    page_title="SLR Crawling, Graf Paper & Analisis Ko-Sitasi Jurnal",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom Styling CSS (selaras dengan app_pagerank.py)
st.markdown("""
<style>
    .main-title {
        font-size: 2.15rem;
        font-weight: 800;
        color: #1E3A8A;
        margin-bottom: 0.2rem;
    }
    .sub-title {
        font-size: 1.03rem;
        color: #4B5563;
        margin-bottom: 1.4rem;
    }
    .author-badge {
        display: inline-block;
        background-color: #EFF6FF;
        color: #1D4ED8;
        padding: 6px 14px;
        border-radius: 20px;
        font-size: 0.9rem;
        font-weight: 600;
        border: 1px solid #BFDBFE;
        margin-bottom: 12px;
    }
    .highlight-box {
        background-color: #F0FDF4;
        border-left: 5px solid #16A34A;
        padding: 14px 18px;
        border-radius: 8px;
        margin-bottom: 14px;
    }
</style>
""", unsafe_allow_html=True)

# Header Aplikasi
st.markdown(
    '<div class="main-title">Crawling Jurnal Ilmiah, Graf Paper & Analisis Ko-Sitasi</div>',
    unsafe_allow_html=True,
)
st.markdown(
    '<div class="author-badge">Angger Maulana Effendi (NIM: 230411100155) • Teknik Informatika • Pencarian & Penambangan Web</div>',
    unsafe_allow_html=True,
)
st.markdown(
    '<div class="sub-title">Topik: <b>Penerapan Extractive Text Summarization Berbasis Sentence-BERT pada Artikel Berita Sepakbola</b> — Integrasi Crawling (Scopus & Web of Science), Ekstraksi Referensi PDF/OpenAlex, Graf Relasi Paper, dan Perankingan Ko-Sitasi Jurnal.</div>',
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner="Memuat data hasil crawling & analisis ko-sitasi...")
def load_project_data():
    data = {}
    files = {
        "corpus": HASIL_DIR / "hasil_gabungan.csv",
        "log": HASIL_DIR / "log_pencarian.csv",
        "refs": HASIL_DIR / "ekstraksi_referensi.csv",
        "pdf_refs": HASIL_DIR / "referensi_dari_pdf.csv",
        "berhasil_pdf": PDF_DIR / "berhasil_download.csv",
        "gagal_pdf": PDF_DIR / "gagal_download.csv",
    }
    for key, path in files.items():
        data[key] = pd.read_csv(path) if path.exists() else pd.DataFrame()

    if not data["corpus"].empty and "no" not in data["corpus"].columns:
        data["corpus"].insert(0, "no", range(1, len(data["corpus"]) + 1))

    kueri_json = HASIL_DIR / "kueri_dipakai.json"
    data["kueri"] = json.loads(kueri_json.read_text(encoding="utf-8")) if kueri_json.exists() else {}
    return data


data = load_project_data()
df_corpus = data["corpus"]
df_log = data["log"]
df_refs = data["refs"]
df_pdf_refs = data["pdf_refs"]
df_berhasil = data["berhasil_pdf"]
df_gagal = data["gagal_pdf"]

if df_corpus.empty:
    st.error("File `hasil_slr/hasil_gabungan.csv` belum ditemukan. Jalankan `crawling_slr.ipynb` terlebih dahulu.")
    st.stop()


@st.cache_data(show_spinner="Membangun graf hubungan paper dan matriks ko-sitasi...")
def compute_graphs(_df_corpus, _df_refs):
    paper_res = build_paper_relationship_graph(_df_corpus, _df_refs)
    cocit_res = compute_cocitation_from_refs(_df_refs) if not _df_refs.empty else {}
    return paper_res, cocit_res


paper_res, cocit_res = compute_graphs(df_corpus, df_refs)

# ================= SIDEBAR KONFIGURASI =================
with st.sidebar:
    st.header("Pengaturan Tampilan & Filter")

    year_min = int(df_corpus["year"].dropna().min()) if not df_corpus["year"].dropna().empty else 2019
    year_max = int(df_corpus["year"].dropna().max()) if not df_corpus["year"].dropna().empty else 2026
    year_range = st.slider(
        "Filter Rentang Tahun Artikel:",
        min_value=year_min,
        max_value=year_max,
        value=(year_min, year_max),
    )

    st.markdown("---")
    st.header("Parameter Graf Paper-Paper")
    min_shared_refs = st.slider(
        "Min. Referensi Bersama (Edge Weight):",
        min_value=1,
        max_value=8,
        value=2,
        help="Menampilkan hubungan antar-paper yang minimal memiliki jumlah referensi bersama sebesar nilai ini.",
    )
    physics_paper = st.checkbox("Aktifkan Physics Graf Paper", value=True)

    st.markdown("---")
    st.header("Parameter Graf Ko-Sitasi Jurnal")
    top_n_journals = st.slider(
        "Jumlah Top Jurnal/Venue di Graf:",
        min_value=10,
        max_value=45,
        value=25,
        step=5,
    )
    min_cocit_edge = st.slider(
        "Min. Frekuensi Ko-Sitasi Bersama:",
        min_value=1,
        max_value=15,
        value=2,
    )
    journal_type_filter = st.selectbox(
        "Filter Tipe Sumber Publikasi:",
        ["Semua Tipe", "Jurnal Ilmiah Murni (journal)", "Konferensi (conference)", "Repository / Preprint (repository)"],
    )
    physics_journal = st.checkbox("Aktifkan Physics Graf Jurnal", value=True)

    st.markdown("---")
    st.caption("Kueri aktif dari `kueri_baru.py`: Extractive Text Summarization + Sentence-BERT + Football/News.")

# Filter korpus berdasarkan tahun
df_corpus_filt = df_corpus[
    (df_corpus["year"].fillna(0).astype(int) >= year_range[0])
    & (df_corpus["year"].fillna(0).astype(int) <= year_range[1])
].copy()

# ================= METRIK RINGKASAN =================
df_jrank = cocit_res.get("df_journal_rank", pd.DataFrame())
df_pure_j = df_jrank[df_jrank["Tipe_Sumber"] == "journal"].reset_index(drop=True) if not df_jrank.empty else pd.DataFrame()

top_venue_name = df_jrank.iloc[0]["Nama_Jurnal_Venue"] if not df_jrank.empty else "-"
top_venue_score = int(df_jrank.iloc[0]["Total_Bobot_Kositasi"]) if not df_jrank.empty else 0
top_pure_name = df_pure_j.iloc[0]["Nama_Jurnal_Venue"] if not df_pure_j.empty else "-"
top_pure_score = int(df_pure_j.iloc[0]["Total_Bobot_Kositasi"]) if not df_pure_j.empty else 0

c1, c2, c3, c4, c5 = st.columns(5)
with c1:
    st.metric("Total Artikel Unik", f"{len(df_corpus):,}", delta=f"{len(df_corpus_filt)} pada filter tahun")
with c2:
    st.metric("Relasi Sitasi Terekstrak", f"{len(df_refs):,}", delta=f"{df_refs['ref_id'].nunique() if not df_refs.empty else 0} ref. unik")
with c3:
    st.metric("PDF Terunduh / Gagal", f"{len(df_berhasil)} / {len(df_gagal)}", delta=f"{len(df_pdf_refs)} ref. dari PDF")
with c4:
    st.metric("Ko-Sitasi #1 (Semua Tipe)", f"Bobot {top_venue_score}", delta="EMNLP" if "Empirical Methods" in top_venue_name else top_venue_name[:22])
with c5:
    st.metric("Jurnal Murni Ko-Sitasi #1", f"Bobot {top_pure_score}", delta=top_pure_name[:28])

st.markdown("---")

# ================= TAB NAVIGASI =================
tab_crawl, tab_refs, tab_paper_graph, tab_cocit, tab_export = st.tabs([
    "1. Hasil Crawling & PDF",
    "2. Ekstraksi Referensi (PDF & API)",
    "3. Graf Hubungan Paper-Paper",
    "4. Analisis Ko-Sitasi Jurnal",
    "5. Ekspor Data & Kueri",
])

# TAB 1: HASIL CRAWLING & PDF
with tab_crawl:
    st.subheader("Ringkasan Pencarian Database Akademik (Scopus & Web of Science)")
    if not df_log.empty:
        st.dataframe(df_log, use_container_width=True, hide_index=True)

    col_c1, col_c2 = st.columns([1.1, 1.4])
    with col_c1:
        st.markdown("#### Distribusi Publikasi per Tahun")
        yr_counts = df_corpus_filt["year"].dropna().astype(int).value_counts().sort_index()
        fig, ax = plt.subplots(figsize=(6, 3.8))
        yr_counts.plot(kind="bar", ax=ax, color="#2563EB", edgecolor="#1E293B")
        ax.set_xlabel("Tahun")
        ax.set_ylabel("Jumlah Artikel")
        ax.grid(axis="y", linestyle="--", alpha=0.5)
        plt.tight_layout()
        st.pyplot(fig)

    with col_c2:
        st.markdown("#### Sumber Database Artikel")
        src_counts = df_corpus_filt["source"].value_counts()
        fig2, ax2 = plt.subplots(figsize=(6, 3.8))
        src_counts.plot(kind="barh", ax=ax2, color="#0D9488", edgecolor="#1E293B")
        ax2.set_xlabel("Jumlah Artikel")
        ax2.grid(axis="x", linestyle="--", alpha=0.5)
        plt.tight_layout()
        st.pyplot(fig2)

    st.markdown("#### Daftar Seluruh Artikel Hasil Crawling")
    search_art = st.text_input("Cari artikel berdasarkan judul, jurnal, atau penulis:", "")
    df_art_view = df_corpus_filt.copy()
    if search_art:
        mask = (
            df_art_view["title"].fillna("").str.contains(search_art, case=False)
            | df_art_view["journal"].fillna("").str.contains(search_art, case=False)
            | df_art_view["authors"].fillna("").str.contains(search_art, case=False)
        )
        df_art_view = df_art_view[mask]

    df_art_view["doi_link"] = df_art_view["doi"].apply(
        lambda d: f"https://doi.org/{d}" if pd.notna(d) and str(d).strip() else None
    )
    st.dataframe(
        df_art_view[["no", "title", "year", "journal", "source", "doi_link"]],
        column_config={
            "no": st.column_config.NumberColumn("No", width="small"),
            "title": st.column_config.TextColumn("Judul Artikel", width="large"),
            "year": st.column_config.NumberColumn("Tahun", format="%d", width="small"),
            "journal": st.column_config.TextColumn("Jurnal / Prosiding", width="medium"),
            "source": st.column_config.TextColumn("Sumber", width="small"),
            "doi_link": st.column_config.LinkColumn("Link DOI", width="medium"),
        },
        use_container_width=True,
        height=380,
        hide_index=True,
    )

    col_pdf1, col_pdf2 = st.columns(2)
    with col_pdf1:
        st.markdown(f"#### PDF Berhasil Diunduh Otomatis ({len(df_berhasil)})")
        if not df_berhasil.empty:
            st.dataframe(df_berhasil, use_container_width=True, height=260, hide_index=True)
    with col_pdf2:
        st.markdown(f"#### Referensi Tidak Dapat Diunduh Otomatis ({len(df_gagal)})")
        if not df_gagal.empty:
            st.dataframe(
                df_gagal[["no", "title", "year", "alasan", "link"]],
                column_config={"link": st.column_config.LinkColumn("DOI Link")},
                use_container_width=True,
                height=260,
                hide_index=True,
            )

# TAB 2: EKSTRAKSI REFERENSI
with tab_refs:
    st.subheader("Ekstraksi Referensi dari PDF & Metadata OpenAlex")

    sub1, sub2 = st.columns([1.2, 1])
    with sub1:
        st.markdown(f"#### Referensi Terekstrak dari File PDF Lokal ({len(df_pdf_refs)} butir)")
        if not df_pdf_refs.empty:
            pdf_counts = df_pdf_refs.groupby("pdf_file").size().reset_index(name="Jumlah_Referensi")
            st.dataframe(pdf_counts, use_container_width=True, height=220, hide_index=True)
            st.dataframe(df_pdf_refs.head(50), use_container_width=True, height=250, hide_index=True)
        else:
            st.info("Belum ada data `referensi_dari_pdf.csv`.")

    with sub2:
        st.markdown("#### Uji Ekstraksi Referensi PDF Baru (Live)")
        uploaded_pdf = st.file_uploader("Unggah file PDF artikel ilmiah untuk diekstrak daftar referensinya:", type=["pdf"])
        if uploaded_pdf is not None:
            with st.spinner("Mengekstrak teks dan daftar referensi dari PDF..."):
                n_pages, extracted = extract_references_from_pdf_stream(uploaded_pdf, uploaded_pdf.name)
            st.success(f"Terbaca **{n_pages} halaman**, ditemukan **{len(extracted)} butir referensi**.")
            if extracted:
                st.dataframe(pd.DataFrame(extracted), use_container_width=True, height=340, hide_index=True)

    st.markdown("---")
    st.markdown(f"#### Dataset Relasi Sitasi Terstruktur Seluruh Korpus ({len(df_refs)} relasi)")
    if not df_refs.empty:
        selected_paper_no = st.selectbox(
            "Filter berdasarkan Paper Penulis (Citing Paper):",
            options=["Semua Paper"] + [
                f"#{int(r['no'])} ({r['year']}) - {str(r['title'])[:75]}"
                for _, r in df_corpus.iterrows()
            ],
        )
        df_refs_view = df_refs.copy()
        if selected_paper_no != "Semua Paper":
            chosen_no = int(selected_paper_no.split(" ")[0].replace("#", ""))
            df_refs_view = df_refs_view[df_refs_view["citing_no"] == chosen_no]
        st.dataframe(
            df_refs_view[["citing_no", "citing_year", "ref_title", "ref_journal", "ref_source_type", "ref_year", "ref_doi"]],
            use_container_width=True,
            height=360,
            hide_index=True,
        )

# TAB 3: GRAF HUBUNGAN PAPER-PAPER
with tab_paper_graph:
    st.subheader("Graf Hubungan Paper dengan Paper")
    st.markdown(
        "Graf di bawah memodelkan hubungan antar-artikel di korpus berdasarkan **kesamaan referensi (*Bibliographic Coupling*)**. "
        "Ukuran node proporsional terhadap nilai **PageRank**, sedangkan warna membedakan tahun publikasi."
    )

    G_p = paper_res["graph"]
    direct_edges = paper_res["direct_edges"]
    df_pstats = paper_res["df_stats"]

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Node Paper Aktif", G_p.number_of_nodes())
    m2.metric("Edge Kesamaan Referensi", G_p.number_of_edges())
    m3.metric("Edge Sitasi Langsung Internal", len(direct_edges))
    m4.metric("Kepadatan Graf", f"{(2 * G_p.number_of_edges() / (G_p.number_of_nodes() * max(G_p.number_of_nodes() - 1, 1))) if G_p.number_of_nodes() > 1 else 0:.4f}")

    if direct_edges:
        with st.expander(f"Lihat {len(direct_edges)} Hubungan Sitasi Langsung Internal (Paper Korpus Mengutip Paper Korpus)"):
            info_map = paper_res["paper_info"]
            for u, v in direct_edges:
                st.write(f"- **Paper #{u} ({info_map[u]['year']})** *{info_map[u]['title']}* ➡️ mengutip ➡️ **Paper #{v} ({info_map[v]['year']})** *{info_map[v]['title']}*")

    paper_html = build_paper_visjs(paper_res, min_shared=min_shared_refs, physics=physics_paper)
    components.html(paper_html, height=620, scrolling=False)
    st.caption("Arahkan kursor ke node untuk melihat judul paper, jurnal, jumlah paper terhubung, dan skor PageRank.")

    st.markdown("#### Peringkat Sentralitas Paper dalam Jaringan (PageRank)")
    st.dataframe(df_pstats, use_container_width=True, height=340, hide_index=True)

# TAB 4: ANALISIS KO-SITASI JURNAL
with tab_cocit:
    st.subheader("Analisis Ko-Sitasi Jurnal & Penentuan Jurnal dengan Ko-Sitasi Tertinggi")

    if not df_jrank.empty:
        st.markdown(f"""
        <div class="highlight-box">
            <b>🏆 Hasil Utama Ko-Sitasi:</b><br>
            • <b>Sumber Publikasi (Semua Tipe) Tertinggi:</b> <b>{top_venue_name}</b> (Total Bobot Ko-Sitasi = <b>{top_venue_score}</b>, Total Sitasi = <b>{int(df_jrank.iloc[0]['Total_Sitasi'])}</b>)<br>
            • <b>Jurnal Ilmiah Murni (Peer-Reviewed Journal) Tertinggi:</b> <b>{top_pure_name}</b> (Total Bobot Ko-Sitasi = <b>{top_pure_score}</b>, Total Sitasi = <b>{int(df_pure_j.iloc[0]['Total_Sitasi'])}</b>)
        </div>
        """, unsafe_allow_html=True)

        # Terapkan filter tipe sumber
        df_rank_filt = df_jrank.copy()
        if "journal" in journal_type_filter:
            df_rank_filt = df_rank_filt[df_rank_filt["Tipe_Sumber"] == "journal"]
        elif "conference" in journal_type_filter:
            df_rank_filt = df_rank_filt[df_rank_filt["Tipe_Sumber"] == "conference"]
        elif "repository" in journal_type_filter:
            df_rank_filt = df_rank_filt[df_rank_filt["Tipe_Sumber"] == "repository"]

        st.markdown("#### Visualisasi Graf Interaktif Ko-Sitasi Jurnal / Venue")
        st.caption("Warna Node: **Hijau** = Jurnal Ilmiah (`journal`), **Oranye** = Konferensi (`conference`), **Biru** = Repository (`arXiv`).")
        journal_html = build_journal_visjs(
            cocit_res,
            top_n=top_n_journals,
            min_edge_weight=min_cocit_edge,
            physics=physics_journal,
        )
        components.html(journal_html, height=620, scrolling=False)

        col_b1, col_b2 = st.columns(2)
        with col_b1:
            st.markdown("#### Top 12 Sumber Publikasi (Semua Tipe)")
            top12 = df_jrank.head(12).iloc[::-1]
            fig_j1, ax_j1 = plt.subplots(figsize=(7, 5))
            labels1 = [s if len(s) <= 38 else s[:35] + "..." for s in top12["Nama_Jurnal_Venue"]]
            ax_j1.barh(labels1, top12["Total_Bobot_Kositasi"], color="#2563EB", edgecolor="#1E293B")
            ax_j1.set_xlabel("Total Bobot Ko-Sitasi")
            ax_j1.grid(axis="x", linestyle="--", alpha=0.5)
            plt.tight_layout()
            st.pyplot(fig_j1)

        with col_b2:
            st.markdown("#### Top 12 Jurnal Ilmiah Murni (Tipe = Journal)")
            top12_p = df_pure_j.head(12).iloc[::-1]
            fig_j2, ax_j2 = plt.subplots(figsize=(7, 5))
            labels2 = [s if len(s) <= 38 else s[:35] + "..." for s in top12_p["Nama_Jurnal_Venue"]]
            ax_j2.barh(labels2, top12_p["Total_Bobot_Kositasi"], color="#16A34A", edgecolor="#1E293B")
            ax_j2.set_xlabel("Total Bobot Ko-Sitasi")
            ax_j2.grid(axis="x", linestyle="--", alpha=0.5)
            plt.tight_layout()
            st.pyplot(fig_j2)

        st.markdown("#### Tabel Peringkat Ko-Sitasi Jurnal")
        search_j = st.text_input("Cari nama jurnal / venue:", "")
        if search_j:
            df_rank_filt = df_rank_filt[df_rank_filt["Nama_Jurnal_Venue"].str.contains(search_j, case=False, na=False)]

        max_w = int(df_jrank["Total_Bobot_Kositasi"].max()) if not df_jrank.empty else 1
        st.dataframe(
            df_rank_filt,
            column_config={
                "Total_Bobot_Kositasi": st.column_config.ProgressColumn(
                    "Total Bobot Ko-Sitasi", format="%d", min_value=0, max_value=max_w
                ),
                "PageRank": st.column_config.NumberColumn("PageRank", format="%.5f"),
            },
            use_container_width=True,
            height=380,
            hide_index=True,
        )

        col_p1, col_p2 = st.columns(2)
        with col_p1:
            st.markdown("#### Top 20 Pasangan Jurnal yang Sering Berko-Sitasi")
            st.dataframe(cocit_res["df_pairs"].head(20), use_container_width=True, height=340, hide_index=True)
        with col_p2:
            st.markdown("#### Top 20 Paper Referensi yang Paling Sering Diko-Sitasi")
            st.dataframe(cocit_res["df_top_refs"].head(20), use_container_width=True, height=340, hide_index=True)

# TAB 5: EKSPOR DATA & KUERI
with tab_export:
    st.subheader("Unduh Dataset Hasil Crawling & Analisis Ko-Sitasi")
    st.markdown("Kueri yang digunakan pada eksperimen ini:")
    if data["kueri"]:
        st.json(data["kueri"])

    col_d1, col_d2, col_d3 = st.columns(3)
    with col_d1:
        st.download_button(
            "Unduh hasil_gabungan.csv",
            data=df_corpus.to_csv(index=False).encode("utf-8-sig"),
            file_name="hasil_gabungan.csv",
            mime="text/csv",
            use_container_width=True,
        )
        if not df_gagal.empty:
            st.download_button(
                "Unduh gagal_download.csv",
                data=df_gagal.to_csv(index=False).encode("utf-8-sig"),
                file_name="gagal_download.csv",
                mime="text/csv",
                use_container_width=True,
            )
    with col_d2:
        if not df_refs.empty:
            st.download_button(
                "Unduh ekstraksi_referensi.csv",
                data=df_refs.to_csv(index=False).encode("utf-8-sig"),
                file_name="ekstraksi_referensi.csv",
                mime="text/csv",
                use_container_width=True,
            )
        if not df_pdf_refs.empty:
            st.download_button(
                "Unduh referensi_dari_pdf.csv",
                data=df_pdf_refs.to_csv(index=False).encode("utf-8-sig"),
                file_name="referensi_dari_pdf.csv",
                mime="text/csv",
                use_container_width=True,
            )
    with col_d3:
        if not df_jrank.empty:
            st.download_button(
                "Unduh peringkat_kositasi_jurnal.csv",
                data=df_jrank.to_csv(index=False).encode("utf-8-sig"),
                file_name="peringkat_kositasi_jurnal.csv",
                mime="text/csv",
                use_container_width=True,
            )
        if not cocit_res.get("df_pairs", pd.DataFrame()).empty:
            st.download_button(
                "Unduh pasangan_kositasi_jurnal.csv",
                data=cocit_res["df_pairs"].to_csv(index=False).encode("utf-8-sig"),
                file_name="pasangan_kositasi_jurnal.csv",
                mime="text/csv",
                use_container_width=True,
            )
