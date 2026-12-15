import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from slr_analyzer import (
    build_coauthorship_graph,
    build_journal_visjs,
    build_keyword_cooccurrence_graph,
    build_paper_relationship_graph,
    build_paper_visjs,
    build_ref_cocit_visjs,
    build_ref_cocitation_graph,
    build_simple_visjs,
    compute_cocitation_from_refs,
    extract_references_from_pdf_stream,
)

APP_DIR = Path(__file__).resolve().parent
HASIL_DIR = APP_DIR / "hasil_slr"
PDF_DIR = APP_DIR / "pdf_downloads"

try:
    st.set_page_config(
        page_title="SLR Crawling, Graf Paper & Analisis Ko-Sitasi Jurnal",
        page_icon="📚",
        layout="wide",
        initial_sidebar_state="expanded",
    )
except Exception:
    pass

# Custom Styling CSS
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
    .highlight-box {
        background-color: rgba(22, 163, 74, 0.16);
        color: inherit;
        border-left: 5px solid #16A34A;
        padding: 14px 18px;
        border-radius: 8px;
        margin-bottom: 14px;
    }
    .bridge-box {
        background-color: rgba(37, 99, 235, 0.16);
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
    '<div class="main-title">Analisis Bibliometrik Berbasis Graf & Ko-Sitasi Jurnal</div>',
    unsafe_allow_html=True,
)
st.markdown(
    '<div class="author-badge">Angger Maulana Effendi (NIM: 230411100155) • Teknik Informatika • Pencarian & Penambangan Web</div>',
    unsafe_allow_html=True,
)
st.markdown(
    '<div class="sub-title">Topik: <b>Sistem Pencarian Lokasi Berbasis Bahasa Alami pada Google Maps Menggunakan Sentence-BERT dengan Integrasi Vektor Spasial dan Citra Satelit (2021–2026)</b> — Mencakup 5 Relasi Bibliometrik (Sitasi Langsung, Ko-Sitasi, Kopling Bibliografis, Ko-Kata Kunci, Ko-Penulisan), Klasterisasi Louvain, Modularity, dan Betweenness Centrality.</div>',
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner="Memuat data hasil crawling & analisis...")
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


# ================= SIDEBAR KONFIGURASI & AMBANG BATAS =================
with st.sidebar:
    st.header("Filter & Pengaturan Ambang (Threshold)")

    year_min = int(df_corpus["year"].dropna().min()) if not df_corpus["year"].dropna().empty else 2021
    year_max = int(df_corpus["year"].dropna().max()) if not df_corpus["year"].dropna().empty else 2026
    year_range = st.slider(
        "Rentang Tahun Artikel Korpus:",
        min_value=year_min,
        max_value=year_max,
        value=(year_min, year_max),
    )

    st.markdown("---")
    st.subheader("Ambang Graf Sitasi & Klaster")
    min_shared_refs = st.slider(
        "Min. Referensi Bersama (s) — Kopling:",
        min_value=1,
        max_value=8,
        value=2,
        help="Ambang s untuk menghubungkan 2 paper yang berbagi referensi.",
    )
    min_cit_ref = st.slider(
        "Min. Kutipan Referensi (k) — Ko-Sitasi:",
        min_value=1,
        max_value=8,
        value=2,
        help="Ambang k: referensi minimal dikutip oleh k studi di korpus.",
    )
    min_cocit_edge = st.slider(
        "Min. Ko-Sitasi Bersama (w):",
        min_value=1,
        max_value=10,
        value=2,
        help="Ambang w: dua referensi/jurnal minimal dikutip bersama w kali.",
    )

    st.markdown("---")
    st.subheader("Pengaturan Visualisasi")
    top_n_journals = st.slider("Top Jurnal di Graf Ko-Sitasi:", min_value=10, max_value=45, value=25, step=5)
    journal_color_mode = st.radio(
        "Warna Node Graf Jurnal:",
        options=["cluster", "type"],
        format_func=lambda x: "Klaster Louvain" if x == "cluster" else "Tipe Sumber (Jurnal/Konferensi/arXiv)",
    )
    journal_type_filter = st.selectbox(
        "Filter Tabel Tipe Sumber:",
        ["Semua Tipe", "Jurnal Ilmiah Murni (journal)", "Konferensi (conference)", "Repository / Preprint (repository)"],
    )
    min_kw_freq = st.slider("Min. Kemunculan Kata Kunci:", min_value=2, max_value=10, value=3)
    physics_on = st.checkbox("Aktifkan Animasi Fisika (Physics)", value=True)


@st.cache_data(show_spinner="Menghitung graf, klaster Louvain, Modularity & Betweenness...")
def compute_all_analyses(_df_corpus, _df_refs, s_thresh: int, k_thresh: int, w_thresh: int, kw_freq: int):
    paper_res = build_paper_relationship_graph(_df_corpus, _df_refs, min_shared=s_thresh)
    cocit_res = compute_cocitation_from_refs(_df_refs, min_cocit_w=w_thresh) if not _df_refs.empty else {}
    ref_cocit_res = build_ref_cocitation_graph(_df_refs, min_cit_k=k_thresh, min_cocit_w=w_thresh) if not _df_refs.empty else {}
    kw_res = build_keyword_cooccurrence_graph(_df_corpus, min_freq=kw_freq)
    auth_res = build_coauthorship_graph(_df_corpus)
    return paper_res, cocit_res, ref_cocit_res, kw_res, auth_res


paper_res, cocit_res, ref_cocit_res, kw_res, auth_res = compute_all_analyses(
    df_corpus, df_refs, min_shared_refs, min_cit_ref, min_cocit_edge, min_kw_freq
)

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
tab_crawl, tab_refs, tab_paper_graph, tab_cocit, tab_kw_auth, tab_export = st.tabs([
    "1. Deskriptif, Crawling & PDF",
    "2. Ekstraksi Referensi",
    "3. Kopling & Sitasi Langsung",
    "4. Ko-Sitasi & Klaster Louvain",
    "5. Ko-Kata Kunci & Ko-Penulisan",
    "6. Ekspor Data & Kueri",
])

# TAB 1: DESKRIPTIF, CRAWLING & PDF
with tab_crawl:
    st.subheader("Analisis Deskriptif Korpus & Log Pencarian")
    if not df_log.empty:
        st.dataframe(df_log, use_container_width=True, hide_index=True)

    col_c1, col_c2, col_c3 = st.columns(3)
    with col_c1:
        st.markdown("#### Tren Publikasi Artikel Korpus")
        yr_counts = df_corpus_filt["year"].dropna().astype(int).value_counts().sort_index()
        fig, ax = plt.subplots(figsize=(5.5, 3.8))
        yr_counts.plot(kind="bar", ax=ax, color="#2563EB", edgecolor="#1E293B")
        ax.set_xlabel("Tahun Publikasi")
        ax.set_ylabel("Jumlah Artikel")
        ax.grid(axis="y", linestyle="--", alpha=0.5)
        plt.tight_layout()
        st.pyplot(fig)

    with col_c2:
        st.markdown("#### Sebaran Tahun Referensi Dikutip")
        if not df_refs.empty and "ref_year" in df_refs.columns:
            ref_yrs = pd.to_numeric(df_refs["ref_year"], errors="coerce").dropna().astype(int)
            ref_yrs = ref_yrs[ref_yrs >= 2000]
            fig_ry, ax_ry = plt.subplots(figsize=(5.5, 3.8))
            ref_yrs.value_counts().sort_index().plot(kind="bar", ax=ax_ry, color="#F59E0B", edgecolor="#1E293B")
            ax_ry.set_xlabel("Tahun Terbit Referensi (>=2000)")
            ax_ry.set_ylabel("Frekuensi Dikutip")
            ax_ry.tick_params(axis="x", labelsize=7, rotation=45)
            ax_ry.grid(axis="y", linestyle="--", alpha=0.5)
            plt.tight_layout()
            st.pyplot(fig_ry)
            st.caption(f"Median tahun referensi: **{int(ref_yrs.median())}** (menunjukkan seberapa baru fondasi riset).")

    with col_c3:
        st.markdown("#### Sumber Database Artikel")
        src_counts = df_corpus_filt["source"].value_counts()
        fig2, ax2 = plt.subplots(figsize=(5.5, 3.8))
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
        height=350,
        hide_index=True,
    )

    col_pdf1, col_pdf2 = st.columns(2)
    with col_pdf1:
        st.markdown(f"#### PDF Berhasil Diunduh Otomatis ({len(df_berhasil)})")
        if not df_berhasil.empty:
            st.dataframe(df_berhasil, use_container_width=True, height=240, hide_index=True)
    with col_pdf2:
        st.markdown(f"#### Referensi Tidak Dapat Diunduh Otomatis ({len(df_gagal)})")
        if not df_gagal.empty:
            st.dataframe(
                df_gagal[["no", "title", "year", "alasan", "link"]],
                column_config={"link": st.column_config.LinkColumn("DOI Link")},
                use_container_width=True,
                height=240,
                hide_index=True,
            )

# TAB 2: EKSTRAKSI REFERENSI
with tab_refs:
    st.subheader("Ekstraksi Referensi dari PDF Lokal & OpenAlex API")

    sub1, sub2 = st.columns([1.2, 1])
    with sub1:
        st.markdown(f"#### Referensi Terekstrak dari File PDF Lokal ({len(df_pdf_refs)} butir)")
        if not df_pdf_refs.empty:
            pdf_counts = df_pdf_refs.groupby("pdf_file").size().reset_index(name="Jumlah_Referensi")
            st.dataframe(pdf_counts, use_container_width=True, height=200, hide_index=True)
            st.dataframe(df_pdf_refs.head(50), use_container_width=True, height=240, hide_index=True)

    with sub2:
        st.markdown("#### Uji Ekstraksi Referensi PDF Baru (Live)")
        uploaded_pdf = st.file_uploader("Unggah file PDF artikel ilmiah untuk diekstrak daftar referensinya:", type=["pdf"])
        if uploaded_pdf is not None:
            with st.spinner("Mengekstrak teks dan daftar referensi dari PDF..."):
                n_pages, extracted = extract_references_from_pdf_stream(uploaded_pdf, uploaded_pdf.name)
            st.success(f"Terbaca **{n_pages} halaman**, ditemukan **{len(extracted)} butir referensi**.")
            if extracted:
                st.dataframe(pd.DataFrame(extracted), use_container_width=True, height=320, hide_index=True)

    st.markdown("---")
    st.markdown(f"#### Tabel Relasi Studi–Referensi Terstruktur ({len(df_refs)} relasi)")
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
            height=340,
            hide_index=True,
        )

# TAB 3: KOPLING BIBLIOGRAFIS & SITASI LANGSUNG
with tab_paper_graph:
    st.subheader("Relasi 1 & 3: Sitasi Langsung & Kopling Bibliografis (Paper–Paper)")
    st.markdown(
        f"Menampilkan jaringan keterhubungan antar-paper yang berbagi minimal **$s = {min_shared_refs}$ referensi bersama**. "
        "Warna node menunjukkan **Klaster Louvain** (tema riset terkini), dan ukuran node proporsional terhadap **PageRank**."
    )

    G_p = paper_res["graph"]
    direct_edges = paper_res["direct_edges"]
    df_pstats = paper_res["df_stats"]
    mod_p = paper_res["modularity"]

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Node Paper Aktif", G_p.number_of_nodes())
    m2.metric("Edge Kopling (s >= {})".format(min_shared_refs), G_p.number_of_edges())
    m3.metric("Sitasi Langsung Internal", len(direct_edges))
    m4.metric("Klaster Louvain", paper_res["num_clusters"])
    m5.metric("Modularity", f"{mod_p:.4f}", delta="Jelas (>0.3)" if mod_p > 0.3 else "Moderat")

    if not df_pstats.empty:
        top_bridge_p = df_pstats.sort_values("Betweenness", ascending=False).iloc[0]
        st.markdown(f"""
        <div class="bridge-box">
            <b>🌉 Paper "Jembatan" Antar-Klaster (Betweenness Centrality Tertinggi):</b><br>
            <b>Paper #{int(top_bridge_p['No'])} ({top_bridge_p['Tahun']})</b> — {top_bridge_p['Judul']}
            (Klaster {int(top_bridge_p['Klaster'])}, Betweenness = <b>{top_bridge_p['Betweenness']:.5f}</b>, PageRank = <b>{top_bridge_p['PageRank']:.5f}</b>)
        </div>
        """, unsafe_allow_html=True)

    if direct_edges:
        with st.expander(f"Lihat {len(direct_edges)} Hubungan Sitasi Langsung Internal (Paper Korpus Mengutip Paper Korpus)"):
            info_map = paper_res["paper_info"]
            for u, v in direct_edges:
                st.write(f"- **Paper #{u} ({info_map[u]['year']})** *{info_map[u]['title']}* ➡️ mengutip ➡️ **Paper #{v} ({info_map[v]['year']})** *{info_map[v]['title']}*")

    paper_html = build_paper_visjs(paper_res, physics=physics_on)
    components.html(paper_html, height=580, scrolling=False)

    st.markdown("#### Peringkat Paper (Klaster Louvain, Betweenness & PageRank)")
    st.dataframe(df_pstats, use_container_width=True, height=340, hide_index=True)

# TAB 4: KO-SITASI & KLASTER LOUVAIN
with tab_cocit:
    st.subheader("Relasi 2: Analisis Ko-Sitasi Jurnal & Paper Referensi (Klaster Louvain)")

    if not df_jrank.empty:
        mod_j = cocit_res.get("modularity", 0.0)
        top_bridge_j = df_jrank.sort_values("Betweenness", ascending=False).iloc[0]

        st.markdown(f"""
        <div class="highlight-box">
            <b>🏆 Hasil Utama Ko-Sitasi Jurnal (Ambang w ≥ {min_cocit_edge}):</b><br>
            • <b>Sumber Publikasi (Semua Tipe) Tertinggi:</b> <b>{top_venue_name}</b> (Bobot Ko-Sitasi = <b>{top_venue_score}</b>, Sitasi = <b>{int(df_jrank.iloc[0]['Total_Sitasi'])}</b>)<br>
            • <b>Jurnal Ilmiah Murni (Peer-Reviewed Journal) Tertinggi:</b> <b>{top_pure_name}</b> (Bobot Ko-Sitasi = <b>{top_pure_score}</b>, Sitasi = <b>{int(df_pure_j.iloc[0]['Total_Sitasi']) if not df_pure_j.empty else 0}</b>)<br>
            • <b>Jembatan Antar-Klaster (Betweenness Tertinggi):</b> <b>{top_bridge_j['Nama_Jurnal_Venue']}</b> (Betweenness = <b>{top_bridge_j['Betweenness']:.5f}</b>) | <b>Modularity Louvain:</b> <b>{mod_j:.4f}</b> ({cocit_res['num_clusters']} klaster)
        </div>
        """, unsafe_allow_html=True)

        st.markdown("#### 4A. Graf Ko-Sitasi Jurnal / Venue")
        journal_html = build_journal_visjs(
            cocit_res,
            top_n=top_n_journals,
            color_by=journal_color_mode,
            physics=physics_on,
        )
        components.html(journal_html, height=580, scrolling=False)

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
            if not df_pure_j.empty:
                top12_p = df_pure_j.head(12).iloc[::-1]
                fig_j2, ax_j2 = plt.subplots(figsize=(7, 5))
                labels2 = [s if len(s) <= 38 else s[:35] + "..." for s in top12_p["Nama_Jurnal_Venue"]]
                ax_j2.barh(labels2, top12_p["Total_Bobot_Kositasi"], color="#16A34A", edgecolor="#1E293B")
                ax_j2.set_xlabel("Total Bobot Ko-Sitasi")
                ax_j2.grid(axis="x", linestyle="--", alpha=0.5)
                plt.tight_layout()
                st.pyplot(fig_j2)

        df_rank_filt = df_jrank.copy()
        if "journal" in journal_type_filter:
            df_rank_filt = df_rank_filt[df_rank_filt["Tipe_Sumber"] == "journal"]
        elif "conference" in journal_type_filter:
            df_rank_filt = df_rank_filt[df_rank_filt["Tipe_Sumber"] == "conference"]
        elif "repository" in journal_type_filter:
            df_rank_filt = df_rank_filt[df_rank_filt["Tipe_Sumber"] == "repository"]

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
                "Betweenness": st.column_config.NumberColumn("Betweenness", format="%.5f"),
                "PageRank": st.column_config.NumberColumn("PageRank", format="%.5f"),
            },
            use_container_width=True,
            height=340,
            hide_index=True,
        )

        st.markdown("---")
        st.markdown(f"#### 4B. Graf Ko-Sitasi Paper Referensi & Penamaan Klaster (k ≥ {min_cit_ref}, w ≥ {min_cocit_edge})")
        df_ref_nodes = ref_cocit_res.get("df_nodes", pd.DataFrame())
        r1, r2, r3, r4 = st.columns(4)
        r1.metric("Referensi Memenuhi Ambang", len(df_ref_nodes))
        r2.metric("Edge Ko-Sitasi Referensi", ref_cocit_res["graph"].number_of_edges())
        r3.metric("Klaster Louvain Referensi", ref_cocit_res["num_clusters"])
        r4.metric("Modularity Referensi", f"{ref_cocit_res['modularity']:.4f}", delta="Jelas (>0.3)" if ref_cocit_res["modularity"] > 0.3 else "Moderat")

        if not df_ref_nodes.empty:
            ref_html = build_ref_cocit_visjs(ref_cocit_res, max_nodes=35, physics=physics_on)
            components.html(ref_html, height=580, scrolling=False)

            col_rc1, col_rc2 = st.columns([1.2, 1])
            with col_rc1:
                st.markdown("##### Top Anggota per Klaster Louvain (untuk Penamaan Tema)")
                cluster_summaries = []
                for cid, grp in df_ref_nodes.groupby("Klaster"):
                    top_members = grp.head(5)["Judul_Referensi"].tolist()
                    cluster_summaries.append({
                        "Klaster": int(cid),
                        "Jumlah_Anggota": len(grp),
                        "Top_5_Karya_Kunci": " | ".join(t[:50] for t in top_members),
                    })
                st.dataframe(pd.DataFrame(cluster_summaries), use_container_width=True, hide_index=True)

            with col_rc2:
                st.markdown("##### Top Pasangan Jurnal Berko-Sitasi")
                st.dataframe(cocit_res["df_pairs"].head(15), use_container_width=True, height=260, hide_index=True)

            st.markdown("##### Daftar Lengkap Referensi Ko-Sitasi (dengan Klaster & Betweenness)")
            st.dataframe(df_ref_nodes.drop(columns=["ref_id"]), use_container_width=True, height=320, hide_index=True)

# TAB 5: KO-KATA KUNCI & KO-PENULISAN (RELASI 4 & 5)
with tab_kw_auth:
    st.subheader("Relasi 4 & 5: Jaringan Ko-Kata Kunci dan Ko-Penulisan")

    col_k1, col_k2 = st.columns(2)
    with col_k1:
        st.markdown(f"#### Relasi 4: Ko-Kata Kunci (Min. Kemunculan ≥ {min_kw_freq})")
        df_kw = kw_res.get("df_kw", pd.DataFrame())
        k_m1, k_m2, k_m3 = st.columns(3)
        k_m1.metric("Kata Kunci", len(df_kw))
        k_m2.metric("Klaster Louvain", kw_res["num_clusters"])
        k_m3.metric("Modularity", f"{kw_res['modularity']:.4f}")
        if not df_kw.empty:
            kw_size = {r["Kata_Kunci"]: r["Kemunculan"] for _, r in df_kw.iterrows()}
            kw_html = build_simple_visjs(kw_res, size_dict=kw_size, physics=physics_on)
            components.html(kw_html, height=550, scrolling=False)
            st.caption("Rata-rata tahun terbit membantu melihat topik yang sedang naik daun.")
            st.dataframe(df_kw, use_container_width=True, height=300, hide_index=True)

    with col_k2:
        st.markdown("#### Relasi 5: Jaringan Ko-Penulisan (Kolaborasi Penulis)")
        df_auth = auth_res.get("df_auth", pd.DataFrame())
        a_m1, a_m2, a_m3 = st.columns(3)
        a_m1.metric("Penulis Berkolaborasi", len(df_auth))
        a_m2.metric("Klaster Kolaborasi", auth_res["num_clusters"])
        a_m3.metric("Modularity", f"{auth_res['modularity']:.4f}")
        if not df_auth.empty:
            auth_size = {r["Penulis"]: r["Jumlah_Rekan_Kolaborasi"] for _, r in df_auth.iterrows()}
            auth_html = build_simple_visjs(auth_res, size_dict=auth_size, physics=physics_on)
            components.html(auth_html, height=550, scrolling=False)
            st.caption("Menunjukkan kelompok riset yang berkolaborasi menulis paper bersama.")
            st.dataframe(df_auth, use_container_width=True, height=300, hide_index=True)

# TAB 6: EKSPOR DATA & KUERI
with tab_export:
    st.subheader("Unduh Dataset Hasil Crawling & Analisis Bibliometrik")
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
