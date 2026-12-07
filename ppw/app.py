import streamlit as st

st.set_page_config(
    page_title="Portal Project PPW — Ko-Sitasi Jurnal & PageRank",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

page_kositasi = st.Page(
    "app_kositasi.py",
    title="Analisis Ko-Sitasi Jurnal",
    icon="📚",
    default=True,
)

page_pagerank = st.Page(
    "app_pagerank.py",
    title="Web Crawling & PageRank",
    icon="🕸️",
)

pg = st.navigation({"Project PPW": [page_kositasi, page_pagerank]})
pg.run()
