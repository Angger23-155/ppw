# Pencarian dan Penambangan Web (PPW)

Repository ini berisi kumpulan project, praktikum, web statis (**Jupyter Book**), dan aplikasi **Multi-Page Streamlit** untuk matakuliah **Pencarian dan Penambangan Web (PPW)** oleh **Angger Maulana Effendi (NIM: 230411100155)** — Program Studi Teknik Informatika.

---

## 📌 Ringkasan Isi Repository

Repository ini mencakup 3 bagian utama:

### 1. `ppw/` — Jupyter Book Materi Praktikum & Portal Aplikasi Multi-Page Streamlit
Folder utama yang menyimpan seluruh notebook perkuliahan, dataset hasil eksperimen, serta aplikasi web interaktif yang dibungkus dengan **Docker**.

* **Web Statis GitHub Pages (Jupyter Book):**  
  Dikonfigurasi melalui `ppw/_config.yml` dan `ppw/_toc.yml`, serta otomatis dibangun oleh GitHub Actions (`.github/workflows/build-deploy.yml`) ke branch `gh-pages`. Berisi modul:
  * Pengantar Web Mining (`pengantarwebmining.ipynb`)
  * Crawling Data Berita & Preprocessing Teks (`crawlingdata.ipynb`, `preprocessing.ipynb`)
  * Pemodelan Fitur TF-IDF, Skip-gram Word2Vec & Klasifikasi Berita Naive Bayes (`Skipgram.ipynb`, `klasifikasi.ipynb`)
  * Analisis Graf & PageRank (`graf.ipynb`, `crawling_pagerank.ipynb`)
  * Crawling SLR Scopus/WoS & Analisis Ko-Sitasi Jurnal (`crawling_slr.ipynb`, `analisis_kositasi_slr.ipynb`)

* **Portal Aplikasi Multi-Page Streamlit (`ppw/app.py`):**  
  Menggabungkan 2 project utama ke dalam satu aplikasi Streamlit pada port **`9001`** (saat dideploy via Docker Compose):
  1. **📚 Analisis Bibliometrik Berbasis Graf & Ko-Sitasi Jurnal (`ppw/app_kositasi.py`, `ppw/slr_analyzer.py`)**  
     * Topik Systematic Literature Review (SLR): *Sistem Pencarian Lokasi Berbasis Bahasa Alami pada Google Maps Menggunakan Sentence-BERT dengan Integrasi Vektor Spasial dan Citra Satelit (2021–2026)*.
     * Crawling metadata artikel dari **Scopus** & **Web of Science (WoS)** (`slr_fetch.py`, `kueri_baru.py`), deduplikasi, pelengkapan abstrak via OpenAlex & Semantic Scholar (`hasil_slr/hasil_gabungan.csv`), serta unduhan PDF open-access (`download_pdf.py`, `pdf_downloads/`).
     * Ekstraksi daftar referensi langsung dari file PDF (`pypdf`) maupun OpenAlex API (`hasil_slr/ekstraksi_referensi.csv`).
     * Analisis 5 relasi bibliometrik: **Sitasi Langsung**, **Ko-Sitasi** (jurnal & referensi), **Kopling Bibliografis** (paper–paper), **Ko-Kata Kunci**, dan **Ko-Penulisan**.
     * Deteksi klaster **Louvain**, nilai **Modularity**, **Betweenness Centrality** (node jembatan antar-klaster), **PageRank**, serta visualisasi graf interaktif **Vis.js**.
  2. **🕸️ Web Crawling & Analisis Algoritma PageRank (`ppw/app_pagerank.py`, `ppw/crawler.py`, `ppw/pagerank.py`, `ppw/visualizer.py`)**  
     * Crawling tautan hyperlink (`<a href>`) secara rekursif dengan normalisasi URL.
     * Perhitungan **PageRank** *Power Iteration* mandiri (termasuk penanganan *dangling nodes*), uji konvergensi L1-norm, validasi terhadap `NetworkX`, dan graf jaringan interaktif **Vis.js**.
  3. **📰 TextRank Ekstraksi & Graf Antar-Kalimat Berita Detik.com (`ppw/app_textrank.py`, `ppw/textrank_analyzer.py`, `ppw/textrank.ipynb`)**  
     * Menggunakan 200 artikel berita Detik.com (`data_berita_sport_finance.csv`).
     * Pemecahan kalimat dokumen, representasi **Sentence Embedding** (TF-IDF + LSA 50 dimensi), perhitungan matriks **Cosine Similarity**, dan filterisasi graf antar-kalimat (**skor similarity `< 0.5` dihilangkan**).
     * Perhitungan skor **TextRank** (*Weighted PageRank*), ringkasan ekstraktif Top-K, serta graf kalimat interaktif **Vis.js**.

* **Arsip Aplikasi Klasifikasi Berita UTS (`ppw/app_uts_klasifikasi.py`):**  
  Aplikasi klasifikasi artikel berita (Sport vs Finance) menggunakan model Naive Bayes dengan fitur TF-IDF dan Skip-gram (`model_tfidf_nb.pkl`, `model_skipgram_nb.pkl`).

### 2. `mytugaswebmining/` — Kerangka Crawler Berbasis Scrapy
Berisi struktur project dasar **Scrapy** untuk latihan web scraping terstruktur (`scrapy.cfg`, `items.py`, `middlewares.py`, `pipelines.py`, `settings.py`, dan folder `spiders/`).

### 3. `.github/workflows/` & `.devcontainer/`
* **`.github/workflows/build-deploy.yml`:** Pipeline CI/CD otomatis yang menjalankan `jupyter-book build ppw/` dan mempublikasikannya ke branch `gh-pages` setiap ada `push` ke branch `main`.
* **`.devcontainer/devcontainer.json`:** Konfigurasi lingkungan pengembangan berbasis container (*Dev Container*).

---

## 📂 Struktur Direktori Repository

```text
.
├── README.md                        # Dokumentasi utama repository
├── .github/
│   └── workflows/
│       └── build-deploy.yml         # CI/CD build & deploy Jupyter Book ke GitHub Pages
├── .devcontainer/
│   └── devcontainer.json            # Konfigurasi Dev Container
├── mytugaswebmining/                # Project kerangka dasar Scrapy
│   ├── scrapy.cfg
│   └── mytugaswebmining/
└── ppw/                             # Folder utama Jupyter Book & Aplikasi Streamlit/Docker
    ├── app.py                       # Router Multi-Page Streamlit utama
    ├── app_kositasi.py              # Halaman Analisis Ko-Sitasi Jurnal & SLR
    ├── app_pagerank.py              # Halaman Web Crawling & PageRank
    ├── app_textrank.py              # Halaman TextRank Ekstraksi & Graf Kalimat Berita
    ├── app_uts_klasifikasi.py       # Arsip aplikasi klasifikasi berita UTS
    ├── slr_analyzer.py              # Modul ekstraksi PDF, graf bibliometrik, Louvain & Vis.js
    ├── textrank_analyzer.py         # Modul pemecahan kalimat, LSA embedding, Cosine Similarity & TextRank
    ├── crawler.py                   # Modul crawler hyperlink website
    ├── pagerank.py                  # Modul algoritma PageRank Power Iteration
    ├── visualizer.py                # Generator graf Vis.js untuk PageRank
    ├── slr_fetch.py                 # Skrip crawling Scopus, WoS & ScienceDirect
    ├── kueri_baru.py                # Kueri pencarian Boolean SLR
    ├── download_pdf.py              # Skrip pengunduh PDF open-access + log gagal download
    ├── crawling_slr.ipynb           # Notebook crawling & download PDF
    ├── analisis_kositasi_slr.ipynb  # Notebook ekstraksi referensi & analisis ko-sitasi
    ├── hasil_slr/                   # Dataset hasil crawling, referensi & peringkat ko-sitasi (.csv/.ris)
    ├── pdf_downloads/               # Log PDF berhasil & gagal diunduh (.csv)
    ├── nodes_pagerank.csv           # Data node graf PageRank
    ├── edges_pagerank.csv           # Data edge hyperlink PageRank
    ├── Dockerfile                   # Konfigurasi build Docker image (Streamlit port 8501)
    ├── docker-compose.yml           # Konfigurasi deploy container (port host 9001)
    ├── .dockerignore                # Pengecualian file saat build Docker
    ├── requirements.txt             # Daftar pustaka Python untuk deployment
    ├── _config.yml                  # Konfigurasi Jupyter Book
    └── _toc.yml                     # Daftar isi Jupyter Book
```

---

## 🚀 Cara Menjalankan Aplikasi

### Opsi 1: Menggunakan Docker Compose (Untuk Deploy Server Lab)
1. Clone repository dan masuk ke subfolder aplikasi `ppw`:
   ```bash
   git clone https://github.com/Angger23-155/ppw.git
   cd ppw/ppw
   ```
2. Build image dan jalankan container:
   ```bash
   docker compose up -d --build
   ```
3. Buka aplikasi di browser melalui:
   ```text
   http://localhost:9001
   ```
   *(atau `http://<IP-SERVER>:9001` apabila dideploy di server lab)*
4. Menghentikan container:
   ```bash
   docker compose down
   ```

### Opsi 2: Menjalankan Secara Lokal dengan Python / Streamlit
1. Masuk ke folder `ppw` dan install dependensi:
   ```bash
   cd ppw
   pip install -r requirements.txt
   ```
2. Jalankan aplikasi Streamlit:
   ```bash
   streamlit run app.py
   ```
3. Akses tautan lokal yang tampil di terminal (umumnya `http://localhost:8501`).

---

## ⚙️ Catatan Crawling Ulang (Opsional)
Seluruh hasil crawling dan ekstraksi referensi sudah tersimpan di `ppw/hasil_slr/`, sehingga dashboard langsung siap dipakai tanpa API key. Jika ingin menjalankan crawling ulang melalui `ppw/crawling_slr.ipynb` atau `ppw/slr_fetch.py`, pasang API key melalui environment variable:
```powershell
$env:SCOPUS_API_KEY = "API_KEY_ELSEVIER_ANDA"
$env:WOS_API_KEY = "API_KEY_WOS_ANDA"
```
