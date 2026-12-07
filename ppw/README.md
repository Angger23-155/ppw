# Pencarian dan Penambangan Web (PPW)

Repository ini berisi kumpulan project dan praktikum matakuliah **Pencarian dan Penambangan Web (PPW)** oleh **Angger Maulana Effendi (NIM: 230411100155)** — Program Studi Teknik Informatika.

Seluruh project utama dibungkus ke dalam **Portal Multi-Page Streamlit** (`app.py`) dan siap dijalankan secara lokal maupun dideploy menggunakan **Docker & Docker Compose** pada port **`9001`**.

---

## 📌 Project Utama di Portal Streamlit (`app.py`)

### 1. 📚 Analisis Bibliometrik Berbasis Graf & Ko-Sitasi Jurnal (`app_kositasi.py`)
Topik kajian Systematic Literature Review (SLR): **Penerapan Extractive Text Summarization Berbasis Sentence-BERT pada Artikel Berita Sepakbola (2019–2026)**.
* **Crawling & Deduplikasi Metadata (`crawling_slr.ipynb`, `slr_fetch.py`, `kueri_baru.py`):** Pengumpulan artikel ilmiah dari API resmi **Scopus** dan **Web of Science (WoS)**, penghapusan duplikat, serta pelengkapan abstrak via OpenAlex & Semantic Scholar (`hasil_slr/hasil_gabungan.csv`).
* **Download & Ekstraksi Referensi (`download_pdf.py`, `slr_analyzer.py`, `analisis_kositasi_slr.ipynb`):** Unduhan PDF open-access (`pdf_downloads/`) beserta catatan referensi yang tidak dapat diunduh, diikuti ekstraksi daftar pustaka langsung dari file PDF (`pypdf`) dan metadata sitasi terstruktur via OpenAlex API (`hasil_slr/ekstraksi_referensi.csv`).
* **5 Relasi Analisis Bibliometrik & Metrik Graf:**
  1. **Sitasi Langsung (*Direct Citation*)** antar-artikel korpus.
  2. **Ko-Sitasi (*Co-Citation*)** untuk memetakan jurnal/venue dan paper referensi yang paling sering dikutip bersama (`hasil_slr/peringkat_kositasi_jurnal.csv`).
  3. **Kopling Bibliografis (*Bibliographic Coupling*)** hubungan paper-dengan-paper berdasarkan kesamaan referensi.
  4. **Ko-Kata Kunci (*Co-Occurrence*)** dengan penyatuan sinonim dan rata-rata tahun terbit.
  5. **Ko-Penulisan (*Co-Authorship*)** jaringan kolaborasi antar-penulis.
* **Deteksi Klaster & Metrik Jaringan:** Algoritma klasterisasi **Louvain**, nilai **Modularity**, **Betweenness Centrality** (node jembatan antar-klaster), **PageRank**, **Density**, pengaturan ambang batas (*threshold* $s, k, w$), serta visualisasi jaringan interaktif (**Vis.js**).

### 2. 🕸️ Web Crawling & Analisis Algoritma PageRank (`app_pagerank.py`)
* **Recursive Web Crawler (`crawler.py`):** Penelusuran tautan hyperlink (`<a href>`) secara rekursif beserta normalisasi URL.
* **Perhitungan PageRank (`pagerank.py`):** Implementasi *Power Iteration* mandiri (termasuk penanganan *dangling nodes*), uji konvergensi L1-norm, dan validasi matematis terhadap `NetworkX`.
* **Visualisasi Topologi Web (`visualizer.py`):** Graf interaktif struktur hyperlink menggunakan Vis.js dengan penandaan ukuran node berdasarkan skor PageRank.

### 3. 📖 Arsip Materi & Tugas Lainnya (Jupyter Book)
Notebook perkuliahan terstruktur dalam `_toc.yml` dan `_config.yml`:
* Pengantar Web Mining (`pengantarwebmining.ipynb`)
* Crawling Data Berita & Preprocessing Teks (`crawlingdata.ipynb`, `preprocessing.ipynb`)
* Pemodelan Fitur TF-IDF, Skip-gram Word2Vec & Klasifikasi Berita Naive Bayes (`Skipgram.ipynb`, `klasifikasi.ipynb`, `app_uts_klasifikasi.py`)
* Analisis Graf & PageRank (`graf.ipynb`, `crawling_pagerank.ipynb`)

---

## 📂 Struktur Repository

```text
ppw/
├── app.py                      # Router Multi-Page Streamlit utama
├── app_kositasi.py             # Dashboard Analisis Ko-Sitasi Jurnal & SLR
├── app_pagerank.py             # Dashboard Web Crawling & PageRank
├── slr_analyzer.py             # Modul ekstraksi PDF, graf bibliometrik, Louvain & Vis.js
├── crawler.py                  # Modul crawler hyperlink website
├── pagerank.py                 # Modul algoritma PageRank Power Iteration
├── visualizer.py               # Generator graf Vis.js untuk PageRank
├── slr_fetch.py                # Skrip crawling Scopus, WoS & ScienceDirect
├── kueri_baru.py               # Kueri pencarian Boolean SLR
├── download_pdf.py             # Skrip pengunduh PDF open-access + log gagal download
├── crawling_slr.ipynb          # Notebook proses crawling & unduh PDF
├── analisis_kositasi_slr.ipynb # Notebook ekstraksi referensi & analisis ko-sitasi
├── hasil_slr/                  # Dataset hasil crawling, ekstraksi referensi & ko-sitasi (.csv/.ris)
├── pdf_downloads/              # Log PDF berhasil & gagal diunduh (.csv)
├── nodes_pagerank.csv          # Data node hasil crawling PageRank
├── edges_pagerank.csv          # Data edge hyperlink untuk PageRank
├── Dockerfile                  # Konfigurasi build Docker image (Streamlit port 8501)
├── docker-compose.yml          # Konfigurasi deploy container pada port host 9001
├── .dockerignore               # Daftar file yang dikecualikan saat build Docker
├── requirements.txt            # Daftar pustaka Python untuk deployment
├── _config.yml                 # Konfigurasi Jupyter Book
└── _toc.yml                    # Daftar isi Jupyter Book
```

---

## 🚀 Cara Menjalankan Aplikasi

### Opsi 1: Menggunakan Docker Compose (Rekomendasi untuk Server Lab)
1. Clone repository dan masuk ke folder project:
   ```bash
   git clone https://github.com/Angger23-155/ppw.git
   cd ppw
   ```
2. Build image dan jalankan container di background:
   ```bash
   docker compose up -d --build
   ```
3. Akses aplikasi di browser melalui:
   ```text
   http://localhost:9001
   ```
   *(atau `http://<IP-SERVER>:9001` jika diakses dari server lab)*
4. Untuk menghentikan container:
   ```bash
   docker compose down
   ```

### Opsi 2: Menjalankan Secara Lokal dengan Python / Streamlit
1. Install dependensi yang dibutuhkan:
   ```bash
   pip install -r requirements.txt
   ```
2. Jalankan aplikasi Streamlit:
   ```bash
   streamlit run app.py
   ```
3. Buka tautan lokal yang tampil di terminal (umumnya `http://localhost:8501`).

---

## ⚙️ Catatan Crawling Ulang (Opsional)
Data hasil crawling dan ekstraksi referensi sudah tersedia di folder `hasil_slr/` sehingga dashboard dapat langsung digunakan tanpa API key. Jika ingin menjalankan ulang crawling di `crawling_slr.ipynb` atau `slr_fetch.py`, siapkan API key melalui environment variable:
```powershell
$env:SCOPUS_API_KEY = "API_KEY_ELSEVIER_ANDA"
$env:WOS_API_KEY = "API_KEY_WOS_ANDA"
```
