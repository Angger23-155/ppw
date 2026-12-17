import json
import math
import re
from collections import Counter
from typing import Any, Dict, List

import networkx as nx
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import svds


INDONESIAN_STOPWORDS = {
    "ada", "adalah", "adanya", "agar", "akan", "aku", "amat", "anda", "antar", "antara",
    "apa", "apakah", "apalagi", "atau", "atas", "bagaimana", "bagi", "bahkan", "bahwa",
    "baik", "bakal", "banyak", "baru", "bawah", "beberapa", "begini", "begitu", "belum",
    "benar", "berapa", "berbagai", "berdasarkan", "berikut", "bersama", "besar", "bila",
    "bisa", "boleh", "buat", "bukan", "bulan", "cara", "cukup", "dalam", "dan", "dapat",
    "dari", "daripada", "datang", "demi", "demikian", "dengan", "depan", "di", "dia",
    "dibuat", "didapat", "digunakan", "dikatakan", "dilakukan", "dimana", "dinilai",
    "dipastikan", "diperkirakan", "disebut", "disampaikan", "dkk", "dll", "dulu",
    "empat", "enggak", "gak", "guna", "hal", "hanya", "hari", "harus", "hendak", "hingga",
    "ia", "ialah", "ibu", "ikut", "ingat", "ingin", "ini", "itu", "jadi", "jalan", "jangan",
    "jelas", "jelasnya", "jika", "juga", "jumlah", "juta", "kali", "kami", "kamis", "kapan",
    "karena", "kata", "katanya", "ke", "kecil", "kedua", "keluar", "kembali", "kemudian",
    "kenapa", "kepada", "ketika", "khusus", "kini", "kira", "kita", "kok", "kurang", "lagi",
    "lain", "lainnya", "lalu", "lama", "lanjut", "lanjutnya", "lebih", "lewat", "lima",
    "luar", "maaf", "maka", "makin", "malah", "mampu", "mana", "masa", "masih", "masing",
    "masuk", "mau", "maupun", "melalui", "melihat", "memang", "memberi", "memberikan",
    "membuat", "memiliki", "meminta", "mempunyai", "menurut", "menjadi", "menjelaskan",
    "menyebut", "menyebutkan", "menyatakan", "mereka", "merupakan", "meski", "meskipun",
    "miliar", "milik", "misal", "misalnya", "mulai", "mungkin", "naik", "namun", "nanti",
    "nggak", "nilai", "oleh", "orang", "pada", "padahal", "paling", "panjang", "para",
    "pasti", "pastinya", "per", "perlu", "pernah", "pertama", "pihak", "poin", "pula",
    "pun", "punya", "rabu", "rata", "resmi", "ribu", "rupiah", "saat", "sabtu", "saja",
    "salah", "sama", "sambil", "sampai", "sana", "sangat", "satu", "saya", "sebab",
    "sebagai", "sebagian", "sebanyak", "sebelum", "sebelumnya", "sebenarnya", "sebesar",
    "secara", "sedang", "sedangkan", "sedikit", "segera", "sehingga", "sejak", "sejumlah",
    "sekali", "sekarang", "sekitar", "selain", "selalu", "selama", "selasa", "seluruh",
    "semakin", "sementara", "sempat", "semua", "sendiri", "senin", "seorang", "seperti",
    "sering", "serta", "sesuai", "setelah", "setiap", "siap", "siapa", "sini", "situ",
    "soal", "suatu", "sudah", "sumber", "supaya", "tahun", "tak", "tampak", "tanpa",
    "tapi", "tegas", "tegasnya", "telah", "tempat", "tengah", "tentang", "tentu", "tepat",
    "terakhir", "terjadi", "terkait", "terlalu", "termasuk", "tersebut", "terhadap",
    "tetap", "tetapi", "tidak", "tiga", "tinggi", "triliun", "tsb", "turut", "tutup",
    "tutupnya", "ucap", "ujar", "ujarnya", "umum", "untuk", "usai", "waktu", "walau",
    "walaupun", "warga", "ya", "yaitu", "yakni", "yang", "yg", "dgn", "dr", "thn", "spt",
}


def split_into_sentences(text: str) -> List[str]:
    """Pecah teks dokumen berita menjadi daftar kalimat bersih."""
    if not isinstance(text, str) or not text.strip():
        return []

    cleaned_text = re.sub(r"\([a-z]{2,5}/[a-z]{2,5}\)\s*$", "", text.strip(), flags=re.I)
    raw_lines = [ln.strip() for ln in cleaned_text.splitlines() if ln.strip()]

    sentences: List[str] = []
    for ln in raw_lines:
        # Lindungi singkatan umum agar titik singkatan tidak memecah kalimat
        protected = re.sub(
            r"\b(Moh|Muh|Dr|Prof|Ir|Ny|Tn|Bp|Bpk|Rp|PT|CV|No|Jl|H|Hj)\.\s+",
            r"\1<DOT> ",
            ln,
        )
        parts = re.split(r'(?<=[.!?])\s+(?=[A-Z""\'\(])', protected)
        for p in parts:
            p = p.replace("<DOT>", ".")
            p = re.sub(r"\s+", " ", p).strip()
            if len(p.split()) >= 4:
                sentences.append(p)
    return sentences


def tokenize_for_embedding(sentence: str) -> List[str]:
    """Tokenisasi kalimat berita (unigram bersih + bigram) untuk representasi embedding."""
    s = re.sub(r"[^a-zA-Z0-9\s]", " ", sentence.lower())
    toks = [w for w in s.split() if len(w) > 2 and w not in INDONESIAN_STOPWORDS and not w.isdigit()]
    bigrams = [f"{toks[i]}_{toks[i + 1]}" for i in range(len(toks) - 1)]
    return toks + bigrams


class LSASentenceEmbedder:
    """Encoder kalimat efisien untuk dokumen berita berbasis TF-IDF + Latent Semantic Analysis (SVD)."""

    def __init__(self, n_components: int = 50, min_df: int = 2, seed: int = 42):
        self.n_components = n_components
        self.min_df = min_df
        self.seed = seed
        self.vocab: Dict[str, int] = {}
        self.idf: np.ndarray = np.array([], dtype=np.float64)
        self.components: np.ndarray = np.array([], dtype=np.float64)
        self.singular_values: np.ndarray = np.array([], dtype=np.float64)
        self.total_corpus_sentences: int = 0
        self.actual_dim: int = 0

    def fit(self, corpus_texts: List[str], n_components: int = None) -> "LSASentenceEmbedder":
        """Latih ruang vektor semantik LSA di atas seluruh kalimat dokumen berita."""
        if n_components is not None:
            self.n_components = n_components

        corpus_sents = [
            s for txt in corpus_texts if isinstance(txt, str) for s in split_into_sentences(txt)
        ]
        self.total_corpus_sentences = len(corpus_sents)
        if self.total_corpus_sentences == 0:
            raise ValueError("Korpus tidak memiliki kalimat yang valid untuk dilatih.")

        df_counts: Counter = Counter()
        tokenized_corpus: List[List[str]] = []
        for s in corpus_sents:
            toks = tokenize_for_embedding(s)
            tokenized_corpus.append(toks)
            for w in set(toks):
                df_counts[w] += 1

        effective_min_df = self.min_df if self.total_corpus_sentences >= 20 else 1
        kept_words = [w for w, c in sorted(df_counts.items()) if c >= effective_min_df]
        if not kept_words:
            kept_words = sorted(df_counts.keys())

        self.vocab = {w: i for i, w in enumerate(kept_words)}
        n_docs = self.total_corpus_sentences
        self.idf = np.array(
            [math.log((1.0 + n_docs) / (1.0 + df_counts[w])) + 1.0 for w in kept_words],
            dtype=np.float64,
        )

        rows, cols, vals = [], [], []
        for r_idx, toks in enumerate(tokenized_corpus):
            cnt = Counter(w for w in toks if w in self.vocab)
            if not cnt:
                continue
            vec = {self.vocab[w]: c * self.idf[self.vocab[w]] for w, c in cnt.items()}
            norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
            for c_idx, v in vec.items():
                rows.append(r_idx)
                cols.append(c_idx)
                vals.append(v / norm)

        X = csr_matrix((vals, (rows, cols)), shape=(n_docs, len(self.vocab)))
        max_k = min(X.shape) - 1
        k_dim = max(2, min(self.n_components, max_k))

        rng = np.random.default_rng(self.seed)
        v0 = rng.standard_normal(min(X.shape))
        _, s_vals, vt = svds(X, k=k_dim, v0=v0)

        order = np.argsort(s_vals)[::-1]
        self.singular_values = s_vals[order]
        vt = vt[order]
        for i in range(vt.shape[0]):
            if vt[i, np.argmax(np.abs(vt[i]))] < 0:
                vt[i] *= -1

        self.components = vt
        self.actual_dim = k_dim
        return self

    def transform(self, sentences: List[str]) -> np.ndarray:
        """Ubah daftar kalimat menjadi matriks dense embedding ter-normalisasi L2."""
        if not sentences:
            return np.zeros((0, max(self.actual_dim, 1)), dtype=np.float64)

        r_l, c_l, v_l = [], [], []
        for r_i, s in enumerate(sentences):
            cnt = Counter(w for w in tokenize_for_embedding(s) if w in self.vocab)
            if not cnt:
                continue
            vec = {self.vocab[w]: c * self.idf[self.vocab[w]] for w, c in cnt.items()}
            norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
            for c_i, v in vec.items():
                r_l.append(r_i)
                c_l.append(c_i)
                v_l.append(v / norm)

        M = csr_matrix((v_l, (r_l, c_l)), shape=(len(sentences), len(self.vocab)))
        dense = M @ self.components.T
        norms = np.linalg.norm(dense, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return dense / norms


def analyze_document_textrank(
    text: str,
    embedder: LSASentenceEmbedder,
    threshold: float = 0.5,
    damping: float = 0.85,
    top_k: int = 3,
) -> Dict[str, Any]:
    """
    Pipeline lengkap TextRank dokumen berita:
    1. Pemecahan kalimat
    2. Sentence embedding (LSA)
    3. Perhitungan matriks Cosine Similarity antar-kalimat
    4. Konstruksi graf & filterisasi edge (similarity < threshold dihilangkan)
    5. Perhitungan skor TextRank (weighted PageRank) & ekstraksi ringkasan
    """
    sentences = split_into_sentences(text)
    n = len(sentences)
    if n == 0:
        raise ValueError("Teks dokumen terlalu pendek atau tidak mengandung kalimat yang valid (minimal 4 kata/kalimat).")

    embeddings = embedder.transform(sentences)
    sim_matrix = np.clip(embeddings @ embeddings.T, -1.0, 1.0)
    np.fill_diagonal(sim_matrix, 1.0)

    filtered_sim_matrix = np.where(sim_matrix >= threshold, sim_matrix, 0.0)
    np.fill_diagonal(filtered_sim_matrix, 0.0)

    G_full = nx.Graph()
    G_filtered = nx.Graph()
    for i in range(n):
        node_lbl = f"S{i + 1}"
        G_full.add_node(node_lbl, index=i + 1, sentence=sentences[i])
        G_filtered.add_node(node_lbl, index=i + 1, sentence=sentences[i])

    kept_rows = []
    removed_rows = []
    for i in range(n):
        for j in range(i + 1, n):
            score = float(sim_matrix[i, j])
            src, dst = f"S{i + 1}", f"S{j + 1}"
            if score > 0:
                G_full.add_edge(src, dst, weight=score)
            pair_record = {
                "Kalimat_A": src,
                "Kalimat_B": dst,
                "Cosine_Similarity": round(score, 4),
                "Teks_A": sentences[i],
                "Teks_B": sentences[j],
            }
            if score >= threshold:
                G_filtered.add_edge(src, dst, weight=score)
                kept_rows.append(pair_record)
            else:
                removed_rows.append(pair_record)

    df_edges_kept = (
        pd.DataFrame(kept_rows).sort_values("Cosine_Similarity", ascending=False).reset_index(drop=True)
        if kept_rows
        else pd.DataFrame(columns=["Kalimat_A", "Kalimat_B", "Cosine_Similarity", "Teks_A", "Teks_B"])
    )
    df_edges_removed = (
        pd.DataFrame(removed_rows).sort_values("Cosine_Similarity", ascending=False).reset_index(drop=True)
        if removed_rows
        else pd.DataFrame(columns=["Kalimat_A", "Kalimat_B", "Cosine_Similarity", "Teks_A", "Teks_B"])
    )

    if G_filtered.number_of_edges() > 0:
        try:
            tr_scores = nx.pagerank(G_filtered, alpha=damping, weight="weight")
        except ModuleNotFoundError:
            tr_scores = nx.algorithms.link_analysis.pagerank_alg._pagerank_numpy(
                G_filtered, alpha=damping, weight="weight"
            )
    else:
        tr_scores = {f"S{i + 1}": (1.0 / n) for i in range(n)}

    deg_after = dict(G_filtered.degree())
    wdeg_after = dict(G_filtered.degree(weight="weight"))

    sent_rows = []
    for i in range(n):
        node_lbl = f"S{i + 1}"
        sent_rows.append({
            "ID": node_lbl,
            "Urutan": i + 1,
            "Kalimat": sentences[i],
            "Jumlah_Kata": len(sentences[i].split()),
            "Token_Bersih": ", ".join(tokenize_for_embedding(sentences[i])[:8]),
            "Degree_Terfilter": deg_after.get(node_lbl, 0),
            "Bobot_Total_Sim": round(float(wdeg_after.get(node_lbl, 0.0)), 4),
            "Skor_TextRank": round(float(tr_scores.get(node_lbl, 0.0)), 6),
        })

    df_sentences = pd.DataFrame(sent_rows)
    df_ranked = df_sentences.sort_values(
        ["Skor_TextRank", "Bobot_Total_Sim", "Urutan"], ascending=[False, False, True]
    ).reset_index(drop=True)
    df_ranked.insert(0, "Peringkat", range(1, len(df_ranked) + 1))

    top_k_eff = min(top_k, n)
    top_ids = set(df_ranked.head(top_k_eff)["ID"])
    df_ranked["Masuk_Ringkasan"] = df_ranked["ID"].isin(top_ids)
    df_sentences["Masuk_Ringkasan"] = df_sentences["ID"].isin(top_ids)

    rank_lookup = dict(zip(df_ranked["ID"], df_ranked["Peringkat"]))
    df_sentences["Peringkat"] = df_sentences["ID"].map(rank_lookup)

    summary_df = df_sentences[df_sentences["Masuk_Ringkasan"]].sort_values("Urutan")
    summary_sentences = summary_df["Kalimat"].tolist()
    summary_text = " ".join(summary_sentences)

    total_pairs = n * (n - 1) // 2
    isolated_nodes = sum(1 for node in G_filtered.nodes() if deg_after.get(node, 0) == 0)

    return {
        "sentences": sentences,
        "embeddings": embeddings,
        "sim_matrix": sim_matrix,
        "filtered_sim_matrix": filtered_sim_matrix,
        "G_full": G_full,
        "G_filtered": G_filtered,
        "tr_scores": tr_scores,
        "df_sentences": df_sentences,
        "df_ranked": df_ranked,
        "df_edges_kept": df_edges_kept,
        "df_edges_removed": df_edges_removed,
        "summary_sentences": summary_sentences,
        "summary_text": summary_text,
        "threshold": threshold,
        "total_pairs": total_pairs,
        "kept_edges_count": len(df_edges_kept),
        "removed_edges_count": len(df_edges_removed),
        "density_before": nx.density(G_full) if n > 1 else 0.0,
        "density_after": nx.density(G_filtered) if n > 1 else 0.0,
        "isolated_nodes": isolated_nodes,
    }


def build_textrank_visjs(result: Dict[str, Any], physics: bool = True) -> str:
    """Bangun HTML graf interaktif Vis.js untuk graf antar-kalimat hasil filterisasi."""
    G: nx.Graph = result["G_filtered"]
    df_ranked: pd.DataFrame = result["df_ranked"]
    tr_scores: Dict[str, float] = result["tr_scores"]
    threshold: float = result["threshold"]

    summary_ids = set(df_ranked[df_ranked["Masuk_Ringkasan"]]["ID"])
    rank_map = dict(zip(df_ranked["ID"], df_ranked["Peringkat"]))
    deg_map = dict(G.degree())

    max_tr = max(tr_scores.values()) if tr_scores else 1.0
    min_tr = min(tr_scores.values()) if tr_scores else 0.0
    tr_span = (max_tr - min_tr) if (max_tr - min_tr) > 0 else 1.0

    vis_nodes = []
    for node_id, data in G.nodes(data=True):
        score = float(tr_scores.get(node_id, 0.0))
        norm = (score - min_tr) / tr_span
        size = 15 + norm * 30
        deg = deg_map.get(node_id, 0)

        if node_id in summary_ids:
            color = {"background": "#F59E0B", "border": "#B45309", "highlight": {"background": "#FBBF24", "border": "#92400E"}}
            status_lbl = "Ringkasan Utama (Top-K)"
        elif deg > 0:
            color = {"background": "#2563EB", "border": "#1E3A8A", "highlight": {"background": "#3B82F6", "border": "#1D4ED8"}}
            status_lbl = f"Terhubung (sim >= {threshold:.2f})"
        else:
            color = {"background": "#94A3B8", "border": "#475569", "highlight": {"background": "#CBD5E1", "border": "#334155"}}
            status_lbl = f"Terisolasi (semua sim < {threshold:.2f})"

        sent_text = data.get("sentence", "")
        vis_nodes.append({
            "id": node_id,
            "label": f"{node_id} (#{rank_map.get(node_id, '-')})",
            "size": round(size, 1),
            "color": color,
            "title": (
                f"<b>{node_id} — Peringkat #{rank_map.get(node_id, '-')} ({status_lbl})</b><br>"
                f"<b>TextRank:</b> {score:.5f} | <b>Degree:</b> {deg}<br>"
                f"<i>{sent_text}</i>"
            ),
        })

    vis_edges = []
    for u, v, d in G.edges(data=True):
        w = float(d.get("weight", 0.0))
        vis_edges.append({
            "from": u,
            "to": v,
            "value": round(w * 4.0, 2),
            "label": f"{w:.2f}",
            "font": {"size": 10, "color": "#475569", "align": "middle"},
            "color": {"color": "#3B82F6", "highlight": "#DC2626"},
            "title": f"Cosine Similarity ({u} ↔ {v}): {w:.4f}",
        })

    nodes_json = json.dumps(vis_nodes)
    edges_json = json.dumps(vis_edges)
    physics_str = "true" if physics else "false"

    return f"""
    <!DOCTYPE html>
    <html>
    <head>
      <meta charset="utf-8">
      <script type="text/javascript" src="https://unpkg.com/vis-network/standalone/umd/vis-network.min.js"></script>
      <style>
        body, html {{ margin: 0; padding: 0; width: 100%; height: 100%; overflow: hidden; background: #ffffff; font-family: Segoe UI, sans-serif; }}
        #mynetwork {{ width: 100%; height: 560px; border: 1px solid #e5e7eb; border-radius: 8px; }}
      </style>
    </head>
    <body>
      <div id="mynetwork"></div>
      <script>
        var nodes = new vis.DataSet({nodes_json});
        var edges = new vis.DataSet({edges_json});
        var container = document.getElementById('mynetwork');
        var data = {{ nodes: nodes, edges: edges }};
        var options = {{
          nodes: {{ shape: 'dot', shadow: true, font: {{ size: 12, color: '#111827', bold: true }} }},
          edges: {{ smooth: {{ type: 'continuous' }}, color: {{ opacity: 0.7 }} }},
          physics: {{ enabled: {physics_str}, barnesHut: {{ gravitationalConstant: -3500, centralGravity: 0.35, springLength: 160 }} }},
          interaction: {{ hover: true, tooltipDelay: 100, navigationButtons: true }}
        }};
        new vis.Network(container, data, options);
      </script>
    </body>
    </html>
    """
