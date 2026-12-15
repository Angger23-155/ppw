import json
import re
from collections import Counter, defaultdict
from typing import Any, Dict, List, Tuple

import networkx as nx
import pandas as pd

try:
    from pypdf import PdfReader
except ImportError:
    try:
        from PyPDF2 import PdfReader
    except ImportError:
        PdfReader = None


CLUSTER_PALETTE = [
    "#2563EB", "#16A34A", "#EA580C", "#9333EA", "#DC2626",
    "#0891B2", "#CA8A04", "#DB2777", "#4F46E5", "#059669",
    "#D97706", "#7C3AED",
]


def extract_references_from_pdf_stream(file_obj, filename: str) -> Tuple[int, List[Dict[str, Any]]]:
    """Ekstrak daftar referensi dari file PDF menggunakan pypdf."""
    if PdfReader is None:
        raise RuntimeError("Pustaka `pypdf` belum terpasang di environment Python ini. Jalankan: pip install pypdf")
    reader = PdfReader(file_obj)
    full_text = "\n".join((page.extract_text() or "") for page in reader.pages)

    matches = list(re.finditer(r"(?im)^\s*(?:\d+\.?\s*)?(references|bibliography)\s*$", full_text))
    if not matches:
        matches = list(re.finditer(r"(?i)\b(references|bibliography)\b", full_text))
    if not matches:
        return len(reader.pages), []

    ref_text = full_text[matches[-1].end():].strip()
    entries = re.split(r"\n(?=\s*(?:\[\d+\]|\d+\.\s+[A-Z]))", ref_text)

    cleaned = []
    for ent in entries:
        line = " ".join(ent.split()).strip()
        if len(line) > 25:
            year_m = re.search(r"\b(19\d{2}|20[0-2]\d)\b", line)
            doi_m = re.search(r"10\.\d{4,9}/[-._;()/:A-Za-z0-9]+", line)
            cleaned.append({
                "pdf_file": filename,
                "raw_reference": line[:350],
                "detected_year": year_m.group(1) if year_m else "",
                "detected_doi": doi_m.group(0).rstrip(".") if doi_m else "",
            })
    return len(reader.pages), cleaned


def compute_louvain_and_metrics(G: nx.Graph, weight: str = "weight") -> Dict[str, Any]:
    """Hitung klaster Louvain, Modularity, Betweenness Centrality, PageRank, dan Density."""
    n_nodes = G.number_of_nodes()
    n_edges = G.number_of_edges()
    density = nx.density(G) if n_nodes > 1 else 0.0

    if n_nodes == 0 or n_edges == 0:
        return {
            "clusters": {n: 1 for n in G.nodes()},
            "num_clusters": 1 if n_nodes > 0 else 0,
            "modularity": 0.0,
            "betweenness": {n: 0.0 for n in G.nodes()},
            "pagerank": {n: 0.0 for n in G.nodes()},
            "degree": dict(G.degree()),
            "wdegree": dict(G.degree(weight=weight)),
            "density": density,
        }

    communities = nx.community.louvain_communities(G, weight=weight, seed=42)
    communities_sorted = sorted(communities, key=len, reverse=True)
    modularity = float(nx.community.modularity(G, communities_sorted, weight=weight))

    clusters = {}
    for cid, comm in enumerate(communities_sorted, start=1):
        for node in comm:
            clusters[node] = cid

    # Topological shortest-path betweenness (menemukan node "jembatan" antar-klaster)
    betweenness = nx.betweenness_centrality(G, weight=None, normalized=True)
    try:
        pagerank = nx.pagerank(G, weight=weight)
    except ModuleNotFoundError:
        pagerank = nx.algorithms.link_analysis.pagerank_alg._pagerank_numpy(G, weight=weight)
    degree = dict(G.degree())
    wdegree = dict(G.degree(weight=weight))

    return {
        "clusters": clusters,
        "num_clusters": len(communities_sorted),
        "modularity": modularity,
        "betweenness": betweenness,
        "pagerank": pagerank,
        "degree": degree,
        "wdegree": wdegree,
        "density": density,
    }


def build_paper_relationship_graph(
    df_corpus: pd.DataFrame, df_refs: pd.DataFrame, min_shared: int = 1
) -> Dict[str, Any]:
    """Bangun graf hubungan paper-dengan-paper (Direct Citation & Bibliographic Coupling + Louvain)."""
    corpus = df_corpus.copy()
    if "no" not in corpus.columns:
        corpus["no"] = range(1, len(corpus) + 1)

    paper_info = {}
    doi_to_no = {}
    for _, row in corpus.iterrows():
        no = int(row["no"])
        doi = str(row["doi"]).strip().lower() if pd.notna(row.get("doi")) else ""
        paper_info[no] = {
            "no": no,
            "title": str(row.get("title", "")),
            "year": str(row.get("year", "")) if pd.notna(row.get("year")) else "",
            "journal": str(row.get("journal", "")) if pd.notna(row.get("journal")) else "",
            "doi": doi,
            "source": str(row.get("source", "")),
        }
        if doi:
            doi_to_no[doi] = no

    paper_refs_map: Dict[int, set] = {no: set() for no in paper_info}
    direct_edges: List[Tuple[int, int]] = []

    if not df_refs.empty:
        for _, row in df_refs.iterrows():
            c_no = int(row["citing_no"])
            rid = str(row.get("ref_id", "")).strip()
            r_doi = str(row.get("ref_doi", "")).strip().lower() if pd.notna(row.get("ref_doi")) else ""
            if rid and c_no in paper_refs_map:
                paper_refs_map[c_no].add(rid)
            if r_doi and r_doi in doi_to_no:
                target_no = doi_to_no[r_doi]
                if target_no != c_no:
                    direct_edges.append((c_no, target_no))

    direct_edges = sorted(set(direct_edges))

    G_paper = nx.Graph()
    for no, info in paper_info.items():
        if paper_refs_map[no]:
            G_paper.add_node(no, **info, ref_count=len(paper_refs_map[no]))

    nos = sorted(G_paper.nodes())
    for i in range(len(nos)):
        for j in range(i + 1, len(nos)):
            u, v = nos[i], nos[j]
            shared = len(paper_refs_map[u] & paper_refs_map[v])
            if shared >= min_shared:
                G_paper.add_edge(u, v, weight=shared)

    # Hapus node terisolasi jika min_shared > 1 agar metrik klaster fokus pada komponen terhubung
    if min_shared > 1:
        G_paper.remove_nodes_from(list(nx.isolates(G_paper)))

    metrics = compute_louvain_and_metrics(G_paper, weight="weight")

    stats = []
    for no in G_paper.nodes():
        stats.append({
            "No": no,
            "Klaster": metrics["clusters"].get(no, 1),
            "Tahun": paper_info[no]["year"],
            "Judul": paper_info[no]["title"],
            "Jurnal": paper_info[no]["journal"],
            "Jumlah_Ref": len(paper_refs_map[no]),
            "Paper_Terhubung": metrics["degree"].get(no, 0),
            "Total_Ref_Bersama": metrics["wdegree"].get(no, 0),
            "Betweenness": round(metrics["betweenness"].get(no, 0.0), 5),
            "PageRank": round(metrics["pagerank"].get(no, 0.0), 5),
        })

    df_stats = (
        pd.DataFrame(stats).sort_values("PageRank", ascending=False).reset_index(drop=True)
        if stats
        else pd.DataFrame()
    )
    return {
        "graph": G_paper,
        "direct_edges": direct_edges,
        "paper_info": paper_info,
        "clusters": metrics["clusters"],
        "num_clusters": metrics["num_clusters"],
        "modularity": metrics["modularity"],
        "betweenness": metrics["betweenness"],
        "pagerank": metrics["pagerank"],
        "degree": metrics["degree"],
        "wdegree": metrics["wdegree"],
        "density": metrics["density"],
        "df_stats": df_stats,
    }


def build_ref_cocitation_graph(
    df_refs: pd.DataFrame, min_cit_k: int = 2, min_cocit_w: int = 2
) -> Dict[str, Any]:
    """Bangun graf ko-sitasi antar-referensi paper dengan ambang k (kutipan) dan w (ko-sitasi) + Louvain."""
    if df_refs.empty:
        return {"graph": nx.Graph(), "df_nodes": pd.DataFrame(), "modularity": 0.0, "num_clusters": 0}

    ref_cit_count = Counter()
    ref_meta_map: Dict[str, Dict[str, Any]] = {}
    paper_ref_sets: Dict[int, set] = defaultdict(set)

    for _, row in df_refs.iterrows():
        c_no = int(row["citing_no"])
        rid = str(row.get("ref_id", "")).strip()
        if not rid:
            continue
        paper_ref_sets[c_no].add(rid)
        if rid not in ref_meta_map:
            ref_meta_map[rid] = {
                "title": str(row.get("ref_title", "") or rid),
                "year": str(row.get("ref_year", "")).replace(".0", "") if pd.notna(row.get("ref_year")) else "",
                "journal": str(row.get("ref_journal", "") or "") if pd.notna(row.get("ref_journal")) else "",
            }

    for rset in paper_ref_sets.values():
        for r in rset:
            ref_cit_count[r] += 1

    eligible_refs = {r for r, c in ref_cit_count.items() if c >= min_cit_k}
    pair_counts = Counter()
    for rset in paper_ref_sets.values():
        filtered = sorted(rset & eligible_refs)
        for i in range(len(filtered)):
            for j in range(i + 1, len(filtered)):
                pair_counts[(filtered[i], filtered[j])] += 1

    G_ref = nx.Graph()
    for (ra, rb), w in pair_counts.items():
        if w >= min_cocit_w:
            G_ref.add_edge(ra, rb, weight=w)

    metrics = compute_louvain_and_metrics(G_ref, weight="weight")

    rows = []
    for rid in G_ref.nodes():
        meta = ref_meta_map.get(rid, {})
        rows.append({
            "ref_id": rid,
            "Klaster": metrics["clusters"].get(rid, 1),
            "Judul_Referensi": meta.get("title", rid),
            "Tahun": meta.get("year", ""),
            "Jurnal_Venue": meta.get("journal", ""),
            "Frekuensi_Sitasi": ref_cit_count[rid],
            "Total_Bobot_Kositasi": metrics["wdegree"].get(rid, 0),
            "Betweenness": round(metrics["betweenness"].get(rid, 0.0), 5),
            "PageRank": round(metrics["pagerank"].get(rid, 0.0), 5),
        })

    df_nodes = (
        pd.DataFrame(rows).sort_values("Total_Bobot_Kositasi", ascending=False).reset_index(drop=True)
        if rows
        else pd.DataFrame()
    )
    return {
        "graph": G_ref,
        "meta_map": ref_meta_map,
        "cit_count": ref_cit_count,
        "clusters": metrics["clusters"],
        "num_clusters": metrics["num_clusters"],
        "modularity": metrics["modularity"],
        "betweenness": metrics["betweenness"],
        "pagerank": metrics["pagerank"],
        "wdegree": metrics["wdegree"],
        "density": metrics["density"],
        "df_nodes": df_nodes,
    }


def compute_cocitation_from_refs(df_refs: pd.DataFrame, min_cocit_w: int = 1) -> Dict[str, Any]:
    """Hitung analisis ko-sitasi jurnal (dengan klaster Louvain, Modularity, dan Betweenness)."""
    G_journal = nx.Graph()
    journal_cit_total = Counter()
    journal_paper_presence = Counter()
    journal_type_map: Dict[str, str] = {}

    ref_co_weight = Counter()
    ref_cit_count = Counter()
    ref_meta_map: Dict[str, Dict[str, Any]] = {}

    for _, group in df_refs.groupby("citing_no"):
        journals_in_paper = []
        refs_in_paper = set()

        for _, row in group.iterrows():
            rid = str(row.get("ref_id", "")).strip()
            if rid:
                refs_in_paper.add(rid)
                if rid not in ref_meta_map:
                    ref_meta_map[rid] = {
                        "Judul_Referensi": str(row.get("ref_title", "") or rid),
                        "Tahun": str(row.get("ref_year", "")).replace(".0", "") if pd.notna(row.get("ref_year")) else "",
                        "Jurnal_Venue": str(row.get("ref_journal", "") or "") if pd.notna(row.get("ref_journal")) else "",
                    }

            j = str(row.get("ref_journal", "")).strip() if pd.notna(row.get("ref_journal")) else ""
            stype = str(row.get("ref_source_type", "")).strip() if pd.notna(row.get("ref_source_type")) else ""
            if j:
                journal_cit_total[j] += 1
                journals_in_paper.append(j)
                if j not in journal_type_map and stype:
                    journal_type_map[j] = stype

        uniq_refs = sorted(refs_in_paper)
        for r in uniq_refs:
            ref_cit_count[r] += 1
        for i in range(len(uniq_refs)):
            for k in range(i + 1, len(uniq_refs)):
                ref_co_weight[uniq_refs[i]] += 1
                ref_co_weight[uniq_refs[k]] += 1

        uniq_j = sorted(set(journals_in_paper))
        for j in uniq_j:
            journal_paper_presence[j] += 1
        for i in range(len(uniq_j)):
            for k in range(i + 1, len(uniq_j)):
                ja, jb = uniq_j[i], uniq_j[k]
                if G_journal.has_edge(ja, jb):
                    G_journal[ja][jb]["weight"] += 1
                else:
                    G_journal.add_edge(ja, jb, weight=1)

    if min_cocit_w > 1:
        G_filtered = nx.Graph()
        for u, v, d in G_journal.edges(data=True):
            if d["weight"] >= min_cocit_w:
                G_filtered.add_edge(u, v, weight=d["weight"])
    else:
        G_filtered = G_journal

    metrics = compute_louvain_and_metrics(G_filtered, weight="weight")

    j_rows = []
    for j in G_filtered.nodes():
        j_rows.append({
            "Nama_Jurnal_Venue": j,
            "Tipe_Sumber": journal_type_map.get(j, "unknown"),
            "Klaster": metrics["clusters"].get(j, 1),
            "Total_Bobot_Kositasi": metrics["wdegree"].get(j, 0),
            "Jumlah_Mitra_Kositasi": metrics["degree"].get(j, 0),
            "Total_Sitasi": journal_cit_total[j],
            "Muncul_di_Paper": journal_paper_presence[j],
            "Betweenness": round(metrics["betweenness"].get(j, 0.0), 5),
            "PageRank": round(metrics["pagerank"].get(j, 0.0), 5),
        })

    df_journal_rank = (
        pd.DataFrame(j_rows).sort_values("Total_Bobot_Kositasi", ascending=False).reset_index(drop=True)
        if j_rows
        else pd.DataFrame()
    )
    if not df_journal_rank.empty:
        df_journal_rank.insert(0, "Peringkat", range(1, len(df_journal_rank) + 1))

    pair_rows = [
        {"Jurnal_A": u, "Jurnal_B": v, "Frekuensi_Kositasi_Bersama": d["weight"]}
        for u, v, d in sorted(G_filtered.edges(data=True), key=lambda x: x[2]["weight"], reverse=True)
    ]
    df_pairs = pd.DataFrame(pair_rows)

    top_ref_rows = []
    for rid, score in ref_co_weight.most_common(25):
        meta = ref_meta_map.get(rid, {})
        top_ref_rows.append({
            "Judul_Referensi": meta.get("Judul_Referensi", rid),
            "Tahun": meta.get("Tahun", ""),
            "Jurnal_Venue": meta.get("Jurnal_Venue", ""),
            "Frekuensi_Sitasi": ref_cit_count[rid],
            "Total_Bobot_Kositasi": score,
        })
    df_top_refs = pd.DataFrame(top_ref_rows)

    return {
        "graph": G_filtered,
        "type_map": journal_type_map,
        "clusters": metrics["clusters"],
        "num_clusters": metrics["num_clusters"],
        "modularity": metrics["modularity"],
        "betweenness": metrics["betweenness"],
        "wdegree": metrics["wdegree"],
        "cit_total": journal_cit_total,
        "pagerank": metrics["pagerank"],
        "density": metrics["density"],
        "df_journal_rank": df_journal_rank,
        "df_pairs": df_pairs,
        "df_top_refs": df_top_refs,
    }


def build_keyword_cooccurrence_graph(df_corpus: pd.DataFrame, min_freq: int = 3) -> Dict[str, Any]:
    """Relasi 4: Graf Ko-Kata Kunci (dari author keywords + istilah inti judul/abstrak) dengan penyatuan sinonim."""
    synonym_map = {
        "sbert": "sentence-bert",
        "sentence bert": "sentence-bert",
        "sentence-bert": "sentence-bert",
        "sentence transformer": "sentence-bert",
        "sentence transformers": "sentence-bert",
        "sentence embedding": "sentence embeddings",
        "sentence embeddings": "sentence embeddings",
        "natural language query": "natural language",
        "natural language search": "natural language",
        "natural language": "natural language",
        "natural language processing": "nlp",
        "semantic search": "semantic search",
        "location search": "location search",
        "google maps": "google maps",
        "openstreetmap": "openstreetmap",
        "point of interest": "poi",
        "points of interest": "poi",
        "poi": "poi",
        "geographic information retrieval": "geographic information retrieval",
        "geospatial": "geospatial",
        "spatial embedding": "spatial embeddings",
        "spatial embeddings": "spatial embeddings",
        "location embedding": "spatial embeddings",
        "location embeddings": "spatial embeddings",
        "vector search": "vector search",
        "satellite image": "satellite imagery",
        "satellite images": "satellite imagery",
        "satellite imagery": "satellite imagery",
        "remote sensing image": "remote sensing",
        "remote sensing images": "remote sensing",
        "remote sensing": "remote sensing",
        "text-image retrieval": "cross-modal retrieval",
        "image-text retrieval": "cross-modal retrieval",
        "cross-modal retrieval": "cross-modal retrieval",
        "vision-language": "vision-language",
        "large language model": "llm",
        "large language models": "llm",
        "llms": "llm",
        "retrieval-augmented generation": "rag",
        "retrieval augmented generation": "rag",
        "bert embeddings": "bert",
        "pretrained transformers": "transformer",
        "transformers": "transformer",
    }

    domain_phrases = [
        "sentence-bert", "sentence embeddings", "bert", "transformer", "llm", "rag", "nlp",
        "deep learning", "machine learning", "natural language", "semantic search",
        "location search", "google maps", "openstreetmap", "poi", "geocoding", "geoparsing",
        "geographic information retrieval", "geospatial", "gis", "spatial embeddings",
        "vector search", "satellite imagery", "remote sensing", "cross-modal retrieval",
        "vision-language", "geolocation",
    ]

    term_freq = Counter()
    term_years: Dict[str, List[int]] = defaultdict(list)
    paper_terms: List[set] = []

    for _, row in df_corpus.iterrows():
        yr = int(row["year"]) if pd.notna(row.get("year")) else None
        terms = set()

        kw_raw = str(row.get("keywords", "")) if pd.notna(row.get("keywords")) else ""
        if kw_raw.strip():
            for tok in kw_raw.split(";"):
                t = re.sub(r"\s+", " ", tok.strip().lower())
                if not t or len(t) < 2:
                    continue
                t = synonym_map.get(t, t)
                terms.add(t)

        text_blob = f"{row.get('title', '')} {row.get('abstract', '')}".lower()
        for syn_k, syn_v in synonym_map.items():
            if re.search(rf"\b{re.escape(syn_k)}\b", text_blob):
                terms.add(syn_v)
        for ph in domain_phrases:
            if re.search(rf"\b{re.escape(ph)}\b", text_blob):
                terms.add(synonym_map.get(ph, ph))

        for t in terms:
            term_freq[t] += 1
            if yr:
                term_years[t].append(yr)
        paper_terms.append(terms)

    keep_terms = {t for t, c in term_freq.items() if c >= min_freq}
    G_kw = nx.Graph()
    for t in keep_terms:
        avg_yr = round(sum(term_years[t]) / len(term_years[t]), 2) if term_years[t] else 0.0
        G_kw.add_node(t, freq=term_freq[t], avg_year=avg_yr)

    for tset in paper_terms:
        filt = sorted(tset & keep_terms)
        for i in range(len(filt)):
            for j in range(i + 1, len(filt)):
                ta, tb = filt[i], filt[j]
                if G_kw.has_edge(ta, tb):
                    G_kw[ta][tb]["weight"] += 1
                else:
                    G_kw.add_edge(ta, tb, weight=1)

    metrics = compute_louvain_and_metrics(G_kw, weight="weight")
    rows = []
    for t in G_kw.nodes():
        rows.append({
            "Kata_Kunci": t,
            "Klaster": metrics["clusters"].get(t, 1),
            "Kemunculan": term_freq[t],
            "Rata2_Tahun_Terbit": G_kw.nodes[t]["avg_year"],
            "Bobot_Ko_Kemunculan": metrics["wdegree"].get(t, 0),
            "Betweenness": round(metrics["betweenness"].get(t, 0.0), 5),
        })

    df_kw = (
        pd.DataFrame(rows).sort_values("Kemunculan", ascending=False).reset_index(drop=True)
        if rows
        else pd.DataFrame()
    )
    return {
        "graph": G_kw,
        "clusters": metrics["clusters"],
        "num_clusters": metrics["num_clusters"],
        "modularity": metrics["modularity"],
        "betweenness": metrics["betweenness"],
        "wdegree": metrics["wdegree"],
        "density": metrics["density"],
        "df_kw": df_kw,
    }


def build_coauthorship_graph(df_corpus: pd.DataFrame) -> Dict[str, Any]:
    """Relasi 5: Graf Ko-Penulisan (Co-Authorship) dari daftar penulis artikel korpus."""
    author_papers = Counter()
    G_auth = nx.Graph()

    for _, row in df_corpus.iterrows():
        raw_auth = str(row.get("authors", "")) if pd.notna(row.get("authors")) else ""
        if not raw_auth.strip():
            continue
        auths = [a.strip() for a in raw_auth.split(";") if a.strip()]
        # Normalisasi koma berlebih agar konsisten
        uniq_auths = sorted(set(auths))
        for a in uniq_auths:
            author_papers[a] += 1
        if len(uniq_auths) >= 2:
            for i in range(len(uniq_auths)):
                for j in range(i + 1, len(uniq_auths)):
                    aa, ab = uniq_auths[i], uniq_auths[j]
                    if G_auth.has_edge(aa, ab):
                        G_auth[aa][ab]["weight"] += 1
                    else:
                        G_auth.add_edge(aa, ab, weight=1)

    metrics = compute_louvain_and_metrics(G_auth, weight="weight")
    rows = []
    for a in G_auth.nodes():
        rows.append({
            "Penulis": a,
            "Klaster_Kolaborasi": metrics["clusters"].get(a, 1),
            "Jumlah_Paper": author_papers[a],
            "Jumlah_Rekan_Kolaborasi": metrics["degree"].get(a, 0),
            "Total_Bobot_Kolaborasi": metrics["wdegree"].get(a, 0),
            "Betweenness": round(metrics["betweenness"].get(a, 0.0), 5),
        })

    df_auth = (
        pd.DataFrame(rows).sort_values(["Jumlah_Rekan_Kolaborasi", "Jumlah_Paper"], ascending=False).reset_index(drop=True)
        if rows
        else pd.DataFrame()
    )
    return {
        "graph": G_auth,
        "author_papers": author_papers,
        "clusters": metrics["clusters"],
        "num_clusters": metrics["num_clusters"],
        "modularity": metrics["modularity"],
        "betweenness": metrics["betweenness"],
        "wdegree": metrics["wdegree"],
        "density": metrics["density"],
        "df_auth": df_auth,
    }


def _short_venue(name: str) -> str:
    if "Empirical Methods in Natural Language Processing" in name:
        return "EMNLP"
    if "Association for Computational Linguistics. Meeting" in name:
        return "ACL"
    if "North American Chapter" in name:
        return "NAACL-HLT"
    if "European Chapter" in name:
        return "EACL"
    if "neural information processing systems" in name.lower():
        return "NeurIPS"
    if "AAAI Conference" in name:
        return "AAAI"
    return name if len(name) <= 28 else name[:25] + "..."


def render_visjs_html(nodes_list: List[Dict[str, Any]], edges_list: List[Dict[str, Any]], height: str = "600px", physics: bool = True) -> str:
    """Bangun kode HTML interaktif Vis.js mandiri untuk disematkan ke Streamlit."""
    nodes_json = json.dumps(nodes_list)
    edges_json = json.dumps(edges_list)
    physics_str = "true" if physics else "false"
    return f"""
    <!DOCTYPE html>
    <html>
    <head>
      <meta charset="utf-8">
      <script type="text/javascript" src="https://unpkg.com/vis-network/standalone/umd/vis-network.min.js"></script>
      <style>
        body, html {{ margin: 0; padding: 0; width: 100%; height: 100%; overflow: hidden; background: #ffffff; font-family: Segoe UI, sans-serif; }}
        #mynetwork {{ width: 100%; height: {height}; border: 1px solid #e5e7eb; border-radius: 8px; }}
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
          nodes: {{ shape: 'dot', shadow: true, font: {{ size: 12, color: '#1F2937' }} }},
          edges: {{ smooth: {{ type: 'continuous' }}, color: {{ opacity: 0.45 }} }},
          physics: {{ enabled: {physics_str}, barnesHut: {{ gravitationalConstant: -4500, centralGravity: 0.3, springLength: 145 }} }},
          interaction: {{ hover: true, tooltipDelay: 100, navigationButtons: true }}
        }};
        new vis.Network(container, data, options);
      </script>
    </body>
    </html>
    """


def build_paper_visjs(paper_graph_res: Dict[str, Any], physics: bool = True) -> str:
    """Siapkan HTML Vis.js untuk graf hubungan paper dengan paper (diwarnai per Klaster Louvain)."""
    G: nx.Graph = paper_graph_res["graph"]
    info_map = paper_graph_res["paper_info"]
    pr = paper_graph_res["pagerank"]
    deg = paper_graph_res["degree"]
    btw = paper_graph_res["betweenness"]
    clusters = paper_graph_res["clusters"]

    vis_edges = [
        {
            "from": int(u),
            "to": int(v),
            "value": int(d.get("weight", 1)),
            "color": {"color": "#64748B", "highlight": "#E11D48"},
            "title": f"Referensi bersama: {d.get('weight', 1)} artikel",
        }
        for u, v, d in G.edges(data=True)
    ]

    vis_nodes = []
    for n in G.nodes():
        info = info_map[n]
        cid = clusters.get(n, 1)
        col = CLUSTER_PALETTE[(cid - 1) % len(CLUSTER_PALETTE)]
        pr_val = pr.get(n, 0.0)
        vis_nodes.append({
            "id": int(n),
            "label": f"P{n}",
            "size": round(12 + pr_val * 500, 1),
            "color": {"background": col, "border": "#1E293B"},
            "title": (
                f"<b>Paper #{n} ({info.get('year', '')}) — Klaster {cid}</b><br>"
                f"{info['title']}<br>"
                f"<i>{info['journal']}</i><br>"
                f"Terhubung: {deg.get(n, 0)} | Betweenness: {btw.get(n, 0.0):.4f} | PageRank: {pr_val:.5f}"
            ),
        })

    return render_visjs_html(vis_nodes, vis_edges, height="560px", physics=physics)


def build_ref_cocit_visjs(ref_res: Dict[str, Any], max_nodes: int = 35, physics: bool = True) -> str:
    """Siapkan HTML Vis.js untuk graf ko-sitasi paper referensi (diwarnai per Klaster Louvain)."""
    G: nx.Graph = ref_res["graph"]
    df_nodes: pd.DataFrame = ref_res["df_nodes"]
    if G.number_of_nodes() == 0 or df_nodes.empty:
        return render_visjs_html([], [], height="520px", physics=False)

    top_ids = list(df_nodes.head(max_nodes)["ref_id"])
    sub = G.subgraph(top_ids)
    meta_map = ref_res["meta_map"]
    clusters = ref_res["clusters"]
    wdeg = ref_res["wdegree"]
    btw = ref_res["betweenness"]
    cit_c = ref_res["cit_count"]

    vis_nodes = []
    for rid in sub.nodes():
        meta = meta_map.get(rid, {})
        cid = clusters.get(rid, 1)
        col = CLUSTER_PALETTE[(cid - 1) % len(CLUSTER_PALETTE)]
        title_str = meta.get("title", rid)
        yr = meta.get("year", "")
        short_lbl = f"{title_str[:20]}... ({yr})" if len(title_str) > 20 else f"{title_str} ({yr})"
        vis_nodes.append({
            "id": rid,
            "label": short_lbl,
            "size": round(13 + cit_c.get(rid, 1) * 1.4, 1),
            "color": {"background": col, "border": "#1F2937"},
            "title": (
                f"<b>{title_str} ({yr}) — Klaster {cid}</b><br>"
                f"<i>{meta.get('journal', '')}</i><br>"
                f"Frekuensi Sitasi: {cit_c.get(rid, 0)} | Bobot Ko-Sitasi: {wdeg.get(rid, 0)} | Betweenness: {btw.get(rid, 0.0):.4f}"
            ),
        })

    vis_edges = [
        {
            "from": u,
            "to": v,
            "value": int(d.get("weight", 1)),
            "color": {"color": "#64748B", "highlight": "#DC2626"},
            "title": f"Diko-sitasi bersama: {d.get('weight', 1)} paper",
        }
        for u, v, d in sub.edges(data=True)
    ]
    return render_visjs_html(vis_nodes, vis_edges, height="560px", physics=physics)


def build_journal_visjs(cocit_res: Dict[str, Any], top_n: int = 25, color_by: str = "cluster", physics: bool = True) -> str:
    """Siapkan HTML Vis.js untuk graf ko-sitasi jurnal (warna per Klaster Louvain atau Tipe Sumber)."""
    G: nx.Graph = cocit_res["graph"]
    df_rank: pd.DataFrame = cocit_res["df_journal_rank"]
    if G.number_of_nodes() == 0 or df_rank.empty:
        return render_visjs_html([], [], height="560px", physics=False)

    type_map = cocit_res["type_map"]
    clusters = cocit_res["clusters"]
    wdeg = cocit_res["wdegree"]
    cit_tot = cocit_res["cit_total"]
    btw = cocit_res["betweenness"]
    pr = cocit_res["pagerank"]

    top_nodes = list(df_rank.head(top_n)["Nama_Jurnal_Venue"])
    sub = G.subgraph(top_nodes)
    type_colors = {"journal": "#10B981", "conference": "#F59E0B", "repository": "#3B82F6"}

    vis_nodes = []
    for j in sub.nodes():
        stype = type_map.get(j, "unknown")
        cid = clusters.get(j, 1)
        col = CLUSTER_PALETTE[(cid - 1) % len(CLUSTER_PALETTE)] if color_by == "cluster" else type_colors.get(stype, "#8B5CF6")
        vis_nodes.append({
            "id": j,
            "label": _short_venue(j),
            "size": round(14 + wdeg.get(j, 0) * 0.04, 1),
            "color": {"background": col, "border": "#1F2937"},
            "title": (
                f"<b>{j}</b><br>"
                f"Klaster Louvain: {cid} | Tipe: {stype}<br>"
                f"Total Bobot Ko-Sitasi: {wdeg.get(j, 0)} | Sitasi: {cit_tot.get(j, 0)}<br>"
                f"Betweenness: {btw.get(j, 0.0):.4f} | PageRank: {pr.get(j, 0.0):.5f}"
            ),
        })

    vis_edges = [
        {
            "from": u,
            "to": v,
            "value": int(d.get("weight", 1)),
            "color": {"color": "#64748B", "highlight": "#DC2626"},
            "title": f"Ko-sitasi bersama: {d.get('weight', 1)} paper",
        }
        for u, v, d in sub.edges(data=True)
    ]

    return render_visjs_html(vis_nodes, vis_edges, height="560px", physics=physics)


def build_simple_visjs(res: Dict[str, Any], label_attr: str = "id", size_dict: Dict[str, int] = None, physics: bool = True) -> str:
    """Bangun HTML Vis.js untuk graf Ko-Kata Kunci atau Ko-Penulisan (diwarnai per Klaster Louvain)."""
    G: nx.Graph = res["graph"]
    if G.number_of_nodes() == 0:
        return render_visjs_html([], [], height="520px", physics=False)

    clusters = res["clusters"]
    btw = res["betweenness"]
    wdeg = res["wdegree"]

    vis_nodes = []
    for n in G.nodes():
        cid = clusters.get(n, 1)
        col = CLUSTER_PALETTE[(cid - 1) % len(CLUSTER_PALETTE)]
        sz = 12 + (size_dict.get(n, 1) * 1.6 if size_dict else wdeg.get(n, 1) * 0.8)
        extra = f"Kemunculan: {G.nodes[n].get('freq', '-')}, Rata2 Tahun: {G.nodes[n].get('avg_year', '-')}" if "freq" in G.nodes[n] else f"Bobot Kolaborasi: {wdeg.get(n, 0)}"
        vis_nodes.append({
            "id": str(n),
            "label": str(n),
            "size": round(min(sz, 48), 1),
            "color": {"background": col, "border": "#1F2937"},
            "title": f"<b>{n} — Klaster {cid}</b><br>{extra}<br>Betweenness: {btw.get(n, 0.0):.4f}",
        })

    vis_edges = [
        {
            "from": str(u),
            "to": str(v),
            "value": int(d.get("weight", 1)),
            "color": {"color": "#64748B", "highlight": "#E11D48"},
            "title": f"Bobot relasi: {d.get('weight', 1)}",
        }
        for u, v, d in G.edges(data=True)
    ]
    return render_visjs_html(vis_nodes, vis_edges, height="540px", physics=physics)
