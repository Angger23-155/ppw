import json
import re
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple, Any

import networkx as nx
import pandas as pd

try:
    from pypdf import PdfReader
except ImportError:
    try:
        from PyPDF2 import PdfReader
    except ImportError:
        PdfReader = None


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


def build_paper_relationship_graph(df_corpus: pd.DataFrame, df_refs: pd.DataFrame) -> Dict[str, Any]:
    """Bangun graf hubungan paper-dengan-paper (Direct Citation & Bibliographic Coupling)."""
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
            if shared > 0:
                G_paper.add_edge(u, v, weight=shared)

    pr_paper = nx.pagerank(G_paper, weight="weight") if G_paper.number_of_edges() > 0 else {n: 0.0 for n in G_paper.nodes()}
    deg_paper = dict(G_paper.degree())
    wdeg_paper = dict(G_paper.degree(weight="weight"))

    stats = []
    for no in G_paper.nodes():
        stats.append({
            "No": no,
            "Tahun": paper_info[no]["year"],
            "Judul": paper_info[no]["title"],
            "Jurnal": paper_info[no]["journal"],
            "Jumlah_Ref": len(paper_refs_map[no]),
            "Paper_Terhubung": deg_paper.get(no, 0),
            "Total_Ref_Bersama": wdeg_paper.get(no, 0),
            "PageRank": round(pr_paper.get(no, 0.0), 5),
        })

    df_stats = pd.DataFrame(stats).sort_values("PageRank", ascending=False).reset_index(drop=True)
    return {
        "graph": G_paper,
        "direct_edges": direct_edges,
        "paper_info": paper_info,
        "pagerank": pr_paper,
        "degree": deg_paper,
        "wdegree": wdeg_paper,
        "df_stats": df_stats,
    }


def compute_cocitation_from_refs(df_refs: pd.DataFrame) -> Dict[str, Any]:
    """Hitung analisis ko-sitasi jurnal dan referensi paper dari tabel ekstraksi_referensi."""
    G_journal = nx.Graph()
    journal_cit_total = Counter()
    journal_paper_presence = Counter()
    journal_type_map: Dict[str, str] = {}

    ref_co_weight = Counter()
    ref_cit_count = Counter()
    ref_meta_map: Dict[str, Dict[str, Any]] = {}

    for citing_no, group in df_refs.groupby("citing_no"):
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

    pr_j = nx.pagerank(G_journal, weight="weight") if G_journal.number_of_edges() > 0 else {}
    deg_j = dict(G_journal.degree())
    wdeg_j = dict(G_journal.degree(weight="weight"))

    j_rows = []
    for j in G_journal.nodes():
        j_rows.append({
            "Nama_Jurnal_Venue": j,
            "Tipe_Sumber": journal_type_map.get(j, "unknown"),
            "Total_Bobot_Kositasi": wdeg_j[j],
            "Jumlah_Mitra_Kositasi": deg_j[j],
            "Total_Sitasi": journal_cit_total[j],
            "Muncul_di_Paper": journal_paper_presence[j],
            "PageRank": round(pr_j.get(j, 0.0), 5),
        })

    df_journal_rank = pd.DataFrame(j_rows).sort_values("Total_Bobot_Kositasi", ascending=False).reset_index(drop=True)
    df_journal_rank.insert(0, "Peringkat", range(1, len(df_journal_rank) + 1))

    pair_rows = [
        {"Jurnal_A": u, "Jurnal_B": v, "Frekuensi_Kositasi_Bersama": d["weight"]}
        for u, v, d in sorted(G_journal.edges(data=True), key=lambda x: x[2]["weight"], reverse=True)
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
        "graph": G_journal,
        "type_map": journal_type_map,
        "wdegree": wdeg_j,
        "cit_total": journal_cit_total,
        "pagerank": pr_j,
        "df_journal_rank": df_journal_rank,
        "df_pairs": df_pairs,
        "df_top_refs": df_top_refs,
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


def build_paper_visjs(paper_graph_res: Dict[str, Any], min_shared: int = 2, physics: bool = True) -> str:
    """Siapkan HTML Vis.js untuk graf hubungan paper dengan paper."""
    G: nx.Graph = paper_graph_res["graph"]
    info_map = paper_graph_res["paper_info"]
    pr = paper_graph_res["pagerank"]
    deg = paper_graph_res["degree"]

    year_palette = {
        "2019": "#94A3B8", "2020": "#64748B", "2021": "#3B82F6",
        "2022": "#06B6D4", "2023": "#10B981", "2024": "#F59E0B",
        "2025": "#F97316", "2026": "#EF4444"
    }

    vis_edges = []
    active_nodes = set()
    for u, v, d in G.edges(data=True):
        w = int(d.get("weight", 1))
        if w >= min_shared:
            active_nodes.add(u)
            active_nodes.add(v)
            vis_edges.append({
                "from": int(u),
                "to": int(v),
                "value": w,
                "color": {"color": "#6366F1", "highlight": "#E11D48"},
                "title": f"Referensi bersama: {w} artikel",
            })

    if not active_nodes:
        active_nodes = set(G.nodes())

    vis_nodes = []
    for n in active_nodes:
        info = info_map[n]
        yr = str(info.get("year", ""))
        pr_val = pr.get(n, 0.0)
        vis_nodes.append({
            "id": int(n),
            "label": f"P{n}",
            "size": round(12 + pr_val * 550, 1),
            "color": {"background": year_palette.get(yr, "#6366F1"), "border": "#1E293B"},
            "title": (
                f"<b>Paper #{n} ({yr})</b><br>"
                f"{info['title']}<br>"
                f"<i>{info['journal']}</i><br>"
                f"Terhubung ke: {deg.get(n, 0)} paper | PageRank: {pr_val:.5f}"
            ),
        })

    return render_visjs_html(vis_nodes, vis_edges, height="600px", physics=physics)


def build_journal_visjs(cocit_res: Dict[str, Any], top_n: int = 25, min_edge_weight: int = 2, physics: bool = True) -> str:
    """Siapkan HTML Vis.js untuk graf ko-sitasi jurnal."""
    G: nx.Graph = cocit_res["graph"]
    df_rank: pd.DataFrame = cocit_res["df_journal_rank"]
    type_map = cocit_res["type_map"]
    wdeg = cocit_res["wdegree"]
    cit_tot = cocit_res["cit_total"]
    pr = cocit_res["pagerank"]

    top_nodes = list(df_rank.head(top_n)["Nama_Jurnal_Venue"])
    sub = G.subgraph(top_nodes)

    color_map = {"journal": "#10B981", "conference": "#F59E0B", "repository": "#3B82F6"}

    vis_nodes = []
    for j in sub.nodes():
        stype = type_map.get(j, "unknown")
        vis_nodes.append({
            "id": j,
            "label": _short_venue(j),
            "size": round(14 + wdeg.get(j, 0) * 0.04, 1),
            "color": {"background": color_map.get(stype, "#8B5CF6"), "border": "#1F2937"},
            "title": (
                f"<b>{j}</b><br>"
                f"Tipe: {stype}<br>"
                f"Total Bobot Ko-Sitasi: {wdeg.get(j, 0)}<br>"
                f"Total Sitasi: {cit_tot.get(j, 0)}<br>"
                f"PageRank: {pr.get(j, 0.0):.5f}"
            ),
        })

    vis_edges = []
    for u, v, d in sub.edges(data=True):
        w = int(d.get("weight", 1))
        if w >= min_edge_weight:
            vis_edges.append({
                "from": u,
                "to": v,
                "value": w,
                "color": {"color": "#64748B", "highlight": "#DC2626"},
                "title": f"Ko-sitasi bersama: {w} paper",
            })

    return render_visjs_html(vis_nodes, vis_edges, height="600px", physics=physics)
