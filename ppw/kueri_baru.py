# =============================================================================
# kueri_baru.py — Kueri pencarian SLR
# Topik: Penerapan Extractive Text Summarization Berbasis Sentence-BERT
#        pada Artikel Berita Sepakbola
# =============================================================================

TAHUN_MULAI = 2021
TAHUN_AKHIR = 2026

# --- Scopus (LIMIT-TO tidak berlaku di API; pakai DOCTYPE() dan LANGUAGE()) ---
SCOPUS = (
    'TITLE-ABS-KEY(('
    '("extractive text summarization" OR "extractive summarization" '
    'OR "text summarization" OR "news summarization") '
    'AND ("Sentence-BERT" OR "SBERT" OR "Sentence BERT")'
    ') OR ('
    '("extractive text summarization" OR "extractive summarization" OR "news summarization") '
    'AND "BERT" AND ("football" OR "soccer" OR "sports" OR "news article*")'
    ')) AND (DOCTYPE(ar) OR DOCTYPE(cp)) AND LANGUAGE(english)'
)

# --- Web of Science (TS = Topic) ---
WOS = (
    '(TS=("extractive text summarization" OR "extractive summarization" '
    'OR "text summarization" OR "news summarization") '
    'AND TS=("Sentence-BERT" OR SBERT OR "Sentence BERT")) '
    'OR (TS=("extractive text summarization" OR "extractive summarization" OR "news summarization") '
    'AND TS=BERT AND TS=(football OR soccer OR sport* OR "news article*"))'
)

# --- ScienceDirect: field "title" (judul) AND "qs" (isi lengkap), masing-masing maks 250 karakter.
SCIENCEDIRECT = [
    {
        "title": (
            '"extractive summarization" OR "text summarization" OR "news summarization" '
            'OR "Sentence-BERT" OR "SBERT"'
        ),
        "qs": (
            '("Sentence-BERT" OR "SBERT" OR "BERT") AND '
            '("extractive" OR "football" OR "soccer" OR "news")'
        ),
    },
]
