# =============================================================================
# kueri_baru.py — Kueri pencarian SLR
# Topik: Sistem Pencarian Lokasi Berbasis Bahasa Alami pada Google Maps
#        Menggunakan Sentence-BERT dengan Integrasi Vektor Spasial dan Citra Satelit
# Rentang Tahun: 2021-2026
# =============================================================================

TAHUN_MULAI = 2021
TAHUN_AKHIR = 2026

# --- Scopus (LIMIT-TO tidak berlaku di API; pakai DOCTYPE() dan LANGUAGE()) ---
SCOPUS = (
    'TITLE-ABS-KEY(('
    '("Sentence-BERT" OR "SBERT" OR "Sentence BERT" OR "sentence transformer*" OR "sentence embedding*") '
    'AND ("Google Maps" OR "OpenStreetMap" OR "location search" OR "point of interest" OR "geocoding" '
    'OR "geoparsing" OR "geographic information retrieval" OR "geospatial" OR "GIS" '
    'OR "satellite image*" OR "satellite imagery")'
    ') OR ('
    '("natural language query" OR "natural language search" OR "semantic search") '
    'AND ("Google Maps" OR "location search" OR "geographic information retrieval" '
    'OR "point of interest" OR "geocoding" OR "geospatial") '
    'AND ("BERT" OR "transformer*" OR "vector search" OR "spatial embedding*" '
    'OR "location embedding*" OR "embedding*")'
    ') OR ('
    '("satellite imagery" OR "satellite image*") '
    'AND ("text-image retrieval" OR "cross-modal retrieval" OR "natural language query" OR "semantic search") '
    'AND ("geolocation" OR "geospatial" OR "point of interest" OR "Google Maps" OR "location" OR "GIS")'
    ')) AND (DOCTYPE(ar) OR DOCTYPE(cp)) AND LANGUAGE(english)'
)

# --- Web of Science (TS = Topic) ---
WOS = (
    '(TS=("Sentence-BERT" OR SBERT OR "Sentence BERT" OR "sentence transformer*" OR "sentence embedding*") '
    'AND TS=("Google Maps" OR OpenStreetMap OR "location search" OR "point of interest" OR geocoding '
    'OR geoparsing OR "geographic information retrieval" OR geospatial OR GIS '
    'OR "satellite image*" OR "satellite imagery")) '
    'OR (TS=("natural language query" OR "natural language search" OR "semantic search") '
    'AND TS=("Google Maps" OR "location search" OR "geographic information retrieval" '
    'OR "point of interest" OR geocoding OR geospatial) '
    'AND TS=(BERT OR transformer* OR "vector search" OR "spatial embedding*" '
    'OR "location embedding*" OR embedding*)) '
    'OR (TS=("satellite imagery" OR "satellite image*") '
    'AND TS=("text-image retrieval" OR "cross-modal retrieval" OR "natural language query" OR "semantic search") '
    'AND TS=(geolocation OR geospatial OR "point of interest" OR "Google Maps" OR location OR GIS))'
)

# --- ScienceDirect: field "title" (judul) AND "qs" (isi lengkap), masing-masing maks 250 karakter.
SCIENCEDIRECT = [
    {
        "title": (
            '"Sentence-BERT" OR "SBERT" OR "location search" OR "geospatial" '
            'OR "Google Maps" OR "satellite imagery" OR "GIS"'
        ),
        "qs": (
            '("Sentence-BERT" OR "SBERT" OR "natural language" OR "semantic search") '
            'AND ("spatial" OR "location" OR "satellite")'
        ),
    },
]
