FROM python:3.11-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app.py app_kositasi.py app_pagerank.py app_textrank.py slr_analyzer.py crawler.py pagerank.py visualizer.py textrank_analyzer.py ./
COPY nodes_pagerank.csv edges_pagerank.csv data_berita_sport_finance.csv ./
COPY hasil_slr ./hasil_slr
COPY pdf_downloads ./pdf_downloads

EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=10s --start-period=15s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health')" || exit 1

CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0", "--server.headless=true"]
