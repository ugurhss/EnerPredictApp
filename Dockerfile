FROM python:3.11-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    MPLBACKEND=Agg \
    MPLCONFIGDIR=/tmp/matplotlib

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt ./requirements.txt
RUN python -m pip install --no-cache-dir -r requirements.txt

COPY src/analysis.py src/report.py src/predict.py src/download.py ./src/
COPY tests/test_analysis.py ./tests/
COPY data/raw/energydata_complete.csv data/raw/download_metadata.json ./data/raw/
COPY output/ ./output/

CMD ["python", "src/analysis.py"]
