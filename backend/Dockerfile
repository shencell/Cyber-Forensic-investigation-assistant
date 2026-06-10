# =============================================================================
# Backend image - FastAPI multi-agent service
# Python 3.11 is used for maximum ML-library wheel compatibility (torch, faiss,
# sentence-transformers), which do not yet ship wheels for very new Python.
# =============================================================================
FROM python:3.11-slim AS base

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/app/storage/hf_cache \
    TRANSFORMERS_OFFLINE=0

# System deps: build tools for some wheels + libgomp for faiss/torch runtime.
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        build-essential \
        libgomp1 \
        curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python dependencies first to leverage Docker layer caching.
COPY requirements.txt .
RUN pip install --upgrade pip \
    && pip install -r requirements.txt

# Copy application source.
COPY . .

# Persisted runtime artifacts (SQLite, FAISS index, Chroma, HF cache).
RUN mkdir -p /app/storage

EXPOSE 8000

# Healthcheck hits the liveness endpoint.
HEALTHCHECK --interval=30s --timeout=10s --start-period=40s --retries=3 \
    CMD curl -f http://localhost:8000/api/v1/health || exit 1

# The entrypoint script seeds the DB + builds indexes (idempotent) then serves.
CMD ["sh", "-c", "python -m scripts.bootstrap && uvicorn app.main:app --host 0.0.0.0 --port 8000"]
