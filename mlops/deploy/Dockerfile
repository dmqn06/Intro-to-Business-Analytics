# FastAPI + LightGBM/KMeans Inference + Evidently Monitoring Dockerfile
# Target: Render.com (Docker Free Tier, dynamic $PORT) & Local Docker Desktop (Port 7860)
FROM python:3.12-slim

# System libraries required by LightGBM (OpenMP) and container healthchecks
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Create non-root user UID 1000 (required by Hugging Face Spaces Docker SDK)
RUN useradd -m -u 1000 user
WORKDIR /app

# Install pinned API + ML + Evidently runtime dependencies first (optimal Docker layer caching)
COPY mlops/api/requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r /app/requirements.txt

# Copy only runtime packages and production model artifacts
COPY src/ /app/src/
COPY models/ /app/models/
COPY mlops/__init__.py /app/mlops/__init__.py
COPY mlops/api/ /app/mlops/api/
COPY mlops/monitoring/ /app/mlops/monitoring/

# Prepare writable runtime directory for SQLite logs & Evidently HTML reports
RUN mkdir -p /app/runtime_data/reports && chown -R user:user /app

USER user
ENV PYTHONPATH=/app
ENV RUNTIME_DATA_DIR=/app/runtime_data
ENV MODELS_DIR=/app/models
ENV PORT=7860

# Pre-seed 3 progressive cold-start monitoring periods (OK -> WARNING -> RETRAIN_REQUIRED)
# at image build time so Render/Docker restarts open populated immediately with low startup RAM
RUN python -m mlops.monitoring.seed_demo

EXPOSE 7860

HEALTHCHECK --interval=30s --timeout=10s --start-period=20s --retries=3 \
    CMD sh -c 'curl -f http://localhost:${PORT:-7860}/health || exit 1'

CMD ["sh", "-c", "exec uvicorn mlops.api.main:app --host 0.0.0.0 --port ${PORT:-7860}"]
