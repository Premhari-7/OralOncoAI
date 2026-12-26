# Stage 1: Build isolated Python 3.10 virtual environment (CPU wheels default; override PIP_EXTRA_INDEX_URL for CUDA)
FROM python:3.10-slim AS builder
WORKDIR /build

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
  && rm -rf /var/lib/apt/lists/*

ARG PIP_EXTRA_INDEX_URL=https://download.pytorch.org/whl/cpu
COPY backend/requirements.txt ./requirements.txt
RUN python -m venv /opt/venv \
  && /opt/venv/bin/pip install --upgrade pip \
  && /opt/venv/bin/pip install --extra-index-url "${PIP_EXTRA_INDEX_URL}" -r requirements.txt

# Stage 2: Slim non-root inference runtime
FROM python:3.10-slim AS runtime
WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:${PATH}" \
    PORT=8000 \
    NO_ALBUMENTATIONS_UPDATE=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    curl \
  && rm -rf /var/lib/apt/lists/* \
  && groupadd --gid 10001 appgroup \
  && useradd --uid 10001 --gid appgroup --create-home --shell /usr/sbin/nologin appuser

COPY --from=builder /opt/venv /opt/venv

# Copy application code & lightweight benchmark JSON snapshots (weights mounted via volume/PVC)
COPY backend ./backend
COPY ml_engine/*.py ./ml_engine/
COPY ml_engine/results/*.json ./ml_engine/results/
COPY ml_engine/models/baseline_archive ./ml_engine/models/baseline_archive

RUN mkdir -p /app/ml_engine/models /app/ml_engine/.cache /app/data \
  && chown -R appuser:appgroup /app

USER appuser
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=45s --retries=3 \
  CMD curl -fsS "http://127.0.0.1:${PORT:-8000}/health" || exit 1

CMD ["sh", "-c", "exec uvicorn backend.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
