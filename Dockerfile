# syntax=docker/dockerfile:1.7
# Multi-stage build: heavy build deps stay in the builder, runtime image
# is a slim Python with only the wheels + app code and a non-root user.

ARG PYTHON_VERSION=3.12

# -----------------------------------------------------------------------------
# Stage 1 — build wheels
# -----------------------------------------------------------------------------
FROM python:${PYTHON_VERSION}-slim AS builder

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /build

RUN apt-get update \
 && apt-get install -y --no-install-recommends build-essential \
 && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip wheel --wheel-dir /wheels -r requirements.txt

# -----------------------------------------------------------------------------
# Stage 2 — runtime
# -----------------------------------------------------------------------------
FROM python:${PYTHON_VERSION}-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1 \
    PATH="/home/app/.local/bin:${PATH}"

# Non-root user (uid 10001 keeps us away from common host uids).
RUN groupadd --system --gid 10001 app \
 && useradd --system --uid 10001 --gid app --create-home --home-dir /home/app app

WORKDIR /app

COPY --from=builder /wheels /wheels
COPY requirements.txt .
RUN pip install --no-index --find-links=/wheels -r requirements.txt \
 && rm -rf /wheels

# Copy application code with the right ownership.
COPY --chown=app:app app/ ./app/
COPY --chown=app:app ml/models/ ./ml/models/

USER app

EXPOSE 8000

# Lightweight healthcheck — hits /health which works even when the model
# failed to load (returns "degraded" instead of crashing).
HEALTHCHECK --interval=30s --timeout=5s --retries=3 \
  CMD python -c "import urllib.request, sys; \
import json; \
r = urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3); \
sys.exit(0 if json.load(r)['status'] in ('ok','degraded') else 1)" \
  || exit 1

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "2"]
