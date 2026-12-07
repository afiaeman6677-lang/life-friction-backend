# syntax=docker/dockerfile:1
# LifeFriction API image (Render: runtime docker, build context = repo root, see render.yaml).
# Build locally:   docker build -t lifefriction-api .

# ---------- stage 1: dependencies + model training ----------
FROM python:3.11-slim AS build

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    UV_PROJECT_ENVIRONMENT=/app/.venv

# libgomp1: OpenMP runtime used by xgboost / scikit-learn
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
COPY --from=ghcr.io/astral-sh/uv:0.8.11 /uv /usr/local/bin/uv

WORKDIR /app
COPY pyproject.toml uv.lock .python-version ./
RUN uv sync --frozen --no-dev --no-install-project

COPY app ./app
COPY training ./training
COPY data/Student-Productivity-data.csv data/survey_responses.csv /data/

# Train the v2 models inside the image (deterministic: fixed seed). Fails the build if training fails.
RUN uv run --no-sync python -m training.train --data /data/Student-Productivity-data.csv \
        --survey /data/survey_responses.csv --out /app/artifacts/v2 \
    && test -f /app/artifacts/v2/feature_schema.json

# ---------- stage 2: runtime ----------
FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/* \
    # group 1000 can read Render secret files mounted at /etc/secrets
    && groupadd --gid 1000 app && useradd --uid 1000 --gid 1000 --no-create-home --shell /usr/sbin/nologin app

WORKDIR /app
COPY --from=build --chown=app:app /app/.venv /app/.venv
COPY --from=build --chown=app:app /app/app /app/app
COPY --from=build --chown=app:app /app/artifacts /app/artifacts

ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    MODEL_DIR=/app/artifacts/v2 \
    PORT=8000

USER app
EXPOSE 8000

# One worker: the models are loaded per process and the free plan has 512 MB RAM.
# Render terminates TLS and sets $PORT; trust its proxy headers.
CMD ["sh", "-c", "exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT} --workers 1 --proxy-headers --forwarded-allow-ips='*'"]
