FROM python:3.12.10-slim

LABEL org.opencontainers.image.title="CloudML Ops"
LABEL org.opencontainers.image.description="Customer churn prediction API"
LABEL org.opencontainers.image.source="https://github.com/1kab1/cloudml-ops"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MODEL_PATH=/app/models/churn_model.joblib \
    METRICS_PATH=/app/models/metrics.json

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements-linux.txt .

RUN python -m pip install --upgrade pip \
    && python -m pip install -r requirements-linux.txt \
    && python -m pip check

RUN groupadd --system appgroup \
    && useradd --system --gid appgroup --create-home appuser

COPY --chown=appuser:appgroup src/ ./src/
COPY --chown=appuser:appgroup configs/ ./configs/

RUN mkdir -p /app/models /app/tracking \
    && chown -R appuser:appgroup /app

USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/ready', timeout=3)"

CMD ["python", "-m", "uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]

