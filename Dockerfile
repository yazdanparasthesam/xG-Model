FROM python:3.12-slim

# libgomp1 is required at runtime by both LightGBM and XGBoost; without it the
# container imports the model and then dies on the first prediction.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 curl \
    && rm -rf /var/lib/apt/lists/*

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Only what the service actually needs - no notebooks, no raw data, no figures.
COPY features.py download_data.py scoring.py predict.py ./
COPY models/xg_pipeline.joblib models/
COPY models/metrics.json models/

# Run as a non-root user.
RUN useradd --create-home --uid 1000 appuser \
    && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD curl -fsS http://localhost:8000/health || exit 1

CMD ["uvicorn", "predict:app", "--host", "0.0.0.0", "--port", "8000"]
