# Fingerprint: production image (used by Render; also works with any Docker host)
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PRODUCTION=1 FINGERPRINT_DB=/data/fingerprint.db
# libgomp1 = OpenMP runtime that XGBoost needs on Linux
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .
# The trained model ships in fusion_model.json. /data must be writable by any user
RUN mkdir -p /data && chmod 777 /data

EXPOSE 10000
# One process (SQLite + in-memory caches), several threads; Render sets $PORT
CMD gunicorn app:app --workers 1 --threads 4 --timeout 120 --bind 0.0.0.0:${PORT:-10000} --access-logfile -
