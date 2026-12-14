# Universal Free-Tier Container (Hugging Face Spaces, Render Docker, Koyeb, Fly.io)
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app \
    LOKY_MAX_CPU_COUNT=1 \
    PORT=7860 \
    SERVICE_MODE=dashboard

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

COPY .streamlit/ ./.streamlit/
COPY config/ ./config/
COPY src/ ./src/
COPY api/ ./api/
COPY dashboard/ ./dashboard/
COPY models_artifacts/ ./models_artifacts/
COPY run_pipeline.py start.py ./

EXPOSE 7860

CMD ["sh", "-c", "if [ \"$SERVICE_MODE\" = \"api\" ]; then exec python start.py --no-venv --api-only --api-port $PORT; elif [ \"$SERVICE_MODE\" = \"both\" ]; then exec python start.py --no-venv --dashboard-port $PORT; else exec python start.py --no-venv --dashboard-only --dashboard-port $PORT; fi"]
