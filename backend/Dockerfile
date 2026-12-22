FROM python:3.12-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends build-essential ca-certificates \
    && rm -rf /var/lib/apt/lists/*

COPY backend/requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.5.1 \
    && pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu -r /app/requirements.txt

ARG PRELOAD_HF_MODELS=false
ENV HF_HOME=/app/.cache/huggingface
ENV SBERT_MODEL=sentence-transformers/all-MiniLM-L6-v2
ENV SENTIMENT_MODEL=distilbert-base-uncased-finetuned-sst-2-english
RUN mkdir -p /app/.cache/huggingface && if [ "$PRELOAD_HF_MODELS" = "true" ]; then \
    python -c "from sentence_transformers import SentenceTransformer; from transformers import pipeline; SentenceTransformer('${SBERT_MODEL}'); pipeline('sentiment-analysis', model='${SENTIMENT_MODEL}', tokenizer='${SENTIMENT_MODEL}', device=-1)" \
    && chmod -R a+rX /app/.cache; \
    fi

COPY backend/app /app/app
RUN mkdir -p /app/data

ENV PYTHONUNBUFFERED=1
EXPOSE 8000

CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000} --workers 1"]
