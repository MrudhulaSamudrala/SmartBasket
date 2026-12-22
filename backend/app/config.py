from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    app_name: str = "PCS API"
    debug: bool = False

    mongodb_uri: str = "mongodb://localhost:27017"
    mongodb_db: str = "price_comparison"

    # Sentence transformer model (small for faster cold start; swap in prod)
    sbert_model: str = "sentence-transformers/all-MiniLM-L6-v2"

    # FAISS index path (persisted under data/)
    faiss_index_path: str = "data/faiss_index.bin"
    faiss_meta_path: str = "data/faiss_meta.json"
    lstm_model_path: str = "data/price_lstm.pt"

    # DistilBERT sentiment
    sentiment_model: str = "distilbert-base-uncased-finetuned-sst-2-english"

    # Production runtime & Atlas tuning
    cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173"
    cors_origin_regex: str = ""
    enable_scheduler: bool = True
    alert_interval_minutes: int = 2
    preload_models: bool = False
    mongo_server_selection_timeout_ms: int = 10000
    mongo_connect_timeout_ms: int = 10000


@lru_cache
def get_settings() -> Settings:
    return Settings()
