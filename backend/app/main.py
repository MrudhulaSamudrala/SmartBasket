import logging
import os
import tempfile
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import IO, Optional

from apscheduler.schedulers.asyncio import AsyncIOScheduler
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.ai.embeddings import get_encoder
from app.ai.faiss_store import get_faiss_store
from app.ai.sentiment import get_sentiment_pipeline
from app.api.routers import api_router
from app.config import get_settings
from app.db.mongo import close_db, get_db
from app.services.alerts_service import check_alerts_once, ensure_alert_baselines
from app.services.catalog_cleanup import purge_disallowed_products
from app.services.embedding_pipeline import rebuild_faiss_from_db
from app.services.product_repository import ProductRepository

logging.basicConfig(level=logging.INFO)
_log = logging.getLogger(__name__)

scheduler = AsyncIOScheduler()
_scheduler_lock_fh: Optional[IO[str]] = None


def _acquire_scheduler_lock() -> bool:
    """Prevent duplicate APScheduler execution if multiple workers run on the same host."""
    global _scheduler_lock_fh
    lock_path = Path(tempfile.gettempdir()) / "smartbasket_scheduler.lock"
    fh = open(lock_path, "a+", encoding="utf-8")
    try:
        if os.name == "nt":
            import msvcrt

            fh.seek(0)
            msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        _scheduler_lock_fh = fh
        return True
    except OSError:
        fh.close()
        return False


def _release_scheduler_lock() -> None:
    global _scheduler_lock_fh
    if _scheduler_lock_fh is None:
        return
    try:
        if os.name == "nt":
            import msvcrt

            _scheduler_lock_fh.seek(0)
            msvcrt.locking(_scheduler_lock_fh.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(_scheduler_lock_fh.fileno(), fcntl.LOCK_UN)
    except OSError:
        pass
    finally:
        _scheduler_lock_fh.close()
        _scheduler_lock_fh = None


async def _alert_tick() -> None:
    try:
        db = await get_db()
        await ensure_alert_baselines(db)
        events = await check_alerts_once(db)
        for ev in events:
            _log.warning("Price alert triggered: %s", ev)
    except Exception:
        _log.exception("Scheduled alert tick failed")


@asynccontextmanager
async def lifespan(app: FastAPI):
    t0 = time.monotonic()
    settings = get_settings()

    if settings.preload_models:
        _log.info("Preloading SBERT and DistilBERT models...")
        get_encoder()
        get_sentiment_pipeline()

    try:
        db = await get_db()
        repo = ProductRepository(db)
        await repo.ensure_indexes()
        await purge_disallowed_products(db)
        await ensure_alert_baselines(db)

        loaded = get_faiss_store().load()
        if loaded:
            _log.info("FAISS preload: ok")
        else:
            _log.info("FAISS index not found on disk; attempting rebuild from MongoDB...")
            n_vec, _ = await rebuild_faiss_from_db(db)
            _log.info("FAISS startup rebuild: %s vectors", n_vec)
    except Exception:
        _log.exception("Startup DB/FAISS initialization failed; continuing in degraded mode")

    scheduler_active = False
    if settings.enable_scheduler:
        if _acquire_scheduler_lock():
            scheduler.add_job(
                _alert_tick,
                "interval",
                minutes=settings.alert_interval_minutes,
                id="price_alerts",
                max_instances=1,
                replace_existing=True,
            )
            scheduler.start()
            scheduler_active = True
            await _alert_tick()
            _log.info("APScheduler started (interval=%sm)", settings.alert_interval_minutes)
        else:
            _log.info("APScheduler skipped in this worker (lock held by another worker).")
    else:
        _log.info("APScheduler disabled via ENABLE_SCHEDULER=false.")

    _log.info("Application startup completed in %.2fs", time.monotonic() - t0)
    yield

    if scheduler_active:
        scheduler.shutdown(wait=False)
        _release_scheduler_lock()
    await close_db()


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(title=settings.app_name, lifespan=lifespan)
    origins = [o.strip().rstrip("/") for o in settings.cors_origins.split(",") if o.strip()]
    origin_regex = settings.cors_origin_regex.strip() or None
    allow_creds = bool(origins or origin_regex)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins if origins else ([] if origin_regex else ["*"]),
        allow_origin_regex=origin_regex,
        allow_credentials=allow_creds,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.include_router(api_router)
    return app


app = create_app()
