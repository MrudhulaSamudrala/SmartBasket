from fastapi import APIRouter
from fastapi.responses import JSONResponse

from app.ai.faiss_store import get_faiss_store
from app.db.mongo import ping_db

router = APIRouter(tags=["health"])


@router.get("/health/live")
async def health_live():
    return {"status": "ok"}


@router.get("/health")
async def health():
    mongo_ok = await ping_db()
    payload = {
        "status": "ok" if mongo_ok else "degraded",
        "mongodb": "ok" if mongo_ok else "error",
        "faiss_ready": get_faiss_store().ready,
    }
    return JSONResponse(status_code=200 if mongo_ok else 503, content=payload)
