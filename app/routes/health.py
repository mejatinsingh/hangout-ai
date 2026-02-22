from fastapi import APIRouter

from app.models.clip_model import clip_analyzer
from app.models.embedder import text_embedder

router = APIRouter()


@router.get("/health")
def health_check() -> dict:
    return {
        "status": "ok",
        "models_loaded": text_embedder.is_loaded and clip_analyzer.is_loaded,
        "models": {
            "text_embedder": {
                "loaded": text_embedder.is_loaded,
                "dimensions": text_embedder.dimensions if text_embedder.is_loaded else None,
            },
            "clip": {
                "loaded": clip_analyzer.is_loaded,
            },
        },
    }
