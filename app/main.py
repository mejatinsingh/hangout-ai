import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import settings
from app.models.clip_model import clip_analyzer
from app.models.embedder import text_embedder
from app.routes import embeddings, health, images, profile

logging.basicConfig(
    level=getattr(logging, settings.log_level.upper()),
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load ML models on startup, cleanup on shutdown."""
    logger.info("Loading ML models...")
    text_embedder.load()
    clip_analyzer.load()
    logger.info("All models loaded and ready.")
    yield
    logger.info("Shutting down.")


app = FastAPI(
    title="Hangout AI - ML Server",
    description="Profile analysis, image analysis, and text embeddings for the Treff matching system.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(health.router, tags=["Health"])
app.include_router(embeddings.router, tags=["Embeddings"])
app.include_router(images.router, tags=["Image Analysis"])
app.include_router(profile.router, tags=["Profile Analysis"])
