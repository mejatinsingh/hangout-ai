from fastapi import APIRouter

from app.models.embedder import text_embedder
from app.schemas.embedding import (
    EmbedBatchRequest,
    EmbedBatchResponse,
    EmbedRequest,
    EmbedResponse,
)

router = APIRouter()


@router.post("/embed", response_model=EmbedResponse)
def embed_text(request: EmbedRequest) -> EmbedResponse:
    embedding = text_embedder.embed(request.text)
    return EmbedResponse(
        embedding=embedding,
        dimensions=text_embedder.dimensions,
    )


@router.post("/embed/batch", response_model=EmbedBatchResponse)
def embed_batch(request: EmbedBatchRequest) -> EmbedBatchResponse:
    embeddings = text_embedder.embed_batch(request.texts)
    return EmbedBatchResponse(
        embeddings=embeddings,
        dimensions=text_embedder.dimensions,
        count=len(embeddings),
    )
