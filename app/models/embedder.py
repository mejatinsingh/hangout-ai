import logging

from sentence_transformers import SentenceTransformer

from app.config import settings

logger = logging.getLogger(__name__)


class TextEmbedder:
    """Wrapper around sentence-transformers for text embedding generation."""

    def __init__(self) -> None:
        self.model: SentenceTransformer | None = None
        self.dimensions: int = 0

    def load(self) -> None:
        logger.info("Loading text embedding model: %s", settings.text_embedding_model)
        self.model = SentenceTransformer(
            settings.text_embedding_model,
            cache_folder=settings.model_cache_dir,
        )
        self.dimensions = self.model.get_sentence_embedding_dimension()
        logger.info("Text embedding model loaded. Dimensions: %d", self.dimensions)

    def embed(self, text: str) -> list[float]:
        if self.model is None:
            raise RuntimeError("Model not loaded. Call load() first.")
        embedding = self.model.encode(text, normalize_embeddings=True)
        return embedding.tolist()

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        if self.model is None:
            raise RuntimeError("Model not loaded. Call load() first.")
        embeddings = self.model.encode(texts, normalize_embeddings=True)
        return [e.tolist() for e in embeddings]

    @property
    def is_loaded(self) -> bool:
        return self.model is not None


# Singleton instance
text_embedder = TextEmbedder()
