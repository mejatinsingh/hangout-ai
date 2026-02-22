from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    model_cache_dir: str = "./models-cache"
    host: str = "0.0.0.0"
    port: int = 8001
    log_level: str = "info"

    # Model names (can override via env vars)
    text_embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    clip_model: str = "ViT-B-32"
    clip_pretrained: str = "openai"

    class Config:
        env_file = ".env"


settings = Settings()
