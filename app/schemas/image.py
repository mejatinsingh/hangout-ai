from pydantic import BaseModel, Field


class ImageAnalyzeRequest(BaseModel):
    image_base64: str = Field(..., description="Base64-encoded image data")
    return_embedding: bool = Field(
        default=False, description="Whether to return the CLIP image embedding"
    )


class ImageTraits(BaseModel):
    activities: list[str] = Field(default_factory=list)
    settings: list[str] = Field(default_factory=list)
    social_style: str = "unknown"
    aesthetic: str = "unknown"


class ImageAnalyzeResponse(BaseModel):
    traits: ImageTraits
    summary: str
    embedding: list[float] | None = None
