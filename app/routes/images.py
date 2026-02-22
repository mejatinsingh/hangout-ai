import base64

from fastapi import APIRouter, HTTPException

from app.models.clip_model import clip_analyzer
from app.schemas.image import ImageAnalyzeRequest, ImageAnalyzeResponse, ImageTraits
from app.services.image_analyzer import analyze_image

router = APIRouter()


@router.post("/analyze-image", response_model=ImageAnalyzeResponse)
def analyze_image_endpoint(request: ImageAnalyzeRequest) -> ImageAnalyzeResponse:
    try:
        image_bytes = base64.b64decode(request.image_base64)
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid base64 image data")

    try:
        image = clip_analyzer.load_image_from_bytes(image_bytes)
    except Exception:
        raise HTTPException(status_code=400, detail="Could not decode image. Ensure it is a valid image file.")

    result = analyze_image(image, return_embedding=request.return_embedding)

    return ImageAnalyzeResponse(
        traits=ImageTraits(**result["traits"]),
        summary=result["summary"],
        embedding=result.get("embedding"),
    )
