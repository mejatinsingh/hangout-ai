import base64
import io

from PIL import Image
from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def _create_test_image(color: str = "green", size: tuple = (224, 224)) -> str:
    """Create a simple test image and return as base64."""
    img = Image.new("RGB", size, color=color)
    buffer = io.BytesIO()
    img.save(buffer, format="JPEG")
    return base64.b64encode(buffer.getvalue()).decode()


def test_analyze_image():
    image_b64 = _create_test_image()
    response = client.post(
        "/analyze-image",
        json={"image_base64": image_b64, "return_embedding": False},
    )
    assert response.status_code == 200
    data = response.json()

    assert "traits" in data
    assert "summary" in data
    assert "embedding" not in data or data["embedding"] is None

    traits = data["traits"]
    assert "activities" in traits
    assert "settings" in traits
    assert "social_style" in traits
    assert "aesthetic" in traits


def test_analyze_image_with_embedding():
    image_b64 = _create_test_image()
    response = client.post(
        "/analyze-image",
        json={"image_base64": image_b64, "return_embedding": True},
    )
    assert response.status_code == 200
    data = response.json()

    assert data["embedding"] is not None
    assert len(data["embedding"]) == 512  # CLIP ViT-B/32 output
    assert all(isinstance(v, float) for v in data["embedding"])


def test_analyze_image_invalid_base64():
    response = client.post(
        "/analyze-image",
        json={"image_base64": "not-valid-base64!!!", "return_embedding": False},
    )
    assert response.status_code == 400


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert data["models_loaded"] is True
