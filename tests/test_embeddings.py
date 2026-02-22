from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_embed_text():
    response = client.post("/embed", json={"text": "I love hiking and outdoor adventures"})
    assert response.status_code == 200
    data = response.json()
    assert "embedding" in data
    assert "dimensions" in data
    assert data["dimensions"] == 384
    assert len(data["embedding"]) == 384
    assert all(isinstance(v, float) for v in data["embedding"])


def test_embed_batch():
    response = client.post(
        "/embed/batch",
        json={"texts": ["I love hiking", "I enjoy cooking"]},
    )
    assert response.status_code == 200
    data = response.json()
    assert data["count"] == 2
    assert len(data["embeddings"]) == 2
    assert all(len(e) == 384 for e in data["embeddings"])


def test_embed_empty_text():
    response = client.post("/embed", json={"text": ""})
    assert response.status_code == 422  # validation error, min_length=1
