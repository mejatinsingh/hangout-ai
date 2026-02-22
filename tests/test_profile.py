from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_analyze_profile_full():
    response = client.post(
        "/analyze-profile",
        json={
            "bio": "Love hiking, cooking, and exploring new cultures. Always up for an adventure!",
            "interests": ["hiking", "cooking", "travel", "photography"],
            "hobbies": ["reading", "yoga", "gardening"],
            "skills": ["python", "design"],
            "profession": "Software Engineer",
            "hereFor": "Meeting new people and making genuine connections",
            "music": ["indie", "jazz"],
            "movies": ["sci-fi", "documentary"],
            "books": ["non-fiction", "philosophy"],
            "activities": ["yoga", "running", "camping"],
            "socializing": ["small groups", "one-on-one"],
            "likes": ["nature", "good food", "deep conversations"],
        },
    )
    assert response.status_code == 200
    data = response.json()

    # Check structure
    assert "big_five" in data
    assert "confidence" in data
    assert "communication_style" in data
    assert "social_energy" in data
    assert "lifestyle" in data
    assert "summary" in data

    # Check Big Five scores are in range
    for trait in ["openness", "conscientiousness", "extraversion", "agreeableness", "neuroticism"]:
        assert 0.0 <= data["big_five"][trait] <= 1.0
        assert 0.0 <= data["confidence"][trait] <= 1.0

    assert 0.0 <= data["social_energy"] <= 1.0
    assert isinstance(data["lifestyle"], list)
    assert len(data["summary"]) > 0


def test_analyze_profile_minimal():
    response = client.post(
        "/analyze-profile",
        json={
            "bio": "Hi",
            "interests": [],
        },
    )
    assert response.status_code == 200
    data = response.json()

    # Should still return valid structure with lower confidence
    assert "big_five" in data
    assert "confidence" in data
    # Confidence should be low with minimal data
    assert data["confidence"]["neuroticism"] < 0.3


def test_analyze_profile_empty():
    response = client.post("/analyze-profile", json={})
    assert response.status_code == 200
    data = response.json()
    assert "big_five" in data
