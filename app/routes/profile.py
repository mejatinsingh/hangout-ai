from fastapi import APIRouter

from app.schemas.profile import (
    BigFiveScores,
    ProfileAnalyzeRequest,
    ProfileAnalyzeResponse,
)
from app.services.personality import analyze_profile

router = APIRouter()


@router.post("/analyze-profile", response_model=ProfileAnalyzeResponse)
def analyze_profile_endpoint(request: ProfileAnalyzeRequest) -> ProfileAnalyzeResponse:
    profile_data = {
        "bio": request.bio,
        "interests": request.interests,
        "hobbies": request.hobbies,
        "skills": request.skills,
        "profession": request.profession,
        "here_for": request.here_for,
        "music": request.music,
        "movies": request.movies,
        "books": request.books,
        "activities": request.activities,
        "socializing": request.socializing,
        "likes": request.likes,
        "gender": request.gender,
        "age": request.age,
    }

    result = analyze_profile(profile_data)

    return ProfileAnalyzeResponse(
        big_five=BigFiveScores(**result["big_five"]),
        confidence=BigFiveScores(**result["confidence"]),
        communication_style=result["communication_style"],
        social_energy=result["social_energy"],
        lifestyle=result["lifestyle"],
        summary=result["summary"],
    )
