from pydantic import BaseModel, Field


class ProfileAnalyzeRequest(BaseModel):
    bio: str | None = None
    interests: list[str] = Field(default_factory=list)
    hobbies: list[str] = Field(default_factory=list)
    skills: list[str] = Field(default_factory=list)
    profession: str | None = None
    here_for: str | None = Field(None, alias="hereFor")
    music: list[str] = Field(default_factory=list)
    movies: list[str] = Field(default_factory=list)
    books: list[str] = Field(default_factory=list)
    activities: list[str] = Field(default_factory=list)
    socializing: list[str] = Field(default_factory=list)
    likes: list[str] = Field(default_factory=list)
    gender: str | None = None
    age: int | None = None

    model_config = {"populate_by_name": True}


class BigFiveScores(BaseModel):
    openness: float = Field(ge=0.0, le=1.0)
    conscientiousness: float = Field(ge=0.0, le=1.0)
    extraversion: float = Field(ge=0.0, le=1.0)
    agreeableness: float = Field(ge=0.0, le=1.0)
    neuroticism: float = Field(ge=0.0, le=1.0)


class ProfileAnalyzeResponse(BaseModel):
    big_five: BigFiveScores
    confidence: BigFiveScores
    communication_style: str
    social_energy: float = Field(ge=0.0, le=1.0)
    lifestyle: list[str]
    summary: str
