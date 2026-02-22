"""
Profile personality analysis using text embeddings and heuristic scoring.

Extracts Big Five personality traits from profile data using a combination of:
1. Keyword-based trait signals from interests, hobbies, and activities
2. Text embedding similarity to trait-descriptive anchor phrases
3. Confidence scoring based on data availability

This runs entirely locally — no external API calls.
"""

import logging

from app.models.embedder import text_embedder

logger = logging.getLogger(__name__)

# Trait anchor phrases for embedding-based comparison.
# Each trait maps to phrases that a high-scorer would relate to.
TRAIT_ANCHORS: dict[str, list[str]] = {
    "openness": [
        "I love trying new things and exploring new ideas",
        "I enjoy art, creativity, and intellectual conversations",
        "I am curious about different cultures and perspectives",
    ],
    "conscientiousness": [
        "I am organized, disciplined, and like to plan ahead",
        "I set goals and work hard to achieve them",
        "I am reliable and take my responsibilities seriously",
    ],
    "extraversion": [
        "I love meeting new people and being the center of attention",
        "I enjoy parties, social gatherings, and group activities",
        "I am energetic, talkative, and outgoing",
    ],
    "agreeableness": [
        "I am kind, empathetic, and care about others feelings",
        "I enjoy helping people and cooperating with others",
        "I value harmony and avoid conflicts",
    ],
    "neuroticism": [
        "I often feel stressed, anxious, or worried",
        "I am sensitive to criticism and get upset easily",
        "My mood changes frequently and I overthink things",
    ],
}

# Keyword signals for each trait (boosts trait score when found in profile data)
TRAIT_KEYWORDS: dict[str, list[str]] = {
    "openness": [
        "travel", "art", "photography", "music", "reading", "creative",
        "philosophy", "culture", "adventure", "exploring", "writing",
        "design", "film", "theater", "meditation", "yoga", "sci-fi",
        "non-fiction", "indie", "jazz", "classical",
    ],
    "conscientiousness": [
        "fitness", "running", "gym", "planning", "organizing", "coding",
        "programming", "engineering", "science", "research", "business",
        "management", "finance", "goal", "discipline", "productivity",
    ],
    "extraversion": [
        "dancing", "parties", "socializing", "networking", "karaoke",
        "festivals", "concerts", "sports", "team", "group", "meeting",
        "people", "events", "hangout", "club", "bar",
    ],
    "agreeableness": [
        "volunteering", "helping", "community", "charity", "animals",
        "gardening", "cooking", "baking", "sharing", "family", "caring",
        "teaching", "mentoring", "nurturing", "pets",
    ],
    "neuroticism": [
        "anxiety", "stress", "overthinking", "sensitive", "emotional",
        "worry", "nervous", "insomnia", "therapy",
    ],
}

# Communication style keywords
COMMUNICATION_SIGNALS: dict[str, list[str]] = {
    "casual_friendly": [
        "hangout", "chill", "fun", "laugh", "humor", "vibe", "easy-going",
    ],
    "intellectual": [
        "philosophy", "science", "debate", "research", "reading", "academic",
        "non-fiction", "podcast", "learning",
    ],
    "adventurous": [
        "travel", "adventure", "explore", "hiking", "surfing", "camping",
        "backpacking", "road trip", "extreme",
    ],
    "creative": [
        "art", "music", "writing", "photography", "design", "film",
        "theater", "painting", "creative", "craft",
    ],
}

LIFESTYLE_MAP: dict[str, list[str]] = {
    "adventurous": [
        "travel", "hiking", "surfing", "camping", "adventure", "explore",
        "backpacking", "climbing", "skiing",
    ],
    "creative": [
        "art", "music", "writing", "photography", "design", "film",
        "theater", "painting", "creative",
    ],
    "active": [
        "fitness", "running", "gym", "sports", "yoga", "cycling",
        "swimming", "dancing", "martial arts",
    ],
    "social": [
        "parties", "socializing", "networking", "events", "festivals",
        "concerts", "hangout", "group", "club",
    ],
    "intellectual": [
        "reading", "philosophy", "science", "research", "podcast",
        "learning", "non-fiction", "debate",
    ],
    "homebody": [
        "cooking", "baking", "gardening", "gaming", "netflix", "reading",
        "home", "crafts", "puzzles",
    ],
}


def _collect_all_text(profile: dict) -> str:
    """Collect all profile text into a single string for embedding."""
    parts = []
    if profile.get("bio"):
        parts.append(profile["bio"])
    if profile.get("here_for"):
        parts.append(profile["here_for"])
    if profile.get("profession"):
        parts.append(f"Works as {profile['profession']}")

    for field in [
        "interests", "hobbies", "skills", "activities",
        "music", "movies", "books", "socializing", "likes",
    ]:
        items = profile.get(field, [])
        if items:
            parts.append(f"{field}: {', '.join(items)}")

    return ". ".join(parts)


def _collect_all_keywords(profile: dict) -> set[str]:
    """Collect all keywords from profile fields for trait matching."""
    keywords: set[str] = set()
    for field in [
        "interests", "hobbies", "skills", "activities",
        "music", "movies", "books", "socializing", "likes",
    ]:
        for item in profile.get(field, []):
            keywords.add(item.lower().strip())

    # Also extract words from bio and here_for
    for text_field in ["bio", "here_for"]:
        text = profile.get(text_field, "")
        if text:
            keywords.update(word.lower().strip(".,!?;:") for word in text.split())

    return keywords


def _keyword_score(keywords: set[str], trait_keywords: list[str]) -> float:
    """Calculate a trait score based on keyword matches (0-1)."""
    if not keywords:
        return 0.0
    matches = sum(1 for kw in trait_keywords if kw in keywords)
    # Normalize: cap at 5 matches for full score
    return min(matches / 5.0, 1.0)


def _embedding_score(profile_text: str, trait_anchors: list[str]) -> float:
    """Calculate trait score by comparing profile embedding to trait anchors."""
    if not profile_text.strip():
        return 0.5  # neutral

    profile_emb = text_embedder.embed(profile_text)
    anchor_embs = text_embedder.embed_batch(trait_anchors)

    # Average cosine similarity (embeddings are already normalized)
    import numpy as np

    profile_vec = np.array(profile_emb)
    similarities = [
        float(np.dot(profile_vec, np.array(anchor_emb)))
        for anchor_emb in anchor_embs
    ]
    avg_sim = sum(similarities) / len(similarities)

    # Map from cosine similarity range (~0.0-0.6) to 0-1 score
    return min(max(avg_sim * 2.0, 0.0), 1.0)


def _calculate_confidence(profile: dict) -> dict[str, float]:
    """Calculate confidence per trait based on data availability."""
    data_points = 0
    max_points = 12

    if profile.get("bio") and len(profile["bio"]) > 20:
        data_points += 2
    elif profile.get("bio"):
        data_points += 1

    if profile.get("here_for"):
        data_points += 1
    if profile.get("profession"):
        data_points += 1

    for field in [
        "interests", "hobbies", "skills", "activities",
        "music", "movies", "books", "socializing",
    ]:
        if profile.get(field):
            data_points += 1

    base_confidence = min(data_points / max_points, 1.0)

    # Traits that are harder to infer get lower confidence
    return {
        "openness": min(base_confidence * 1.1, 1.0),
        "conscientiousness": base_confidence * 0.8,
        "extraversion": min(base_confidence * 1.0, 1.0),
        "agreeableness": base_confidence * 0.85,
        "neuroticism": base_confidence * 0.5,  # hardest to infer from profile
    }


def _detect_communication_style(keywords: set[str]) -> str:
    """Detect communication style from profile keywords."""
    best_style = "casual_friendly"
    best_score = 0

    for style, style_keywords in COMMUNICATION_SIGNALS.items():
        score = sum(1 for kw in style_keywords if kw in keywords)
        if score > best_score:
            best_score = score
            best_style = style

    return best_style


def _detect_lifestyle(keywords: set[str]) -> list[str]:
    """Detect lifestyle indicators from profile keywords."""
    lifestyles = []
    for lifestyle, lifestyle_keywords in LIFESTYLE_MAP.items():
        score = sum(1 for kw in lifestyle_keywords if kw in keywords)
        if score >= 2:
            lifestyles.append(lifestyle)

    return lifestyles if lifestyles else ["balanced"]


def analyze_profile(profile: dict) -> dict:
    """
    Analyze a user profile and extract personality traits.

    Combines keyword matching with embedding similarity to trait anchors.
    Returns Big Five scores, confidence, communication style, and summary.
    """
    profile_text = _collect_all_text(profile)
    keywords = _collect_all_keywords(profile)

    # Calculate Big Five scores: 40% keyword, 60% embedding
    big_five = {}
    for trait in ["openness", "conscientiousness", "extraversion", "agreeableness", "neuroticism"]:
        kw_score = _keyword_score(keywords, TRAIT_KEYWORDS[trait])
        emb_score = _embedding_score(profile_text, TRAIT_ANCHORS[trait])
        big_five[trait] = round(0.4 * kw_score + 0.6 * emb_score, 2)

    confidence = {k: round(v, 2) for k, v in _calculate_confidence(profile).items()}
    communication_style = _detect_communication_style(keywords)
    social_energy = big_five["extraversion"]
    lifestyle = _detect_lifestyle(keywords)

    # Generate summary
    high_traits = [t for t, v in big_five.items() if v >= 0.6]
    summary_parts = []
    if high_traits:
        trait_names = ", ".join(t.replace("_", " ") for t in high_traits)
        summary_parts.append(f"Shows strong {trait_names}")
    if lifestyle:
        summary_parts.append(f"Lifestyle: {', '.join(lifestyle)}")
    if communication_style:
        summary_parts.append(f"Communication: {communication_style.replace('_', ' ')}")
    summary = ". ".join(summary_parts) if summary_parts else "Insufficient data for personality summary"

    return {
        "big_five": big_five,
        "confidence": confidence,
        "communication_style": communication_style,
        "social_energy": round(social_energy, 2),
        "lifestyle": lifestyle,
        "summary": summary,
    }
