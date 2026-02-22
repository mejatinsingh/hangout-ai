"""
Image analysis service using CLIP.

Combines CLIP zero-shot classification with image embeddings to extract
structured traits from profile images.
"""

import logging

from PIL import Image

from app.models.clip_model import clip_analyzer

logger = logging.getLogger(__name__)


def analyze_image(image: Image.Image, return_embedding: bool = False) -> dict:
    """
    Analyze a single profile image using CLIP.

    Returns structured traits (activities, settings, social style, aesthetic)
    and optionally the raw CLIP image embedding.
    """
    traits = clip_analyzer.analyze_image(image)

    # Build human-readable summary from traits
    summary_parts = []
    if traits["activities"]:
        summary_parts.append(f"Activities: {', '.join(traits['activities'])}")
    if traits["settings"]:
        summary_parts.append(f"Settings: {', '.join(traits['settings'])}")
    if traits["social_style"] != "unknown":
        summary_parts.append(f"Social: {traits['social_style']}")
    if traits["aesthetic"] != "unknown":
        summary_parts.append(f"Vibe: {traits['aesthetic'].replace('_', ' ')}")

    summary = ". ".join(summary_parts) if summary_parts else "Unable to extract traits from image"

    result = {
        "traits": traits,
        "summary": summary,
    }

    if return_embedding:
        result["embedding"] = clip_analyzer.get_image_embedding(image)

    return result


def analyze_multiple_images(
    images: list[Image.Image], return_embeddings: bool = False
) -> dict:
    """
    Analyze multiple profile images and merge traits.

    Combines traits across all images, deduplicating and taking the most
    common social style and aesthetic.
    """
    all_activities: list[str] = []
    all_settings: list[str] = []
    social_styles: list[str] = []
    aesthetics: list[str] = []
    summaries: list[str] = []
    embeddings: list[list[float]] = []

    for image in images:
        result = analyze_image(image, return_embedding=return_embeddings)
        all_activities.extend(result["traits"]["activities"])
        all_settings.extend(result["traits"]["settings"])
        social_styles.append(result["traits"]["social_style"])
        aesthetics.append(result["traits"]["aesthetic"])
        summaries.append(result["summary"])
        if return_embeddings and "embedding" in result:
            embeddings.append(result["embedding"])

    # Deduplicate while preserving order
    unique_activities = list(dict.fromkeys(all_activities))
    unique_settings = list(dict.fromkeys(all_settings))

    # Most common social style and aesthetic
    from collections import Counter

    social_style = Counter(social_styles).most_common(1)[0][0] if social_styles else "unknown"
    aesthetic = Counter(aesthetics).most_common(1)[0][0] if aesthetics else "unknown"

    merged = {
        "traits": {
            "activities": unique_activities[:6],
            "settings": unique_settings[:4],
            "social_style": social_style,
            "aesthetic": aesthetic,
        },
        "summary": " | ".join(summaries),
    }

    if return_embeddings and embeddings:
        # Average the embeddings
        import numpy as np

        avg_embedding = np.mean(embeddings, axis=0)
        avg_embedding = avg_embedding / np.linalg.norm(avg_embedding)
        merged["embedding"] = avg_embedding.tolist()

    return merged
