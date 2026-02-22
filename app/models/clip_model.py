import io
import logging

import numpy as np
import open_clip
import torch
from PIL import Image

from app.config import settings

logger = logging.getLogger(__name__)

# Predefined categories for CLIP zero-shot classification
ACTIVITY_LABELS = [
    "hiking", "cooking", "travel", "sports", "music", "reading",
    "gaming", "photography", "yoga", "dancing", "swimming", "cycling",
    "art", "gardening", "fitness", "camping", "surfing", "skiing",
    "running", "meditation",
]

SETTING_LABELS = [
    "outdoor", "indoor", "urban", "nature", "beach", "mountain",
    "restaurant", "home", "gym", "office", "park", "concert",
    "bar", "museum", "countryside",
]

SOCIAL_STYLE_LABELS = [
    "solo person",
    "couple",
    "small group of friends",
    "large group or party",
]

AESTHETIC_LABELS = [
    "casual_relaxed", "active_sporty", "formal_elegant",
    "creative_artistic", "adventurous_outdoorsy", "cozy_homebody",
]


class CLIPAnalyzer:
    """Wrapper around OpenCLIP for image analysis and embedding."""

    def __init__(self) -> None:
        self.model = None
        self.preprocess = None
        self.tokenizer = None

    def load(self) -> None:
        logger.info(
            "Loading CLIP model: %s (pretrained: %s)",
            settings.clip_model,
            settings.clip_pretrained,
        )
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            settings.clip_model,
            pretrained=settings.clip_pretrained,
            cache_dir=settings.model_cache_dir,
        )
        self.tokenizer = open_clip.get_tokenizer(settings.clip_model)
        self.model.eval()
        logger.info("CLIP model loaded.")

    def get_image_embedding(self, image: Image.Image) -> list[float]:
        if self.model is None or self.preprocess is None:
            raise RuntimeError("Model not loaded. Call load() first.")

        image_input = self.preprocess(image).unsqueeze(0)
        with torch.no_grad():
            image_features = self.model.encode_image(image_input)
            image_features = image_features / image_features.norm(dim=-1, keepdim=True)
        return image_features.squeeze().tolist()

    def classify_image(
        self, image: Image.Image, labels: list[str], top_k: int = 3
    ) -> list[dict[str, float]]:
        if self.model is None or self.preprocess is None or self.tokenizer is None:
            raise RuntimeError("Model not loaded. Call load() first.")

        image_input = self.preprocess(image).unsqueeze(0)
        text_tokens = self.tokenizer(labels)

        with torch.no_grad():
            image_features = self.model.encode_image(image_input)
            text_features = self.model.encode_text(text_tokens)

            image_features = image_features / image_features.norm(dim=-1, keepdim=True)
            text_features = text_features / text_features.norm(dim=-1, keepdim=True)

            similarity = (image_features @ text_features.T).squeeze()
            probs = torch.softmax(similarity * 100, dim=-1)

        top_indices = probs.argsort(descending=True)[:top_k]
        return [
            {"label": labels[i], "score": float(probs[i])}
            for i in top_indices
            if float(probs[i]) > 0.05
        ]

    def analyze_image(self, image: Image.Image) -> dict:
        activities = self.classify_image(image, ACTIVITY_LABELS, top_k=4)
        settings_result = self.classify_image(image, SETTING_LABELS, top_k=3)
        social = self.classify_image(image, SOCIAL_STYLE_LABELS, top_k=1)
        aesthetic = self.classify_image(image, AESTHETIC_LABELS, top_k=2)

        return {
            "activities": [r["label"] for r in activities],
            "settings": [r["label"] for r in settings_result],
            "social_style": social[0]["label"] if social else "unknown",
            "aesthetic": aesthetic[0]["label"] if aesthetic else "unknown",
        }

    def load_image_from_bytes(self, image_bytes: bytes) -> Image.Image:
        return Image.open(io.BytesIO(image_bytes)).convert("RGB")

    @property
    def is_loaded(self) -> bool:
        return self.model is not None


# Singleton instance
clip_analyzer = CLIPAnalyzer()
