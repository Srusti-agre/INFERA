"""
ML model loader — loads the model once and exposes predict().
Drop the fake_profile_model.pkl into backend/ml/
"""
import logging
import os
import pandas as pd
import numpy as np
from django.conf import settings

logger = logging.getLogger(__name__)

_pipeline = None

FEATURE_COLS = [
    "follower_count",
    "following_count",
    "follower_following_ratio",
    "account_age_days",
    "posts_per_week",
    "has_profile_picture",
    "has_bio",
    "bio_length",
    "engagement_rate",
    "avg_caption_length",
    "emoji_ratio",
    "url_in_bio",
    "spam_keyword_score",
    "total_posts",
    "profile_completeness",
]

def _load():
    global _pipeline
    if _pipeline is not None:
        return _pipeline
    try:
        import joblib
        path = settings.ML_MODEL_PATH
        _pipeline = joblib.load(path)
        logger.info("ML model loaded from %s", path)
    except Exception as e:
        logger.error("Failed to load ML model: %s", e)
        _pipeline = None
    return _pipeline


def _engineer(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["follower_following_ratio"] = df["follower_count"] / (df["following_count"] + 1)
    df["profile_completeness"] = (
        df["has_profile_picture"] * 0.4 +
        df["has_bio"] * 0.3 +
        (df["bio_length"].clip(0, 150) / 150) * 0.3
    )
    return df


def predict(profile: dict) -> dict:
    """
    Run fake-profile prediction on a raw profile dict.
    Falls back to a heuristic score if the model isn't loaded.
    """
    pipeline = _load()

    defaults = {
        "follower_count": 0, "following_count": 0, "account_age_days": 0,
        "posts_per_week": 0.0, "has_profile_picture": 0, "has_bio": 0,
        "bio_length": 0, "engagement_rate": 0.0, "avg_caption_length": 0,
        "emoji_ratio": 0.0, "url_in_bio": 0, "spam_keyword_score": 0.0,
        "total_posts": 0,
    }
    merged = {**defaults, **profile}
    df = _engineer(pd.DataFrame([merged]))[FEATURE_COLS]

    if pipeline:
        proba     = pipeline.predict_proba(df)[0]
        fake_prob = float(proba[1])
    else:
        # Heuristic fallback
        ratio      = merged["follower_count"] / (merged["following_count"] + 1)
        fake_prob  = max(0.0, min(1.0, 1 - ratio * 0.3))

    is_fake = fake_prob >= 0.5
    risk    = "Low" if fake_prob < 0.35 else ("Medium" if fake_prob < 0.65 else "High")

    return {
        "is_fake":          is_fake,
        "confidence":       round(max(fake_prob, 1 - fake_prob), 4),
        "risk_level":       risk,
        "fake_probability": round(fake_prob, 4),
        "real_probability": round(1 - fake_prob, 4),
    }
