"""
Fake Profile Detection — ML Pipeline
Supports: Instagram, Twitter/X, Facebook, LinkedIn
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.pipeline import Pipeline
import joblib
import os

# ── 1. Synthetic Dataset Generation ───────────────────────────────────────────

def generate_dataset(n_samples=5000, random_state=42):
    """
    Generate a synthetic dataset of social media profiles.
    Each row is a profile with features that distinguish real vs fake accounts.
    """
    rng = np.random.default_rng(random_state)

    # --- FAKE profiles (label = 1) ---
    n_fake = n_samples // 2

    fake = pd.DataFrame({
        # Follower/following ratio — fakes tend to follow many, have few followers
        "follower_count":        rng.integers(0, 300, n_fake),
        "following_count":       rng.integers(500, 5000, n_fake),

        # Account age in days — fakes are usually new
        "account_age_days":      rng.integers(1, 180, n_fake),

        # Post frequency (posts per week) — fakes post erratically
        "posts_per_week":        rng.uniform(0, 1.5, n_fake),

        # Profile completeness score 0–1
        "has_profile_picture":   rng.choice([0, 1], n_fake, p=[0.6, 0.4]),
        "has_bio":               rng.choice([0, 1], n_fake, p=[0.7, 0.3]),
        "bio_length":            rng.integers(0, 30, n_fake),

        # Engagement rate (likes+comments / followers) — fakes have near-zero
        "engagement_rate":       rng.uniform(0.0, 0.02, n_fake),

        # Caption/text analysis signals
        "avg_caption_length":    rng.integers(0, 40, n_fake),
        "emoji_ratio":           rng.uniform(0.0, 0.05, n_fake),
        "url_in_bio":            rng.choice([0, 1], n_fake, p=[0.3, 0.7]),
        "spam_keyword_score":    rng.uniform(0.3, 1.0, n_fake),

        # Total posts
        "total_posts":           rng.integers(0, 20, n_fake),

        "label": 1
    })

    # --- REAL profiles (label = 0) ---
    n_real = n_samples - n_fake

    real = pd.DataFrame({
        "follower_count":        rng.integers(100, 50000, n_real),
        "following_count":       rng.integers(50, 2000, n_real),
        "account_age_days":      rng.integers(180, 3650, n_real),
        "posts_per_week":        rng.uniform(1.0, 10.0, n_real),
        "has_profile_picture":   rng.choice([0, 1], n_real, p=[0.05, 0.95]),
        "has_bio":               rng.choice([0, 1], n_real, p=[0.1, 0.9]),
        "bio_length":            rng.integers(10, 200, n_real),
        "engagement_rate":       rng.uniform(0.01, 0.15, n_real),
        "avg_caption_length":    rng.integers(30, 300, n_real),
        "emoji_ratio":           rng.uniform(0.01, 0.3, n_real),
        "url_in_bio":            rng.choice([0, 1], n_real, p=[0.5, 0.5]),
        "spam_keyword_score":    rng.uniform(0.0, 0.2, n_real),
        "total_posts":           rng.integers(10, 1000, n_real),
        "label": 0
    })

    df = pd.concat([fake, real], ignore_index=True).sample(
        frac=1, random_state=random_state
    ).reset_index(drop=True)

    return df


# ── 2. Feature Engineering ─────────────────────────────────────────────────────

FEATURE_COLS = [
    "follower_count",
    "following_count",
    "follower_following_ratio",   # engineered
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
    "profile_completeness",       # engineered
]

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # Follower / following ratio (avoid div-by-zero)
    df["follower_following_ratio"] = df["follower_count"] / (
        df["following_count"] + 1
    )

    # Profile completeness: weighted sum of profile signals
    df["profile_completeness"] = (
        df["has_profile_picture"] * 0.4 +
        df["has_bio"] * 0.3 +
        (df["bio_length"].clip(0, 150) / 150) * 0.3
    )

    return df


# ── 3. Model Training ──────────────────────────────────────────────────────────

def train_model(df: pd.DataFrame):
    df = engineer_features(df)

    X = df[FEATURE_COLS]
    y = df["label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("clf",    RandomForestClassifier(
            n_estimators=200,
            max_depth=12,
            min_samples_leaf=4,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        ))
    ])

    pipeline.fit(X_train, y_train)

    # ── Evaluation ──
    y_pred  = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)[:, 1]

    print("=" * 55)
    print("  Fake Profile Detection Model — Evaluation Report")
    print("=" * 55)
    print(classification_report(y_test, y_pred, target_names=["Real", "Fake"]))
    print(f"  ROC-AUC Score : {roc_auc_score(y_test, y_proba):.4f}")
    cv_scores = cross_val_score(pipeline, X, y, cv=5, scoring="roc_auc")
    print(f"  5-Fold CV AUC : {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
    print("=" * 55)

    return pipeline, (X_test, y_test)


# ── 4. Save / Load ─────────────────────────────────────────────────────────────

MODEL_PATH = os.path.join(os.path.dirname(__file__), "fake_profile_model.pkl")

def save_model(pipeline, path: str = MODEL_PATH):
    joblib.dump(pipeline, path)
    print(f"  Model saved → {path}")

def load_model(path: str = MODEL_PATH):
    return joblib.load(path)


# ── 5. Prediction API ──────────────────────────────────────────────────────────

def build_profile_features(profile: dict) -> pd.DataFrame:
    """
    Convert a raw profile dict (from your API scraper) into a feature DataFrame.

    Expected keys (all optional — missing values are imputed):
        follower_count, following_count, account_age_days,
        posts_per_week, has_profile_picture, has_bio, bio_length,
        engagement_rate, avg_caption_length, emoji_ratio,
        url_in_bio, spam_keyword_score, total_posts
    """
    defaults = {
        "follower_count":     0,
        "following_count":    0,
        "account_age_days":   0,
        "posts_per_week":     0.0,
        "has_profile_picture": 0,
        "has_bio":            0,
        "bio_length":         0,
        "engagement_rate":    0.0,
        "avg_caption_length": 0,
        "emoji_ratio":        0.0,
        "url_in_bio":         0,
        "spam_keyword_score": 0.0,
        "total_posts":        0,
    }
    merged = {**defaults, **profile}
    df = pd.DataFrame([merged])
    return engineer_features(df)[FEATURE_COLS]


def predict(profile: dict, pipeline=None) -> dict:
    """
    Predict whether a profile is fake.

    Args:
        profile: dict with profile fields (see build_profile_features)
        pipeline: trained sklearn pipeline (loads from disk if None)

    Returns:
        {
            "is_fake": bool,
            "confidence": float (0–1),
            "risk_level": "Low" | "Medium" | "High",
            "fake_probability": float,
            "real_probability": float,
        }
    """
    if pipeline is None:
        pipeline = load_model()

    features = build_profile_features(profile)
    proba    = pipeline.predict_proba(features)[0]  # [real_prob, fake_prob]

    fake_prob = float(proba[1])
    is_fake   = fake_prob >= 0.5

    if fake_prob < 0.35:
        risk = "Low"
    elif fake_prob < 0.65:
        risk = "Medium"
    else:
        risk = "High"

    return {
        "is_fake":          is_fake,
        "confidence":       round(max(proba), 4),
        "risk_level":       risk,
        "fake_probability": round(fake_prob, 4),
        "real_probability": round(float(proba[0]), 4),
    }


# ── 6. Feature Importance ──────────────────────────────────────────────────────

def feature_importance(pipeline) -> pd.DataFrame:
    clf = pipeline.named_steps["clf"]
    importance_df = pd.DataFrame({
        "feature":    FEATURE_COLS,
        "importance": clf.feature_importances_,
    }).sort_values("importance", ascending=False)
    return importance_df


# ── 7. Entry point ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("\n[1] Generating synthetic dataset …")
    df = generate_dataset(n_samples=5000)
    print(f"    Dataset: {len(df)} profiles — {df['label'].sum()} fake, "
          f"{(df['label']==0).sum()} real\n")

    print("[2] Training model …\n")
    pipeline, _ = train_model(df)

    print("\n[3] Saving model …")
    save_model(pipeline)

    print("\n[4] Top feature importances:")
    fi = feature_importance(pipeline)
    print(fi.to_string(index=False))

    print("\n[5] Sample predictions:")
    samples = [
        {
            "name": "Suspicious account",
            "follower_count": 12, "following_count": 3400,
            "account_age_days": 15, "posts_per_week": 0.2,
            "has_profile_picture": 0, "has_bio": 0, "bio_length": 0,
            "engagement_rate": 0.001, "avg_caption_length": 5,
            "emoji_ratio": 0.01, "url_in_bio": 1,
            "spam_keyword_score": 0.85, "total_posts": 3,
        },
        {
            "name": "Looks real",
            "follower_count": 4200, "following_count": 380,
            "account_age_days": 1200, "posts_per_week": 3.5,
            "has_profile_picture": 1, "has_bio": 1, "bio_length": 95,
            "engagement_rate": 0.06, "avg_caption_length": 120,
            "emoji_ratio": 0.12, "url_in_bio": 0,
            "spam_keyword_score": 0.05, "total_posts": 250,
        },
    ]

    for s in samples:
        name = s.pop("name")
        result = predict(s, pipeline)
        print(f"\n  [{name}]")
        for k, v in result.items():
            print(f"    {k}: {v}")
