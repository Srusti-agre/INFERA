"""
Firebase integration — initializes the app once and exposes
helper functions to read/write scan results to Firestore.
"""
import os
import logging
from django.conf import settings

logger = logging.getLogger(__name__)

_db = None

def _get_db():
    global _db
    if _db is not None:
        return _db

    try:
        import firebase_admin
        from firebase_admin import credentials, firestore

        if not firebase_admin._apps:
            cred_path = settings.FIREBASE_CREDENTIALS
            if os.path.exists(cred_path):
                cred = credentials.Certificate(cred_path)
                firebase_admin.initialize_app(cred)
                logger.info("Firebase initialised from %s", cred_path)
            else:
                logger.warning(
                    "Firebase credentials not found at %s — "
                    "running without Firebase persistence.", cred_path
                )
                return None

        _db = firestore.client()
    except Exception as e:
        logger.error("Firebase init failed: %s", e)
        _db = None

    return _db


def save_scan_result(platform: str, username: str, result: dict) -> str | None:
    """
    Persist a scan result to Firestore.
    Returns the document ID, or None if Firebase is unavailable.
    """
    db = _get_db()
    if db is None:
        return None

    doc_ref = db.collection("scan_results").document()
    doc_ref.set({
        "platform": platform,
        "username": username,
        "result":   result,
        "timestamp": __import__("datetime").datetime.utcnow().isoformat(),
    })
    return doc_ref.id


def get_recent_scans(limit: int = 50) -> list[dict]:
    """Return the most recent scan results from Firestore."""
    db = _get_db()
    if db is None:
        return []

    docs = (
        db.collection("scan_results")
        .order_by("timestamp", direction="DESCENDING")
        .limit(limit)
        .stream()
    )
    return [{"id": d.id, **d.to_dict()} for d in docs]


def get_stats() -> dict:
    """Return aggregate stats for the dashboard."""
    db = _get_db()
    if db is None:
        return {"total": 0, "fake": 0, "real": 0, "platforms": {}}

    docs = list(db.collection("scan_results").stream())
    total  = len(docs)
    fake   = sum(1 for d in docs if d.to_dict().get("result", {}).get("is_fake"))
    real   = total - fake

    platforms: dict[str, int] = {}
    for d in docs:
        p = d.to_dict().get("platform", "unknown")
        platforms[p] = platforms.get(p, 0) + 1

    return {"total": total, "fake": fake, "real": real, "platforms": platforms}
