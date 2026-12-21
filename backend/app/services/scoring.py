"""Unified ArcFace cosine-to-confidence calibration and match tier labels.

Single source of truth shared by local vector search, live web re-ranking,
API responses, and tests.
"""

from __future__ import annotations


def calibrate_face_confidence(cosine_similarity: float) -> float:
    """Map raw ArcFace 512D cosine similarity to a calibrated 0.0-99.9 display score."""
    sim = float(cosine_similarity)
    if sim >= 0.65:
        val = 90.0 + min(9.9, ((sim - 0.65) / 0.35) * 9.9)
    elif sim >= 0.50:
        val = 80.0 + ((sim - 0.50) / 0.15) * 9.9
    elif sim >= 0.38:
        val = 66.0 + ((sim - 0.38) / 0.12) * 13.9
    elif sim >= 0.26:
        val = 50.0 + ((sim - 0.26) / 0.12) * 15.9
    elif sim >= 0.15:
        val = 32.0 + ((sim - 0.15) / 0.11) * 17.9
    else:
        val = max(0.0, (max(0.0, sim) / 0.15) * 31.9)
    return round(min(99.9, max(0.0, val)), 1)


def get_match_tier(confidence: float, biometrically_verified: bool = True) -> str:
    """Return the calibrated human-readable tier label for a search candidate."""
    if not biometrically_verified:
        return "Unverified Web Lead"
    if confidence >= 85.0:
        return "Definite Match"
    if confidence >= 72.0:
        return "High Confidence"
    if confidence >= 58.0:
        return "Strong Lookalike"
    if confidence >= 42.0:
        return "Similar Features"
    return "Low Similarity"
