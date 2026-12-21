from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.core.security import SlidingWindowRateLimiter, UnsafeURLError, validate_public_http_url
from app.main import app
from app.services.feedback import _as_utc
from app.services.web_search import (
    WebCandidate,
    WebFaceSearchService,
    _prioritize_and_dedupe,
    _select_balanced_pools,
)


@pytest.mark.parametrize(
    "bad_url",
    [
        "",
        "file:///etc/passwd",
        "ftp://example.com/image.jpg",
        "http://localhost:8000/health",
        "http://127.0.0.1:8000/health",
        "http://[::1]:8000/health",
        "http://169.254.169.254/latest/meta-data/",
        "http://10.0.0.1/internal",
        "http://192.168.1.1/admin",
        "http://172.16.0.5/secret",
        "http://user:pass@example.com/photo.jpg",
        "http://service.internal/data",
    ],
)
def test_validate_public_http_url_blocks_unsafe_targets(bad_url: str) -> None:
    with pytest.raises(UnsafeURLError):
        validate_public_http_url(bad_url)


def test_rate_limiter_enforces_window() -> None:
    limiter = SlidingWindowRateLimiter(max_keys=100)
    ok1, _ = limiter.check("1.2.3.4:/search", limit=2, window_seconds=60.0)
    ok2, _ = limiter.check("1.2.3.4:/search", limit=2, window_seconds=60.0)
    ok3, retry = limiter.check("1.2.3.4:/search", limit=2, window_seconds=60.0)
    assert ok1 and ok2
    assert not ok3
    assert retry >= 1


def test_yandex_prioritized_ahead_of_google_lens_and_balanced_pool() -> None:
    lens = [
        WebCandidate(f"https://lens.example/{i}.jpg", f"https://lens.example/p/{i}", engine="google_lens")
        for i in range(40)
    ]
    yandex = [
        WebCandidate(f"https://yandex.example/{i}.jpg", f"https://yandex.example/p/{i}", engine="yandex")
        for i in range(20)
    ]
    fc = [WebCandidate("https://fc.example/0.jpg", "https://fc.example/p/0", engine="facecheck")]

    merged = _prioritize_and_dedupe(fc, yandex, lens, max_total=80)
    assert merged[0].engine == "facecheck"
    assert merged[1].engine == "yandex"

    deep_pool, remaining = _select_balanced_pools(
        merged, deep_limit=24, remaining_limit=12, biometric_quota=18, lens_quota=6
    )
    deep_engines = [c.engine for c in deep_pool]
    assert deep_engines.count("facecheck") == 1
    assert deep_engines.count("yandex") == 17
    assert deep_engines.count("google_lens") == 6
    assert len(remaining) == 12


def test_unverified_candidates_never_outrank_verified_matches() -> None:
    pipeline = MagicMock()
    service = WebFaceSearchService(pipeline=pipeline, api_key_override="dummy")
    # 24 candidates fill deep_pool (25th lands in unscored remaining_pool)
    candidates = [
        WebCandidate("https://a.example/face.jpg", "https://a.example/page", engine="yandex"),
        WebCandidate("https://b.example/noface.jpg", "https://b.example/page", engine="yandex"),
    ] + [
        WebCandidate(f"https://extra.example/{i}.jpg", "https://extra.example/page", engine="google_lens")
        for i in range(23)
    ]
    probe = np.ones(512, dtype=np.float32)
    probe /= np.linalg.norm(probe)

    scores = [0.12, -1.0] + [-1.0] * 22
    with (
        patch("app.services.web_search.safe_download_bytes", new=AsyncMock(return_value=b"x" * 500)),
        patch.object(service, "_score_candidate_bytes", side_effect=scores),
    ):
        matches = asyncio.run(service.search_and_rerank(probe, candidates, top_k=30))

    assert len(matches) == 25
    # Even a low verified similarity (0.12) MUST rank above ALL unverified/failed/unscored candidates (0.0)
    assert matches[0].biometrically_verified is True
    assert matches[0].raw_cosine_similarity == 0.12
    assert matches[0].source_image_url == "https://a.example/face.jpg"
    assert all(m.biometrically_verified is False for m in matches[1:])
    assert all(m.raw_cosine_similarity == 0.0 and m.confidence_percent == 0.0 for m in matches[1:])


def test_as_utc_normalizes_naive_sqlite_datetime() -> None:
    naive = datetime.now(UTC).replace(tzinfo=None) - timedelta(seconds=1)
    aware = _as_utc(naive)
    assert aware.tzinfo is not None
    assert aware < datetime.now(UTC)


def test_api_health_feedback_crawl_ssrf_and_security_headers() -> None:
    client = TestClient(app, raise_server_exceptions=False)

    # 1. Single clean /health route with accurate model metadata & security headers
    h = client.get("/health")
    assert h.status_code == 200
    body = h.json()
    assert body["status"] == "online"
    assert "SCRFD-10GF" in body["detector"]
    assert "ArcFace-R50" in body["recognizer"]
    assert h.headers["x-content-type-options"] == "nosniff"
    assert h.headers["x-frame-options"] == "DENY"
    assert h.headers["referrer-policy"] == "no-referrer"

    # 2. /feedback on transient live web match UUIDs MUST return 200 (not 500 ValidationError)
    fb = client.post(
        "/feedback",
        json={
            "search_id": str(uuid4()),
            "indexed_face_id": str(uuid4()),
            "is_match": True,
        },
    )
    assert fb.status_code == 200
    assert fb.json()["status"] == "recorded"
    assert fb.json()["feedback_id"]

    # 3. /crawl blocks SSRF target immediately with 400
    cr = client.post("/crawl", json={"page_url": "http://127.0.0.1:8000/health", "max_images": 5})
    assert cr.status_code == 400
