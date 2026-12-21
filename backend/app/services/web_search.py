"""Web reverse face search and deep neural re-ranking engine.

Discovers candidate web pages via FaceCheck.ID (optional), Yandex Images CBIR
(biometric facial retrieval using a 35% padded upright head crop), and Google Lens,
then safely downloads and scores candidates with SCRFD multi-face detection, Umeyama
alignment, and ArcFace 512D flip-TTA embeddings.

Key integrity guarantees:
- Yandex CBIR and FaceCheck candidates are strictly prioritized ahead of Google Lens
  so ArcFace always evaluates real biometric candidates first.
- Unscored or no-face candidates are NEVER given fabricated cosine similarity scores
  and always rank strictly below biometrically verified matches.
- All downloads enforce SSRF validation and byte-size caps, and all CPU ONNX work is
  offloaded via asyncio.to_thread so the FastAPI event loop stays responsive.
"""

from __future__ import annotations

import asyncio
import io
import logging
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlparse
from uuid import uuid4

import cv2
import httpx
import numpy as np

from app.core.config import Settings, get_settings
from app.core.security import safe_download_bytes
from app.services.face_pipeline import (
    FacePipeline,
    align_face,
    decode_image,
    get_search_crop,
)
from app.services.face_search import SearchMatch
from app.services.scoring import calibrate_face_confidence

logger = logging.getLogger(__name__)

USER_AGENTS = [
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.2 Safari/605.1.15",
]

MAX_CANDIDATE_IMAGE_BYTES = 10 * 1024 * 1024


@dataclass(frozen=True)
class WebCandidate:
    source_image_url: str
    page_context_url: str
    title: str = ""
    domain: str = ""
    engine: str = "web"


def prepare_serpapi_upload_bytes(image_bytes: bytes) -> bytes:
    """Ensure image is encoded as JPEG/PNG under 450 KB for SerpApi's 500 KB limit."""
    if len(image_bytes) <= 450_000 and (image_bytes.startswith(b"\xff\xd8") or image_bytes.startswith(b"\x89PNG")):
        return image_bytes
    try:
        img = decode_image(image_bytes)
        h, w = img.shape[:2]
        max_dim = 1000
        if max(h, w) > max_dim:
            scale = max_dim / float(max(h, w))
            img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)

        encoded = image_bytes
        quality = 85
        ok = False
        while quality >= 25:
            ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
            if ok:
                encoded = buf.tobytes()
                if len(encoded) <= 450_000:
                    return encoded
            quality -= 15
        return encoded if ok else image_bytes
    except Exception as exc:
        logger.warning("Image preparation encountered warning: %s", exc)
        return image_bytes


def crop_face_region(image_bytes: bytes, pipeline: FacePipeline) -> bytes | None:
    """Extract an upright 35% padded head crop for external visual/biometric search."""
    try:
        img = decode_image(image_bytes)
        face, working_image = pipeline.detect_primary_face_with_image(img)
        crop_bytes = get_search_crop(working_image, face, pad_ratio=0.35)
        return prepare_serpapi_upload_bytes(crop_bytes)
    except Exception as exc:
        logger.info("Could not extract 35%% padded head crop: %s", exc)
    return None


def upload_temp_image_fallback(image_bytes: bytes) -> str | None:
    """Upload padded head crop to a temporary public host for Yandex CBIR reverse search."""
    # 1. Uguu.se - fast direct static image link
    try:
        with httpx.Client(timeout=6.0) as client:
            r = client.post("https://uguu.se/upload", files={"files[]": ("probe.jpg", image_bytes, "image/jpeg")})
            if r.status_code == 200:
                data = r.json()
                files = data.get("files", [])
                if files and files[0].get("url"):
                    return str(files[0]["url"])
    except Exception as exc:
        logger.info("Uguu upload fallback notice: %s", exc)

    # 2. Litterbox (Catbox) 1-hour failover
    try:
        with httpx.Client(timeout=6.0) as client:
            r = client.post(
                "https://litterbox.catbox.moe/resources/internals/api.php",
                data={"reqtype": "fileupload", "time": "1h"},
                files={"fileToUpload": ("probe.jpg", image_bytes, "image/jpeg")},
            )
            if r.status_code == 200 and r.text.strip().startswith("http"):
                return r.text.strip()
    except Exception as exc:
        logger.info("Litterbox upload fallback notice: %s", exc)

    return None


def _prioritize_and_dedupe(
    facecheck_candidates: list[WebCandidate],
    yandex_candidates: list[WebCandidate],
    lens_candidates: list[WebCandidate],
    max_total: int = 80,
) -> list[WebCandidate]:
    """Deduplicate candidates with strict priority: FaceCheck -> Yandex CBIR -> Google Lens."""
    seen: set[str] = set()
    ordered: list[WebCandidate] = []
    for group in (facecheck_candidates, yandex_candidates, lens_candidates):
        for cand in group:
            if cand.source_image_url not in seen:
                seen.add(cand.source_image_url)
                ordered.append(cand)
                if len(ordered) >= max_total:
                    return ordered
    return ordered


def _select_balanced_pools(
    candidates: list[WebCandidate],
    deep_limit: int = 24,
    remaining_limit: int = 12,
    biometric_quota: int = 18,
    lens_quota: int = 6,
) -> tuple[list[WebCandidate], list[WebCandidate]]:
    """Build a balanced neural re-ranking pool so Yandex/FaceCheck are never starved by Google Lens."""
    biometric = [c for c in candidates if c.engine in ("facecheck", "yandex")]
    lens = [c for c in candidates if c.engine == "google_lens"]
    other = [c for c in candidates if c.engine not in ("facecheck", "yandex", "google_lens")]

    deep_pool: list[WebCandidate] = []
    selected_urls: set[str] = set()

    def _take(src: list[WebCandidate], count: int) -> None:
        for cand in src:
            if len(deep_pool) >= deep_limit or count <= 0:
                break
            if cand.source_image_url not in selected_urls:
                deep_pool.append(cand)
                selected_urls.add(cand.source_image_url)
                count -= 1

    _take(biometric, biometric_quota)
    _take(lens, lens_quota)
    # Fill any remaining deep slots with leftover biometric, then lens, then other
    _take(biometric, deep_limit - len(deep_pool))
    _take(lens, deep_limit - len(deep_pool))
    _take(other, deep_limit - len(deep_pool))

    remaining_pool = [c for c in candidates if c.source_image_url not in selected_urls][:remaining_limit]
    return deep_pool, remaining_pool


class WebFaceSearchService:
    def __init__(
        self,
        pipeline: FacePipeline,
        settings: Settings | None = None,
        api_key_override: str | None = None,
        facecheck_key_override: str | None = None,
    ) -> None:
        self.pipeline = pipeline
        self.settings = settings or get_settings()
        self.api_key = (api_key_override or self.settings.serpapi_api_key or "").strip()
        self.facecheck_key = (facecheck_key_override or self.settings.facecheck_api_key or "").strip()

    async def fetch_web_candidates(
        self,
        image_bytes: bytes,
        face_crop_bytes: bytes | None = None,
        top_k: int = 80,
    ) -> list[WebCandidate]:
        """Discover live web candidates using FaceCheck.ID (if set), Yandex CBIR, and Google Lens."""
        facecheck_task: asyncio.Task | None = None
        yandex_task: asyncio.Task | None = None
        lens_task: asyncio.Task | None = None

        if self.facecheck_key:
            facecheck_task = asyncio.create_task(self._search_facecheck_api(image_bytes))

        if self.api_key:
            crop_bytes = face_crop_bytes
            if crop_bytes is None:
                crop_bytes = await asyncio.to_thread(crop_face_region, image_bytes, self.pipeline)

            lens_payload = crop_bytes if crop_bytes else await asyncio.to_thread(prepare_serpapi_upload_bytes, image_bytes)
            lens_task = asyncio.create_task(self._search_google_lens(lens_payload))

            if crop_bytes:
                yandex_task = asyncio.create_task(self._search_yandex_pipeline(crop_bytes))

        async def _await_list(task: asyncio.Task | None, label: str) -> list[WebCandidate]:
            if task is None:
                return []
            try:
                res = await task
                return res if isinstance(res, list) else []
            except Exception as exc:
                logger.warning("%s candidate fetch warning: %s", label, exc)
                return []

        fc_cands, yandex_cands, lens_cands = await asyncio.gather(
            _await_list(facecheck_task, "FaceCheck"),
            _await_list(yandex_task, "Yandex"),
            _await_list(lens_task, "Google Lens"),
        )

        ordered = _prioritize_and_dedupe(fc_cands, yandex_cands, lens_cands, max_total=top_k)
        logger.info(
            "Discovered web candidates: facecheck=%d, yandex=%d, google_lens=%d, merged=%d",
            len(fc_cands),
            len(yandex_cands),
            len(lens_cands),
            len(ordered),
        )
        return ordered

    async def _search_yandex_pipeline(self, face_crop_bytes: bytes) -> list[WebCandidate]:
        """Upload upright padded face crop and query Yandex Images CBIR facial index."""
        try:
            crop_url = await asyncio.to_thread(upload_temp_image_fallback, face_crop_bytes)
            if not crop_url:
                return []

            import serpapi

            client = serpapi.Client(api_key=self.api_key)
            logger.info("Querying Yandex Images CBIR facial index")
            res = await asyncio.to_thread(client.search, {"engine": "yandex_images", "url": crop_url})
            parsed = self._parse_yandex_results(res)
            logger.info("Yandex Images returned %d biometric candidates", len(parsed))
            return parsed
        except Exception as exc:
            logger.warning("Yandex facial search query warning: %s", exc)
            return []

    def _parse_yandex_results(self, results: dict[str, Any]) -> list[WebCandidate]:
        candidates: list[WebCandidate] = []
        for item in results.get("image_results", []):
            orig = (item.get("original_image") or {}).get("link")
            thumb = (item.get("thumbnail") or {}).get("link")
            img_url = orig or thumb
            page_url = item.get("link")
            if img_url and page_url:
                candidates.append(
                    WebCandidate(
                        source_image_url=img_url,
                        page_context_url=page_url,
                        title=item.get("title", ""),
                        domain=item.get("source", "") or urlparse(page_url).netloc,
                        engine="yandex",
                    )
                )

        for item in results.get("similar_images", []):
            img_info = item.get("image") or {}
            img_url = img_info.get("link") or item.get("thumbnail")
            page_url = item.get("link")
            if img_url and page_url:
                candidates.append(
                    WebCandidate(
                        source_image_url=img_url,
                        page_context_url=page_url,
                        title="Yandex Facial Match",
                        domain=urlparse(page_url).netloc,
                        engine="yandex",
                    )
                )

        return candidates

    async def _search_google_lens(self, payload_bytes: bytes) -> list[WebCandidate]:
        """Single-pass Google Lens search (conserves free SerpApi credits and allows free cached replays)."""
        import serpapi

        client = serpapi.Client(api_key=self.api_key)

        def _query_lens() -> list[WebCandidate]:
            try:
                try:
                    buf = io.BytesIO(payload_bytes)
                    buf.name = "probe.jpg"
                    upload_res = client.upload_image(buf)
                    image_id = upload_res.get("image_id")
                    if image_id:
                        logger.info("SerpApi Google Lens upload successful")
                        res = client.search(
                            {
                                "engine": "google_lens",
                                "image_id": image_id,
                                "hl": "en",
                            }
                        )
                        return self._parse_lens_results(res)
                except Exception as up_err:
                    logger.info("Direct SerpApi upload failed (%s); trying temp URL fallback", up_err)

                public_url = upload_temp_image_fallback(payload_bytes)
                if public_url:
                    logger.info("Querying Google Lens via temp URL fallback")
                    res = client.search(
                        {
                            "engine": "google_lens",
                            "url": public_url,
                            "hl": "en",
                        }
                    )
                    return self._parse_lens_results(res)
            except Exception as exc:
                logger.warning("Google Lens search failed: %s", exc)
            return []

        return await asyncio.to_thread(_query_lens)

    def _parse_lens_results(self, results: dict[str, Any]) -> list[WebCandidate]:
        candidates: list[WebCandidate] = []

        kg = results.get("knowledge_graph")
        if isinstance(kg, list):
            for item in kg:
                img_url = item.get("thumbnail") or item.get("image")
                page_url = item.get("link")
                if img_url and page_url:
                    candidates.append(
                        WebCandidate(
                            source_image_url=img_url,
                            page_context_url=page_url,
                            title=item.get("title", ""),
                            domain=urlparse(page_url).netloc,
                            engine="google_lens",
                        )
                    )
        elif isinstance(kg, dict):
            img_url = kg.get("thumbnail") or kg.get("image")
            page_url = kg.get("link")
            if img_url and page_url:
                candidates.append(
                    WebCandidate(
                        source_image_url=img_url,
                        page_context_url=page_url,
                        title=kg.get("title", ""),
                        domain=urlparse(page_url).netloc,
                        engine="google_lens",
                    )
                )

        for item in results.get("visual_matches", []):
            img_url = item.get("thumbnail") or item.get("original")
            page_url = item.get("link")
            if img_url and page_url:
                candidates.append(
                    WebCandidate(
                        source_image_url=img_url,
                        page_context_url=page_url,
                        title=item.get("title", ""),
                        domain=item.get("source", "") or urlparse(page_url).netloc,
                        engine="google_lens",
                    )
                )

        return candidates

    async def _search_facecheck_api(self, image_bytes: bytes) -> list[WebCandidate]:
        """Query optional FaceCheck.ID REST API (/api/upload_pic + /api/search)."""
        candidates: list[WebCandidate] = []
        try:
            headers = {"Authorization": f"Bearer {self.facecheck_key}"}
            async with httpx.AsyncClient(timeout=30.0) as client:
                files = {"images": ("probe.jpg", image_bytes, "image/jpeg")}
                up_resp = await client.post("https://facecheck.id/api/upload_pic", headers=headers, files=files)
                if up_resp.status_code != 200:
                    logger.warning("FaceCheck upload failed: HTTP %s", up_resp.status_code)
                    return []
                id_search = up_resp.json().get("id_search")
                if not id_search:
                    return []

                search_payload = {"id_search": id_search}
                for _ in range(10):
                    await asyncio.sleep(2.0)
                    sr_resp = await client.post("https://facecheck.id/api/search", headers=headers, json=search_payload)
                    if sr_resp.status_code == 200:
                        data = sr_resp.json()
                        items = (data.get("output") or {}).get("items", [])
                        if items:
                            for it in items:
                                img_url = it.get("url_image") or it.get("base64")
                                page_url = it.get("url")
                                if img_url and page_url:
                                    candidates.append(
                                        WebCandidate(
                                            source_image_url=img_url,
                                            page_context_url=page_url,
                                            title=str(it.get("group", "FaceCheck match")),
                                            domain=urlparse(page_url).netloc,
                                            engine="facecheck",
                                        )
                                    )
                            break
                        if data.get("progress", 0) >= 100:
                            break
        except Exception as exc:
            logger.warning("FaceCheck.ID API query encountered error: %s", exc)
        return candidates

    def _score_candidate_bytes(self, image_bytes: bytes, probe_vector: np.ndarray) -> float:
        """Decode image, detect all faces, align with Umeyama, embed with flip-TTA, return max cosine sim."""
        image = decode_image(image_bytes)
        faces = self.pipeline.detect_candidate_faces(image)
        if not faces:
            return -1.0

        best_sim = -1.0
        for face in faces[:6]:
            try:
                aligned = align_face(image, face.landmarks)
                cand_vector = self.pipeline.embed_aligned_face(aligned)
                if cand_vector is None:
                    continue
                sim = float(np.dot(probe_vector, cand_vector))
                if np.isfinite(sim) and sim > best_sim:
                    best_sim = sim
            except Exception:
                continue
        return best_sim

    async def verify_and_rerank_candidate(
        self,
        candidate: WebCandidate,
        probe_vector: np.ndarray,
        http_client: httpx.AsyncClient,
        sem: asyncio.Semaphore,
    ) -> SearchMatch:
        """Safely download candidate image, score ALL faces with ArcFace, never fabricate scores."""
        async with sem:
            best_sim = -1.0
            try:
                img_bytes = await safe_download_bytes(
                    http_client,
                    candidate.source_image_url,
                    max_bytes=MAX_CANDIDATE_IMAGE_BYTES,
                    timeout=7.0,
                )
                if len(img_bytes) >= 300:
                    best_sim = await asyncio.to_thread(self._score_candidate_bytes, img_bytes, probe_vector)
            except Exception:
                pass

            if best_sim > -1.0:
                return SearchMatch(
                    indexed_face_id=uuid4(),
                    profile_id=uuid4(),
                    source_image_url=candidate.source_image_url,
                    page_context_url=candidate.page_context_url,
                    raw_cosine_similarity=round(best_sim, 4),
                    confidence_percent=calibrate_face_confidence(best_sim),
                    biometrically_verified=True,
                    source_engine=candidate.engine,
                )

            return SearchMatch(
                indexed_face_id=uuid4(),
                profile_id=uuid4(),
                source_image_url=candidate.source_image_url,
                page_context_url=candidate.page_context_url,
                raw_cosine_similarity=0.0,
                confidence_percent=0.0,
                biometrically_verified=False,
                source_engine=candidate.engine,
            )

    async def search_and_rerank(
        self,
        probe_vector: np.ndarray,
        candidates: list[WebCandidate],
        top_k: int = 24,
    ) -> list[SearchMatch]:
        if not candidates:
            return []

        deep_pool, remaining_pool = _select_balanced_pools(
            candidates,
            deep_limit=24,
            remaining_limit=12,
            biometric_quota=18,
            lens_quota=6,
        )

        sem = asyncio.Semaphore(5)
        limits = httpx.Limits(max_keepalive_connections=15, max_connections=20)
        headers = {"User-Agent": USER_AGENTS[0]}

        async with httpx.AsyncClient(headers=headers, limits=limits, follow_redirects=False) as http_client:
            tasks = [
                self.verify_and_rerank_candidate(cand, probe_vector, http_client, sem)
                for cand in deep_pool
            ]
            results = await asyncio.gather(*tasks, return_exceptions=True)

        matches: list[SearchMatch] = []
        for r in results:
            if isinstance(r, SearchMatch):
                matches.append(r)

        # Unscored leads are kept strictly flagged as unverified with zero fabricated similarity.
        for cand in remaining_pool:
            matches.append(
                SearchMatch(
                    indexed_face_id=uuid4(),
                    profile_id=uuid4(),
                    source_image_url=cand.source_image_url,
                    page_context_url=cand.page_context_url,
                    raw_cosine_similarity=0.0,
                    confidence_percent=0.0,
                    biometrically_verified=False,
                    source_engine=cand.engine,
                )
            )

        # Biometrically verified faces ALWAYS rank strictly above unverified leads.
        matches.sort(key=lambda m: (m.biometrically_verified, m.raw_cosine_similarity), reverse=True)
        return matches[:top_k]
