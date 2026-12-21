"""Web page face crawler and batch indexer with SSRF protection and thread-safe inference."""

from __future__ import annotations

import asyncio
import logging
from urllib.parse import urljoin

import httpx
from bs4 import BeautifulSoup
from qdrant_client import QdrantClient
from sqlalchemy.orm import Session

from app.core.config import Settings, get_settings
from app.core.security import UnsafeURLError, safe_download_bytes, validate_public_http_url
from app.services.face_pipeline import FacePipeline
from app.services.vector_index import FaceIndexer, IndexedFaceRecord

logger = logging.getLogger(__name__)

USER_AGENT = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36"
MAX_HTML_BYTES = 3 * 1024 * 1024
MAX_CRAWL_IMAGE_BYTES = 10 * 1024 * 1024


class WebCrawlerService:
    def __init__(
        self,
        session: Session,
        pipeline: FacePipeline,
        qdrant: QdrantClient | None = None,
        settings: Settings | None = None,
    ) -> None:
        self.session = session
        self.pipeline = pipeline
        self.settings = settings or get_settings()
        self.indexer = FaceIndexer(session=session, qdrant=qdrant, settings=self.settings)

    async def crawl_page(self, page_url: str, max_images: int = 40) -> list[IndexedFaceRecord]:
        """Safely fetch a public webpage, extract valid faces via FacePipeline, and index them."""
        safe_page_url = await asyncio.to_thread(validate_public_http_url, page_url)
        capped_images = max(1, min(int(max_images), 40))

        image_urls = await self._discover_image_urls(safe_page_url, capped_images)
        logger.info("Found %d image candidates on %s", len(image_urls), safe_page_url)

        indexed_records: list[IndexedFaceRecord] = []
        limits = httpx.Limits(max_keepalive_connections=5, max_connections=10)
        async with httpx.AsyncClient(
            headers={"User-Agent": USER_AGENT},
            limits=limits,
            follow_redirects=False,
        ) as client:
            for img_url in image_urls:
                try:
                    if self.indexer.has_source_url(img_url):
                        continue

                    img_bytes = await safe_download_bytes(
                        client,
                        img_url,
                        max_bytes=MAX_CRAWL_IMAGE_BYTES,
                        timeout=8.0,
                    )
                    if len(img_bytes) < 1000:
                        continue

                    embeddings = await asyncio.to_thread(self.pipeline.extract_all, img_bytes, 10)
                    for emb in embeddings:
                        if emb.detected_face.detection_confidence < 0.55:
                            continue
                        record = self.indexer.index(
                            embedding=emb.vector,
                            source_image_url=img_url,
                            page_context_url=safe_page_url,
                        )
                        indexed_records.append(record)
                except UnsafeURLError:
                    logger.info("Skipping non-public image URL during crawl: %s", img_url)
                    continue
                except Exception as exc:
                    logger.debug("Failed processing image %s: %s", img_url, exc)
                    continue

        return indexed_records

    async def _discover_image_urls(self, page_url: str, max_images: int) -> list[str]:
        async with httpx.AsyncClient(
            headers={"User-Agent": USER_AGENT},
            follow_redirects=False,
        ) as client:
            html_bytes = await safe_download_bytes(
                client,
                page_url,
                max_bytes=MAX_HTML_BYTES,
                timeout=12.0,
            )
            html_text = html_bytes.decode("utf-8", errors="replace")
            soup = BeautifulSoup(html_text, "html.parser")
            found: list[str] = []
            seen: set[str] = set()

            def _add(candidate: str) -> None:
                if candidate not in seen and self._is_valid_image_url(candidate):
                    seen.add(candidate)
                    found.append(candidate)

            for img in soup.find_all("img"):
                src = img.get("src") or img.get("data-src") or img.get("srcset")
                if src:
                    src_clean = str(src).split(",")[0].strip().split(" ")[0]
                    _add(urljoin(page_url, src_clean))

            for meta in soup.find_all("meta"):
                prop = meta.get("property") or meta.get("name") or ""
                if prop in ("og:image", "twitter:image", "image"):
                    content = meta.get("content")
                    if content:
                        _add(urljoin(page_url, str(content)))

            return found[:max_images]

    @staticmethod
    def _is_valid_image_url(url: str) -> bool:
        lower = url.lower()
        if not lower.startswith(("http://", "https://")):
            return False
        if any(skip in lower for skip in ("icon", "logo", "spinner", "badge", ".svg", "pixel.gif")):
            return False
        return any(ext in lower for ext in (".jpg", ".jpeg", ".png", ".webp")) or "image" in lower
