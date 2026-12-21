"""Qdrant collection provisioning and consistent SQL/Qdrant indexing."""

from __future__ import annotations

import os
from dataclasses import dataclass
from uuid import UUID, uuid4

import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.http import models as qmodels
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import Settings, get_settings
from app.db.models import FaceProfile, IndexedFace


EMBEDDING_DIMENSION = 512
_qdrant_singleton: QdrantClient | None = None


@dataclass(frozen=True)
class IndexedFaceRecord:
    profile_id: UUID
    indexed_face_id: UUID
    vector_id: UUID


def create_qdrant_client(settings: Settings | None = None) -> QdrantClient:
    global _qdrant_singleton
    if _qdrant_singleton is not None:
        return _qdrant_singleton

    config = settings or get_settings()
    if config.qdrant_url and config.qdrant_url.startswith("http"):
        try:
            client = QdrantClient(url=config.qdrant_url, timeout=0.4)
            client.get_collections()
            _qdrant_singleton = client
            return _qdrant_singleton
        except Exception:
            pass

    os.makedirs(str(config.qdrant_storage_path), exist_ok=True)
    _qdrant_singleton = QdrantClient(path=str(config.qdrant_storage_path))
    return _qdrant_singleton


def ensure_face_collection(client: QdrantClient, collection_name: str) -> None:
    """Provision the fixed 512D cosine collection with an explicit HNSW index."""
    if client.collection_exists(collection_name):
        collection = client.get_collection(collection_name)
        vectors = collection.config.params.vectors
        if not isinstance(vectors, qmodels.VectorParams) or vectors.size != EMBEDDING_DIMENSION:
            raise RuntimeError(f"Qdrant collection '{collection_name}' does not have a 512D dense vector schema.")
        if vectors.distance != qmodels.Distance.COSINE:
            raise RuntimeError(f"Qdrant collection '{collection_name}' must use cosine distance.")
        return

    client.create_collection(
        collection_name=collection_name,
        vectors_config=qmodels.VectorParams(
            size=EMBEDDING_DIMENSION,
            distance=qmodels.Distance.COSINE,
            hnsw_config=qmodels.HnswConfigDiff(m=16, ef_construct=200, full_scan_threshold=10_000),
        ),
    )


def validate_embedding(vector: np.ndarray) -> list[float]:
    values = np.asarray(vector, dtype=np.float32).reshape(-1)
    if values.shape != (EMBEDDING_DIMENSION,):
        raise ValueError(f"Face vector must contain {EMBEDDING_DIMENSION} dimensions; got {values.shape}.")
    if not np.isfinite(values).all():
        raise ValueError("Face vector contains non-finite values.")
    magnitude = float(np.linalg.norm(values))
    if magnitude == 0:
        raise ValueError("Face vector cannot be zero.")
    return (values / magnitude).tolist()


class FaceIndexer:
    """Atomically-as-practical writer across SQL metadata and Qdrant."""

    def __init__(
        self,
        session: Session,
        qdrant: QdrantClient | None = None,
        settings: Settings | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.session = session
        self.qdrant = qdrant or create_qdrant_client(self.settings)
        ensure_face_collection(self.qdrant, self.settings.qdrant_collection)

    def has_source_url(self, source_image_url: str) -> bool:
        existing = self.session.scalar(
            select(IndexedFace.id).where(IndexedFace.source_image_url == source_image_url).limit(1)
        )
        return existing is not None

    def get_by_source_url(self, source_image_url: str) -> IndexedFaceRecord | None:
        existing = self.session.scalar(
            select(IndexedFace).where(IndexedFace.source_image_url == source_image_url).limit(1)
        )
        if existing is None:
            return None
        return IndexedFaceRecord(existing.profile_id, existing.id, existing.vector_id)

    def index(
        self,
        embedding: np.ndarray,
        source_image_url: str,
        page_context_url: str,
        profile_id: UUID | None = None,
        skip_if_url_exists: bool = False,
    ) -> IndexedFaceRecord:
        if not source_image_url or not page_context_url:
            raise ValueError("Both source_image_url and page_context_url are required.")

        if skip_if_url_exists:
            existing = self.get_by_source_url(source_image_url)
            if existing is not None:
                return existing

        normalized_vector = validate_embedding(embedding)
        profile = self._get_or_create_profile(profile_id)
        vector_id = uuid4()
        indexed_face = IndexedFace(
            id=uuid4(),
            profile_id=profile.id,
            vector_id=vector_id,
            source_image_url=source_image_url,
            page_context_url=page_context_url,
        )
        self.session.add(indexed_face)
        self.session.flush()

        try:
            self.qdrant.upsert(
                collection_name=self.settings.qdrant_collection,
                points=[
                    qmodels.PointStruct(
                        id=str(vector_id),
                        vector=normalized_vector,
                        payload={
                            "profile_id": str(profile.id),
                            "indexed_face_id": str(indexed_face.id),
                        },
                    )
                ],
                wait=True,
            )
            self.session.commit()
        except Exception:
            self.session.rollback()
            try:
                self.qdrant.delete(
                    collection_name=self.settings.qdrant_collection,
                    points_selector=qmodels.PointIdsList(points=[str(vector_id)]),
                    wait=True,
                )
            except Exception:
                pass
            raise

        return IndexedFaceRecord(profile.id, indexed_face.id, vector_id)

    def _get_or_create_profile(self, profile_id: UUID | None) -> FaceProfile:
        if profile_id is None:
            profile = FaceProfile(id=uuid4())
            self.session.add(profile)
            self.session.flush()
            return profile

        profile = self.session.get(FaceProfile, profile_id)
        if profile is None:
            raise ValueError(f"Face profile '{profile_id}' does not exist.")
        return profile
