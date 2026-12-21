"""Cosine search and confidence translation for public result cards."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from uuid import UUID, uuid4

import numpy as np
from qdrant_client import QdrantClient
from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from app.core.config import Settings, get_settings
from app.db.models import IndexedFace, SearchSession
from app.services.scoring import calibrate_face_confidence
from app.services.vector_index import validate_embedding


CONFIDENCE_THRESHOLD = 25.0


@dataclass(frozen=True)
class SearchMatch:
    indexed_face_id: UUID
    profile_id: UUID
    source_image_url: str
    page_context_url: str
    raw_cosine_similarity: float
    confidence_percent: float
    biometrically_verified: bool = True
    source_engine: str = "local"


@dataclass(frozen=True)
class SearchResult:
    search_id: UUID
    matches: list[SearchMatch]


class FaceSearchService:
    def __init__(self, session: Session, qdrant: QdrantClient, settings: Settings | None = None) -> None:
        self.session = session
        self.qdrant = qdrant
        self.settings = settings or get_settings()

    def search(self, embedding: np.ndarray, top_k: int) -> SearchResult:
        vector = validate_embedding(embedding)
        search_id = uuid4()
        try:
            self.session.execute(delete(SearchSession).where(SearchSession.expires_at < datetime.now(UTC)))
            search_session = SearchSession(
                id=search_id,
                query_embedding=vector,
                expires_at=datetime.now(UTC) + timedelta(hours=24),
            )
            self.session.add(search_session)
            self.session.commit()
        except Exception:
            self.session.rollback()
            search_session = None

        response = self.qdrant.query_points(
            collection_name=self.settings.qdrant_collection,
            query=vector,
            limit=max(top_k * 8, top_k),
            with_payload=True,
            with_vectors=False,
        )
        hits = response.points
        profile_ids = self._profile_ids(hits)
        hit_face_ids = self._face_ids(hits)
        faces_by_id = self._faces_by_id(hit_face_ids)
        representatives = self._public_representatives(profile_ids)
        results: dict[UUID, SearchMatch] = {}

        for hit in hits:
            confidence = calibrate_face_confidence(hit.score)
            if confidence < CONFIDENCE_THRESHOLD:
                continue
            payload = hit.payload or {}
            profile_id = self._uuid_payload(payload, "profile_id")
            if profile_id is None:
                continue
            face = self._face_from_hit_or_profile(payload, profile_id, faces_by_id, representatives)
            if face is None:
                continue
            candidate = SearchMatch(
                indexed_face_id=face.id,
                profile_id=profile_id,
                source_image_url=face.source_image_url,
                page_context_url=face.page_context_url,
                raw_cosine_similarity=round(float(hit.score), 4),
                confidence_percent=confidence,
                biometrically_verified=True,
                source_engine="local",
            )
            if profile_id not in results:
                results[profile_id] = candidate
            if len(results) == top_k:
                break

        matches = list(results.values())
        if search_session is not None:
            try:
                search_session.result_indexed_face_ids = [str(match.indexed_face_id) for match in matches]
                self.session.commit()
            except Exception:
                self.session.rollback()

        return SearchResult(search_id=search_id, matches=matches)

    def _profile_ids(self, hits: list[object]) -> set[UUID]:
        ids: set[UUID] = set()
        for hit in hits:
            profile_id = self._uuid_payload(getattr(hit, "payload", None) or {}, "profile_id")
            if profile_id:
                ids.add(profile_id)
        return ids

    def _face_ids(self, hits: list[object]) -> set[UUID]:
        ids: set[UUID] = set()
        for hit in hits:
            face_id = self._uuid_payload(getattr(hit, "payload", None) or {}, "indexed_face_id")
            if face_id:
                ids.add(face_id)
        return ids

    def _faces_by_id(self, face_ids: set[UUID]) -> dict[UUID, IndexedFace]:
        if not face_ids:
            return {}
        rows = self.session.scalars(select(IndexedFace).where(IndexedFace.id.in_(face_ids))).all()
        return {row.id: row for row in rows}

    def _public_representatives(self, profile_ids: set[UUID]) -> dict[UUID, IndexedFace]:
        if not profile_ids:
            return {}
        rows = self.session.scalars(
            select(IndexedFace)
            .where(IndexedFace.profile_id.in_(profile_ids))
            .order_by(IndexedFace.created_at.desc())
        ).all()
        representatives: dict[UUID, IndexedFace] = {}
        for row in rows:
            representatives.setdefault(row.profile_id, row)
        return representatives

    def _face_from_hit_or_profile(
        self,
        payload: dict[str, object],
        profile_id: UUID,
        faces_by_id: dict[UUID, IndexedFace],
        representatives: dict[UUID, IndexedFace],
    ) -> IndexedFace | None:
        face_id = self._uuid_payload(payload, "indexed_face_id")
        if face_id:
            face = faces_by_id.get(face_id)
            if face is not None and face.profile_id == profile_id:
                return face
        return representatives.get(profile_id)

    @staticmethod
    def _uuid_payload(payload: dict[str, object], key: str) -> UUID | None:
        value = payload.get(key)
        if not isinstance(value, str):
            return None
        try:
            return UUID(value)
        except ValueError:
            return None
