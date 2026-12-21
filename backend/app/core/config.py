from functools import lru_cache
from pathlib import Path

from pydantic import AliasChoices, Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


BACKEND_DIR = Path(__file__).resolve().parents[2]


def _resolve_backend_path(value: Path) -> Path:
    return value if value.is_absolute() else (BACKEND_DIR / value).resolve()


class Settings(BaseSettings):
    """Runtime configuration for the fixed face-inference pipeline."""

    model_config = SettingsConfigDict(
        env_file=str(BACKEND_DIR / ".env"),
        env_prefix="VERIFACE_",
        extra="ignore",
        populate_by_name=True,
    )

    retinaface_model_path: Path = Field(default=BACKEND_DIR / "models" / "retinaface_r50_v1.onnx")
    arcface_model_path: Path = Field(default=BACKEND_DIR / "models" / "arcface_r100_v1.onnx")
    onnx_providers: str = Field(default="CPUExecutionProvider")
    blur_threshold: float = Field(default=15.0, gt=0)
    min_face_size: int = Field(default=48, ge=16)
    database_url: str = Field(
        default="postgresql+psycopg://veriface:veriface-development-only@localhost:5432/veriface"
    )
    sqlite_url: str = Field(default=f"sqlite:///{(BACKEND_DIR / 'data' / 'veriface.db').as_posix()}")
    qdrant_url: str = Field(default="http://localhost:6333")
    qdrant_storage_path: Path = Field(default=BACKEND_DIR / "data" / "qdrant_storage")
    qdrant_collection: str = Field(default="face_embeddings", min_length=1)
    max_upload_bytes: int = Field(default=15 * 1024 * 1024, ge=1)
    serpapi_api_key: str | None = Field(
        default=None,
        validation_alias=AliasChoices("VERIFACE_SERPAPI_API_KEY", "SERPAPI_API_KEY"),
    )
    facecheck_api_key: str | None = Field(
        default=None,
        validation_alias=AliasChoices("VERIFACE_FACECHECK_API_KEY", "FACECHECK_API_KEY"),
    )
    allowed_origins: str = Field(
        default="http://localhost:3000,http://127.0.0.1:3000,https://ilikeapplesandbananas.github.io"
    )

    @field_validator("retinaface_model_path", "arcface_model_path", "qdrant_storage_path", mode="after")
    @classmethod
    def _ensure_resolved_path(cls, value: Path) -> Path:
        return _resolve_backend_path(value)

    @property
    def resolved_sqlite_url(self) -> str:
        prefix = "sqlite:///"
        if not self.sqlite_url.startswith(prefix):
            return self.sqlite_url
        raw_path = self.sqlite_url[len(prefix) :]
        if raw_path == ":memory:":
            return self.sqlite_url
        path = Path(raw_path)
        if not path.is_absolute():
            path = (BACKEND_DIR / path).resolve()
        return f"sqlite:///{path.as_posix()}"

    @property
    def provider_list(self) -> list[str]:
        providers = [provider.strip() for provider in self.onnx_providers.split(",")]
        return [provider for provider in providers if provider]

    @property
    def allowed_origin_list(self) -> list[str]:
        return [o.strip().rstrip("/") for o in self.allowed_origins.split(",") if o.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()
