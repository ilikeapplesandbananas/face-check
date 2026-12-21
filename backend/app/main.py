from contextlib import asynccontextmanager
import logging

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.routes import router
from app.core.config import get_settings
from app.core.security import SlidingWindowRateLimiter
from app.db.session import create_session_factory, initialize_schema
from app.services.face_pipeline import FacePipeline
from app.services.vector_index import create_qdrant_client, ensure_face_collection

logger = logging.getLogger("veriface")
_rate_limiter = SlidingWindowRateLimiter()

_RATE_LIMITS: dict[tuple[str, str], tuple[int, float]] = {
    ("POST", "/search"): (20, 60.0),
    ("POST", "/crawl"): (10, 60.0),
    ("POST", "/seed"): (5, 60.0),
    ("POST", "/feedback"): (60, 60.0),
}

_DOCS_PATHS = {"/docs", "/redoc", "/openapi.json", "/docs/oauth2-redirect"}


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    initialize_schema(settings)
    qdrant = create_qdrant_client(settings)
    ensure_face_collection(qdrant, settings.qdrant_collection)
    app.state.session_factory = create_session_factory(settings)
    app.state.qdrant = qdrant
    app.state.face_pipeline = FacePipeline(settings)
    yield


settings = get_settings()

app = FastAPI(
    title="VeriFace API",
    version="0.2.0",
    description="Reverse face search with SCRFD-10GF alignment, ArcFace 512D embeddings, and verified vector enrichment.",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.allowed_origin_list,
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "X-SerpApi-Key"],
)


@app.middleware("http")
async def security_and_rate_limit_middleware(request: Request, call_next):
    # Rate limiting for write/compute endpoints
    rule = _RATE_LIMITS.get((request.method, request.url.path))
    if rule is not None:
        limit, window = rule
        client_ip = request.client.host if request.client else "unknown"
        allowed, retry_after = _rate_limiter.check(f"{client_ip}:{request.url.path}", limit, window)
        if not allowed:
            return JSONResponse(
                status_code=429,
                content={"detail": "Rate limit exceeded. Please wait a moment and try again."},
                headers={
                    "Retry-After": str(retry_after),
                    "X-Content-Type-Options": "nosniff",
                    "X-Frame-Options": "DENY",
                },
            )

    response = await call_next(request)
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "DENY")
    response.headers.setdefault("Referrer-Policy", "no-referrer")
    response.headers.setdefault("Permissions-Policy", "camera=(), microphone=(), geolocation=()")
    if request.url.path not in _DOCS_PATHS:
        response.headers.setdefault("Content-Security-Policy", "default-src 'none'; frame-ancestors 'none'")
    return response


app.include_router(router)


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    logger.exception("Unhandled error on %s", request.url.path)
    headers: dict[str, str] = {
        "X-Content-Type-Options": "nosniff",
        "X-Frame-Options": "DENY",
        "Referrer-Policy": "no-referrer",
    }
    origin = (request.headers.get("origin") or "").rstrip("/")
    if origin and origin in get_settings().allowed_origin_list:
        headers["Access-Control-Allow-Origin"] = origin
        headers["Vary"] = "Origin"
    return JSONResponse(
        status_code=500,
        content={"detail": "An internal error occurred while processing the request."},
        headers=headers,
    )
