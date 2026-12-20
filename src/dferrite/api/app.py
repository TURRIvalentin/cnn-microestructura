"""HTTP service: ``GET /health``, ``POST /predict`` (API key) and ``POST /demo/predict``.

Design choices (see docs/API.md and docs/adr/0002-public-access-and-cost-ceiling.md):

- Both prediction routes take the raw image as the request body (``Content-Type:
  image/png``, ``image/tiff`` or ``image/jpeg``) and their options as query parameters.
  There is no multipart parsing, so nothing is spooled to a temporary file: the body is read
  into memory in chunks, capped, and discarded after the response.
- ``/predict`` is for programmatic use and requires an ``X-API-Key``; with no keys
  configured it rejects every request. ``/demo/predict`` is keyless for the web demo, with
  strict per-IP and global rate limits, one prediction at a time and a smaller body limit.
- Cheap checks come first (key, rate limit, media type) so rejected requests cost little;
  reading the body and the prediction have timeouts, and a concurrency slot is released only
  when the computation really ends.
- The model is never part of the image: it is read at start-up from ``MODEL_DIR`` (a
  mounted volume) or downloaded into memory from Azure Blob Storage (``MODEL_BLOB_URL``),
  and checked against the expected SHA-256 digests. ``/health`` exposes the ONNX digest.
- Logs carry only a request id, method, path, status, body size, latency and the predicted
  class; never the image, the client address, keys or query strings.

Configuration (environment variables; defaults in :class:`Settings`):

``MODEL_DIR``, ``MODEL_BLOB_URL``, ``AZURE_CLIENT_ID``, ``MODEL_SHA256_ONNX``,
``MODEL_SHA256_HEAD``, ``MODEL_SHA256_META``, ``MAX_UPLOAD_MB``, ``DEMO_MAX_UPLOAD_MB``,
``LOW_CONFIDENCE``, ``MAX_IMAGE_PIXELS``, ``ONNX_THREADS``, ``MAX_CONCURRENT``,
``API_KEYS``, ``API_RATE_PER_MIN``, ``DEMO_ENABLED``, ``DEMO_RATE_PER_MIN``,
``DEMO_RATE_PER_DAY``, ``DEMO_GLOBAL_RATE_PER_MIN``, ``FORWARDED_HOPS``, ``CORS_ORIGINS``,
``DOCS_ENABLED``, ``BODY_TIMEOUT_S``, ``PREDICT_TIMEOUT_S``, ``QUEUE_TIMEOUT_S``,
``APPLICATIONINSIGHTS_CONNECTION_STRING`` (telemetry, see :mod:`dferrite.api.telemetry`).
"""

from __future__ import annotations

import asyncio
import logging
import os
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from contextlib import asynccontextmanager
from dataclasses import dataclass, field, replace
from pathlib import Path

from fastapi import FastAPI, Query, Request, Response
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from dferrite.infer.bundle import (
    BUNDLE_FILES,
    HEAD_FILE,
    META_FILE,
    ONNX_FILE,
    ModelBundle,
    OnnxBackbone,
    verify_files,
)
from dferrite.infer.predict import DEFAULT_LOW_CONFIDENCE, DEFAULT_MAX_PIXELS, Prediction, Predictor
from dferrite.infer.preprocess import CONTENT_TYPES, InputError
from dferrite.infer.remote import ManagedIdentity, fetch_files

from .limits import ApiKeys, Rate, RateLimiter, client_ip, retry_after
from .telemetry import Telemetry

logger = logging.getLogger("dferrite.api")
if not logger.handlers:  # uvicorn configures only its own loggers
    _handler = logging.StreamHandler()
    _handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s"))
    logger.addHandler(_handler)
    logger.setLevel(logging.INFO)
    logger.propagate = False

MB = 1024 * 1024
MAX_CROP_BOTTOM = 4096
MAX_MAGNIFICATION = 1e7
DEMO_BUSY_RETRY_S = 5
MINUTE, DAY = 60.0, 86_400.0


def _flag(value: str) -> bool:
    return value.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    """Service configuration (values fixed in ADR 0002)."""

    model_dir: Path = Path("/models/resnet18_logreg_v1")
    model_blob_url: str = ""
    azure_client_id: str = ""
    expected_sha256: Mapping[str, str] = field(default_factory=dict)
    max_upload_bytes: int = 10 * MB
    demo_max_upload_bytes: int = 5 * MB
    low_confidence: float = DEFAULT_LOW_CONFIDENCE
    max_image_pixels: int = DEFAULT_MAX_PIXELS
    onnx_threads: int = 0
    max_concurrent: int = 2
    api_keys: str = ""
    api_rate_per_min: int = 60
    demo_enabled: bool = False
    demo_rate_per_min: int = 5
    demo_rate_per_day: int = 50
    demo_global_rate_per_min: int = 60
    forwarded_hops: int = 0
    cors_origins: tuple[str, ...] = ()
    docs_enabled: bool = False
    body_timeout_s: float = 15.0
    predict_timeout_s: float = 10.0
    queue_timeout_s: float = 5.0
    appinsights_connection_string: str = field(default="", repr=False)

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> Settings:
        """Read the settings from environment variables (defaults when unset)."""
        env = os.environ if env is None else env
        d = cls()

        def get(name: str, default: object) -> str:
            return env.get(name, str(default))

        expected = {
            file: env[var]
            for file, var in (
                (ONNX_FILE, "MODEL_SHA256_ONNX"),
                (HEAD_FILE, "MODEL_SHA256_HEAD"),
                (META_FILE, "MODEL_SHA256_META"),
            )
            if env.get(var)
        }
        return cls(
            model_dir=Path(get("MODEL_DIR", d.model_dir)),
            model_blob_url=get("MODEL_BLOB_URL", ""),
            azure_client_id=get("AZURE_CLIENT_ID", ""),
            expected_sha256=expected,
            max_upload_bytes=int(float(get("MAX_UPLOAD_MB", 10)) * MB),
            demo_max_upload_bytes=int(float(get("DEMO_MAX_UPLOAD_MB", 5)) * MB),
            low_confidence=float(get("LOW_CONFIDENCE", d.low_confidence)),
            max_image_pixels=int(float(get("MAX_IMAGE_PIXELS", d.max_image_pixels))),
            onnx_threads=int(get("ONNX_THREADS", d.onnx_threads)),
            max_concurrent=int(get("MAX_CONCURRENT", d.max_concurrent)),
            api_keys=get("API_KEYS", ""),
            api_rate_per_min=int(get("API_RATE_PER_MIN", d.api_rate_per_min)),
            demo_enabled=_flag(get("DEMO_ENABLED", "false")),
            demo_rate_per_min=int(get("DEMO_RATE_PER_MIN", d.demo_rate_per_min)),
            demo_rate_per_day=int(get("DEMO_RATE_PER_DAY", d.demo_rate_per_day)),
            demo_global_rate_per_min=int(
                get("DEMO_GLOBAL_RATE_PER_MIN", d.demo_global_rate_per_min)
            ),
            forwarded_hops=int(get("FORWARDED_HOPS", d.forwarded_hops)),
            cors_origins=tuple(o.strip() for o in get("CORS_ORIGINS", "").split(",") if o.strip()),
            docs_enabled=_flag(get("DOCS_ENABLED", "false")),
            body_timeout_s=float(get("BODY_TIMEOUT_S", d.body_timeout_s)),
            predict_timeout_s=float(get("PREDICT_TIMEOUT_S", d.predict_timeout_s)),
            queue_timeout_s=float(get("QUEUE_TIMEOUT_S", d.queue_timeout_s)),
            appinsights_connection_string=get("APPLICATIONINSIGHTS_CONNECTION_STRING", ""),
        )


class ApiError(Exception):
    """An HTTP error with a client-safe message and optional headers."""

    def __init__(
        self, status_code: int, message: str, headers: dict[str, str] | None = None
    ) -> None:
        """Store the response parts."""
        super().__init__(message)
        self.status_code = status_code
        self.message = message
        self.headers = headers or {}


class ModelInfo(BaseModel):
    """Identity of the loaded model."""

    name: str
    version: str
    onnx_sha256: str
    classes: list[str]


class HealthResponse(BaseModel):
    """``/health`` body."""

    status: str
    model: ModelInfo | None = None


class WarningItem(BaseModel):
    """A domain or confidence warning."""

    code: str
    message: str


class PredictionResponse(BaseModel):
    """Prediction body."""

    predicted_class: str
    confidence: float = Field(description="Mean patch probability of the predicted class.")
    probabilities: dict[str, float]
    low_confidence: bool
    low_confidence_threshold: float
    n_patches: int
    patch_agreement: float = Field(description="Share of patches voting for the prediction.")
    mahalanobis: float
    edge_band_share: float
    warnings: list[WarningItem]
    model: ModelInfo


class ErrorResponse(BaseModel):
    """Error body."""

    detail: str


def _model_info(bundle: ModelBundle) -> ModelInfo:
    return ModelInfo(
        name=bundle.name,
        version=bundle.version,
        onnx_sha256=bundle.onnx_sha256,
        classes=list(bundle.classes),
    )


def load_bundle_files(settings: Settings, env: Mapping[str, str] | None = None) -> dict[str, bytes]:
    """Read the bundle from Blob Storage (into memory) or from ``MODEL_DIR``, then verify it.

    Raises:
        ValueError: A file does not match the expected SHA-256.
        dferrite.infer.remote.RemoteError: The download failed.
        OSError: A local file is missing.
    """
    if settings.model_blob_url:
        identity = ManagedIdentity.from_env(
            os.environ if env is None else env, settings.azure_client_id
        )
        files = fetch_files(settings.model_blob_url, BUNDLE_FILES, identity)
    else:
        files = {name: (settings.model_dir / name).read_bytes() for name in BUNDLE_FILES}
    verify_files(files, settings.expected_sha256)
    return files


def load_predictor(settings: Settings, env: Mapping[str, str] | None = None) -> Predictor:
    """Load and verify the bundle and open the ONNX session from memory."""
    files = load_bundle_files(settings, env)
    bundle = ModelBundle.from_bytes(files)
    backbone = OnnxBackbone(files[ONNX_FILE], threads=settings.onnx_threads)
    return Predictor(
        bundle,
        backbone,
        low_confidence=settings.low_confidence,
        max_pixels=settings.max_image_pixels,
    )


def _media_type(request: Request) -> str:
    return request.headers.get("content-type", "").split(";")[0].strip().lower()


async def read_body(request: Request, limit: int, timeout: float) -> bytes:
    """Read the body into memory: 413 beyond ``limit`` bytes, 408 after ``timeout`` seconds."""
    declared = request.headers.get("content-length")
    if declared is not None and declared.isdigit() and int(declared) > limit:
        raise ApiError(413, f"Body larger than {limit / MB:g} MB.")

    async def collect() -> bytes:
        body = bytearray()
        async for chunk in request.stream():
            body.extend(chunk)
            if len(body) > limit:
                raise ApiError(413, f"Body larger than {limit / MB:g} MB.")
        return bytes(body)

    try:
        return await asyncio.wait_for(collect(), timeout)
    except TimeoutError:
        raise ApiError(408, "Timed out reading the request body.") from None


class Limits:
    """Per-process limiters and concurrency slots."""

    def __init__(self, settings: Settings) -> None:
        """Build the limiters from the settings."""
        self.keys = ApiKeys.parse(settings.api_keys)
        self.api = RateLimiter([Rate(settings.api_rate_per_min, MINUTE)])
        self.demo_ip = RateLimiter(
            [Rate(settings.demo_rate_per_min, MINUTE), Rate(settings.demo_rate_per_day, DAY)]
        )
        self.demo_global = RateLimiter([Rate(settings.demo_global_rate_per_min, MINUTE)])
        self.slots = asyncio.Semaphore(settings.max_concurrent)
        self.demo_slot = asyncio.Semaphore(1)


async def run_limited(
    fn: Callable[[], Prediction],
    slots: list[asyncio.Semaphore],
    *,
    queue_timeout: float,
    run_timeout: float,
) -> Prediction:
    """Run ``fn`` in a worker thread holding ``slots``; release them only when it ends.

    The first slots are never waited for (busy: 429); the last one is waited for at most
    ``queue_timeout`` seconds (503). If ``fn`` runs longer than ``run_timeout``, the
    request fails with 504 while the computation finishes in the background and still holds
    its slots, so timeouts cannot oversubscribe the CPU.
    """
    *held, queued = slots
    if any(slot.locked() for slot in held):
        raise ApiError(429, "Demo is busy.", {"Retry-After": str(DEMO_BUSY_RETRY_S)})
    for slot in held:
        await slot.acquire()  # free (checked above): returns without suspending
    try:
        await asyncio.wait_for(queued.acquire(), queue_timeout)
    except TimeoutError:
        for slot in held:
            slot.release()
        raise ApiError(503, "Server busy, try again later.", {"Retry-After": "5"}) from None

    def release(task: asyncio.Future[Prediction]) -> None:
        for slot in slots:
            slot.release()
        if not task.cancelled():
            task.exception()  # retrieved, so a late failure is not reported as unhandled

    task = asyncio.ensure_future(run_in_threadpool(fn))
    task.add_done_callback(release)
    try:
        return await asyncio.wait_for(asyncio.shield(task), run_timeout)
    except TimeoutError:
        raise ApiError(504, "Prediction timed out.") from None


def create_app(settings: Settings | None = None, predictor: Predictor | None = None) -> FastAPI:
    """Build the application.

    Args:
        settings: Configuration; read from the environment when ``None``.
        predictor: A ready predictor (tests); otherwise loaded at start-up.

    Returns:
        The FastAPI application.
    """
    settings = settings or Settings.from_env()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.telemetry = Telemetry.from_connection_string(
            settings.appinsights_connection_string
        )
        if app.state.predictor is None:
            try:
                app.state.predictor = await asyncio.to_thread(load_predictor, settings)
                logger.info("model loaded: %s", app.state.predictor.bundle.version)
            except Exception as exc:  # the service stays up and reports 503
                logger.error("model not loaded: %s: %s", type(exc).__name__, exc)
        yield
        if app.state.telemetry is not None:
            app.state.telemetry.close()

    docs = settings.docs_enabled
    app = FastAPI(
        title="dferrite",
        summary="Primary microconstituent of SEM micrographs of ultrahigh-carbon steel.",
        version="0.1.0",
        lifespan=lifespan,
        docs_url="/docs" if docs else None,
        redoc_url=None,
        openapi_url="/openapi.json" if docs else None,
    )
    app.state.predictor = predictor
    app.state.telemetry = None
    try:
        app.state.limits = Limits(settings)
    except ValueError as exc:  # invalid keys: fail closed, /predict rejects everything
        logger.error("invalid API_KEYS (%s); /predict disabled", exc)
        app.state.limits = Limits(replace(settings, api_keys=""))
    if not app.state.limits.keys:
        logger.warning("no API keys configured: /predict rejects every request")

    if settings.cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=list(settings.cors_origins),
            allow_methods=["GET", "POST"],
            allow_headers=["Content-Type"],
            expose_headers=["X-Request-ID", "Retry-After"],
            max_age=600,
        )

    @app.middleware("http")
    async def request_context(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        request_id = uuid.uuid4().hex
        start = time.perf_counter()
        response = await call_next(request)
        response.headers["X-Request-ID"] = request_id
        elapsed = time.perf_counter() - start
        route = request.scope.get("route")
        telemetry: Telemetry | None = request.app.state.telemetry
        if telemetry is not None:
            telemetry.track_request(
                request_id=request_id,
                method=request.method,
                path=getattr(route, "path", "unmatched"),  # route template, never the raw URL
                status=response.status_code,
                duration_s=elapsed,
                predicted_class=getattr(request.state, "predicted_class", None),
            )
        logger.info(
            "request_id=%s method=%s path=%s status=%d bytes=%s latency_ms=%.1f class=%s",
            request_id,
            request.method,
            request.url.path,
            response.status_code,
            getattr(request.state, "body_bytes", "-"),
            1000 * elapsed,
            getattr(request.state, "predicted_class", "-"),
        )
        return response

    @app.exception_handler(InputError)
    async def input_error(request: Request, exc: InputError) -> JSONResponse:
        return JSONResponse(status_code=exc.status_code, content={"detail": exc.message})

    @app.exception_handler(ApiError)
    async def api_error(request: Request, exc: ApiError) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code, content={"detail": exc.message}, headers=exc.headers
        )

    @app.get("/health", response_model=HealthResponse, responses={503: {"model": HealthResponse}})
    async def health(request: Request) -> JSONResponse:
        """Liveness plus model identity (SHA-256 of the ONNX file). Public."""
        current: Predictor | None = request.app.state.predictor
        if current is None:
            body = HealthResponse(status="unavailable")
            return JSONResponse(status_code=503, content=body.model_dump())
        body = HealthResponse(status="ok", model=_model_info(current.bundle))
        return JSONResponse(content=body.model_dump())

    async def classify(
        request: Request,
        *,
        limit: int,
        slots: list[asyncio.Semaphore],
        magnification: float | None,
        crop_bottom: int | None,
    ) -> PredictionResponse:
        media_type = _media_type(request)
        if media_type not in CONTENT_TYPES:
            raise ApiError(415, f"Content-Type must be one of {', '.join(sorted(CONTENT_TYPES))}.")
        data = await read_body(request, limit, settings.body_timeout_s)
        request.state.body_bytes = len(data)
        if not data:
            raise ApiError(400, "Empty body.")
        current: Predictor | None = request.app.state.predictor
        if current is None:
            raise ApiError(503, "Model not loaded.", {"Retry-After": "10"})

        def work() -> Prediction:
            return current.predict(
                data, media_type, magnification=magnification, crop_bottom=crop_bottom
            )

        result = await run_limited(
            work,
            slots,
            queue_timeout=settings.queue_timeout_s,
            run_timeout=settings.predict_timeout_s,
        )
        request.state.predicted_class = result.predicted_class
        return PredictionResponse(
            predicted_class=result.predicted_class,
            confidence=result.confidence,
            probabilities=result.probabilities,
            low_confidence=result.low_confidence,
            low_confidence_threshold=current.low_confidence,
            n_patches=result.n_patches,
            patch_agreement=result.patch_agreement,
            mahalanobis=result.mahalanobis,
            edge_band_share=result.edge_band_share,
            warnings=[WarningItem(code=w.code, message=w.message) for w in result.warnings],
            model=_model_info(current.bundle),
        )

    error_responses = {
        code: {"model": ErrorResponse} for code in (400, 401, 408, 413, 415, 422, 429, 503, 504)
    }
    body_schema = {
        "requestBody": {
            "required": True,
            "content": {
                t: {"schema": {"type": "string", "format": "binary"}} for t in CONTENT_TYPES
            },
        }
    }
    magnification_query = Query(
        None, gt=0, le=MAX_MAGNIFICATION, description="Nominal magnification (x)."
    )
    crop_query = Query(
        None,
        ge=0,
        le=MAX_CROP_BOTTOM,
        description="Pixels removed at the bottom (SEM data bar); model default if unset.",
    )

    @app.post(
        "/predict",
        response_model=PredictionResponse,
        responses=error_responses,
        openapi_extra=body_schema,
    )
    async def predict(
        request: Request,
        magnification: float | None = magnification_query,
        crop_bottom: int | None = crop_query,
    ) -> PredictionResponse:
        """Classify one micrograph (programmatic use; requires ``X-API-Key``)."""
        limits: Limits = request.app.state.limits
        key_id = limits.keys.identify(request.headers.get("x-api-key"))
        if key_id is None:
            raise ApiError(401, "Missing or invalid API key.", {"WWW-Authenticate": "ApiKey"})
        wait = limits.api.acquire(key_id)
        if wait:
            raise ApiError(429, "Rate limit exceeded.", {"Retry-After": retry_after(wait)})
        return await classify(
            request,
            limit=settings.max_upload_bytes,
            slots=[limits.slots],
            magnification=magnification,
            crop_bottom=crop_bottom,
        )

    if settings.demo_enabled:

        @app.post(
            "/demo/predict",
            response_model=PredictionResponse,
            responses=error_responses,
            openapi_extra=body_schema,
        )
        async def demo_predict(
            request: Request,
            magnification: float | None = magnification_query,
            crop_bottom: int | None = crop_query,
        ) -> PredictionResponse:
            """Classify one micrograph for the web demo (no key; strict limits)."""
            limits: Limits = request.app.state.limits
            wait = limits.demo_ip.acquire(client_ip(request, settings.forwarded_hops))
            if wait:
                raise ApiError(429, "Demo rate limit exceeded.", {"Retry-After": retry_after(wait)})
            wait = limits.demo_global.acquire("global")
            if wait:
                raise ApiError(429, "Demo is busy.", {"Retry-After": retry_after(wait)})
            if limits.demo_slot.locked():
                raise ApiError(429, "Demo is busy.", {"Retry-After": str(DEMO_BUSY_RETRY_S)})
            return await classify(
                request,
                limit=settings.demo_max_upload_bytes,
                slots=[limits.demo_slot, limits.slots],
                magnification=magnification,
                crop_bottom=crop_bottom,
            )

    return app


app = create_app()
