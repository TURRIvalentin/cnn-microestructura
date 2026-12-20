"""HTTP service: ``GET /health`` and ``POST /predict``.

Design choices:

- ``/predict`` takes the raw image as the request body (``Content-Type: image/png``,
  ``image/tiff`` or ``image/jpeg``) and its options as query parameters. There is no
  multipart parsing, so nothing is spooled to a temporary file: the body is read into
  memory in chunks, capped at ``MAX_UPLOAD_MB``, and discarded after the response.
- The model is never part of the image: it is read at start-up from ``MODEL_DIR``
  (a mounted volume locally; Azure Storage in Phase 5). Its SHA-256 is verified on load
  and exposed by ``/health`` so a deployment can be checked against the registered model.
- Logs carry only a request id, sizes, latency, status and the predicted class; never
  the image, its bytes or client metadata.

Configuration (environment variables):

``MODEL_DIR``           bundle directory (default ``/models/resnet18_logreg_v1``)
``MAX_UPLOAD_MB``       body size limit in MB (default 10)
``LOW_CONFIDENCE``      low-confidence threshold on the top probability (default 0.6)
``MAX_IMAGE_PIXELS``    decoded pixel limit, against decompression bombs (default 40e6)
``ONNX_THREADS``        ONNX Runtime intra-op threads, 0 = automatic (default 0)
``MAX_CONCURRENT``      predictions computed at the same time (default 2)
"""

from __future__ import annotations

import asyncio
import logging
import os
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path

from fastapi import FastAPI, Query, Request, Response
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from dferrite.infer.bundle import ONNX_FILE, ModelBundle, OnnxBackbone
from dferrite.infer.predict import DEFAULT_LOW_CONFIDENCE, DEFAULT_MAX_PIXELS, Predictor
from dferrite.infer.preprocess import CONTENT_TYPES, InputError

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


@dataclass(frozen=True)
class Settings:
    """Service configuration."""

    model_dir: Path = Path("/models/resnet18_logreg_v1")
    max_upload_bytes: int = 10 * MB
    low_confidence: float = DEFAULT_LOW_CONFIDENCE
    max_image_pixels: int = DEFAULT_MAX_PIXELS
    onnx_threads: int = 0
    max_concurrent: int = 2

    @classmethod
    def from_env(cls) -> Settings:
        """Read the settings from environment variables (defaults when unset)."""
        env = os.environ
        return cls(
            model_dir=Path(env.get("MODEL_DIR", str(cls.model_dir))),
            max_upload_bytes=int(float(env.get("MAX_UPLOAD_MB", "10")) * MB),
            low_confidence=float(env.get("LOW_CONFIDENCE", str(DEFAULT_LOW_CONFIDENCE))),
            max_image_pixels=int(float(env.get("MAX_IMAGE_PIXELS", str(DEFAULT_MAX_PIXELS)))),
            onnx_threads=int(env.get("ONNX_THREADS", "0")),
            max_concurrent=int(env.get("MAX_CONCURRENT", "2")),
        )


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
    """``/predict`` body."""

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


def load_predictor(settings: Settings) -> Predictor:
    """Load the bundle (SHA-256 verified) and open the ONNX session."""
    bundle = ModelBundle.load(settings.model_dir)
    backbone = OnnxBackbone(settings.model_dir / ONNX_FILE, threads=settings.onnx_threads)
    return Predictor(
        bundle,
        backbone,
        low_confidence=settings.low_confidence,
        max_pixels=settings.max_image_pixels,
    )


def _media_type(request: Request) -> str:
    return request.headers.get("content-type", "").split(";")[0].strip().lower()


async def _read_body(request: Request, limit: int) -> bytes:
    """Read the body into memory, failing with 413 as soon as it exceeds ``limit``."""
    declared = request.headers.get("content-length")
    if declared is not None and declared.isdigit() and int(declared) > limit:
        raise InputError(413, f"Body larger than {limit // MB} MB.")
    body = bytearray()
    async for chunk in request.stream():
        body.extend(chunk)
        if len(body) > limit:
            raise InputError(413, f"Body larger than {limit // MB} MB.")
    return bytes(body)


def create_app(settings: Settings | None = None, predictor: Predictor | None = None) -> FastAPI:
    """Build the application.

    Args:
        settings: Configuration; read from the environment when ``None``.
        predictor: A ready predictor (tests); loaded from ``settings.model_dir`` when ``None``.

    Returns:
        The FastAPI application.
    """
    settings = settings or Settings.from_env()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.predictor = predictor
        if predictor is None:
            try:
                app.state.predictor = load_predictor(settings)
                logger.info("model loaded: %s", app.state.predictor.bundle.version)
            except Exception as exc:  # the service stays up and reports 503
                logger.error("model not loaded: %s", type(exc).__name__)
        app.state.slots = asyncio.Semaphore(settings.max_concurrent)
        yield

    app = FastAPI(
        title="dferrite",
        summary="Primary microconstituent of SEM micrographs of ultrahigh-carbon steel.",
        version="0.1.0",
        lifespan=lifespan,
    )

    @app.middleware("http")
    async def request_context(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        request_id = uuid.uuid4().hex
        request.state.request_id = request_id
        start = time.perf_counter()
        response = await call_next(request)
        response.headers["X-Request-ID"] = request_id
        logger.info(
            "request_id=%s method=%s path=%s status=%d bytes=%s latency_ms=%.1f class=%s",
            request_id,
            request.method,
            request.url.path,
            response.status_code,
            getattr(request.state, "body_bytes", "-"),
            1000 * (time.perf_counter() - start),
            getattr(request.state, "predicted_class", "-"),
        )
        return response

    @app.exception_handler(InputError)
    async def input_error(request: Request, exc: InputError) -> JSONResponse:
        return JSONResponse(status_code=exc.status_code, content={"detail": exc.message})

    @app.get(
        "/health",
        response_model=HealthResponse,
        responses={503: {"model": HealthResponse}},
    )
    async def health(request: Request) -> JSONResponse:
        """Liveness plus model identity (SHA-256 of the ONNX file)."""
        current: Predictor | None = request.app.state.predictor
        if current is None:
            body = HealthResponse(status="unavailable")
            return JSONResponse(status_code=503, content=body.model_dump())
        body = HealthResponse(status="ok", model=_model_info(current.bundle))
        return JSONResponse(content=body.model_dump())

    @app.post(
        "/predict",
        response_model=PredictionResponse,
        responses={code: {"model": ErrorResponse} for code in (400, 413, 415, 422, 503)},
        openapi_extra={
            "requestBody": {
                "required": True,
                "content": {
                    t: {"schema": {"type": "string", "format": "binary"}} for t in CONTENT_TYPES
                },
            }
        },
    )
    async def predict(
        request: Request,
        magnification: float | None = Query(
            None, gt=0, le=MAX_MAGNIFICATION, description="Nominal magnification (x)."
        ),
        crop_bottom: int | None = Query(
            None,
            ge=0,
            le=MAX_CROP_BOTTOM,
            description="Pixels removed at the bottom (SEM data bar); model default if unset.",
        ),
    ) -> PredictionResponse:
        """Classify one micrograph sent as the raw request body."""
        current: Predictor | None = request.app.state.predictor
        if current is None:
            raise InputError(503, "Model not loaded.")
        media_type = _media_type(request)
        if media_type not in CONTENT_TYPES:
            raise InputError(
                415, f"Content-Type must be one of {', '.join(sorted(CONTENT_TYPES))}."
            )
        data = await _read_body(request, settings.max_upload_bytes)
        request.state.body_bytes = len(data)
        if not data:
            raise InputError(400, "Empty body.")

        async with request.app.state.slots:
            result = await run_in_threadpool(
                current.predict,
                data,
                media_type,
                magnification=magnification,
                crop_bottom=crop_bottom,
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

    return app


app = create_app()
