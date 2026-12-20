# syntax=docker/dockerfile:1
# API image: FastAPI + ONNX Runtime, no torch, pandas or scikit-learn.
# The model is NOT in the image: mount the bundle directory at $MODEL_DIR (read-only).
#   docker build -t dferrite-api .
#   docker run --rm -p 8000:8000 --read-only --tmpfs /tmp \
#     -v "$PWD/data/models/resnet18_logreg_v1:/models/resnet18_logreg_v1:ro" dferrite-api

FROM python:3.11-slim AS build
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
RUN python -m venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH
COPY requirements/api.lock.txt /tmp/api.lock.txt
RUN pip install -r /tmp/api.lock.txt
COPY pyproject.toml README.md LICENSE /src/
COPY src /src/src
RUN pip install --no-deps /src && pip uninstall -y pip setuptools wheel || true

FROM python:3.11-slim
LABEL org.opencontainers.image.title="dferrite-api" \
      org.opencontainers.image.description="Microconstituent classification of SEM micrographs (model mounted at runtime)" \
      org.opencontainers.image.licenses="MIT"
# The runtime never installs packages: drop the base image's pip/setuptools/wheel.
RUN python -m pip uninstall -y --root-user-action=ignore pip setuptools wheel     && useradd --uid 10001 --no-create-home --shell /usr/sbin/nologin app
COPY --from=build /opt/venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MODEL_DIR=/models/resnet18_logreg_v1 \
    MAX_UPLOAD_MB=10 \
    LOW_CONFIDENCE=0.6
USER 10001
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
  CMD ["python", "-c", "import urllib.request,sys; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4); sys.exit(0)"]
CMD ["uvicorn", "dferrite.api.app:app", "--host", "0.0.0.0", "--port", "8000", \
     "--workers", "1", "--timeout-keep-alive", "5", "--limit-concurrency", "8", \
     "--no-server-header", "--no-access-log"]
