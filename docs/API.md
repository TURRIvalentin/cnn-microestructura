# Inference API

HTTP service for the deployment model `resnet18_logreg_v1` (see the
[model card](MODEL_CARD.md)). It classifies the primary microconstituent of one SEM
micrograph per request and returns calibrated probabilities with confidence and domain
warnings.

> Research and demonstration only. Not for quality-control, acceptance or safety decisions.
> See the model card for the intended use and the known failure modes.

## Endpoints

| route | access | use |
|---|---|---|
| `GET /health` | public | liveness and model identity |
| `POST /predict` | `X-API-Key` header | programmatic use |
| `POST /demo/predict` | public, strict limits; only when `DEMO_ENABLED=true` | the web demo |

The limits of the two prediction routes, and why they differ, are in
[ADR 0002](adr/0002-public-access-and-cost-ceiling.md).

### `GET /health`

| status | body |
|---|---|
| 200 | `{"status": "ok", "model": {"name", "version", "onnx_sha256", "classes"}}` |
| 503 | `{"status": "unavailable", "model": null}` (the model is not loaded) |

`onnx_sha256` is the SHA-256 of the `model.onnx` that was loaded. The service refuses to
load a bundle whose files do not match `model.json` or the expected digests
(see [Verifying the model](#verifying-the-model)).

### `POST /predict` and `POST /demo/predict`

The body is the **raw image** (no multipart form). Options go in the query string.

```bash
curl -X POST "https://<host>/predict?magnification=4910" \
     -H "X-API-Key: $DFERRITE_API_KEY" \
     -H "Content-Type: image/tiff" --data-binary @micrograph.tif
```

| part | value |
|---|---|
| `X-API-Key` | `/predict` only: one of the configured keys. Never send it from a browser |
| `Content-Type` | `image/png`, `image/tiff` or `image/jpeg`; it must match the file's magic bytes |
| body | at most **10 MB** on `/predict` and **5 MB** on `/demo/predict`; at most **40 million pixels** after decoding; single frame |
| `magnification` (query, optional) | nominal magnification, `> 0`. Used only for warnings: the model does not see it. If missing, the response carries `magnification_unknown` |
| `crop_bottom` (query, optional) | pixels removed at the bottom (SEM data bar), `0–4096`. Default: the model's value (38 px for UHCSDB) |

Colour images are converted to grayscale and 16-bit images are rescaled to 8 bits, both with
a warning. The usable area (image minus the crop) must hold at least one 224×224 patch.

Response (200):

```json
{
  "predicted_class": "pearlite",
  "confidence": 0.980,
  "probabilities": {"spheroidite": 0.001, "network": 0.000,
                    "spheroidite+widmanstatten": 0.005, "pearlite": 0.980,
                    "pearlite+spheroidite": 0.013},
  "low_confidence": false,
  "low_confidence_threshold": 0.6,
  "n_patches": 9,
  "patch_agreement": 1.0,
  "mahalanobis": 18.07,
  "edge_band_share": 0.14,
  "warnings": [],
  "model": {"name": "resnet18_logreg_v1", "version": "resnet18_logreg_v1",
            "onnx_sha256": "3b32b2f2…", "classes": ["…"]}
}
```

`confidence` is the averaged, temperature-scaled probability of the predicted class.
`patch_agreement` is the share of patches whose own top class matches it. `mahalanobis` is
the distance of the image embedding to the training embeddings. `edge_band_share` is the
largest share of positive class evidence (CAM) in one of the four 10 % border bands.

### Limits

Fixed in ADR 0002 before deployment. Limits are kept in memory **per replica**; with the
maximum of 2 replicas the effective limits can be up to twice these values.

| | `/predict` | `/demo/predict` |
|---|---|---|
| rate | 60/min per key | 5/min and 50/day per client IP; 60/min in total |
| concurrency | 2 predictions per replica; waits at most 5 s, then 503 | 1 prediction per replica; busy → 429 |
| body | 10 MB | 5 MB |

Both: reading the body times out after 15 s (408); a prediction after 10 s (504); at most 8
open connections per replica (beyond that, 503 from uvicorn). 429 and 503 responses carry
`Retry-After`. The client IP is read from `X-Forwarded-For`, counting `FORWARDED_HOPS`
entries from the right (1 behind the Azure Container Apps ingress); entries further left are
set by the client and ignored.

### Status codes

| code | when |
|---|---|
| 200 | prediction returned (check `warnings` and `low_confidence`) |
| 400 | empty body, or bytes that cannot be decoded as the declared format |
| 401 | `/predict` without a valid `X-API-Key` (also when no keys are configured) |
| 408 | the body was not received within 15 s |
| 413 | body over the size limit (checked on `Content-Length` and while streaming) |
| 415 | missing or unsupported `Content-Type`, or content that does not match it |
| 422 | invalid query parameter, too many pixels, multi-frame image, or image too small for one patch |
| 429 | rate limit exceeded, or the demo is busy |
| 503 | model not loaded, server busy, or the connection limit reached |
| 504 | the prediction took more than 10 s |

Error bodies are `{"detail": "<message>"}` and never contain stack traces or file paths.
Every response carries an `X-Request-ID` header. The order of checks is: key, rate limit,
media type, body, model, concurrency, so rejected requests cost little.

### API keys, CORS and documentation

- `API_KEYS` holds one or two comma-separated keys (two allow rotation), each at least 32
  characters; generate them with `python -c "import secrets; print(secrets.token_urlsafe(32))"`.
  Keys are compared in constant time on their SHA-256 digests and never logged. With no
  valid key configured, `/predict` rejects every request.
- CORS is off unless `CORS_ORIGINS` lists origins (the demo page's origin only). It allows
  `GET`/`POST` with `Content-Type`, never credentials and never the `X-API-Key` header, so
  browsers can only use the demo route.
- `/docs` and `/openapi.json` are off unless `DOCS_ENABLED=true` (useful locally).

## Low-confidence threshold

`low_confidence` is `true` when `confidence < 0.6` (`LOW_CONFIDENCE`). The value was fixed
before measuring its effect and has not been tuned. What it implies in the cross-validation
of the deployment procedure (E3 out-of-fold predictions, grouped CV, 3 repeats × 5 folds,
temperature-scaled probabilities; mean ± std over the 15 folds):

| threshold | coverage | accuracy (confident) | accuracy (flagged) | accuracy (all) |
|---|---|---|---|---|
| **0.6 (API)** | **0.844 ± 0.023** | **0.930 ± 0.030** | **0.556 ± 0.137** | 0.871 ± 0.048 |

So about 84 % of images are returned without the flag, with about 93 % accuracy among them;
the flagged 16 % are right only about 56 % of the time and should be reviewed by a person.
Other thresholds, for context only, are in
[`results/phase4/confidence_operating_point.md`](results/phase4/confidence_operating_point.md),
produced by `scripts/confidence_operating_point.py`. These are cross-validation estimates on
UHCSDB-like images; on images from another domain the probabilities are not calibrated.

**Decision rule.** The API predicts the argmax of the temperature-scaled probabilities
(temperature applied per patch, then averaged). The pre-registered metrics in the model card
use the argmax of the raw averaged probabilities. On the same folds the API rule gives
macro-F1 0.759 ± 0.084 vs 0.752 ± 0.079 (accuracy 0.871 ± 0.048 vs 0.868 ± 0.047); the
declared performance stays the pre-registered one.

## Warnings

Warnings are heuristics fixed at export time from the training data and from the Phase 2–3
analyses (`scripts/export_model.py`, stored in `model.json`). They are **not** an
out-of-distribution detector: an image can be outside the domain and raise none. Example
(2026-12-20): a synthetic 645×522 image of uniform random grey levels, sent without
magnification, is classified `spheroidite` with confidence 0.80 and only the
`magnification_unknown` warning.

| code | fires when | threshold source |
|---|---|---|
| `magnification_unknown` | `magnification` not given | E9: shrinking images by 25 % lowered five-class macro-F1 by 0.033 ± 0.071 |
| `magnification_out_of_range` | outside 32x–98200x | training range |
| `size_differs` | image size ≠ 645×522 | training images all 645×522 |
| `colour_converted` | channels differ by more than 2 grey levels | training images are grayscale |
| `bit_depth_rescaled` | 16-bit or float input | training images are 8-bit |
| `low_contrast` | intensity std of the usable area < 9.27 | 1st percentile of the training images |
| `saturated` | share of 0/255 pixels > 0.246 | 99th percentile of the training images |
| `patch_disagreement` | fewer than 50 % of patches vote for the predicted class | fixed rule |
| `edge_evidence` | ≥ 20 % of the positive evidence in one border band | Phase 3, post hoc: error rate 0.39 vs 0.13 |
| `out_of_distribution` | Mahalanobis distance > 56.7 | 99th percentile of held-out distances (Ledoit-Wolf, repeat-0 grouped folds) |
| `low_confidence` | `confidence` < 0.6 | see above |

## Privacy and data handling

- Uploaded images are held **in memory only** for the duration of the request and are never
  written to disk, logged or kept. There is no multipart parsing, so nothing is spooled to a
  temporary file; a test (`tests/test_api.py::test_predict_never_writes_to_disk`) fails on any
  attempt to open a file for writing or create a temporary file during a request.
- Logs contain only the request id, method, path, status, body size, latency and predicted
  class: no client address, key or query string (checked by
  `tests/test_api_protection.py::test_logs_hold_no_key_ip_or_query`). The uvicorn access log
  is disabled in the image. The client IP is used in memory only, for the demo rate limit.
- Optional telemetry (Application Insights) sends one item per request with the route
  template (never the raw URL or query), status, duration and predicted class; the client IP
  field is forced to `0.0.0.0` (checked by `tests/test_telemetry.py`).
- ONNX Runtime's own usage telemetry is disabled (`ORT_DISABLE_TELEMETRY=1`, set in the
  image and by the code before the runtime starts). Without it, onnxruntime 1.32.0 opened an
  HTTPS connection to a Microsoft endpoint at session creation; with it, a check of the
  container's network table during start-up and three predictions saw no outbound connection.
- The container runs as a non-root user and works with a read-only root filesystem.

## Running locally with Docker

The model is **not** in the image or in the repository. Export it
(`scripts/train_final.py`, then `scripts/export_model.py`) and mount the bundle directory
read-only:

```bash
export DFERRITE_API_KEY="$(python -c 'import secrets; print(secrets.token_urlsafe(32))')"
docker build -t dferrite-api .
docker run --rm -p 8000:8000 --read-only --tmpfs /tmp \
  -e API_KEYS="$DFERRITE_API_KEY" -e DEMO_ENABLED=true -e DOCS_ENABLED=true \
  -v "$PWD/data/models/resnet18_logreg_v1:/models/resnet18_logreg_v1:ro" \
  dferrite-api
curl http://localhost:8000/health
```

The image (Python 3.11 slim, FastAPI, ONNX Runtime; no torch, pandas, scikit-learn or pip)
is about 115 MB compressed and 350 MB unpacked. A prediction for a 645×522 image takes about
0.2 s on a laptop CPU. Without a model the service starts and answers 503.

| variable | default | meaning |
|---|---|---|
| `MODEL_DIR` | `/models/resnet18_logreg_v1` | bundle directory (`model.onnx`, `head.npz`, `model.json`) |
| `MODEL_BLOB_URL` | unset | if set, the bundle is downloaded into memory from this Blob prefix instead |
| `AZURE_CLIENT_ID` | unset | client id of the user-assigned managed identity used for Blob |
| `MODEL_SHA256_ONNX`, `MODEL_SHA256_HEAD`, `MODEL_SHA256_META` | unset | expected digests (from `deploy/model.lock.json`); any mismatch leaves the model unloaded |
| `API_KEYS` | unset | comma-separated keys for `/predict` |
| `API_RATE_PER_MIN` | 60 | per key |
| `DEMO_ENABLED` | false | expose `/demo/predict` |
| `DEMO_RATE_PER_MIN`, `DEMO_RATE_PER_DAY` | 5, 50 | per client IP |
| `DEMO_GLOBAL_RATE_PER_MIN` | 60 | all demo clients together |
| `DEMO_MAX_UPLOAD_MB` | 5 | demo body limit |
| `FORWARDED_HOPS` | 0 | trusted proxies appending to `X-Forwarded-For` (1 on Container Apps) |
| `CORS_ORIGINS` | unset | comma-separated allowed origins |
| `DOCS_ENABLED` | false | serve `/docs` and `/openapi.json` |
| `MAX_UPLOAD_MB` | 10 | `/predict` body limit |
| `LOW_CONFIDENCE` | 0.6 | low-confidence threshold |
| `MAX_IMAGE_PIXELS` | 40000000 | decoded pixel limit |
| `ONNX_THREADS` | 0 | ONNX Runtime intra-op threads (0 = automatic) |
| `MAX_CONCURRENT` | 2 | predictions computed at once per replica |
| `BODY_TIMEOUT_S`, `PREDICT_TIMEOUT_S`, `QUEUE_TIMEOUT_S` | 15, 10, 5 | timeouts |
| `APPLICATIONINSIGHTS_CONNECTION_STRING` | unset | send request telemetry to Application Insights |

The image runs a single uvicorn worker with `--limit-concurrency 8` and
`--timeout-keep-alive 5`.

## Loading the model from Azure Blob Storage

With `MODEL_BLOB_URL` set, the app gets a token for `https://storage.azure.com/` from the
Container Apps managed identity endpoint (`IDENTITY_ENDPOINT`, `IDENTITY_HEADER`,
`AZURE_CLIENT_ID`), downloads `model.onnx`, `head.npz` and `model.json` into memory (with
timeouts, a size cap and 3 attempts), checks them against the `MODEL_SHA256_*` digests, and
opens the ONNX session from memory. Nothing is written to disk. Blob URLs must use HTTPS
(plain HTTP only on loopback, for the identity endpoint and local tests). The design is in
[ADR 0001](adr/0001-azure-deployment-architecture.md).

## Verifying the model

`deploy/model.lock.json` records the SHA-256 and size of the three bundle files
(`python scripts/model_lock.py` writes it, `--check` verifies the local bundle against it).

```bash
python scripts/model_lock.py --check
curl -s http://localhost:8000/health | python -c "import json,sys; print(json.load(sys.stdin)['model']['onnx_sha256'])"
```

The digest from `/health` must equal `files["model.onnx"].sha256` in the lock
(`3b32b2f2f874139ebfb533aed12c9f4251f94935759afdb6ac21d39be4c1f700` for this export). The
ONNX export is checked against PyTorch on all 759 training images by
`tests/test_onnx_parity.py` (slow): maximum feature-map difference 7.2e-5, maximum
probability difference 1.0e-6 against the scikit-learn probe, identical predicted class
for every image.

## Updating the lock file

`requirements/api.txt` lists the top-level runtime packages; `requirements/api.lock.txt` pins
the full set **with hashes**, and the image installs it with `--require-hashes --no-deps
--only-binary=:all:` (no resolution and no source builds at build time; the package itself is
copied as source, so no build backend runs). Regenerate it inside the same base image:

```bash
docker run --rm -v "$PWD/requirements:/req" python:3.11-slim sh -c \
  "pip install -q pip-tools && cd /req && pip-compile --generate-hashes --strip-extras \
   --allow-unsafe --no-emit-index-url --output-file api.lock.txt api.txt"
```

CI audits the lock (`pip-audit --require-hashes`) and the test environment on every push and
weekly.
