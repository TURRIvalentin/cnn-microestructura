# Inference API

HTTP service for the deployment model `resnet18_logreg_v1` (see the
[model card](MODEL_CARD.md)). It classifies the primary microconstituent of one SEM
micrograph per request and returns calibrated probabilities with confidence and domain
warnings.

> Research and demonstration only. Not for quality-control, acceptance or safety decisions.
> See the model card for the intended use and the known failure modes.

## Endpoints

### `GET /health`

| status | body |
|---|---|
| 200 | `{"status": "ok", "model": {"name", "version", "onnx_sha256", "classes"}}` |
| 503 | `{"status": "unavailable", "model": null}` (the model is not loaded) |

`onnx_sha256` is the SHA-256 of the `model.onnx` that was loaded. It is checked against
`model.json` at start-up; the service refuses to load a bundle whose hash does not match.
A deployment can compare it with the registered value (see [Verifying the model](#verifying-the-model)).

### `POST /predict`

The body is the **raw image** (no multipart form). Options go in the query string.

```bash
curl -X POST "http://localhost:8000/predict?magnification=4910" \
     -H "Content-Type: image/tiff" --data-binary @micrograph.tif
```

| part | value |
|---|---|
| `Content-Type` | `image/png`, `image/tiff` or `image/jpeg`; it must match the file's magic bytes |
| body | at most **10 MB** (`MAX_UPLOAD_MB`) and **40 million pixels** after decoding (`MAX_IMAGE_PIXELS`); single frame |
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

### Status codes

| code | when |
|---|---|
| 200 | prediction returned (check `warnings` and `low_confidence`) |
| 400 | empty body, or bytes that cannot be decoded as the declared format |
| 413 | body over the size limit (checked on `Content-Length` and while streaming) |
| 415 | missing or unsupported `Content-Type`, or content that does not match it |
| 422 | invalid query parameter, too many pixels, multi-frame image, or image too small for one patch |
| 503 | model not loaded, or the server's concurrency limit reached |

Error bodies are `{"detail": "<message>"}` and never contain stack traces or file paths.
Every response carries an `X-Request-ID` header.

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
out-of-distribution detector: an image can be outside the domain and raise none.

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
  class. The uvicorn access log (client address, query string) is disabled in the image.
- The container runs as a non-root user and works with a read-only root filesystem.

## Running locally with Docker

The model is **not** in the image or in the repository. Export it
(`scripts/train_final.py`, then `scripts/export_model.py`) and mount the bundle directory
read-only:

```bash
docker build -t dferrite-api .
docker run --rm -p 8000:8000 --read-only --tmpfs /tmp \
  -v "$PWD/data/models/resnet18_logreg_v1:/models/resnet18_logreg_v1:ro" \
  dferrite-api
curl http://localhost:8000/health
```

The image (Python 3.11 slim, FastAPI, ONNX Runtime; no torch, pandas or scikit-learn) is
about 115 MB compressed and 350 MB unpacked. A prediction for a 645×522 image takes about
0.2 s on a laptop CPU. Without a mounted model the service starts and answers 503.

| variable | default | meaning |
|---|---|---|
| `MODEL_DIR` | `/models/resnet18_logreg_v1` | bundle directory (`model.onnx`, `head.npz`, `model.json`) |
| `MAX_UPLOAD_MB` | 10 | body size limit |
| `LOW_CONFIDENCE` | 0.6 | low-confidence threshold |
| `MAX_IMAGE_PIXELS` | 40000000 | decoded pixel limit |
| `ONNX_THREADS` | 0 | ONNX Runtime intra-op threads (0 = automatic) |
| `MAX_CONCURRENT` | 2 | predictions computed at once (others wait) |

The image runs a single uvicorn worker with `--limit-concurrency 8` (further connections get
503) and `--timeout-keep-alive 5`.

## Verifying the model

```bash
sha256sum data/models/resnet18_logreg_v1/model.onnx
curl -s http://localhost:8000/health | python -c "import json,sys; print(json.load(sys.stdin)['model']['onnx_sha256'])"
```

Both must equal `onnx.sha256` in `model.json`
(`3b32b2f2f874139ebfb533aed12c9f4251f94935759afdb6ac21d39be4c1f700` for this export). The
ONNX export is checked against PyTorch on all 759 training images by
`tests/test_onnx_parity.py` (slow): maximum feature-map difference 7.2e-5, maximum
probability difference 1.0e-6 against the scikit-learn probe, identical predicted class
for every image.

## Updating the lock file

`requirements/api.txt` lists the top-level runtime packages; `requirements/api.lock.txt` pins
the resolved set used by the image. Regenerate it inside the same base image:

```bash
docker run --rm -v "$PWD/requirements:/req" python:3.11-slim sh -c \
  "pip install -q -r /req/api.txt && pip freeze --exclude pip --exclude setuptools --exclude wheel"
```

CI audits the lock and the test environment with `pip-audit` on every push and weekly.
