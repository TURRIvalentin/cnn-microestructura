# CLAUDE.md — project conventions

Classification of steel microstructures in SEM micrographs with CNNs (transfer learning).
Development dataset: UHCSDB (Ultrahigh Carbon Steel micrograph database, NIST / CMU).
The pipeline must stay **dataset-agnostic**: a future delta-ferrite dataset must work by
providing a valid `labels.csv` manifest, without code changes.

## Workflow

- Plan first. Show the plan for each phase and **stop at the end of every phase for approval**.
- Ask before heavy downloads (datasets, `torch`, pretrained weights) and before any destructive action.
- Small, descriptive commits in English following Conventional Commits
  (`feat:`, `fix:`, `docs:`, `test:`, `refactor:`, `build:`, `ci:`, `chore:`).
- Briefly justify every important technical decision (in the PR, commit body or `docs/`).

## Authorship (mandatory)

- Every commit is authored **and** committed solely by the repository owner
  (`EXPECTED_EMAIL` in `.githooks/authorship.conf`). No AI co-author trailers or attribution lines.
- Hooks live in `.githooks/` and must be activated once per clone:
  `git config core.hooksPath .githooks`
  - `commit-msg`: rejects AI attribution in the message and foreign author/committer emails.
  - `pre-push`: re-checks every commit being pushed (catches `--no-verify` commits).
- `.claude/settings.json` disables Claude Code attribution (`attribution.commit/pr = ""`).
- Never use `--no-verify`.

## Code standards

- Python 3.11+, PyTorch + timm. Type hints everywhere; Google-style docstrings.
- Lint/format: `ruff check .` and `ruff format .` must pass.
- Tests: `pytest` must pass. Every data-handling rule (schema, splits, leakage) has a test.
- Configs in YAML under `configs/`; fixed seeds; experiments tracked with MLflow.

## Data and experimental rigor

- **Never commit data, weights or exported models** (`/data/`, `*.pt`, `*.onnx`, `mlruns/` are
  ignored). Notebooks are committed **without outputs** (enforced by `tests/test_notebooks.py`).
- The UHCSDB `user` table (contributor personal data) is never read: the connection's SQLite
  authorizer denies it.
- Splits are **grouped by `sample_id`** and stratified by label; no `sample_id` may cross
  train/validation. Patches are indexed **after** the splits and inherit their image's fold.
- The SEM data bar is always cropped (it prints the sample name: a direct label leak).
- Augmentations must be physically plausible (rotation, flips, brightness/contrast, mild noise);
  no strong rescaling: magnification carries information.

## Evaluation protocol (agreed, see `docs/DATA.md`)

- Repeated stratified grouped 5-fold CV over all samples, seeds `[0, 1, 2]` (15 folds); **no
  held-out test set**. Hyperparameters fixed in advance or tuned in inner grouped folds only.
- Report **mean ± std across folds** (state that it is not a formal confidence interval) for
  accuracy and macro-F1, plus the confusion matrix of pooled **out-of-fold** predictions. Never a
  single number.
- Always report metrics **per magnification range** (`dferrite.eval.stats.magnification_bin`).
- Required comparisons, all on the same folds and seeds:
  1. **Magnification-only control**: a classifier that sees only `magnification` / `um_per_px`
     (label–magnification Cramér's V = 0.58). Image models must be judged against it.
  2. Classical baseline: texture features + logistic regression.
  3. CNNs (timm: ResNet18, EfficientNet-B0, ConvNeXt-Tiny).
  4. **Leakage experiment** (main result): image-level vs sample-grouped splits.
- No GPU: first **frozen backbone + linear classifier** (patch embeddings computed once and reused
  across folds); full fine-tuning only for the best candidate, small models and few epochs.

## Dataset contract (`labels.csv`)

Required: `filename`, `label`, `sample_id`, `magnification`, `source` (no missing values).
Optional: `um_per_px`, `detector`. Full rules in `docs/DATA.md`; validate any dataset with
`scripts/validate_manifest.py`.

## Layout

```
src/dferrite/
  data/     manifest loading/validation, grouped splits, patch extraction
  models/   texture baseline and timm backbones
  train/    training loops, CV orchestration, MLflow tracking
  eval/     metrics across folds, calibration, Grad-CAM
  infer/    reproducible inference (CLI + function) from ONNX
  api/      FastAPI service (/predict, /health)
configs/    YAML experiment configs
tests/      pytest suite
docker/     Dockerfiles
infra/      Azure Bicep templates
.github/workflows/  CI (ruff, pytest, image build) and deployment
notebooks/  short EDA and result exploration
scripts/    CLI entry points (download, inspect, build/validate manifest, splits, patches)
docs/       experiment write-ups (data-leakage experiment is the main result)
```

## Setup

```bash
py -3.11 -m venv .venv
.venv/Scripts/python -m pip install -e ".[dev]"   # heavy extras: [train], [export], [api]
git config core.hooksPath .githooks
```
