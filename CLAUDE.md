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

- **Never commit data, weights or exported models** (`data/`, `*.pt`, `*.onnx`, `mlruns/` are ignored).
- Small dataset: always report **mean ± std across folds**, never a single number.
- Splits and CV are **grouped by `sample_id`** (and stratified by label). No `sample_id` may appear
  in more than one of train / val / test.
- Patches are cropped **after** the split is defined, to avoid leakage.
- Augmentations must be physically plausible (rotation, flips, brightness/contrast, mild noise);
  no strong rescaling: magnification carries information.

## Dataset contract (`labels.csv`)

| column          | meaning                                                    |
|-----------------|------------------------------------------------------------|
| `filename`      | image path relative to the dataset root                    |
| `label`         | target class (primary microconstituent)                    |
| `sample_id`     | physical sample / heat-treatment condition (grouping key)  |
| `magnification` | nominal magnification of the micrograph                    |
| `source`        | dataset of origin (e.g. `uhcsdb`)                          |

The exact types and validation rules are defined in Phase 1 (validation script in `scripts/`).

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
scripts/    CLI entry points (download, manifest validation, ...)
docs/       experiment write-ups (data-leakage experiment is the main result)
```

## Setup

```bash
py -3.11 -m venv .venv
.venv/Scripts/python -m pip install -e ".[dev]"   # heavy extras: [train], [export], [api]
git config core.hooksPath .githooks
```
