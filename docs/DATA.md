# Data card — UHCSDB

## Source

| | |
|---|---|
| Dataset | *Ultrahigh Carbon Steel Micrographs* (UHCSDB) |
| Authors | M.D. Hecht, B.L. DeCost, T. Francis, E.A. Holm, Y.N. Picard, B.A. Webler (Carnegie Mellon University) |
| Original record | NIST Materials Data Repository, handle [11256/940](http://hdl.handle.net/11256/940) (accessioned 2017-04-17) |
| License | [Creative Commons Attribution 3.0 United States (CC BY 3.0 US)](http://creativecommons.org/licenses/by/3.0/us/) |
| Content | 961 SEM micrographs of one ultrahigh carbon steel under systematically varied heat treatments, plus a SQLite metadata database |

### Required citation

> B.L. DeCost, M.D. Hecht, T. Francis, Y.N. Picard, B.A. Webler & E.A. Holm,
> *UHCSDB (UltraHigh Carbon Steel micrograph DataBase): tools for exploring large heterogeneous
> microstructure datasets*. Integrating Materials and Manufacturing Innovation, 6(2):197–205, 2017.
> doi: [10.1007/s40192-017-0097-0](https://doi.org/10.1007/s40192-017-0097-0)

The license (`dc.rights = Attribution 3.0 United States`, `dc.rights.uri =
http://creativecommons.org/licenses/by/3.0/us/`) was read from the archived NIST item page and its
`license_rdf` bitstream (permits reproduction, distribution and derivative works; requires
attribution and notice). The sibling record 11256/964 (*Microconstituent Annotations*, CC BY-SA 3.0)
is a different dataset and is **not** used.

### Adapted micrographs in this repository (figures)

The raw data is **not** redistributed. The only exception is a small, fixed set of explanation
figures in [`docs/figures/phase3/`](figures/phase3/): at most 12 JPEG figures, chosen by the rule
written in `configs/experiments/phase3_plan.yaml` before any figure was made. CC BY 3.0 US allows
this redistribution with attribution and notice of changes.
- **Attribution.** Every figure prints the attribution in its footer: UHCSDB, B.L. DeCost et al.,
  Integr. Mater. Manuf. Innov. 6:197–205 (2017), CC BY 3.0 US. The folder's README repeats it.
- **They are adaptations, not the original images.** The SEM data bar is cropped, the image is
  downscaled to 50 %, and class-activation overlays (CAM and Grad-CAM) are drawn on top.
- **Local only.** Any other figure, including the larger example set of the Phase 3 plan, is
  written to the git-ignored `data/figures/`.

## Provenance: why the Internet Archive

As of 2026-12-20 the original NIST DSpace repository is offline: the item handle returns HTTP 404
and `materialsdata.nist.gov` now serves a different system (MDCS). The CMU explorer
(`uhcsdb.materials.cmu.edu`) is unreachable. The files are therefore downloaded from
Internet Archive snapshots of the **original NIST bitstreams** (captured 2020-12-06), which CC BY
allows. Only the two files the pipeline needs are fetched; the precomputed representations (1 GB)
and figures (466 MB) are not.

## Integrity

**NIST never published official checksums for this record.** The integrity evidence is:

1. **Size**: each downloaded file matches, to the byte, the size listed on the archived NIST item
   page (`micrographs.zip` = 257.2 MB, `microstructures.sqlite` = 116 KB).
2. **Zip CRC**: every member of `micrographs.zip` passes its CRC-32 check.
3. **Content**: the database has the expected tables and 961 micrographs, as reported in the papers.
4. **SHA-256 of our download**: the digests below were **computed from the files we downloaded**,
   not provided by NIST. They are pinned in `configs/data/uhcsdb.yaml` so that any later download
   is verified to be byte-identical to the one used in this project.

| File | Size (bytes) | SHA-256 (of our download) |
|---|---|---|
| `microstructures.sqlite` | 118 784 | `665fbcabc89fcb5ece4adfe75f1236bac3f42d8a86ac0264dd10545efad71d44` |
| `micrographs.zip` | 269 726 289 | `18bd7f00836a8a927a5d604f35072e3eb71284031b588b749da135e05d05956b` |

## Personal data

The database's `user` table contains contributor names and email addresses. The pipeline opens the
database read-only and never queries, prints or exports that table; contributor fields are excluded
from every derived file.

## Known properties of the raw data (from `scripts/inspect_uhcsdb.py`)

- **Images**: 961 files (915 TIFF grayscale `L`, 46 PNG palette `P`), all 645×522 px; every DB path
  maps to a file.
- **SEM data bar**: rows 484–521 (38 px) are the microscope's data bar. Besides the scale bar it
  prints the magnification, detector and, in many images, the **sample/heat-treatment name**.
  It is cropped before patching (`crop.bottom: 38`; usable area 645×484), otherwise a model can
  read the answer.
- **Labels**: all 961 micrographs have `primary_microconstituent` (7 classes); labels are per image,
  and 39 of the 43 referenced samples contain images of more than one class.
- **Missing sample**: 158 micrographs (16 %) have no `sample_key`.
- **Magnification**: stored as free text (`1964X`, `1964x`, ...), 113 missing. Pixel size from the
  scale bar (`micron_bar / micron_bar_px`, unit-converted; no missing values) is consistent with
  it: magnification × µm/px ≈ 190.7 for every image once `nm` units are converted.

## From raw data to the manifest

Decisions (agreed before modelling):

1. **Images without `sample_id` are excluded.** They cannot be assigned to a group without risking
   leakage: if they come from a sample that sits in another fold, train and validation would share
   a sample.
2. **Five classes are kept**: `spheroidite`, `network`, `spheroidite+widmanstatten`, `pearlite`,
   `pearlite+spheroidite`. Excluded:
   - `martensite`: only **2 samples**; grouped CV would train on one sample and validate on the
     other, which measures nothing reliable.
   - `pearlite+widmanstatten`: only **8 images with a known sample** (5 samples with 1–3 images
     each).
3. **Missing magnifications are imputed** from pixel size as `190.7 / um_per_px` (87 of the kept
   images); `um_per_px` is kept as an optional column.

Impact per original class (`data/processed/uhcsdb/exclusions.csv`):

| Class | Images | No `sample_id` | Excluded class | **Kept** | Samples kept |
|---|---:|---:|---:|---:|---:|
| spheroidite | 374 | 0 | 0 | **374** | 32 |
| network | 212 | 38 | 0 | **174** | 31 |
| pearlite | 124 | 31 | 0 | **93** | 9 |
| pearlite+spheroidite | 107 | 69 | 0 | **38** | 6 |
| spheroidite+widmanstatten | 81 | 1 | 0 | **80** | 23 |
| martensite | 36 | 0 | 36 | 0 | – |
| pearlite+widmanstatten | 27 | 19 | 8 | 0 | – |
| **Total** | **961** | **158** | **44** | **759** | **43** (distinct) |

The exclusion of images without a sample hits `pearlite+spheroidite` hardest (65 % of its images)
and `network` / `pearlite` moderately (18 % / 25 %). `pearlite+spheroidite` is the weakest kept
class: 38 images, 6 samples, one sample holding 39 % of its images.

**Possible future extension — recovering `sample_id` from the SEM data bar.** Many data bars print
the heat-treatment name (e.g. `AC1 5M 800WQ`). Reading that text (OCR or manual transcription) and
matching it to the `sample` table could recover part of the 158 excluded images, mostly
`pearlite+spheroidite`, `network` and `pearlite`. It needs a manual audit of every match, since a
wrong match would reintroduce leakage. Not done in this project.

## Confounding with acquisition settings (final manifest)

Class and magnification are strongly associated (bias-corrected Cramér's V = 0.58): every image
below 200x is `network` (170/170), 98 % of `network` images are below 200x, and 90 % of images at
10000x or more are `pearlite`. Detector association is weak (V = 0.14). A model can partly solve
the task from imaging scale alone; the evaluation therefore includes a magnification-only control
baseline and metrics per magnification range (see the protocol below and `notebooks/01_eda.ipynb`).

## Manifest contract (`labels.csv`)

This is what any dataset (e.g. a future delta-ferrite dataset) must provide; nothing else in the
pipeline is dataset-specific. Validate with `scripts/validate_manifest.py`.

| Column | Status | Type | Rule |
|---|---|---|---|
| `filename` | **required** | string | Relative POSIX path under the image root; no `..`, no absolute paths; unique; file must exist |
| `label` | **required** | string | Target class; must be one of the configured `classes`, and every class must occur |
| `sample_id` | **required** | string | Physical sample / processing condition: the grouping key for splits; may not be shared across `source` values (namespace it, e.g. `uhcsdb-42`) |
| `magnification` | **required** | number > 0 | Nominal magnification; impute it (e.g. from pixel size) rather than leave it empty |
| `source` | **required** | string | Dataset of origin |
| `um_per_px` | optional | number > 0 | Physical pixel size in µm; may be missing |
| `detector` | optional | string | SEM detector (`SE`, `BSE`, ...); may be missing |

Required columns may not contain missing values. Additional columns are allowed and ignored (the
validator reports them as warnings). Every class needs at least as many distinct `sample_id`s as
CV folds. Per-dataset settings — image root, classes, border crop, folds, seeds, patch size — live
in the dataset YAML (`configs/data/uhcsdb.yaml` is the reference).

## Evaluation protocol

- **Repeated stratified grouped 5-fold CV over all samples, 3 seeds (15 folds), no held-out test
  set.** A 20 % held-out set would leave 0–1 samples of the small classes for testing.
  scikit-learn's `StratifiedGroupKFold` ignores its seed when samples mix classes, so a seeded
  greedy assignment is used instead (`dferrite.data.splits`). Every class appears in every
  validation fold and no `sample_id` crosses train/validation (tested).
- Hyperparameters are fixed in advance or tuned only in **inner grouped folds** inside each
  training set, never on the validation fold.
- Results are reported as **mean ± standard deviation across the 15 folds**. This summarises
  fold-to-fold variability; it is **not a formal confidence interval** (folds share training data
  and repeats reuse the same samples, so they are not independent). The confusion matrix is
  computed on the pooled **out-of-fold** predictions.
- The image-level scheme (`scheme = image` in `splits.csv`) ignores samples and is used only for the
  data-leakage experiment.
- **Patches** are indexed after the splits: a 3 × 3 grid of 224 px windows per image at native
  resolution inside the usable area (6 831 patches), each inheriting its image's sample and fold.

## Reproduce

```bash
python scripts/download_data.py --config configs/data/uhcsdb.yaml   # download + verify -> data/raw/uhcsdb/
python scripts/inspect_uhcsdb.py --raw-dir data/raw/uhcsdb          # read-only report
python scripts/build_manifest.py   --config configs/data/uhcsdb.yaml  # labels.csv + exclusions.csv
python scripts/validate_manifest.py --config configs/data/uhcsdb.yaml
python scripts/make_splits.py      --config configs/data/uhcsdb.yaml  # splits.csv
python scripts/index_patches.py    --config configs/data/uhcsdb.yaml  # patches.csv
```
