# dferrite

[![CI](https://github.com/TURRIvalentin/cnn-microestructura/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/TURRIvalentin/cnn-microestructura/actions/workflows/ci.yml)

> **Resumen.** Clasificación de microestructuras de acero en micrografías SEM con transfer
> learning sobre UHCSDB: se usan 759 de sus 961 imágenes (43 muestras) y 5 de sus 7 clases; se
> excluyeron las 158 imágenes sin `sample_id` y las clases `martensite` y
> `pearlite+widmanstatten` ([impacto](docs/DATA.md#from-raw-data-to-the-manifest)). El
> resultado principal es metodológico: separando las micrografías por imagen, el macro-F1 ronda
> 0,90; manteniendo
> juntas las imágenes de cada muestra física, la estimación honesta de los mismos modelos es
> de alrededor de 0,75, y el mejor modelo supera en todos los folds a un clasificador que solo
> ve la magnificación.

Classifying steel microstructures in SEM micrographs with transfer learning, evaluated so
that the numbers mean something. Developed on the public Ultrahigh Carbon Steel micrograph
database (UHCSDB): 759 of its 961 images (43 samples) and 5 of its 7 classes, after excluding
the 158 images without a `sample_id` and the classes `martensite` and `pearlite+widmanstatten`
([impact](docs/DATA.md#from-raw-data-to-the-manifest)). The pipeline is dataset-agnostic and
only needs a `labels.csv` manifest ([contract](docs/DATA.md#manifest-contract-labelscsv)).

The name `dferrite` comes from the long-term goal, delta ferrite; today the model classifies
UHCSDB microconstituents.

**The main result is methodological.** Splitting the micrographs by image, as is common,
reports a macro-F1 of about **0.90**. Keeping the images of each physical sample together,
the honest estimate for the same models is about **0.75**. The best image model still beats
a classifier that only sees the magnification in every fold.

## Data leakage: split by image vs by sample

![Macro-F1 under a sample-grouped and an image-level split, per model](docs/figures/leakage_macro_f1.png)

Several micrographs come from the same physical sample. With an image-level split, images of
one sample land in training and validation at once, and the model is plausibly rewarded for
recognising the sample rather than the microstructure. The table gives mean ± std across the 15
outer folds (5-fold cross-validation × 3 seeds). Both splits use the same seeds (0, 1, 2), but
the partitions differ, so the folds are not paired: the inflation is the difference of the two
means. The std describes fold-to-fold variability and **is not a confidence interval**.

| model | macro-F1, split by sample | macro-F1, split by image | inflation |
|---|---|---|---|
| magnification only (control) | 0.498 ± 0.066 | 0.511 ± 0.021 | +0.012 |
| texture (GLCM + LBP) | 0.553 ± 0.089 | 0.737 ± 0.044 | +0.183 |
| ResNet18 (frozen) | 0.752 ± 0.079 | 0.896 ± 0.033 | +0.143 |
| EfficientNet-B0 (frozen) | 0.717 ± 0.089 | 0.890 ± 0.025 | +0.173 |
| ConvNeXt-Tiny (frozen) | 0.748 ± 0.096 | 0.900 ± 0.020 | +0.152 |

Every model that looks at the image gains +0.14 to +0.18 from the leaky split; the
magnification-only control, which has little sample-specific information to memorise, barely
moves.
Without the `network` class the inflation is +0.15 to +0.20
([four-class figure](docs/figures/leakage_macro_f1_four_class.png)). Details: experiment E4
in the [Phase 2 report](docs/results/phase2/REPORT_E1-E6.md#e4--data-leakage-split-by-image-vs-by-sample).

## Results (split by sample)

All numbers come from repeated, stratified 5-fold cross-validation **grouped by sample**
(seeds 0, 1, 2: 15 outer folds), with **no held-out test set**: the dataset has only 43
samples. The protocol, models and hyperparameter grids were pre-registered
([`phase2_preregistration.yaml`](configs/experiments/phase2_preregistration.yaml)) before
any result was seen. Later amendments and post hoc analyses are labelled as such where they are
reported: amendment 01 (an exploratory wider C grid,
[`phase2_amendment_01.yaml`](configs/experiments/phase2_amendment_01.yaml)) has its own
[report](docs/results/phase2/exploratory/REPORT_amendment01.md) and changes no primary result.

| model | macro-F1 | balanced accuracy | Δ macro-F1 vs control (paired) | folds better than control |
|---|---|---|---|---|
| E1 magnification only (control) | 0.498 ± 0.066 | 0.600 ± 0.048 | – | – |
| E2 texture (GLCM + LBP) | 0.553 ± 0.089 | 0.590 ± 0.096 | +0.055 ± 0.091 | 12 / 15 |
| E3 ResNet18 (frozen) | **0.752 ± 0.079** | 0.758 ± 0.088 | +0.254 ± 0.103 | 15 / 15 |
| E3 EfficientNet-B0 (frozen) | 0.717 ± 0.089 | 0.719 ± 0.099 | +0.218 ± 0.110 | 15 / 15 |
| E3 ConvNeXt-Tiny (frozen) | 0.748 ± 0.096 | 0.756 ± 0.105 | +0.250 ± 0.106 | 15 / 15 |

- **Magnification is a confounder, so it is the baseline.** Magnification alone is strongly
  associated with the label (Cramér's V 0.58; every `network` image is below 200x). Image
  models are judged against that control, not against chance.
- **Frozen ImageNet features + logistic regression** beat the control in every fold. The three
  backbones cannot be told apart (differences well within one std).
- **Fine-tuning did not help** (E7): fine-tuned ResNet18 vs its frozen probe, Δ macro-F1
  −0.003 ± 0.083 over 5 paired folds. The frozen probe is simpler and was kept.
- **Weak points:** the two mixed classes (F1 ≈ 0.43 for `pearlite+spheroidite`, ≈ 0.54 for
  `spheroidite+widmanstatten`); most of their errors go to one of their components. Without
  `network` (four classes) ResNet18 reaches 0.707 ± 0.104.

Accuracy by magnification range (mean ± std across folds; the ≥ 10000x range has about 6
images per fold):

| model | < 200x | 200–1000x | 1000–3000x | 3000–10000x | ≥ 10000x |
|---|---|---|---|---|---|
| E1 magnification only | 1.00 ± 0.00 | 0.27 ± 0.08 | 0.77 ± 0.10 | 0.40 ± 0.19 | 0.82 ± 0.29 |
| E3 ResNet18 (frozen) | 1.00 ± 0.01 | 0.69 ± 0.09 | 0.86 ± 0.07 | 0.91 ± 0.10 | 0.97 ± 0.06 |

The 200–1000x range is the hardest for every model. Out-of-fold confusion matrices, calibration,
per-class F1 and all four-class numbers are in the
[result tables](docs/results/phase2/tables_E1-E6.md); scale sensitivity (E9) and fine-tuning
(E7) in the [E7/E9 report](docs/results/phase2/REPORT_E7_E9.md).

**Interpretability and shortcut checks** ([Phase 3 report](docs/results/phase3/REPORT.md)):
class activation maps that decompose each logit exactly, sanity checks on the maps, and tests
for shortcuts (the cropped data bar, image borders, global brightness). No systematic shortcut
was found; individual images with scratches, debris or specimen edges can mislead the model.
The maps show *where* the evidence lies, not *why*: any metallurgical reading of them is a
hypothesis for experts. [Figures](docs/figures/phase3/README.md).

## The deployed model

`resnet18_logreg_v1`: frozen ResNet18 (ImageNet-1k) features from 224 px patches at native
resolution, averaged per image, then a class-balanced logistic regression with temperature
scaling. It always answers one of the five UHCSDB classes, with confidence and domain warnings;
it has no out-of-domain detector. Intended for research and demonstration on images similar to
UHCSDB, **not** for quality-control or safety decisions. See the
[model card](docs/MODEL_CARD.md) for its performance, caveats and intended use.

## Live demo

**Status: offline.** <!-- During a promotion window: "Status: online until <date>: <link>". -->

A web demo and a protected API are deployed on Azure Container Apps only during promotion
windows; outside them nothing is deployed. While deployed, they scale to zero, so the first
request after a pause waits 10–40 s while the app starts, and the page says so. The status line
above gives the link during a window.

<table>
  <tr>
    <th>While the service wakes up</th>
    <th>After classifying a micrograph</th>
  </tr>
  <tr>
    <td valign="top"><img src="docs/figures/demo/demo_cold_start.png" alt="Demo page showing the cold-start message while the service wakes up" width="420"></td>
    <td valign="top"><img src="docs/figures/demo/demo_result.png" alt="Demo page with a UHCSDB micrograph classified as pearlite+spheroidite and the class probabilities" width="420"></td>
  </tr>
</table>

The micrograph is UHCSDB `micrograph12` (CC BY 3.0 US, DeCost et al. 2017), chosen by a fixed
rule among images never used for training. A single example, **not a performance estimate**:
[how it was chosen and captured](docs/figures/demo/README.md). The page also offers five
example micrographs from the training set, one per class, and a hard one, to classify with
one click; it says that they do not measure performance
([record](docs/THIRD_PARTY.md#example-micrographs-of-the-demo-page)). Design and costs:
[ADR 0001](docs/adr/0001-azure-deployment-architecture.md),
[ADR 0002](docs/adr/0002-public-access-and-cost-ceiling.md),
[deployment guide](docs/DEPLOY.md).

## How it is evaluated

- **Splits grouped by `sample_id`** and stratified by label; no sample crosses training and
  validation. Patches are indexed after the split and inherit their image's fold.
- **The SEM data bar is always cropped**: it prints the sample name, a direct label leak.
- **Hyperparameters** are fixed in advance or chosen in inner folds that are also grouped by
  sample.
- **Always reported:** mean ± std across folds (never a single number), per magnification
  range, against the magnification-only control.
- **Augmentations** (fine-tuning only) are physically plausible: rotations, flips, mild
  brightness, contrast and noise; no rescaling, because magnification carries information.

## Reproduce

Python 3.11, CPU only. Data and weights are downloaded, never committed.

```bash
py -3.11 -m venv .venv && source .venv/Scripts/activate   # Linux/macOS: python3.11 -m venv .venv && source .venv/bin/activate
python -m pip install -e ".[dev,train,eda]"

# Data (UHCSDB, 257 MB download): manifest, grouped splits, patches (docs/DATA.md#reproduce)
python scripts/download_data.py     --config configs/data/uhcsdb.yaml
python scripts/build_manifest.py    --config configs/data/uhcsdb.yaml
python scripts/validate_manifest.py --config configs/data/uhcsdb.yaml
python scripts/make_splits.py       --config configs/data/uhcsdb.yaml
python scripts/index_patches.py     --config configs/data/uhcsdb.yaml

# Phase 2 experiments (E1-E6), tables and the leakage figures
python scripts/download_weights.py --config configs/models/backbones.yaml
python scripts/extract_features.py --which texture resnet18 efficientnet_b0 convnext_tiny
python scripts/run_phase2.py --models mag_only texture resnet18 efficientnet_b0 convnext_tiny
python scripts/report_phase2.py > docs/results/phase2/tables_E1-E6.md
python scripts/figure_leakage.py && python scripts/figure_leakage.py --label-set four_class

# Later phases: run_e9.py, run_e7.py (hours on CPU), run_phase3.py, train_final.py, export_model.py
```

Experiments are tracked locally with MLflow (`mlruns/`, not committed). Seeds are fixed; the
pinned backbone revisions and SHA-256 digests are in
[`configs/models/backbones.yaml`](configs/models/backbones.yaml).

## Inference API

A FastAPI service serves the deployment model through ONNX Runtime, with confidence and
domain warnings: `GET /health` (public), `POST /predict` (raw image body, `X-API-Key`) and
`POST /demo/predict` (keyless, strict limits, for the web demo). The model is not in the
repository or the image: it is mounted at runtime or downloaded into memory from Azure Blob
Storage and checked by SHA-256. See [docs/API.md](docs/API.md), the
[model card](docs/MODEL_CARD.md), the deployment guide [docs/DEPLOY.md](docs/DEPLOY.md) and
the decisions in [docs/adr/](docs/adr/).

```bash
export DFERRITE_API_KEY="$(python -c 'import secrets; print(secrets.token_urlsafe(32))')"
docker build -t dferrite-api .
docker run --rm -p 8000:8000 --read-only --tmpfs /tmp -e API_KEYS="$DFERRITE_API_KEY" \
  -v "$PWD/data/models/resnet18_logreg_v1:/models/resnet18_logreg_v1:ro" dferrite-api
```

## Repository layout

```
src/dferrite/   data (manifest, grouped splits, patches), models, train, eval, interpret, infer, api
configs/        data, model and experiment configs (pre-registration and amendments)
scripts/        command-line entry points (data, experiments, reports, export, Azure)
docs/           data contract, results, model card, API, deployment, ADRs, figures
infra/          Azure Bicep          web/  demo page          tests/  pytest suite
```

## Data and attribution

Development uses the **Ultrahigh Carbon Steel Micrographs** dataset (UHCSDB, NIST handle
11256/940), licensed under
[Creative Commons Attribution 3.0 United States (CC BY 3.0 US)](http://creativecommons.org/licenses/by/3.0/us/).
The original NIST record is no longer online: the files come from an archived copy (Internet
Archive snapshots of the original NIST files), checked by size and pinned SHA-256
([provenance and integrity](docs/DATA.md#provenance-why-the-internet-archive)).

Of its 961 micrographs and 7 classes, 759 images (43 samples) and 5 classes are used: the 158
images without a `sample_id` cannot be grouped without risking leakage, and `martensite` (2
samples) and `pearlite+widmanstatten` (8 images with a known sample) are too small for grouped
cross-validation. The impact on each class, including the weakest kept class
`pearlite+spheroidite` (38 images, 6 samples), is in
[docs/DATA.md](docs/DATA.md#from-raw-data-to-the-manifest).

The data is **not** redistributed in this repository; `scripts/download_data.py` fetches it and
the data pipeline is listed in [docs/DATA.md](docs/DATA.md#reproduce).

If you use this data, cite:

> B.L. DeCost, M.D. Hecht, T. Francis, Y.N. Picard, B.A. Webler & E.A. Holm,
> *UHCSDB (UltraHigh Carbon Steel micrograph DataBase): tools for exploring large heterogeneous
> microstructure datasets*. Integrating Materials and Manufacturing Innovation, 6(2):197–205, 2017.
> doi: [10.1007/s40192-017-0097-0](https://doi.org/10.1007/s40192-017-0097-0)

Figures and screenshots that show micrographs are adaptations (cropped, downscaled, overlaid
or embedded in a page); each folder states the changes: [Phase 3 figures](docs/figures/phase3/README.md),
[demo screenshots](docs/figures/demo/README.md).

**Pretrained weights.** The backbones are timm's ImageNet-1k models
(`resnet18.a1_in1k`, `efficientnet_b0.ra_in1k`, `convnext_tiny.fb_in1k`), released under
Apache-2.0 and pinned by revision and SHA-256 in
[`configs/models/backbones.yaml`](configs/models/backbones.yaml). They are downloaded, never
committed. ImageNet's own terms of access cover the dataset they were trained on; see
[docs/THIRD_PARTY.md](docs/THIRD_PARTY.md#pretrained-weights-and-imagenet).

## Future extensions

- **Domain-specific pretrained encoders (Phase 2, E8).** Compare the ImageNet weights with
  encoders pretrained on micrographs, such as MicroNet (NASA). This was optional in the Phase 2
  pre-registration and is out of the current scope; no MicroNet weights have been downloaded.
- **Recovering `sample_id` from the SEM data bar** for the 158 images excluded without one (see
  [docs/DATA.md](docs/DATA.md)).
- **Delta-ferrite dataset.** The pipeline only needs a manifest that follows the contract in
  [docs/DATA.md](docs/DATA.md).

## License

- **Code:** [MIT](LICENSE).
- **Data:** UHCSDB, CC BY 3.0 US, owned by its authors (see above); not redistributed here.
- **Pretrained weights:** Apache-2.0 (timm), trained on ImageNet-1k; not redistributed here.
- **Third-party software** in the API image: all permissive (MIT, BSD, Apache-2.0, PSF);
  inventory and notes in [docs/THIRD_PARTY.md](docs/THIRD_PARTY.md).
