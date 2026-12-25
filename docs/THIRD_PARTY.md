# Third-party components and licenses

What this project uses, under which terms, and what it distributes. Checked on 2026-12-24.
This is an engineering inventory, not legal advice.

## Summary

| component | where it is used | license | distributed by this project? |
|---|---|---|---|
| This repository's code | everything | [MIT](../LICENSE) | yes (the repository) |
| UHCSDB micrographs and metadata (DeCost et al., 2017) | training and evaluation data | [CC BY 3.0 US](http://creativecommons.org/licenses/by/3.0/us/) | the data is **not**, except six example micrographs of the demo page (see [below](#example-micrographs-of-the-demo-page)); adapted micrographs appear in [figures/phase3](figures/phase3/README.md) and [figures/demo](figures/demo/README.md), and per-image results derived from its metadata in `docs/results/`, all with attribution |
| Pretrained weights `timm/resnet18.a1_in1k`, `timm/efficientnet_b0.ra_in1k`, `timm/convnext_tiny.fb_in1k` | frozen backbones (Phase 2); ResNet18 is the deployed backbone | Apache-2.0 (model cards at the revisions pinned in [`backbones.yaml`](../configs/models/backbones.yaml)); trained on ImageNet-1k, see below | **no**: downloaded by `scripts/download_weights.py`; the ResNet18 weights are inside the deployed `model.onnx`, kept in a private storage container |
| 21 Python packages of the API image | the API container | permissive (table below) | no: the image lives in a private registry and is only run |
| `python:3.11-slim` base image | the API container | Python: PSF-2.0; Debian packages: their own licenses | no |
| Development and experiment packages (PyTorch, timm, scikit-learn, MLflow, …) | local experiments and CI | permissive, plus MPL-2.0 for `certifi` and `tqdm` (161 packages checked) | no |

## Example micrographs of the demo page

**An exception to "never commit data".** `web/examples/` holds six UHCSDB micrographs, so
that visitors without SEM images can try the demo with one click. They are the only dataset
images in the repository; the rest of the data stays out (`/data/` is ignored).
`tests/test_web_examples.py` fails if a file is added, removed or changed without updating
this table, or if the page stops referencing it.

| file | UHCSDB label | sample | magnification | role | SHA-256 |
|---|---|---|---|---|---|
| `micrograph76.png` | spheroidite | uhcsdb-6 | 1964 | clear | `2dd35980f7a5eba8dccb974c61fd2c577e123b3d1900481681b919eafafc94d4` |
| `micrograph1134.png` | network | uhcsdb-3 | 98 | clear | `93cb0a2f3ac2afca93a89f1e6bc868d8739eacae7004243279ee97b8a293e41a` |
| `micrograph359.png` | spheroidite+widmanstatten | uhcsdb-34 | 982 | clear | `44895c11e44242455d5dbec737586da0c5824ad3204fb645b12e00dd360e36cc` |
| `micrograph1260.png` | pearlite | uhcsdb-3 | 11785 | clear | `dc042f10892df49df28cb16272bf2e7bb10f56a572d768d43057d012c441d739` |
| `micrograph193.png` | pearlite+spheroidite | uhcsdb-5 | 4910 | clear | `17416bbe2ddbf586e371d00817f103c7f83d2945e493d3b9b9fcd4a71b2c2e1f` |
| `micrograph351.png` | spheroidite | uhcsdb-16 | 982 | hard | `584b8ab60bfd644994aedd8e20c469541c3170f4b8a64f8b4f097fd1e4f353ad` |

- **License and attribution.** CC BY 3.0 US, attributed on the page next to the images:
  B.L. DeCost, M.D. Hecht, T. Francis, Y.N. Picard, B.A. Webler & E.A. Holm, *UHCSDB
  (UltraHigh Carbon Steel micrograph DataBase): tools for exploring large heterogeneous
  microstructure datasets*, Integrating Materials and Manufacturing Innovation 6(2):197–205,
  2017, doi: [10.1007/s40192-017-0097-0](https://doi.org/10.1007/s40192-017-0097-0).
- **Changes made.** Converted from TIFF to PNG without changing any pixel, at the original
  645×522 px (the model is sensitive to scale, E9). The SEM data bar stays in the files, as
  in an upload; the page's thumbnails hide it with CSS and the service crops it before
  predicting.
- **How they were chosen.** By the Phase 3 selection rule, fixed before this page existed
  ([report](results/phase3/REPORT.md), "Committed figures"): per class, the most confident
  correct out-of-fold prediction of the E3 probe (repeat 0) is a clear example; the hard
  example is the most confident `spheroidite` error, which the deployed model also
  misclassifies (as `spheroidite+widmanstatten`, 0.70).
- **They do not measure performance.** All six are training images of the deployed model,
  and the page says so. `python scripts/build_demo_examples.py` rebuilds them from the
  UHCSDB TIFFs, checks the pixels, verifies the model bundle against
  `deploy/model.lock.json` and fails if a clear example is not classified as its label.

## Pretrained weights and ImageNet

The three timm model cards declare **Apache-2.0** (checked at the pinned revisions; the
ResNet18 card says "Trained on ImageNet-1k"). Apache-2.0 allows use, modification and
redistribution with the license text and notices. The weights were trained on
**ImageNet-1k**, whose terms of access limit the *dataset* to non-commercial research and
educational purposes; whether such terms carry over to models trained on it is not settled.
This project is non-commercial research and demonstration; anyone reusing the deployed model
commercially should check both terms first.

## API image: Python packages

Exactly the packages pinned with hashes in [`requirements/api.lock.txt`](../requirements/api.lock.txt)
(installed with `--no-deps`), plus this repository's `dferrite` package (MIT):

| package | version | license (as declared by the package) |
|---|---|---|
| annotated-doc | 0.0.7 | MIT |
| annotated-types | 0.8.0 | MIT |
| anyio | 4.16.0 | MIT |
| click | 8.5.1 | BSD-3-Clause |
| fastapi | 0.168.3 | MIT |
| flatbuffers | 26.12.11 | Apache 2.0 |
| h11 | 0.16.0 | MIT License |
| idna | 3.22 | BSD-3-Clause |
| numpy | 2.4.6 | BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0 |
| onnxruntime | 1.32.0 | MIT License |
| opentelemetry-api | 1.46.2 | Apache-2.0 |
| packaging | 26.4 | Apache-2.0 OR BSD-2-Clause |
| pillow | 13.0.0 | MIT-CMU |
| protobuf | 7.37.1 | BSD-3-Clause |
| pydantic | 2.14.4 | MIT |
| pydantic_core | 2.50.5 | MIT |
| PyYAML | 6.0.5 | MIT License |
| starlette | 1.11.2 | BSD-3-Clause |
| typing-inspection | 0.4.5 | MIT |
| typing_extensions | 4.16.0 | PSF-2.0 |
| uvicorn | 0.58.0 | BSD-3-Clause |

No package in the image is under the GPL, LGPL, AGPL or another copyleft license.

**Native libraries bundled inside the wheels** (license texts ship with them, inside the image):

- **NumPy** bundles OpenBLAS (BSD-3-Clause), LAPACK (BSD-3-Clause-Open-MPI) and the GCC
  runtime library (GPL-3.0-or-later **with the GCC Runtime Library Exception 3.1**, which
  allows its use in programs under any license). Checked in the NumPy 2.4.6 wheel's
  `licenses/`; the Linux wheel in the image carries its own copy of those terms under
  `numpy-2.4.6.dist-info/licenses/`.
- **Pillow** (MIT-CMU) bundles libjpeg-turbo (IJG, BSD-3-Clause), libtiff, zlib-ng (Zlib),
  libwebp and OpenJPEG (BSD), libavif (BSD-2-Clause), Little CMS (MIT) and FreeType (FTL);
  its SBOM is in `pillow-13.0.0.dist-info/sboms/`. Two components the SBOM lists as
  *optional* are copyleft: **libimagequant** (GPL-3.0-or-later) and **FriBiDi**
  (LGPL-2.1-or-later, only loaded at run time if the system provides it). Neither is loaded
  in the image: CI asserts `PIL.features.check("libimagequant")` and
  `check("fribidi")` are false inside the built image.
- **ONNX Runtime** (MIT) lists its bundled components in `onnxruntime/ThirdPartyNotices.txt`.

## Obligations, in short

- **The repository and the demo page** distribute MIT code and documentation, and adapted
  UHCSDB micrographs with the attribution CC BY 3.0 US requires (authors, title, license
  link, changes made).
- **The service** runs the image without distributing it. None of its components is under a
  network-copyleft license (AGPL), so running it creates no source-disclosure obligation.
- **If the image were ever published**, the license texts above already travel inside it;
  the Debian packages of the base image under the GPL would also require offering their
  corresponding source (Debian's source archive).

## How this was produced

```bash
# pip-licenses in its own environment, pointed at the project environment, whose versions of
# the 21 locked packages match requirements/api.lock.txt exactly
python -m venv /tmp/lic && /tmp/lic/bin/python -m pip install pip-licenses
/tmp/lic/bin/pip-licenses --python .venv/bin/python --from=mixed --with-urls \
  --packages $(grep -oE '^[A-Za-z0-9_.-]+==' requirements/api.lock.txt | tr -d '=')
```

Bundled libraries: each wheel's `dist-info/licenses/` and Pillow's SBOM; Pillow features
with `python -c "from PIL import features; print(features.pilinfo())"`. Weights: the
Hugging Face model cards at the pinned revisions.
