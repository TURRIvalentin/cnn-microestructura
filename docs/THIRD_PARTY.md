# Third-party components and licenses

What this project uses, under which terms, and what it distributes. Checked on 2026-12-24.
This is an engineering inventory, not legal advice.

## Summary

| component | where it is used | license | distributed by this project? |
|---|---|---|---|
| This repository's code | everything | [MIT](../LICENSE) | yes (the repository) |
| UHCSDB micrographs and metadata (DeCost et al., 2017) | training and evaluation data | [CC BY 3.0 US](http://creativecommons.org/licenses/by/3.0/us/) | the data is **not**; adapted micrographs appear in [figures/phase3](figures/phase3/README.md) and [figures/demo](figures/demo/README.md), and per-image results derived from its metadata in `docs/results/`, all with attribution |
| Pretrained weights `timm/resnet18.a1_in1k`, `timm/efficientnet_b0.ra_in1k`, `timm/convnext_tiny.fb_in1k` | frozen backbones (Phase 2); ResNet18 is the deployed backbone | Apache-2.0 (model cards at the revisions pinned in [`backbones.yaml`](../configs/models/backbones.yaml)); trained on ImageNet-1k, see below | **no**: downloaded by `scripts/download_weights.py`; the ResNet18 weights are inside the deployed `model.onnx`, kept in a private storage container |
| 21 Python packages of the API image | the API container | permissive (table below) | no: the image lives in a private registry and is only run |
| `python:3.11-slim` base image | the API container | Python: PSF-2.0; Debian packages: their own licenses | no |
| Development and experiment packages (PyTorch, timm, scikit-learn, MLflow, …) | local experiments and CI | permissive, plus MPL-2.0 for `certifi` and `tqdm` (161 packages checked) | no |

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

- **The repository** distributes MIT code and documentation, and adapted UHCSDB micrographs
  with the attribution CC BY 3.0 US requires (authors, title, license link, changes made).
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
