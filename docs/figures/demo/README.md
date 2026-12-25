# Demo page screenshots

- `demo_cold_start.png`: the page while the service wakes up from zero replicas.
- `demo_result.png`: the page after classifying one micrograph.

Both show the page's example micrographs as thumbnails (see the attribution below).

**Attribution.** The micrograph classified in `demo_result.png` is `micrograph12` of the
*Ultrahigh Carbon Steel Micrographs* dataset (UHCSDB), NIST handle 11256/940, licensed under
[CC BY 3.0 US](http://creativecommons.org/licenses/by/3.0/us/). The thumbnails in both
screenshots are the page's example micrographs, `micrograph76`, `micrograph1134`,
`micrograph359`, `micrograph1260` and `micrograph193` of the same dataset and license
([record](../../THIRD_PARTY.md#example-micrographs-of-the-demo-page)). Cite:

> B.L. DeCost, M.D. Hecht, T. Francis, Y.N. Picard, B.A. Webler & E.A. Holm, *UHCSDB (UltraHigh
> Carbon Steel micrograph DataBase): tools for exploring large heterogeneous microstructure
> datasets*. Integrating Materials and Manufacturing Innovation, 6(2):197–205, 2017.
> doi: [10.1007/s40192-017-0097-0](https://doi.org/10.1007/s40192-017-0097-0)

**Changes made (an adaptation, not the original images).** Converted from TIFF to PNG without
changing any pixel, then shown inside a screenshot of the demo page (downscaled by the
browser). The SEM data bar of `micrograph12` is visible in the page's preview, as a user
would see their own upload; the API crops it before predicting. The thumbnails show only the
area above the data bar.

**How the screenshots were made.** `bash scripts/demo_capture/capture.sh` (Edge headless, no
Playwright) against the API running locally, the same application and model bundle as the
deployment (ONNX SHA-256 `3b32b2f2…`, as in `deploy/model.lock.json`), taken on 2026-12-25
with the restyled page.
The page is a temporary copy of `web/` with one extra script that selects the file and
submits the form; for the cold-start view the page points at a closed port, so it keeps
waiting.

**How the micrograph was chosen.** By a rule fixed before seeing the result: the UHCSDB
micrograph with the lowest id among those without a sample id, which were never used for
training, whose label is one of the five classes. It is labelled `pearlite+spheroidite`
(982x) and the model predicts `pearlite+spheroidite` with confidence 1.00.

**This is not a performance estimate.** The image was not used for training, but it may come
from a sample whose other images were (it has no sample id to check), which is exactly the
leakage the project measures. The cross-validated performance is in the
[README](../../../README.md) and the [model card](../../MODEL_CARD.md).
