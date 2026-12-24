# Model card — `resnet18_logreg_v1`

Follows the structure of Mitchell et al., *Model Cards for Model Reporting* (FAT* 2019).
mean ± std across folds describes fold-to-fold variability; **it is not a confidence interval**.

## Model details

| | |
|---|---|
| Task | Classify the primary microconstituent of an SEM micrograph of ultrahigh carbon steel (5 classes) |
| Architecture | Frozen `resnet18.a1_in1k` (timm, ImageNet-1k) → global average pooling → StandardScaler → multinomial logistic regression (lbfgs, class-balanced), temperature-scaled |
| Backbone weights | Hugging Face `timm/resnet18.a1_in1k`, revision `491b427b45c94c7fb0e78b5474cc919aff584bbf`, SHA-256 pinned in `configs/models/backbones.yaml` |
| Classifier | C = 0.01, chosen from the pre-registered grid {0.01, 0.1, 1, 10} by grouped 3-fold CV on all images; temperature T = 0.614 |
| Input | Grayscale micrograph. The SEM data bar is cropped (bottom 38 px for UHCSDB), the image is tiled into 224 px patches at native resolution (3×3 for 645×484) and patch probabilities are averaged per image |
| Output | Probability for each class: `spheroidite`, `network`, `spheroidite+widmanstatten`, `pearlite`, `pearlite+spheroidite` |
| Training data | All 759 UHCSDB images with a sample id (43 samples, 6831 patches) |
| Serving | ONNX backbone + NumPy head, SHA-256 verified on load; see [API.md](API.md) |
| Code / version | This repository; metadata in [`docs/results/phase2/deployment_candidate_resnet18_logreg_v1.json`](results/phase2/deployment_candidate_resnet18_logreg_v1.json). Weights are not committed |
| License | Code MIT. Training data CC BY 3.0 US (DeCost et al., 2017), see [DATA.md](DATA.md). Backbone weights Apache-2.0 (timm), trained on ImageNet-1k, whose terms of access limit the dataset to non-commercial research and education; see [THIRD_PARTY.md](THIRD_PARTY.md#pretrained-weights-and-imagenet). The bundle (`model.onnx` contains the ResNet18 weights) is not redistributed |

### Why this model

- **Fine-tuning did not help.** E7 showed no consistent gain over the frozen probe in 5 paired
  folds (macro-F1 Δ −0.003 ± 0.083), so the simpler and cheaper frozen probe was kept.
- **ResNet18 by the pre-registered rule.** Among the frozen backbones it was selected by the
  pre-registered rule: ConvNeXt-Tiny was within 0.005 macro-F1, and ties go to the smaller model.
- **Temperature scaling.** It is applied because it lowered the ECE in the cross-validation in 13
  of 15 folds (−0.024 ± 0.019).

## Intended use

- **Intended:** research and demonstration; exploring microstructure classification on images
  similar to UHCSDB (same alloy family, SEM, comparable magnifications and preparation); a
  starting point for other datasets (the planned delta-ferrite study) **after retraining and
  revalidation**.
- **Not intended:** quality-control, acceptance or safety decisions; images from other alloys,
  microscopes, preparations or imaging modes (optical, EBSD) without revalidation; any use where
  a wrong label has consequences without review by a metallurgist.

## Performance (declared)

Evaluation follows the E3 protocol: repeated grouped 5-fold CV by sample (split seeds 0–2,
15 outer folds) with no held-out test set. These are cross-validation estimates of the
*procedure*; the model fitted on all images has no separate test result.

| metric | value |
|---|---|
| balanced accuracy | 0.758 ± 0.088 |
| macro-F1 | 0.752 ± 0.079 |
| accuracy | 0.868 ± 0.047 |
| ECE (15 bins), after temperature scaling | 0.069 ± 0.015 (0.094 ± 0.023 before) |
| Brier score, after temperature scaling | 0.192 ± 0.057 |

| class | F1 |
|---|---|
| spheroidite | 0.90 ± 0.04 |
| network | 0.98 ± 0.02 |
| spheroidite+widmanstatten | 0.54 ± 0.13 |
| pearlite | 0.90 ± 0.10 |
| pearlite+spheroidite | 0.43 ± 0.28 |

Accuracy by magnification range:
- <200x: 1.00
- 200–1000x: 0.69 ± 0.09
- 1000–3000x: 0.86 ± 0.07
- 3000–10000x: 0.91 ± 0.10
- ≥10000x: 0.97 ± 0.06 (about 6 images per fold)

Four classes, without `network`: macro-F1 0.707 ± 0.104.

## Factors and caveats you must know

- **Magnification is confounded with class.** Magnification alone reaches 0.600 balanced accuracy
  (Cramér's V 0.58), and every `network` image is below 200x. The model beats this control in
  15 of 15 folds (Δ macro-F1 +0.254 ± 0.103), but `network` performance largely reflects scale.
- **Data leakage would inflate the result.** Splitting by image instead of by sample inflates
  macro-F1 by +0.14 (0.896 vs 0.752). Any evaluation of this model on new data must keep the
  images of one sample together.
- **Sensitivity to scale (E9).** The model is trained at native resolution and depends on the
  apparent size of features.
  - **Shrinking hurts.** Validation images shrunk ×0.75 lower macro-F1 by 0.033 ± 0.071 (worse in
    12 of 15 folds), with about −0.12 accuracy in the 200–1000x range.
  - **Enlarging barely matters.** Images enlarged ×1.25 change it by −0.005 ± 0.040.
  - **Practical consequence.** Images must come at a known magnification and pixel size close to
    the training data. A pixel-size error of about 25 % costs a few hundredths of macro-F1, more
    at 200–1000x.
- **Mixed classes are the weak point.** Most errors are between a mixed class and its components:
  80 % of `spheroidite+widmanstatten` errors are predicted as `spheroidite`, and 69 % of
  `pearlite+spheroidite` errors go to `pearlite` or `spheroidite`. This is consistent with
  ambiguous labels, so treat those two outputs with caution.
- **Fine-tuned variant (E7, not deployed).** Its drop in `network` recall (1.00 → 0.91) comes
  almost entirely from one sample, `uhcsdb-47`: 11 of its 16 `network` errors, all predicted as
  `pearlite+spheroidite`. That sample is classified well by this frozen probe (error rate 0.05).
- **Small data.** 43 samples from one alloy and one laboratory. Fold-to-fold variability is large
  (macro-F1 std about 0.08), and the per-class and per-magnification numbers rest on few images.
- **Calibration.** Reasonable on cross-validation, but not validated on another source. Low
  maximum probabilities should trigger review.

## Interpretability

- **Class activation maps.** They are computed on `layer4` and decompose each logit exactly; see
  [Phase 3 report](results/phase3/REPORT.md).
- **Checks on the maps.** They depend on the learned weights (randomisation check) and are
  class-specific.
- **No systematic shortcut detected.** On average, the checks found no evidence that the model
  uses the cropped data bar, the image borders or global brightness and contrast.
- **Individual images can mislead it.** Some images contain non-microstructure content, such as
  preparation scratches, debris or specimen edges. In those images the evidence can concentrate
  there, and such images are misclassified more often: 23 images with ≥ 20 % of their evidence in
  one border band have an error rate of 0.39, against 0.13 for the rest (post hoc, small numbers).
  Inputs should be clean, representative fields of view.
- **The maps say where, not why.** Any metallurgical interpretation of them (for example, which
  phase or morphology drives a prediction) is a **hypothesis to be validated by experts** and has
  not been validated.

## Ethical and legal considerations

- **No personal data.** The model contains no personal data. The source database's `user` table
  (contributor emails) was never read or exported.
- **Attribution.** The training data is CC BY 3.0 US and must be attributed to DeCost et al.
  (2017). The figures in this repository are adapted micrographs with attribution.
- **Risk.** The main risk is misuse outside the intended domain. The model has no out-of-domain
  detector. The API ([API.md](API.md)) flags low-confidence predictions (threshold 0.6:
  in the CV, 84 % coverage with 0.93 accuracy among unflagged images) and some inputs outside
  the training conditions; these warnings are heuristics, not a guarantee.

## Owner's observations

> *(Reserved for the project owner's review.)*
>
> -
