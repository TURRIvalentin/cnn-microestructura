# Phase 2 — interim report, E0–E6 (frozen backbones and baselines)

Pre-registration: [`configs/experiments/phase2_preregistration.yaml`](../../../configs/experiments/phase2_preregistration.yaml)
(frozen, SHA-256 of the LF-normalised file `a43334ac…31a5`). Full tables:
[`tables_E1-E6.md`](tables_E1-E6.md); per-fold numbers:
[`fold_metrics.csv`](fold_metrics.csv), [`magnification_metrics.csv`](magnification_metrics.csv).
This report stops at the review checkpoint required by the pre-registration, before E9 and E7.

## Reporting declarations (pre-registered)

1. Mean ± std across folds describes fold-to-fold variability; it is **not** a confidence interval.
   The 15 folds (5 folds × 3 split seeds) share images across repeats, so they are not independent.
2. E7's backbone is selected using E3 results on the same outer folds used to evaluate E7, which
   introduces a **slight optimistic selection bias**.
3. E7 is evaluated on 5 folds only (repeat 0); it is compared with its E3 probe through **paired
   per-fold differences**, and **no statistical significance is claimed**.
4. E4 (data leakage) **does not include the fine-tuned model**.
5. Amendments to the pre-registration: **none** to date. Deviations: none.

## Setup in one paragraph

Five classes (spheroidite, network, spheroidite+widmanstatten, pearlite, pearlite+spheroidite),
plus a four-class report without network (E5). Each image is cropped (SEM data bar removed) and
split into a 3×3 grid of 224 px patches at native resolution; patch probabilities are averaged per
image and every metric is computed at image level. Classifier: balanced logistic regression on
standardised features, C ∈ {0.01, 0.1, 1, 10} chosen in a grouped 3-fold inner CV on macro-F1
(ties → smaller C). Outer evaluation: grouped (by `sample_id`), stratified 5-fold CV repeated with
split seeds 0, 1, 2. Backbones are ImageNet-1k weights pinned by Hugging Face revision and SHA-256.

## Main results (five classes, grouped CV, 15 folds)

| model | macro-F1 | balanced accuracy | Δ macro-F1 vs E1 (paired) | folds better |
|---|---|---|---|---|
| E1 magnification only | 0.498 ± 0.066 | 0.600 ± 0.048 | – | – |
| E2 texture (GLCM+LBP) | 0.553 ± 0.089 | 0.590 ± 0.096 | +0.055 ± 0.091 | 12/15 |
| E3 ResNet18 | **0.752 ± 0.079** | 0.758 ± 0.088 | +0.254 ± 0.103 | 15/15 |
| E3 EfficientNet-B0 | 0.717 ± 0.089 | 0.719 ± 0.099 | +0.218 ± 0.110 | 15/15 |
| E3 ConvNeXt-Tiny | 0.748 ± 0.096 | 0.756 ± 0.105 | +0.250 ± 0.106 | 15/15 |

### Interpretation

- **Confounding control (E1).** Magnification alone reaches 0.60 balanced accuracy, driven
  by `network` (F1 0.99, every `network` image is below 200x). This is the floor any image model has
  to beat for its result to say something about microstructure rather than acquisition.
- **Frozen CNN features beat the control in every fold** (15/15, Δ ≈ +0.22 to +0.25 macro-F1).
  Handcrafted texture (E2) gives a small, inconsistent gain (12/15).
- **The three backbones cannot be told apart.** ResNet18 and ConvNeXt-Tiny differ by 0.004 macro-F1
  with fold std ≈ 0.08–0.10; EfficientNet-B0 is ≈ 0.03 lower, still well within one std.
- **Hard classes.** `pearlite+spheroidite` (F1 0.34–0.43, std ≈ 0.3) and
  `spheroidite+widmanstatten` (0.45–0.54) are the weak points. Both are mixed labels, and
  most of their errors go to `spheroidite` (35–43 % of true spheroidite+widmanstatten images).
  The large std reflects few samples per fold for `pearlite+spheroidite`.
- **By magnification.** The 200–1000x range is the hardest for every model
  (CNN accuracy 0.62–0.69 against ≥ 0.83 elsewhere); the ≥ 10000x range has ≈ 6 images per fold,
  so its numbers are noisy.

## E4 — data leakage (split by image vs by sample)

| model | macro-F1 grouped | macro-F1 by image | inflation |
|---|---|---|---|
| E1 magnification only | 0.498 ± 0.066 | 0.511 ± 0.021 | +0.012 |
| E2 texture | 0.553 ± 0.089 | 0.737 ± 0.044 | +0.183 |
| E3 ResNet18 | 0.752 ± 0.079 | 0.896 ± 0.033 | +0.143 |
| E3 EfficientNet-B0 | 0.717 ± 0.089 | 0.890 ± 0.025 | +0.173 |
| E3 ConvNeXt-Tiny | 0.748 ± 0.096 | 0.900 ± 0.020 | +0.152 |

Splitting by image instead of by sample inflates macro-F1 by **+0.14 to +0.18** for every
image-based model (four classes: +0.15 to +0.20). It barely changes the magnification-only
control, which has little sample-specific information to memorise. An image-level split would report ≈ 0.90
macro-F1 for a model whose honest estimate is ≈ 0.75. This is the main methodological result so far.
The fine-tuned model is not part of E4 (declaration 4).

## E5 — four classes (no network)

`network` is separable by magnification alone, so it inflates the five-class numbers.

| model | macro-F1 | balanced accuracy | Δ vs E1 | folds better |
|---|---|---|---|---|
| E1 magnification only | 0.371 ± 0.078 | 0.473 ± 0.067 | – | – |
| E2 texture | 0.513 ± 0.117 | 0.570 ± 0.124 | +0.143 ± 0.117 | 13/15 |
| E3 ResNet18 | 0.707 ± 0.104 | 0.717 ± 0.109 | +0.337 ± 0.133 | 15/15 |
| E3 EfficientNet-B0 | 0.661 ± 0.106 | 0.664 ± 0.115 | +0.291 ± 0.131 | 15/15 |
| E3 ConvNeXt-Tiny | 0.692 ± 0.127 | 0.709 ± 0.133 | +0.321 ± 0.144 | 15/15 |

Without `network`, all models lose about 0.04–0.06 macro-F1, but the margin over the control grows,
because magnification alone has little left to use. The ranking and the weak classes are the same.

## E6 — calibration (five classes)

| model | ECE | ECE after temperature | Brier | Brier after temperature |
|---|---|---|---|---|
| E3 ResNet18 | 0.094 ± 0.023 | 0.069 ± 0.015 | 0.198 ± 0.054 | 0.192 ± 0.057 |
| E3 EfficientNet-B0 | 0.071 ± 0.020 | 0.069 ± 0.019 | 0.214 ± 0.072 | 0.216 ± 0.076 |
| E3 ConvNeXt-Tiny | 0.069 ± 0.011 | 0.072 ± 0.020 | 0.198 ± 0.070 | 0.197 ± 0.073 |

The image-averaged probabilities of the linear probes are already reasonably calibrated
(ECE 0.07–0.09, 15 bins). Temperature scaling fitted on inner out-of-fold logits helps ResNet18
(median T = 0.70, which sharpens its probabilities) and leaves the other two unchanged within
fold noise. With ≈ 150 images per fold, a 15-bin ECE is itself noisy.

## Selected regularisation

The CNN probes chose C = 0.01 (the strongest regularisation on the grid) in 11–14 of 15 folds.
The optimum may sit at or beyond the grid edge. Under the pre-registration the grid is not
extended after seeing results; this is noted as a limitation. The texture model chose C = 10 in
12 of 15 folds.

## E7 candidate under the pre-registered rule

Rule: the E3 backbone with the highest mean five-class grouped macro-F1; ties (difference < 0.005)
go to the smaller model. ResNet18 0.752 vs ConvNeXt-Tiny 0.748 is a difference of 0.004 < 0.005.
That is a tie, so the smaller model wins: **ResNet18** (11.7 M parameters vs 28.6 M), which also has
the highest mean. No permission question is triggered (that applies only to ConvNeXt-Tiny).
See declaration 2 on selection bias.

## Implementation notes

- The inner C search is **always grouped by sample**, including in the image-split arm of E4, so
  only the outer split differs between E4's two arms.
- Inner CV seed = `1000 * split_seed + fold`. Outer folds come from a seeded greedy
  stratified-group assignment, because `StratifiedGroupKFold` ignored its seed on this data.
- Tracking uses a local MLflow file store (`mlruns/`, git-ignored). MLflow 3.x requires an explicit
  opt-in (`MLFLOW_ALLOW_FILE_STORE=true`), which `setup_tracking` sets.
- Run on CPU only. Embedding throughput: ResNet18 39, EfficientNet-B0 32, ConvNeXt-Tiny
  18 patches/s.

## Next steps (pending review)

E9 (scale sensitivity, ResNet18, validation images rescaled ×0.75 / ×1.25), then E7 (fine-tuning
ResNet18 on repeat 0 with resumable per-fold checkpoints), then E8 only with explicit approval.
