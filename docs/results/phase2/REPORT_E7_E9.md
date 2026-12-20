# Phase 2 — report, E9 (scale sensitivity) and E7 (fine-tuning)

Pre-registration: [`configs/experiments/phase2_preregistration.yaml`](../../../configs/experiments/phase2_preregistration.yaml)
(frozen, unchanged). Full tables: [`tables_E7_E9.md`](tables_E7_E9.md). Per-fold numbers:
[`e9_fold_metrics.csv`](e9_fold_metrics.csv), [`e7_fold_metrics.csv`](e7_fold_metrics.csv),
[`e7_training_history.csv`](e7_training_history.csv). E1–E6:
[`REPORT_E1-E6.md`](REPORT_E1-E6.md). Run in the pre-registered order (E9 before E7).

## Reporting declarations (pre-registered)

1. Mean ± std across folds describes fold-to-fold variability; it is **not** a confidence interval.
2. E7's backbone is selected using E3 results on the same outer folds used to evaluate E7, which
   introduces a **slight optimistic selection bias** in favour of the selected backbone.
3. E7 is evaluated on 5 folds only (repeat 0); it is compared with its E3 probe through **paired
   per-fold differences**, and **no statistical significance is claimed**. With 5 folds,
   differences of a few hundredths cannot be told apart from fold-to-fold noise.
4. E4 (data leakage) **does not include the fine-tuned model**.
5. Amendments to the pre-registration: none affects these results. Amendment 01
   ([`phase2_amendment_01.yaml`](../../../configs/experiments/phase2_amendment_01.yaml), 2026-12-20)
   proposes an **exploratory** analysis with a wider C grid for E3. It was written after these
   results, has not been executed, and changes no primary result. Deviations: none.

## E9 — scale sensitivity (ResNet18 linear probe, grouped CV, 15 folds)

Each validation image is cropped, rescaled by s (PIL bicubic, antialiased on downscale) and
re-gridded into 224 px patches. The fold's E3 probe (trained at native scale, same C and
temperature) is applied unchanged. Before any scaled prediction, the refitted probe was checked to
reproduce the stored E3 out-of-fold probabilities in all 30 folds (tolerance 1e-6).

| label set | s | macro-F1 | Δ macro-F1 vs native (paired) | folds worse | Δ balanced accuracy |
|---|---|---|---|---|---|
| five_class | 0.75 | 0.719 ± 0.072 | −0.033 ± 0.071 | 12 / 15 | −0.017 ± 0.057 |
| five_class | 1.00 | 0.752 ± 0.079 | – | – | – |
| five_class | 1.25 | 0.748 ± 0.085 | −0.005 ± 0.040 | 8 / 15 | −0.009 ± 0.034 |
| four_class | 0.75 | 0.665 ± 0.068 | −0.042 ± 0.088 | 10 / 15 | −0.028 ± 0.077 |
| four_class | 1.00 | 0.707 ± 0.104 | – | – | – |
| four_class | 1.25 | 0.718 ± 0.098 | +0.011 ± 0.020 | 4 / 15 | +0.002 ± 0.023 |

Δ accuracy per magnification range of the original image (five classes):

| s | <200x | 200–1000x | 1000–3000x | 3000–10000x | ≥10000x |
|---|---|---|---|---|---|
| 0.75 | −0.00 ± 0.01 | **−0.12 ± 0.09** | −0.04 ± 0.07 | +0.01 ± 0.04 | 0.00 ± 0.00 |
| 1.25 | −0.01 ± 0.02 | +0.01 ± 0.08 | +0.02 ± 0.05 | +0.01 ± 0.02 | −0.05 ± 0.06 |

**Interpretation.** The probe is moderately and asymmetrically sensitive to scale.
- **Shrinking (×0.75)** lowers macro-F1 by about 0.03–0.04 on average, worse in 10–12 of 15 folds.
  The loss is concentrated in the 200–1000x range, which was already the hardest range.
- **Enlarging (×1.25)** changes almost nothing.

So the frozen features carry part of their information through the apparent size of
microstructural features, which is consistent with magnification being informative (E1). A
±25 % calibration error would therefore cost little to a few hundredths of macro-F1. The ≥ 10000x
range has about 6 images per fold, so its deltas are noise.

## E7 — fine-tuned ResNet18 vs its E3 probe (five classes, repeat 0, 5 folds)

**Candidate under the pre-registered rule.** E3 five-class grouped macro-F1 was ResNet18 0.7523,
ConvNeXt-Tiny 0.7480 and EfficientNet-B0 0.7167. The gap between ResNet18 and ConvNeXt-Tiny is
0.0043, below 0.005, so the tie rule picks the smaller model, ResNet18, which also has the highest
mean. The script applied the rule automatically from the E3 results.

**Training setup.** The hyperparameters are exactly those pre-registered:
- 6 epochs, 4 random 224 px crops per image and epoch, batch 32;
- AdamW with lr 1e-4 for the backbone and 1e-3 for the head, weight decay 0.05 on weights only;
- warm-up, then cosine decay;
- weighted cross-entropy;
- D4 symmetries, brightness and contrast ±10 %, Gaussian noise σ 0.01.

Evaluation uses the 3×3 patch grid with probabilities averaged per image, and no temperature
scaling, because none was pre-registered for E7. Each fold took about 16 min of CPU. Per-epoch
checkpoints were written to `data/checkpoints/E7/resnet18/fold<k>/` (git-ignored). A unit test
checks that an interrupted and resumed run reproduces the uninterrupted weights bit for bit.

| model (repeat 0) | balanced accuracy | macro-F1 | accuracy | ECE | Brier |
|---|---|---|---|---|---|
| E3 probe (frozen) | 0.747 ± 0.106 | 0.740 ± 0.093 | 0.859 ± 0.067 | 0.095 ± 0.030 | 0.211 ± 0.073 |
| E7 fine-tuned | 0.762 ± 0.079 | 0.738 ± 0.073 | 0.824 ± 0.049 | 0.098 ± 0.011 | 0.260 ± 0.063 |
| **Δ (E7 − E3), paired** | +0.015 ± 0.079 | −0.003 ± 0.083 | −0.035 ± 0.056 | +0.004 ± 0.039 | +0.048 ± 0.052 |

ECE and Brier are computed without temperature scaling for both models. The E3 repeat-0 means
(macro-F1 0.740) differ from the 15-fold E3 mean (0.752) only because they cover a subset of folds.

| fold | E3 macro-F1 | E7 macro-F1 | Δ macro-F1 | Δ balanced accuracy |
|---|---|---|---|---|
| 0 | 0.684 | 0.636 | −0.048 | −0.043 |
| 1 | 0.794 | 0.751 | −0.043 | −0.013 |
| 2 | 0.869 | 0.778 | −0.092 | −0.066 |
| 3 | 0.632 | 0.698 | +0.066 | +0.097 |
| 4 | 0.722 | 0.824 | +0.102 | +0.101 |

E7 beats the probe in 2 of 5 folds on macro-F1 and balanced accuracy, and in 1 of 5 on accuracy.

### Interpretation

- **No consistent gain.** Under the pre-registered CPU budget (6 epochs), fine-tuning does not
  improve on the frozen linear probe. The mean paired difference is about zero for macro-F1 and
  balanced accuracy, and per-fold differences go both ways by up to ±0.10. Accuracy is lower
  (−0.035, 1/5 folds better) and the Brier score is worse (+0.048). The result is "no detectable
  difference with 5 folds", not "fine-tuning is worse".
- **Errors move between classes rather than shrink.** Out-of-fold recall improves on the mixed
  classes:
  - `spheroidite+widmanstatten` goes from 0.50 to 0.64;
  - `pearlite+spheroidite` goes from 0.39 to 0.55.

  It drops on the pure classes:
  - `spheroidite` goes from 0.90 to 0.83;
  - `pearlite` goes from 0.96 to 0.91;
  - `network` goes from 1.00 to 0.91.
- **`network` and low magnification.** Accuracy below 200x falls from 1.00 to 0.91. Of the 16
  misclassified `network` images, 11 belong to one sample (`uhcsdb-47`, fold 0) and 14 were
  predicted as `pearlite+spheroidite`. Sample-level effects like this are exactly why folds are
  grouped by sample, and why 5 folds are not enough to rank the two approaches.
- **Training behaviour.** Training loss fell from 1.46 to 0.33 and flattened over epochs 5–6,
  with accuracy on augmented crops at about 0.88. There is no sign of divergence. Whether more
  epochs or other settings would help is outside the pre-registration and was not tried.
- **Caveats.** The selection bias in declaration 2 favours E7 slightly, and the comparison still
  shows no gain. E7 has no temperature scaling while E3 could use one (E6), so the calibration
  comparison above is limited to uncalibrated probabilities.

## Implementation notes

- E9 refits each fold's E3 probe with the recorded C and temperature under a single BLAS thread,
  as in E3. With several threads, lbfgs converged to a slightly different solution (probability
  differences up to 2e-3, no change in predicted class). The reproduction check caught this and
  stopped the run before any result was written.
- E7 seeds are `1000 * split_seed + fold` for Python, NumPy, torch and the DataLoader generator,
  with `torch.use_deterministic_algorithms(True)` and `num_workers=0`. MLflow runs are logged to
  the local file store (`mlruns/`, git-ignored) as `e7__resnet18__grouped__five_class` and
  `e9__resnet18__<label_set>__s<scale>`.

## Status and owner decisions (2026-12-20)

Phase 2 primary experiments E0–E7 and E9 are complete.
- **E7 is final.** The null result is reported as is, with no further fine-tuning changes.
- **E8 (MicroNet encoders) is out of the current scope.** It was optional in the pre-registration,
  so leaving it out is not a deviation. No MicroNet weights were downloaded. It is documented as
  a future extension in the [README](../../../README.md#future-extensions).
- **Amendment 01** (exploratory wider C grid) was approved and executed. It is reported separately
  in [`exploratory/REPORT_amendment01.md`](exploratory/REPORT_amendment01.md), and no primary result
  changes.
- **Deployment candidate:** the frozen ResNet18 + logistic regression of E3, fitted on all
  images with the E3 procedure and the pre-registered C grid (C = 0.01). Temperature scaling is
  applied because it lowered the ECE in the E3 cross-validation (13/15 folds, −0.024 ± 0.019);
  the fitted temperature is 0.614. Its declared performance is the E3 CV result (macro-F1
  0.752 ± 0.079, balanced accuracy 0.758 ± 0.088, ECE after temperature 0.069 ± 0.015), not the
  fit on all images. Metadata:
  [`deployment_candidate_resnet18_logreg_v1.json`](deployment_candidate_resnet18_logreg_v1.json).
  The weights stay in the git-ignored `data/models/`.
