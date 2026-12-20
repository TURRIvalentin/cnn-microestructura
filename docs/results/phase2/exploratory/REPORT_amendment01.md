# Exploratory: wider C grid (amendment 01)

> **EXPLORATORY, POST HOC.** This analysis was decided after the E1–E6 results were seen
> ([`phase2_amendment_01.yaml`](../../../../configs/experiments/phase2_amendment_01.yaml), proposed
> and approved 2026-12-20). It does **not** replace or modify any primary result. The E7 candidate
> selection and the deployment candidate are not revisited because of it. Full tables:
> [`tables_amendment01.md`](tables_amendment01.md).

## Why

In E3 the inner grouped CV picked the smallest pre-registered value, C = 0.01, in most folds:
11/15 for ResNet18, 14/15 for EfficientNet-B0 and 13/15 for ConvNeXt-Tiny. This run repeats E3
with the grid {1e-4, 1e-3, 1e-2, 0.1, 1, 10}. Everything else is identical to E3: features, nested
CV, the 15 outer folds, the tie rule and the temperature fit.

## Results (grouped CV, 15 folds; Δ = wider − primary, paired by fold)

| label set | model | macro-F1 primary | macro-F1 wider grid | Δ macro-F1 | folds better / same / worse |
|---|---|---|---|---|---|
| five_class | ResNet18 | 0.752 ± 0.079 | 0.754 ± 0.077 | +0.002 ± 0.026 | 5 / 7 / 3 |
| five_class | EfficientNet-B0 | 0.717 ± 0.089 | 0.737 ± 0.083 | +0.020 ± 0.053 | 8 / 2 / 5 |
| five_class | ConvNeXt-Tiny | 0.748 ± 0.096 | 0.757 ± 0.095 | +0.009 ± 0.032 | 7 / 3 / 5 |
| four_class | ResNet18 | 0.707 ± 0.104 | 0.708 ± 0.100 | +0.001 ± 0.027 | 6 / 6 / 3 |
| four_class | EfficientNet-B0 | 0.661 ± 0.106 | 0.699 ± 0.100 | +0.037 ± 0.060 | 11 / 1 / 3 |
| four_class | ConvNeXt-Tiny | 0.692 ± 0.127 | 0.690 ± 0.129 | −0.002 ± 0.025 | 4 / 7 / 4 |

Selected C with the wider grid (five classes): ResNet18 is spread over 1e-4…1, with 1e-3 most
frequent (6/15). EfficientNet-B0 takes **1e-4 in 9/15** folds. ConvNeXt-Tiny takes 1e-3 in 12/15.

## Reading

- **ResNet18 and ConvNeXt-Tiny barely change:** the mean Δ is between −0.002 and +0.009, well
  inside fold-to-fold variability. Their primary results were not limited by the grid in any way
  that matters.
- **EfficientNet-B0 gains the most** (+0.02 with five classes, +0.04 with four), and it now sits
  at the new lower edge (1e-4) in most folds. Its primary E3 result was probably limited by the
  grid, and 1e-4 may still not be its optimum. This is not pursued further: extending the grid
  again would be another post hoc step.
- **With the wider grid the three backbones are even closer** (five-class macro-F1 0.737–0.757).
  The conclusion that they cannot be told apart is unchanged.
- **The selected C varies a lot between folds.** The inner-CV curve is flat at low C, so the
  exact choice of C matters little for ResNet18.
- **Calibration** (ECE after temperature scaling) changes by at most ±0.007 on average.

## Consequences

None for the primary conclusions. The deployment candidate keeps the pre-registered procedure,
including its grid, so that its declared CV metric is the primary, pre-registered one.
