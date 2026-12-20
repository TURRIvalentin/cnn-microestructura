# Amendment 01 — EXPLORATORY: wider C grid for the E3 linear probes

Post hoc analysis (decided after seeing E1-E6). Primary results are unchanged. mean ± std across the 15 grouped outer folds; std is fold-to-fold variability, not a confidence interval. Δ = wider grid − primary grid, paired by fold; no significance claims.

## five_class

| model | macro-F1 primary | macro-F1 wider grid | Δ macro-F1 | folds better / same / worse | Δ balanced accuracy | ECE (temp.) wider grid | Δ ECE (temp.) |
|---|---|---|---|---|---|---|---|
| ResNet18 | 0.752 ± 0.079 | 0.754 ± 0.077 | 0.002 ± 0.026 | 5 / 7 / 3 | 0.010 ± 0.030 | 0.062 ± 0.011 | -0.007 ± 0.014 |
| EfficientNet-B0 | 0.717 ± 0.089 | 0.737 ± 0.083 | 0.020 ± 0.053 | 8 / 2 / 5 | 0.037 ± 0.055 | 0.071 ± 0.022 | 0.002 ± 0.030 |
| ConvNeXt-Tiny | 0.748 ± 0.096 | 0.757 ± 0.095 | 0.009 ± 0.032 | 7 / 3 / 5 | 0.016 ± 0.029 | 0.074 ± 0.018 | 0.002 ± 0.014 |

**Selected C per outer fold (five_class, wider grid)**

| model | C=0.0001 | C=0.001 | C=0.01 | C=0.1 | C=1 | C=10 |
|---|---|---|---|---|---|---|
| ResNet18 | 2 | 6 | 5 | 1 | 1 | 0 |
| EfficientNet-B0 | 9 | 4 | 1 | 1 | 0 | 0 |
| ConvNeXt-Tiny | 0 | 12 | 2 | 0 | 0 | 1 |

## four_class

| model | macro-F1 primary | macro-F1 wider grid | Δ macro-F1 | folds better / same / worse | Δ balanced accuracy | ECE (temp.) wider grid | Δ ECE (temp.) |
|---|---|---|---|---|---|---|---|
| ResNet18 | 0.707 ± 0.104 | 0.708 ± 0.100 | 0.001 ± 0.027 | 6 / 6 / 3 | 0.013 ± 0.024 | 0.081 ± 0.019 | -0.006 ± 0.021 |
| EfficientNet-B0 | 0.661 ± 0.106 | 0.699 ± 0.100 | 0.037 ± 0.060 | 11 / 1 / 3 | 0.063 ± 0.070 | 0.089 ± 0.024 | 0.002 ± 0.033 |
| ConvNeXt-Tiny | 0.692 ± 0.127 | 0.690 ± 0.129 | -0.002 ± 0.025 | 4 / 7 / 4 | 0.007 ± 0.020 | 0.086 ± 0.022 | 0.004 ± 0.019 |

**Selected C per outer fold (four_class, wider grid)**

| model | C=0.0001 | C=0.001 | C=0.01 | C=0.1 | C=1 | C=10 |
|---|---|---|---|---|---|---|
| ResNet18 | 4 | 5 | 4 | 2 | 0 | 0 |
| EfficientNet-B0 | 9 | 5 | 0 | 1 | 0 | 0 |
| ConvNeXt-Tiny | 2 | 6 | 3 | 0 | 1 | 3 |

