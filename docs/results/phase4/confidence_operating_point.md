# Low-confidence operating point (E3 out-of-fold, grouped CV, five classes)

Mean ± std over 15 folds (3 repeats × 5 folds); temperature-scaled probabilities. A prediction is *confident* when its top probability is ≥ the threshold. The API threshold (0.6) was fixed beforehand; the other rows are context only.

| threshold | coverage | accuracy_confident | accuracy_flagged | accuracy_all |
|---|---|---|---|---|
| 0.5 | 0.948 ± 0.019 | 0.892 ± 0.044 | 0.477 ± 0.163 | 0.871 ± 0.048 |
| 0.6 (API) | 0.844 ± 0.023 | 0.930 ± 0.030 | 0.556 ± 0.137 | 0.871 ± 0.048 |
| 0.7 | 0.746 ± 0.042 | 0.955 ± 0.022 | 0.631 ± 0.104 | 0.871 ± 0.048 |
| 0.8 | 0.644 ± 0.048 | 0.976 ± 0.017 | 0.687 ± 0.096 | 0.871 ± 0.048 |
| 0.9 | 0.514 ± 0.055 | 0.994 ± 0.007 | 0.745 ± 0.079 | 0.871 ± 0.048 |

## Decision rule

The pre-registered metrics take the argmax of the raw patch-averaged probabilities; the API takes the argmax of the temperature-scaled ones (temperature applied per patch, then averaged), which can change a few predictions. Same folds, mean ± std:

| decision rule | macro_f1 | balanced_accuracy | accuracy |
|---|---|---|---|
| declared (argmax of p) | 0.752 ± 0.079 | 0.758 ± 0.088 | 0.868 ± 0.047 |
| API (argmax of p_cal) | 0.759 ± 0.084 | 0.764 ± 0.092 | 0.871 ± 0.048 |
