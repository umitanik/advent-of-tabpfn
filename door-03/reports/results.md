# Results

Written by `reports/make_report.py` from the saved predictions; no API calls. Scores on the dev folds are each seed's pooled out-of-fold predictions, averaged over 3 seeds. Tokens and seconds are the mean per dev run for fit + `predict_proba`. Intervals are 95% bootstrap intervals over whole prompts (Name that LLM), recordings (CTG) or rows (Polish); ✓ marks an interval that excludes 0.

## Scores and cost per arm

| Dataset | Input | Model | Metric | Dev | Locked | Dev log loss | Locked log loss | Tokens per run | Seconds per run |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| Name that LLM | char_svd | standard | balanced accuracy | 0.322 | 0.376 | 1.738 | 1.639 | 12,000 | 3.6 |
| Name that LLM | char_svd | thinking_micro | balanced accuracy | 0.330 | 0.383 | 1.718 | 1.623 | 166,269 | 287.3 |
| Name that LLM | text | standard | balanced accuracy | 0.164 | 0.159 | 2.549 | 2.500 | 13,841 | 4.2 |
| Name that LLM | text | thinking_micro | balanced accuracy | 0.169 | 0.161 | 2.513 | 2.510 | 66,408 | 109.8 |
| CTG | – | standard | balanced accuracy | 0.879 | 0.871 | 0.190 | 0.217 | 12,000 | 1.8 |
| CTG | – | thinking_micro | balanced accuracy | 0.894 | 0.870 | 0.181 | 0.200 | 46,781 | 72.4 |
| Polish Bankruptcy | – | standard | average precision | 0.964 | 0.950 | 0.025 | 0.031 | 12,000 | 3.8 |
| Polish Bankruptcy | – | thinking_micro | average precision | 0.965 | 0.954 | 0.024 | 0.029 | 97,381 | 139.0 |
| Polish Bankruptcy | – | gradient boosting | average precision | 0.668 | 0.632 | 0.121 | 0.123 | 0 (local) | – |
| Polish Bankruptcy | – | gradient boosting + flags | average precision | 0.951 | 0.915 | 0.045 | 0.069 | 0 (local) | – |

## Thinking minus standard

| Dataset | Metric | Dev | Locked test |
|---|---|---|---|
| Name that LLM, char_svd | balanced accuracy | +0.0074 [-0.0005, +0.0153] | +0.0074 [-0.0204, +0.0352] |
| Name that LLM, char_svd | log loss | -0.0192 [-0.0282, -0.0099] ✓ | -0.0158 [-0.0307, -0.0021] ✓ |
| Name that LLM, raw text | balanced accuracy | +0.0046 [-0.0036, +0.0125] | +0.0019 [-0.0259, +0.0278] |
| Name that LLM, raw text | log loss | -0.0359 [-0.0509, -0.0210] ✓ | +0.0100 [-0.0336, +0.0584] |
| CTG | balanced accuracy | +0.0150 [+0.0015, +0.0332] ✓ | -0.0006 [-0.0137, +0.0096] |
| CTG | balanced accuracy, balanced rule | +0.0039 [-0.0032, +0.0122] | +0.0037 [-0.0020, +0.0115] |
| CTG | log loss | -0.0090 [-0.0177, -0.0010] ✓ | -0.0174 [-0.0429, +0.0045] |
| Polish Bankruptcy | average precision | +0.0017 [-0.0010, +0.0043] | +0.0039 [-0.0023, +0.0107] |
| Polish Bankruptcy | ROC AUC | +0.0005 [-0.0000, +0.0010] | +0.0012 [-0.0003, +0.0037] |
| Polish Bankruptcy | log loss | -0.0007 [-0.0017, +0.0002] | -0.0019 [-0.0043, +0.0003] |

## Other choices, on the main metric

| Dataset | Change | Metric | Dev | Locked test |
|---|---|---|---|---|
| Name that LLM | char_svd input instead of raw text (standard) | balanced accuracy | +0.1583 [+0.1419, +0.1756] ✓ | +0.2167 [+0.1685, +0.2593] ✓ |
| CTG | balanced decision rule instead of argmax (standard) | balanced accuracy | +0.0453 [+0.0179, +0.0753] ✓ | +0.0378 [-0.0081, +0.0859] |
| Polish Bankruptcy | TabPFN standard instead of gradient boosting | average precision | +0.2956 [+0.2570, +0.3368] ✓ | +0.3181 [+0.2410, +0.3968] ✓ |
| Polish Bankruptcy | equality flags added to gradient boosting | average precision | +0.2834 [+0.2440, +0.3232] ✓ | +0.2828 [+0.2025, +0.3693] ✓ |

## Tokens spent

All API calls of the study, Thinking's `predict()` calls included.

| Dataset | Tokens |
|---|---:|
| Name that LLM | 4,551,758 |
| CTG | 1,118,261 |
| Polish Bankruptcy | 1,774,401 |
| **Total** | **7,444,420** |
