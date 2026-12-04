# Results

Generated from `reports/runs/*.jsonl` and saved predictions. Values are means ± sample standard deviations across seeds.

Smaller training sets are nested random samples of the same 10M-row pool. Each dataset has a fixed, later test period.

Wall-clock times include upload and queueing. Resumed waits are excluded from wall-clock averages. All metrics and server timings remain in the run records. PR-AUC is computed as average precision.

## NYC taxi trip duration (ETA at booking)

pool = the last 10,000,000 yellow-taxi trips before 2025-05 (Feb 12 to Apr 30 2025, 44,202 distinct zone pairs); test = 50,000 trips from 2025-05.
Source: https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page

Execution: Prior Labs API (server GPU not disclosed); client: Apple M4 (10 cores, 16 GB RAM, Apple M4 integrated GPU (MPS)).

- **TabPFN-4, 10k → 10M**: RMSE 6.4852 → 6.0999 (5.9% lower).
- **TabPFN-4, 100k → 10M**: RMSE 6.2368 → 6.0999 (2.2% lower).
- **Each at its limit**: TabPFN-3.5 with 1M rows 6.0911 vs TabPFN-4 with 10M 6.0999 (0.1% higher); at the same 1M rows TabPFN-4 scores 6.1311.

![learning curve](figures/taxi_curve.png)

![error by zone-pair rarity](figures/taxi_segments.png)

![runtime](figures/taxi_runtime.png)

| Model | Train rows | Seeds | RMSE (min) | MAE (min) | Fit (s) | Predict (s) |
|---|---|---|---|---|---|---|
| TabPFN-4 (1 est.) | 10,000 | 3 | 6.4852 ± 0.0223 | 4.1200 ± 0.0196 | 1.6 | 2.2 |
| TabPFN-4 (1 est.) | 100,000 | 3 | 6.2368 ± 0.0173 | 3.9543 ± 0.0114 | 1.4 | 2.5 |
| TabPFN-4 (1 est.) | 1,000,000 | 2 | 6.1311 ± 0.0058 | 3.8877 ± 0.0001 | 4.1 | 13.9 |
| TabPFN-4 (1 est.) | 10,000,000 | 2 | 6.0999 ± 0.0070 | 3.8656 ± 0.0007 | 15.7 | 366.2 |
| TabPFN-3.5 (1 est.) | 10,000 | 3 | 6.6059 ± 0.0198 | 4.1842 ± 0.0187 | 6.7 | 2.1 |
| TabPFN-3.5 (1 est.) | 100,000 | 3 | 6.2709 ± 0.0181 | 3.9820 ± 0.0146 | 0.9 | 7.2 |
| TabPFN-3.5 (1 est.) | 1,000,000 | 1 | 6.0911 | 3.8748 | 2.2 | 211.1 |

## Card fraud detection (IBM TabFormer)

pool = the last 10,000,000 transactions before 2019-01-01 (Feb 2013 to Dec 2018, 12,676 frauds); test = all 2,087 frauds of 2019 + 48,000 of its 1,721,851 legitimate transactions (inverse-probability weighted).
Source: https://github.com/IBM/TabFormer

Execution: Prior Labs API (server GPU not disclosed); client: Apple M4 (10 cores, 16 GB RAM, Apple M4 integrated GPU (MPS)).

- **TabPFN-4, 10k → 10M**: PR-AUC 0.3786 → 0.9363 (+0.558).
- **TabPFN-4, 100k → 10M**: PR-AUC 0.9608 → 0.9363 (-0.024).
- TabPFN-4's best observed PR-AUC is 0.9821 at 1M rows.
- **Each at its limit**: TabPFN-3.5 with 1M rows 0.9881 vs TabPFN-4 with 10M 0.9363 (-0.052); at the same 1M rows TabPFN-4 scores 0.9821.

![learning curve](figures/fraud_curve.png)

![recall at 0.1% FPR](figures/fraud_recall.png)

![runtime](figures/fraud_runtime.png)

| Model | Train rows | Frauds in train | Seeds | PR-AUC | Recall@0.1%FPR | Fit (s) | Predict (s) |
|---|---|---|---|---|---|---|---|
| TabPFN-4 (1 est.) | 10,000 | 8 | 3 | 0.3786 ± 0.3464 | 0.2726 ± 0.3856 | 1.4 | 11.7 |
| TabPFN-4 (1 est.) | 100,000 | 122 | 3 | 0.9608 ± 0.0137 | 0.9890 ± 0.0095 | 1.4 | 2.6 |
| TabPFN-4 (1 est.) | 1,000,000 | 1,262 | 2 | 0.9821 ± 0.0096 | 0.9986 ± 0.0000 | 5.4 | 14.0 |
| TabPFN-4 (1 est.) | 10,000,000 | 12,676 | 2 | 0.9363 ± 0.0176 | 0.9729 ± 0.0112 | 36.2 | 323.4 |
| TabPFN-3.5 (1 est.) | 10,000 | 8 | 3 | 0.4764 ± 0.4424 | 0.5384 ± 0.4860 | 2.7 | 2.2 |
| TabPFN-3.5 (1 est.) | 100,000 | 122 | 3 | 0.9346 ± 0.0275 | 0.9599 ± 0.0361 | 1.6 | 7.3 |
| TabPFN-3.5 (1 est.) | 1,000,000 | 1,245 | 1 | 0.9881 | 0.9986 | 2.1 | 211.4 |
