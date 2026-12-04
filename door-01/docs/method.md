# Method

## Data and split

Each task uses the last 10M eligible rows before a fixed test period. Smaller training sets are nested random samples of the same pool, in time order.

| Task | Training period | Test period |
|---|---|---|
| Taxi | 12 February–30 April 2025 | May 2025 |
| Fraud | February 2013–December 2018 | 2019 |

Taxi trips must last 1–180 minutes and have valid zone IDs. Features are pickup/drop-off zones, zone centroids, straight-line distance, time, passengers and vendor. Metered trip distance is excluded because it is known after arrival.

Fraud features describe the transaction and earlier activity: time since the previous card transaction, 24-hour count, amount relative to the user's last 200 transactions, and first merchant/city visits. History uses no labels and is computed before restricting the training pool. Ties within a minute follow source row order; later transactions are excluded. All training sizes share these history features.

Taxi test data is a fixed random sample of 50k trips. Fraud test data keeps all 2,087 frauds plus 48k of 1,721,851 legitimate transactions. Legitimate rows receive weight 1,721,851 / 48,000; fraud rows receive weight 1.

## Models and metrics

Both models run through the Prior Labs API with one estimator. Training sizes are 10k, 100k, 1M and 10M; TabPFN-3.5 stops at 1M. Small sizes have three seeds. The saved TabPFN-4 runs at 1M and 10M have two seeds; TabPFN-3.5 at 1M has one.

Taxi uses RMSE, MAE and R², plus RMSE by route frequency in the training pool. Fraud uses weighted average precision (labelled PR-AUC), ROC-AUC and recall at 1% and 0.1% false-positive rates. Tables show means and sample standard deviations across available seeds.

Fit and prediction times use `time.perf_counter()`. They include upload and queueing. Resumed waits are excluded from wall-clock averages; server timings remain in the run records. The client is an Apple M4 with 16 GB RAM. Server GPU details are unavailable.

## Limits and checks

- TabFormer is synthetic. All test frauds have missing ZIP codes, versus about 13% of legitimate transactions; this makes some metrics saturate early.
- One 10k fraud run has no saved predictions. Its original metrics are retained; recall at 0.1% FPR uses the other two seeds.
- Two large-run seeds describe limited variability, not a confidence interval.
- Tests check pool size, time separation, feature exclusions, same-minute history counts, test weights, nested samples, budget checks and job resumption.
