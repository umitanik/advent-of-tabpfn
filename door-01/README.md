# TabPFN-4: from 10k to 10M rows

How much do more training rows improve predictions? This study compares TabPFN-4 and TabPFN-3.5 on two tasks using fixed future test sets.

## Results

| Training rows | Taxi RMSE, minutes ↓ | Fraud PR-AUC ↑ |
|---:|---:|---:|
| 10k | 6.4852 | 0.3786 |
| 100k | 6.2368 | 0.9608 |
| 1M | 6.1311 | 0.9821 |
| 10M | 6.0999 | 0.9363 |

These are TabPFN-4 means. Taxi error falls by **5.9% from 10k to 10M**, with larger gains on rare routes. Fraud improves from 10k but peaks at 1M. More rows do not always help.

The study contains 34 completed runs. Small sizes use three seeds; TabPFN-4 at 1M and 10M uses two, and TabPFN-3.5 at 1M uses one. Every run uses one estimator. Error bars show ±1 standard deviation across seeds.

### Taxi trip duration

<p align="center">
  <img src="reports/figures/taxi_curve.png" alt="NYC taxi RMSE versus training rows for TabPFN-4 and TabPFN-3.5" width="80%">
</p>

Error falls with every step in data size, most between 10k and 100k rows. At 1M rows TabPFN-3.5 is slightly ahead of TabPFN-4: 6.09 versus 6.13 minutes, from a single TabPFN-3.5 seed.

<p align="center">
  <img src="reports/figures/taxi_segments.png" alt="TabPFN-4 taxi RMSE by how often the zone pair appears in the training pool" width="80%">
</p>

Rare routes gain the most. For zone pairs seen fewer than 100 times in the pool, RMSE falls by 14.5% (10.68 → 9.13 minutes) from 10k to 10M rows. For pairs seen at least 10k times, it falls by 3.3% (5.13 → 4.96).

<p align="center">
  <img src="reports/figures/taxi_runtime.png" alt="Taxi wall-clock time per run versus training rows" width="80%">
</p>

At 1M rows a TabPFN-4 run takes 18 seconds, against 213 seconds for TabPFN-3.5. With 10M rows TabPFN-4 takes 382 seconds, almost all of it for prediction. Times include upload and queueing.

### Card fraud

<p align="center">
  <img src="reports/figures/fraud_curve.png" alt="Card fraud PR-AUC versus training rows for TabPFN-4 and TabPFN-3.5" width="80%">
</p>

PR-AUC jumps from 0.38 to 0.96 between 10k and 100k rows. The 10k samples contain only 8 frauds, so their three seeds vary widely. TabPFN-4 peaks at 0.98 with 1M rows and drops to 0.94 with 10M.

<p align="center">
  <img src="reports/figures/fraud_recall.png" alt="Share of frauds caught at a 0.1% false-positive rate versus training rows" width="80%">
</p>

At a 0.1% false-positive rate, TabPFN-4 catches 98.9% of test frauds with 100k rows, 99.9% with 1M and 97.3% with 10M.

<p align="center">
  <img src="reports/figures/fraud_runtime.png" alt="Fraud wall-clock time per run versus training rows" width="80%">
</p>

At 1M rows a run takes 19 seconds with TabPFN-4 and 214 seconds with TabPFN-3.5. With 10M rows TabPFN-4 takes 360 seconds.

[Full tables](reports/results.md) · [Notebook](notebooks/tabpfn4_scale_study.ipynb) · [Method](docs/method.md)

## Data

| Task | Public source | Training pool | Fixed test |
|---|---|---|---|
| Taxi duration | [NYC TLC](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page) | Last 10M trips before May 2025 | 50k trips from May 2025 |
| Card fraud | [IBM TabFormer](https://github.com/IBM/TabFormer) | Last 10M transactions before 2019 | All 2,087 frauds and 48k legitimate transactions from 2019, weighted to the full year |

“Full data” means the defined 10M-row training pool. Smaller sets are nested random samples of that pool. DuckDB prepares the data; pandas and NumPy supply it to the models.

## Run

Use Python 3.10–3.13, about 10 GB of disk space and 16 GB of RAM.

```bash
uv sync
uv run jupyter lab notebooks/tabpfn4_scale_study.ipynb
```

Run the notebook to view existing results. `RUN_API = False` makes no API calls. Missing data is downloaded and prepared automatically.

To run new experiments, add `TABPFN_TOKEN=...` to `.env`, choose the settings, enable `RUN_API` and set `API_BUDGET`. The estimated batch cost must fit the budget and account balance. Finished runs are skipped; interrupted jobs resume from saved IDs. Failed jobs require `RETRY_FAILED = True`.

```bash
uv run pytest
```

## Files

- `scale/data_*.py`: data preparation and features.
- `scale/models.py`: API models and saved jobs.
- `scale/experiment.py`: sampling, budget checks, runs and metrics.
- `scale/report.py`: tables and plots.
- `reports/runs/`: original run records and saved predictions.

## Limits

TabFormer is synthetic and contains easy fraud signals. PR-AUC is average precision, with test weights. API times include upload and queueing; the server GPU is undisclosed. The Apple M4 with 16 GB RAM is the client machine. These results do not show a general advantage over TabPFN-3.5.
