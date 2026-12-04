# Advent of TabPFN

My submissions for the **Advent of TabPFN** competition, exploring tabular foundation models through practical prediction tasks.

Each entry includes code, a notebook and measured results, with an emphasis on reproducibility and honest reporting.

## Door 01 — TabPFN at scale

How do prediction quality and runtime change when training data grows from **10k to 10M rows**?

This study compares **TabPFN-4** and **TabPFN-3.5** on NYC taxi duration prediction and IBM TabFormer synthetic card fraud detection, using fixed future test sets.

Taxi RMSE falls by **5.9% from 10k to 10M rows**. Fraud performance peaks at 1M, showing that more data does not always improve predictions.

[Study overview](door-01/README.md) · [Results and plots](door-01/reports/results.md) · [Notebook](door-01/notebooks/tabpfn4_scale_study.ipynb)

## Run Door 01

```bash
cd door-01
uv sync
uv run jupyter lab notebooks/tabpfn4_scale_study.ipynb
```

API runs are disabled by default. The notebook displays saved results and prepares missing data when needed.
