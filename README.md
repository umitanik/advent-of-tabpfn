# Advent of TabPFN

My submissions for the **Advent of TabPFN** competition, exploring tabular foundation models through practical prediction tasks.

Each entry includes code, recorded results and a short write-up, with an emphasis on reproducibility and honest reporting.

## Door 01 — TabPFN at scale

How do prediction quality and runtime change when training data grows from **10k to 10M rows**?

This study compares **TabPFN-4** and **TabPFN-3.5** on NYC taxi duration prediction and IBM TabFormer synthetic card fraud detection, using fixed future test sets.

Taxi RMSE falls by **5.9% from 10k to 10M rows**. Fraud performance peaks at 1M, showing that more data does not always improve predictions.

[Study overview](door-01/README.md) · [Results and plots](door-01/reports/results.md) · [Notebook](door-01/notebooks/tabpfn4_scale_study.ipynb)

## Door 02 — Autofit on Kaggle

How does **Autofit (TabPFN-4)** compare against **Claude alone** on a 700k-row Kaggle dataset, does human steering help, and do the two families complement each other?

Using the same LLM (`claude-opus-5-5`) and a shared stratified 2-fold split on **Kaggle Playground S6E12** (699,689 employee attrition rows), this study compares a 4-model classical stack (XGBoost, LightGBM, CatBoost, binned logistic regression), plain Autofit (5 experiments) and steered Autofit guided by one local diagnostic brief (12 experiments across two rounds).

Steered Autofit raises OOF ROC AUC from **0.835874** (plain TabPFN-4 baseline) and **0.835924** (plain Autofit) to **0.836376**, beating Claude alone (**0.835948**). Blending **0.70 × Steered Autofit R2 + 0.30 × Claude alone** reaches **0.836460 OOF ROC AUC** and **0.83825 Public LB** (up from **0.83752** plain Autofit and **0.83771** Claude alone) at 0 extra TabPFN tokens.

[Notebook](door-02/notebooks/door02_autofit_kaggle_s6e12.ipynb) · [Results CSV](door-02/results/results.csv) · [Autofit report (plain)](door-02/approaches/02_autofit_plain/autofit-report-9b0b20.html) · [Autofit report (steered R2)](door-02/approaches/03_autofit_insights/round2/autofit-report-16693f.html) · [Leaderboard (steered R2)](door-02/approaches/03_autofit_insights/round2/session/leaderboard.md)

## Door 03 — TabPFN-4 Thinking on small data

Does **TabPFN-4 Thinking** (`micro` effort) pay off on small datasets once token and runtime costs are counted?

This study compares **standard TabPFN-4** and **TabPFN-4 Thinking** on three small datasets (**Name that LLM**, **CTG**, and **Polish Bankruptcy**) using repeated 5-fold dev splits (3 seeds) and a locked test set, recording score, wall-clock time and API tokens for every run.

On the locked tests, Thinking yields **no statistically significant gain** on any main metric (point gains **−0.001 to +0.007**) at **4–14× the tokens** and **26–80× the runtime**. Its one lasting locked-test improvement is log loss on Name that LLM with `char_svd` (**−0.016**); zero-token modeling choices (input representation, decision rules, equality flags) mattered far more.

[Study overview](door-03/README.md) · [Results and tables](door-03/reports/results.md) · Notebooks: [Name that LLM](door-03/notebooks/01_name_that_llm.ipynb), [CTG](door-03/notebooks/02_ctg.ipynb), [Polish Bankruptcy](door-03/notebooks/03_polish_bankruptcy.ipynb)

## Running locally

- **Door 01:** `cd door-01 && uv sync && uv run jupyter lab notebooks/tabpfn4_scale_study.ipynb` (API runs disabled by default; displays saved results and prepares missing data automatically).
- **Door 02:** Open [door02_autofit_kaggle_s6e12.ipynb](door-02/notebooks/door02_autofit_kaggle_s6e12.ipynb) on Kaggle (attached to Playground S6E12) or locally with the competition CSVs under `door-02/data/`.
- **Door 03:** See [door-03/README.md](door-03/README.md#reproducibility) for dataset placement (`door-03/data/`) and notebook switches (`SEND_TO_API = False` by default).
