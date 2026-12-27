# Approach 2: Autofit (no steering)

- Autofit session: `9b0b20`, started 2026-12-14
- Data: `folds/train_folds.csv` (shared 2-fold split, hash `b9bc7633bf7c`), target `attrition`, metric ROC AUC
- Dropped: `id`. Lookup table `original` = `employee_attrition_hr_2026.csv` (5,000 rows)
- Test set on (`data/test.csv`): features may use the rows to predict
- Budget: 5 experiments including the baseline; approval off; no steering during the run
- Agent: claude-opus-5-5, effort high, audience expert
- TabPFN: v4_default, n_estimators 4; 1,963,212 tokens per experiment (2 folds)

Context given to the agent, word for word:

> Kaggle Playground Series (2026): predict employee attrition. One row is one employee; the target is `attrition` (Yes/No), predicted as P(Yes). The metric is ROC AUC, higher is better (the competition's metric). The `fold` column is a fixed stratified 2-fold split. `id` is only a row number and is dropped. Lookup table `original`: per the competition page, the competition data was generated from this 5,000-row public dataset; it has the same 27 features plus `attrition` and no key to the main table (its `employee_id` is unrelated to `id`). The test set is the fixed Kaggle test file.
