# Approach 3: analysis findings

Every number below comes from a script in this folder; the file it comes from is named in brackets. All of it runs locally on the shared 2-fold split (`folds/train_folds.csv`, split hash `b9bc7633bf7c`) with no TabPFN calls. Approach 1's `insights.md` was not used as a source.

Scripts: `a1_univariate.py` (normal EDA), `a2_synthetic.py` (synthetic-data traces), `a3_interactions.py` (column pairs, additivity), `a4_baseline_errors.py` (where Approach 2's plain TabPFN baseline leaves signal). Shared helpers: `common.py`.

## 1. The data

- Train 699,689 rows, 17.79% attrition; test 299,867 rows; `original` 5,000 rows, 17.90% attrition. 27 features: 20 numeric, 7 categorical. No missing values in train or test. [overview.csv]
- Every numeric column has at most 320 distinct values, except `monthly_income` (5,446). Scores (`burnout_score`, `engagement_score`, ...) run 1.0 to 10.0 in steps of 0.1. [overview.csv]
- Train and test come from the same distribution: a tree model separating them scores AUC 0.502. [synthetic.json]

## 2. Where the signal is (single columns)

- Five columns carry most of the single-column signal: `engagement_score` 0.7785, `burnout_score` 0.7784, `manager_support_score` 0.7136, `work_life_balance_score` 0.6812, `overtime_hours_per_week` 0.6643. Then `performance_rating` 0.6245, `salary_hike_pct` 0.6227, `years_since_promotion` 0.5859, `perceived_ai_job_risk` 0.5785, `work_mode` 0.5784, `commute_minutes` 0.5729, `last_review_score` 0.5650. Every other column alone is at or below 0.541; every categorical except `work_mode` at or below 0.516. [univariate.csv]
- Every numeric column is monotone in attrition over its deciles (Spearman of decile rates at least 0.80 in absolute value). Encoding a column by its per-value attrition rate (out of fold) beats its raw value by at most +0.0035 AUC (`years_since_promotion`). There are no hidden thresholds or U shapes to engineer. [univariate.csv, shapes.csv]
- Decile extremes: `engagement_score` 53.6% attrition in the lowest decile vs 1.7% in the highest; `burnout_score` 1.6% vs 50.7%; `manager_support_score` 43.5% vs 3.9%. [shapes.csv]
- `work_mode`: Onsite 23.8%, Hybrid 17.1%, Remote 11.3%. `job_role` rates span only 15.8% to 19.2%, `department` 17.3% to 18.6%. [categories.csv]

## 3. The synthetic generator vs `original`

- Each column alone barely tells train from `original` (at most AUC 0.575, `commute_minutes`), but all columns together do: AUC 0.776. The generator kept the marginals and changed the joint structure. Correlations shifted by up to 0.10 (`commute_minutes` x `overtime_hours_per_week`: 0.093 in train, -0.008 in original). [synthetic.json, adversarial_cols.csv, corr_shift.csv]
- For the strong numeric columns, a value's attrition rate in `original` tracks its rate in train (weighted correlation 0.95 to 0.98), but train's effect is 1.3 to 1.8 times steeper (`burnout_score` slope 1.40, `engagement_score` 1.41, `work_mode` 1.80). [value_rate_agreement.csv]
- Category effects in `original` mostly did not survive: train's per-value rate moves 0.06 per unit of `original`'s rate for `job_role` (correlation 0.25), 0.07 for `department` (0.52), 0.20 for `education_level`. `gender` and `total_working_years` show no agreement at all. Example: Support Team Lead 26.0% in `original`, 17.1% in train. [value_rate_agreement.csv, categories.csv]
- So per-value statistics taken from `original` are on the wrong scale for the strong columns and the wrong pattern for the categories; rows from `original` follow a different conditional structure than train.
- Train caps `commute_minutes` at 71 and `training_hours` at 49 (`original` reaches 92 and 67). Rows at the cap: 118 and 462 in train (0.017% and 0.066%). Too few to matter for AUC. [synthetic.json]
- `years_since_promotion > years_at_company`: 0.125% of train (876 rows), 26.6% attrition vs 17.8%; never occurs in `original`. `years_at_company > total_working_years`: 0.30% of train, 18.7% attrition. [synthetic.json]
- No train row equals an `original` row. [synthetic.json]

## 4. Interactions

- Gradient-boosted trees on the shared folds: one split per tree (a purely additive model) 0.83506, depth 2 (pairs only) 0.83503, 31 leaves (any interaction) 0.83383. Allowing interactions does not help; the target is close to additive in the columns. [additivity.json]
- Of 351 column pairs, 7 gain more than 0.001 AUC from their joint 8x8 table over an additive model of the two. The largest: `perceived_ai_job_risk` x `department` +0.0043 and x `job_role` +0.0040, `years_at_company` x `years_since_promotion` +0.0022. [pairs.csv]
- The `perceived_ai_job_risk` x `department` gain is mostly confounding, not an interaction: within every quarter of AI risk, Engineering and R&D leave more often than Customer Support (25.7% vs 20.6% in the top quarter), yet their overall rates are flat, because departments differ in AI risk. Department carries a small conditional effect that its marginal rate hides. Raw columns let a model see it.

## 5. Where plain TabPFN leaves signal (Approach 2's baseline, OOF 0.835874)

A correction is always fit on one fold's rows and scored on the other fold's rows.

- Per-bin offsets on the baseline's logit, one column at a time (raw values, or 50 bins for `monthly_income`): none of the 27 columns beats the baseline. Best -0.0000008 AUC, worst -0.00046. Recalibrating the logit alone: 0.835872. [baseline_correction.csv, baseline_residual.json]
- The same for the 15 strongest column pairs of section 4 (8x8 tables): none beats the baseline; best -0.00005. [baseline_pair_correction.csv]
- Tree models on the baseline's logit plus all 27 columns: 0.83500 (31 leaves) and 0.83536 (depth 2), both below the baseline. [baseline_residual.json]
- Calibration: across the 220 column bins with at least 10,000 rows, the actual attrition rate and the mean prediction differ by at most 0.0061. [baseline_calibration.csv]
- Trees alone (0.83383) and the baseline rank rows almost the same way (Spearman 0.990). Rank blends: 80/20 baseline/trees 0.835898, 70/30 0.835831, 50/50 0.835532. [baseline_residual.json]
- The worst 1% of rows by log loss (6,997 rows) are 6,993 leavers given a mean chance of 3.7% and 4 stayers. The missed leavers look like stayers on every strong column: `burnout_score` 1.41 SD below other leavers, `engagement_score` 1.41 SD above, `work_life_balance_score` 0.93 SD above, `overtime_hours_per_week` 0.88 SD below. Remote workers are 2.0 times as common among them as among all leavers. [worst_errors.csv]
- Approach 2's other experiments rank rows almost exactly like the baseline (Spearman 0.9984 to 0.9988). Mean of each with the baseline: 003 0.835894, 004 0.835898, 005 0.835874. [deney2_members.csv]

## 6. What this means for Approach 3

These are readings of the numbers above, to be tested by Autofit, not results.

- The signal sits in a handful of monotone columns and is close to additive; plain TabPFN already uses it. Offsets per column or per pair, interaction tables and trees on top of it all fail to beat it on held-out rows. New features built from these 27 columns have little to find.
- `original` is a poor guide for per-value statistics (wrong scale for the strong columns, lost category effects, different joint structure). Approach 2's `original` experiment agrees (0.835692).
- Train and test are one distribution (0.502), so statistics over the test rows have little to add. Approach 2's value-frequency experiment agrees (0.835718).
- What is left is model-side: TabPFN's own preprocessing and settings, which columns it sees (7 columns have no single-column signal above 0.511), and members that rank rows differently from the baseline for the final ensemble. Approach 2's members all had Spearman 0.998 or more with the baseline.
- The worst errors are leavers who look like stayers on every column; no column in this data separates them.
