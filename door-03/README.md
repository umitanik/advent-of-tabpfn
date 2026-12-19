# TabPFN-4 Thinking: does it pay off on small data?

TabPFN-4 Thinking spends extra compute at fit time to search for a better setup. We ran **standard TabPFN-4** and **TabPFN-4 Thinking** (effort `micro`) on three small datasets of different kinds, on the same folds, and recorded the score, time and API tokens of every run.

## Results

| Dataset | Main metric | Standard | Thinking | Gain, dev | Gain, locked test | Tokens per run | Seconds per run |
|---|---|---:|---:|---:|---:|---|---|
| Name that LLM, `char_svd` input | Balanced accuracy | 0.376 | 0.383 | +0.007 | +0.007 | 12,000 → 166,269 (14×) | 3.6 → 287 (80×) |
| Name that LLM, raw text | Balanced accuracy | 0.159 | 0.161 | +0.005 | +0.002 | 13,841 → 66,408 (5×) | 4.2 → 110 (26×) |
| CTG | Balanced accuracy | 0.871 | 0.870 | **+0.015 ✓** | −0.001 | 12,000 → 46,781 (4×) | 1.8 → 72 (40×) |
| Polish Bankruptcy | Average precision | 0.950 | 0.954 | +0.002 | +0.004 | 12,000 → 97,381 (8×) | 3.8 → 139 (37×) |

Scores are from the locked test. Gains are Thinking minus standard. ✓ marks a 95% bootstrap interval that excludes 0. Tokens and seconds are means per dev run for fit plus `predict_proba`.

- **No significant gain on the locked test.** Thinking never improved the main metric significantly there. Its point gains were between −0.001 and +0.007.
- **The one dev gain did not hold.** On CTG, +0.015 on the dev folds fell to −0.001 on the locked test.
- **Cost.** Each Thinking run took 4 to 14 times the tokens and 26 to 80 times the wall-clock time of a standard run.
- **Probabilities improved a little.** Thinking lowered log loss in 7 of 8 comparisons. Only one improvement held on a locked test: Name that LLM with `char_svd` input, −0.016.
- **Other choices mattered more.** The input representation added 0.217 balanced accuracy on Name that LLM. On Polish Bankruptcy, TabPFN beat free gradient boosting by 0.318 AP, and a simple pattern in the data explains most of that gap ([below](#polish-bankruptcy)).

### Accuracy against compute

<p align="center">
  <img src="reports/figures/pareto.png" alt="Main metric against API tokens per run for standard TabPFN-4 and Thinking on three datasets" width="100%">
</p>

Thinking is on the right in every panel: it costs more tokens. It is slightly higher in every panel, by less than 0.02. Every y axis spans 0.25, so the slopes can be compared across panels. Time per run follows the same order; see the table above.

### Thinking's gain with uncertainty

<p align="center">
  <img src="reports/figures/thinking_gain.png" alt="Thinking minus standard with 95% bootstrap intervals, dev folds and locked test, for the main metric and log loss" width="100%">
</p>

Every interval on the main metric includes 0, except CTG on the dev folds. Its locked-test diamond sits at 0.

### Thinking against other choices

<p align="center">
  <img src="reports/figures/other_choices.png" alt="Locked-test gains from other choices next to the gains from Thinking" width="85%">
</p>

The other choices cost no API tokens. All but the CTG decision rule have intervals that exclude 0. The CTG rule gained 0.045 on dev (✓), but its locked interval includes 0.

[Full tables](reports/results.md) · Notebooks: [Name that LLM](notebooks/01_name_that_llm.ipynb), [CTG](notebooks/02_ctg.ipynb), [Polish Bankruptcy](notebooks/03_polish_bankruptcy.ipynb)

## Turn Thinking on when…

No dataset here met the conditions under which Thinking paid off on the main metric. From what we measured, and from what the TabPFN documentation says:

**Turn it on when**
- **You need better probabilities and can pay several times the tokens.** Thinking's one lasting gain was log loss (Name that LLM, `char_svd`: −0.016 on the locked test).
- **The data is large, or has groups or a time order.** The documentation names these as Thinking's strongest cases. Our training sets had 1,300 to 8,300 rows, so we did not test this.
- **The fit uses most of its time budget.** Then a higher effort may help. Here only Name that LLM with the `char_svd` input came close: fits of 190–250 s of `micro`'s 300 s.

**Leave it off when**
- **Standard TabPFN is already near the ceiling.** On Polish Bankruptcy standard TabPFN was at 0.964 AP on the dev folds.
- **The fit ends well inside its budget.** CTG fits took 69 s and Polish fits 129–159 s, of 300 s. The documentation says more effort is then unlikely to help.
- **The gain you want is a decision threshold.** Thinking's `predict()` with `thinking_metric="balanced_accuracy"` gave the same labels as a free rule on 99.6% of CTG dev segments and on all locked ones.
- **The input is still open.** On Name that LLM a better input added 30 times what Thinking added.

**Check first, for free.** Try the input representation, the decision rule, and a free baseline, to see what drives the score.

## Where Thinking did not help

### Name that LLM

[Kaggle's Name that LLM](https://www.kaggle.com/competitions/name-that-llm): which of 18 language models wrote a passage? 2,699 passages answer 150 prompts, one passage per model per prompt.
- **Validation.** All passages of a prompt stay on the same side of every split. Dev: 120 prompts (2,159 passages). Locked test: 30 prompts (540 passages).
- **Inputs.**
  - The raw text, read by TabPFN's own text handling.
  - `char_svd`: character 1–5-gram TF-IDF with case kept, reduced to 256 numbers by SVD fitted on the training fold, then centred within each prompt.
- **Thinking settings.** `thinking_metric="balanced_accuracy"`.

The input decided the result: `char_svd` beat raw text by 0.158 on dev and 0.217 on the locked test, both ✓. Thinking added 0.002 to 0.007, with no significant gain. Thinking's `predict()` gave the same label as the most probable class for 99.9–100% of passages, so that extra API call added tokens and nothing else.

### CTG

[Cardiotocography](https://archive.ics.uci.edu/dataset/193/cardiotocography) (UCI 193): is a fetal heart-rate segment normal, suspect or pathologic? 21 numeric features. Segments are cut from 352 recordings, so all segments of a recording stay together.
- **Validation.** Dev: 1,657 segments from 282 recordings. Locked test: 453 segments from 70 recordings.
- **Thinking settings.** `thinking_metric="balanced_accuracy"` and `group_col="recording"`, so Thinking's internal validation also holds out whole recordings.

Thinking's +0.015 on the dev folds was the only significant main-metric gain in the study, and it disappeared on the locked test.

Its `predict()` labels matched a free rule: divide each probability by the class's share of the training data, then take the largest. The documentation says that with metrics such as balanced accuracy, Thinking chooses its own decision rule. Applied to standard TabPFN's probabilities, the free rule reached 0.925 on dev and 0.908 on the locked test. Thinking's `predict()` reached 0.927 and 0.912.

### Polish Bankruptcy

[Polish companies bankruptcy data](https://archive.ics.uci.edu/dataset/365/polish+companies+bankruptcy+data) (UCI 365), file `3year`: will a company go bankrupt within three years? 64 financial ratios, 4.7% bankrupt, many missing values.
- **Validation.** Dev: 8,332 rows (394 bankrupt). Locked test: 2,084 rows (99 bankrupt).
- **Thinking settings.** `thinking_metric="average_precision"`.

Standard TabPFN already scored 0.964 AP on the dev folds, and Thinking added at most 0.004.

The striking result is TabPFN's lead over free gradient boosting: 0.950 against 0.632 AP on the locked test. Several ratios measure nearly the same thing, and whether two of them are exactly equal differs sharply between the classes:

| Pair | Equal among operating firms | Equal among bankrupt firms |
|---|---:|---:|
| `Attr9` = `Attr36` (both sales / total assets) | 68% | 10% |
| `Attr7` = `Attr24` | 6% | 51% |

A tree splits one column at a time and does not easily see that two columns are equal. We added 150 flags of the form "these two ratios are exactly equal", choosing the pairs without looking at labels. The results:
- **Flags alone.** A logistic regression on the flags reaches 0.842 AP on the locked test, without any ratio value.
- **Flags added to gradient boosting.** AP rises from 0.632 to 0.915.
- **Remaining gap to TabPFN.** No longer significant: +0.035 [−0.007, +0.082].

So most of TabPFN's lead comes from spotting this pattern. A likely cause is that the two groups' statements were compiled differently; we have not verified it. We found this after the locked test, and it changes none of the results above.

## Why the gains were not significant

- **The effects are smaller than the uncertainty.** On the locked tests the 95% intervals reach about ±0.028 (Name that LLM, 30 prompts), ±0.012 (CTG, 70 recordings) and ±0.007 (Polish, 99 bankrupt firms). Thinking's point gains were 0.007 or less.
- **The direction is mostly positive.** Thinking was ahead in 7 of 8 main-metric comparisons and lowered log loss in 7 of 8. This suggests a real effect that is too small to measure at these sizes.
- **The search stopped early.** On CTG and Polish, Thinking used 69 s and 129–159 s of its 300 s budget.
- **There was little room to improve.** Standard TabPFN was close to the top on Polish.
- **The bottleneck was elsewhere.** The input on Name that LLM, the decision rule on CTG, and the equality pattern on Polish mattered more than the model's setup.
- **Some dev results were chance.** About a dozen Thinking comparisons were made on the dev folds, so one or two significant results are expected by chance. Of the significant dev results, only the log loss gain on Name that LLM with `char_svd` held on the locked test.

We did not test higher efforts, other `thinking_metric` choices, or datasets above 10,000 rows.

## Method

- **Splits.** Each dataset has a locked test, opened once at the end, and a dev part with 5 folds repeated with 3 seeds. Related rows stay together: prompts in Name that LLM, recordings in CTG. Classes are balanced across folds.
- **Models.**
  - Standard: `TabPFNClassifier.create_default_for_version("v4")`.
  - Thinking: `TabPFNClassifier(model_path="v4_default", thinking_mode=True, thinking_effort="micro", thinking_metric=...)`, plus `group_col` on CTG.
  - Both see the same features. Nothing is trained or tuned on the locked test.
- **Scoring.** Each seed's out-of-fold predictions are pooled over its 5 folds, and the 3 seeds are averaged. The locked test uses one fit on all dev rows.
- **Paired differences.** Both models are scored on the same rows. 95% intervals come from 2,000 bootstrap draws of whole prompts, recordings or rows.
- **Cost.**
  - Tokens are the account usage read before and after each API step.
  - Seconds are wall-clock time, including upload and queueing.
  - Per-run cost counts fit plus `predict_proba`. On Name that LLM and CTG we also called Thinking's `predict()`; it is left out of the per-run cost but included in the totals below.

## Reproducibility

| | Name that LLM | CTG | Polish Bankruptcy |
|---|---|---|---|
| Notebook | [01_name_that_llm](notebooks/01_name_that_llm.ipynb) | [02_ctg](notebooks/02_ctg.ipynb) | [03_polish_bankruptcy](notebooks/03_polish_bankruptcy.ipynb) |
| Split script | `splits/make_splits.py` | `splits/ctg/make_split.py` | `splits/polish3y/make_split.py` |
| Split hash | `d24c27a3736f` | `1b0aa1a969e0` | `e2b509ba83fc` |
| Dev runs | 60 | 30 | 30 |
| Tokens spent | 4,551,758 | 1,118,261 | 1,774,401 |

- **Runs.** All runs took place on 19 December 2026 with tabpfn-client 0.11.3, Python 3.12.13, scikit-learn 1.9.0, numpy 2.5.5, pandas 2.3.3, scipy 1.18.1 and matplotlib 3.11.2. The study spent 7,444,420 tokens.
- **Data.** Place the raw files under `data/`: Kaggle's `train.csv` in `data/`, UCI's `CTG.xls` in `data/ctg/` and `3year.arff` in `data/polish/`. `splits/ctg/export_features.py` writes the CTG features to `data/ctg/features.csv`. Each split script writes its split once and records its hash. Each notebook checks the hash before it runs.
- **Notebooks.** Each sends only the runs missing from `results/<dataset>/runs.jsonl`. Nothing is sent until `SEND_TO_API = True`. The locked test has its own switch, `RUN_LOCKED_TEST`.
- **Report.** `python reports/make_report.py` rebuilds [the tables](reports/results.md) and the three figures from the saved predictions, without API calls.

Data: Name that LLM from Kaggle, under the competition's rules; it is not redistributed here. CTG and Polish companies bankruptcy data from the [UCI Machine Learning Repository](https://archive.ics.uci.edu).
