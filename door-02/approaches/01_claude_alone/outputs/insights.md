# Employee attrition: modelling brief

**Final result: OOF ROC AUC 0.83595** (fold 0: 0.83591, fold 1: 0.83600), from an equal-weight average of 4 models.

## Data findings that mattered
- **Size and balance:** 699,689 training rows, 299,867 test rows, 27 features. 17.8% of rows are "Yes", the same in both folds and in the original 5k-row dataset. No values are missing. Every test value also appears in training. There are only **2 folds** of about 350k rows each.
- **The signal is concentrated in a few features.** On its own, each feature has these AUCs: burnout_score 0.78, engagement_score 0.78 (inverse), manager_support_score 0.71, work_life_balance_score 0.68, overtime_hours_per_week 0.66, salary_hike_pct 0.62, performance_rating 0.62. Together, burnout and engagement carry about 56% of the LightGBM gain importance. Among categoricals, only **work_mode** is strong: Remote 11.3%, Hybrid 17.1%, Onsite 23.8%. Gender, education, department, marital status and AI-tool use barely move the rate.
- **The target structure is nearly additive.** A logistic regression on one-hot quantile bins of every feature (a GAM with no interactions) scores 0.8340–0.8345. An untuned LightGBM scores 0.8341. Interactions are worth only about 0.001–0.0015 AUC. Hand-crafted interaction terms in the logistic model made it worse (0.831, overfitting), and so did ratio or difference features in LightGBM (0.83515 vs 0.83534).
- **The original dataset adds nothing.** A model trained only on the 5k original rows scores 0.808 AUC on train, so it shares the same structure. But appending it to each training fold changed the OOF AUC by only +0.00003, so I left it out of the final blend.

## How it was used
- **Validation:** I followed the fold rules exactly. Each model is trained on fold != f and predicts fold == f, and `id` and `fold` are never used as features. Early stopping uses a random 10% holdout taken *from the training fold only*.
- **Test predictions:** each model is refit on all training rows with 1.2× the mean early-stopped iteration count.
- **The four models:** I used plain features with native categorical handling, since feature engineering didn't help.

  | Model | Setup | OOF AUC |
  |---|---|---|
  | XGBoost | hist, depth 5, eta 0.02 | 0.83553 |
  | LightGBM | 31 leaves, lr 0.02, min_child 200, colsample 0.5 | 0.83534 |
  | CatBoost | depth 6, lr 0.06 | 0.83506 |
  | Binned logistic regression | 100 quantile bins, one-hot, C=0.3 | 0.83446 |

- **Blend:** a plain mean of the four probabilities, with equal weights fixed in advance. I didn't fit the weights on the OOF predictions, because that would tune on the predicted folds. The trees and the additive logistic model correlate at only about 0.987, and blending adds about +0.0004 over the best single model.
