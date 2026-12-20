# Part B, Stage 2: Cancellation-risk classifier

Produced by `scripts/partB_cancel.py`. Business costs: a missed cancellation (false negative) costs INR 120; a flag on an order that would have completed (false positive) costs INR 15. No selection, tuning or threshold choice uses the test set.

## 9. Framing and imbalance diagnostics

Positive class = `cancelled == 1` (the order gets cancelled).

| set | orders | cancelled (1) | completed (0) | positive rate |
|---|---|---|---|---|
| train | 9568 | 626 | 8942 | 0.0654 |
| test | 2392 | 157 | 2235 | 0.0656 |

A dummy that always predicts 'never cancelled' scores accuracy **0.9344** on the test set, and a no-skill classifier has a precision-recall AUC equal to the positive rate, **0.0656**.

Accuracy is a poor headline metric because 93 to 94 percent of orders are never cancelled, so a model that catches no cancellation at all still looks excellent. ROC-AUC is also flattering for a rare class because the false-positive rate divides by the huge number of negatives, so many false alarms barely move it; the precision-recall AUC looks only at the positive class (how many flagged orders are real and how many real ones are found), and its no-skill level is the positive rate, so any gain is visible.

## 10. Leakage audit with evidence

A plain logistic regression trained **with** `refund_issued` and `delivery_time_min` as features reaches a test ROC-AUC of **0.9978** (reporting figure). That is unrealistically high: `refund_issued` is recorded after the outcome (it equals 1 for every cancelled order by construction), and `delivery_time_min` is only known after delivery (for a cancelled order it is not a real delivery). Neither exists at order time, so both are removed and everything below uses the leak-free feature set of Stage 1.

Leakage register (additions for order-time prediction; the Stage 1 register still applies):

| column | decision | reason |
|---|---|---|
| refund_issued | excluded | set after the order outcome; equals 1 for every cancellation (target leakage) |
| delivery_time_min | excluded | realised only after delivery; not available when risk must be scored |
| cancelled | target | the label being predicted |
| prep_time_min | excluded | realised kitchen time is unknown at order time (same decision as Stage 1); restaurant `avg_prep_min` is used instead |
| rider_load | kept | known to dispatch when the order is scored (same decision as Stage 1) |
| order_id, customer_id, is_value_outlier | excluded | identifier / derived flag, no order-time signal |

## 11. Logistic regression

Default settings, threshold 0.5 (test set):

|  | pred 0 | pred 1 |
|---|---|---|
| actual 0 (completed) | 2228 | 7 |
| actual 1 (cancelled) | 143 | 14 |

Precision = 0.6667, recall = 0.0892, F1 = 0.1573. Computed by hand from the confusion-matrix cells and asserted equal to the scikit-learn values.

Class predictions versus predicted probabilities for the five test orders with the highest predicted risk: the model gives a probability, and the 0.5 cut-off turns it into a class, which hides how much risk is present.

| order_id | actual | predicted class (0.5) | predicted probability |
|---|---|---|---|
| 108498.0000 | 1.0000 | 1.0000 | 0.8645 |
| 108013.0000 | 1.0000 | 1.0000 | 0.7856 |
| 106784.0000 | 1.0000 | 1.0000 | 0.7589 |
| 107570.0000 | 1.0000 | 1.0000 | 0.7516 |
| 101676.0000 | 0.0000 | 1.0000 | 0.6955 |

With class weights inversely proportional to class frequency (`class_weight="balanced"`), threshold 0.5:

|  | pred 0 | pred 1 |
|---|---|---|
| actual 0 (completed) | 1654 | 581 |
| actual 1 (cancelled) | 42 | 115 |

Precision = 0.1652, recall = 0.7325, F1 = 0.2696 (hand-computed values asserted equal to the library's). Weighting trades precision for much higher recall.

## 12. Resampling inside the validation loop

Stratified 5-fold cross-validation on the training set (`shuffle=True`, `random_state=42`), the same folds for every approach. SMOTE is applied only inside each training fold through an `imblearn.pipeline.Pipeline` (the validation fold and the test set are never oversampled). Its structure:

```
ImbPipeline([('features', FunctionTransformer(build_features, kw_args={'freq_counts': ...})),
              ('prep', make_preprocessor(linear=True)),
              ('smote', SMOTE(random_state=42)),     # runs ONLY on the training part of each fold
              ('model', LogisticRegression(max_iter=2000))])
```

XGBoost uses `scale_pos_weight = 14.284` (negatives / positives of the training labels). Note: SMOTE interpolates the one-hot dummy columns, so synthetic rows have fractional dummies; this is a known limitation of plain SMOTE with categorical data.

| approach | precision | recall | f1 | PR-AUC (mean) | PR-AUC (fold SD) | ROC-AUC (mean) |
|---|---|---|---|---|---|---|
| (a) LR default | 0.5301 | 0.0591 | 0.1058 | 0.2613 | 0.0343 | 0.7786 |
| (b) LR class weights | 0.1532 | 0.6854 | 0.2504 | 0.2521 | 0.0326 | 0.7767 |
| (c) LR + SMOTE (inside folds) | 0.1529 | 0.6854 | 0.2500 | 0.2511 | 0.0324 | 0.7737 |
| (d) RF class weights | 0.2720 | 0.3531 | 0.3066 | 0.2555 | 0.0262 | 0.7736 |
| (e) XGBoost scale_pos_weight | 0.1711 | 0.6486 | 0.2707 | 0.2749 | 0.0314 | 0.7823 |

Best by mean cross-validated precision-recall AUC: **(e) XGBoost scale_pos_weight** (0.2749). The gap to the runner-up ((a) LR default, 0.2613) is 0.0136, smaller than one fold standard deviation (0.0314), so this is a **near-tie**; I still pick by the stated criterion.

## 13. Interpretable tree and pruning

| tree | train PR-AUC | test PR-AUC | train - test gap |
|---|---|---|---|
| unpruned (depth 24, 751 leaves) | 1.0000 | 0.0855 | 0.9145 |
| pruned {'max_depth': 4, 'min_samples_leaf': 50} (14 leaves) | 0.2033 | 0.2071 | -0.0038 |

The unpruned tree memorises the training data (train PR-AUC 1.000) but generalises poorly (test 0.085); pruning (chosen by 5-fold CV PR-AUC over depth 2 to 4 and minimum leaf size 50, 100, 200) shrinks the gap from 0.915 to -0.004.

Root-node Gini impurity by hand: 1 - (p0^2 + p1^2) = **0.1222916096**, equal to the library value 0.1222916096 (asserted to within 1e-9).

Rules of the pruned tree (depth <= 4):

```
|--- distance_km <= 1.52
|   |--- payment_mode_cod <= 0.50
|   |   |--- order_value_inr <= 0.02
|   |   |   |--- rider_load <= 0.36
|   |   |   |   |--- class: 0
|   |   |   |--- rider_load >  0.36
|   |   |   |   |--- class: 0
|   |   |--- order_value_inr >  0.02
|   |   |   |--- rider_load <= 1.07
|   |   |   |   |--- class: 0
|   |   |   |--- rider_load >  1.07
|   |   |   |   |--- class: 0
|   |--- payment_mode_cod >  0.50
|   |   |--- rider_load <= 1.78
|   |   |   |--- order_value_inr <= 0.05
|   |   |   |   |--- class: 0
|   |   |   |--- order_value_inr >  0.05
|   |   |   |   |--- class: 0
|   |   |--- rider_load >  1.78
|   |   |   |--- class: 0
|--- distance_km >  1.52
|   |--- rider_load <= 0.36
|   |   |--- payment_mode_cod <= 0.50
|   |   |   |--- order_value_inr <= -0.00
|   |   |   |   |--- class: 0
|   |   |   |--- order_value_inr >  -0.00
|   |   |   |   |--- class: 0
|   |   |--- payment_mode_cod >  0.50
|   |   |   |--- class: 0
|   |--- rider_load >  0.36
|   |   |--- order_value_inr <= -0.16
|   |   |   |--- distance_km <= 2.19
|   |   |   |   |--- class: 0
|   |   |   |--- distance_km >  2.19
|   |   |   |   |--- class: 0
|   |   |--- order_value_inr >  -0.16
|   |   |   |--- hour_cos <= -1.08
|   |   |   |   |--- class: 0
|   |   |   |--- hour_cos >  -1.08
|   |   |   |   |--- class: 0

```

## 14. Threshold tuning by business cost

Chosen model (task 12): **(e) XGBoost scale_pos_weight**. Out-of-fold predicted probabilities on the training set (5-fold stratified, seed 42) were swept from 0.05 to 0.95 in steps of 0.01. Expected cost = (120 x FN + 15 x FP) / orders x 1000, in INR per 1,000 orders. The lowest-cost threshold (lowest value on ties) is **0.59**, saved in `models/cancel_threshold.json`. (For a well-calibrated model the theoretical optimum is 15 / (120 + 15) = 0.111.)

Cost sweep (every 5th step shown; the full sweep is computed in the script):

| threshold | tp | fp | fn | precision | recall | cost_per_1000 |
|---|---|---|---|---|---|---|
| 0.0500 | 624.0000 | 8665.0000 | 2.0000 | 0.0672 | 0.9968 | 13609.4273 |
| 0.1000 | 611.0000 | 7789.0000 | 15.0000 | 0.0727 | 0.9760 | 12399.1430 |
| 0.1500 | 591.0000 | 6772.0000 | 35.0000 | 0.0803 | 0.9441 | 11055.6020 |
| 0.2000 | 576.0000 | 5788.0000 | 50.0000 | 0.0905 | 0.9201 | 9701.0870 |
| 0.2500 | 547.0000 | 4919.0000 | 79.0000 | 0.1001 | 0.8738 | 8702.4457 |
| 0.3000 | 521.0000 | 4147.0000 | 105.0000 | 0.1116 | 0.8323 | 7818.2483 |
| 0.3500 | 499.0000 | 3433.0000 | 127.0000 | 0.1269 | 0.7971 | 6974.8119 |
| 0.4000 | 467.0000 | 2885.0000 | 159.0000 | 0.1393 | 0.7460 | 6517.0360 |
| 0.4500 | 439.0000 | 2396.0000 | 187.0000 | 0.1549 | 0.7013 | 6101.5886 |
| 0.5000 | 406.0000 | 1966.0000 | 220.0000 | 0.1712 | 0.6486 | 5841.3462 |
| 0.5500 | 364.0000 | 1559.0000 | 262.0000 | 0.1893 | 0.5815 | 5730.0376 |
| 0.6000 | 329.0000 | 1223.0000 | 297.0000 | 0.2120 | 0.5256 | 5642.2450 |
| 0.6500 | 279.0000 | 871.0000 | 347.0000 | 0.2426 | 0.4457 | 5717.4958 |
| 0.7000 | 234.0000 | 629.0000 | 392.0000 | 0.2711 | 0.3738 | 5902.4875 |
| 0.7500 | 185.0000 | 403.0000 | 441.0000 | 0.3146 | 0.2955 | 6162.7299 |
| 0.8000 | 136.0000 | 218.0000 | 490.0000 | 0.3842 | 0.2173 | 6487.2492 |
| 0.8500 | 80.0000 | 98.0000 | 546.0000 | 0.4494 | 0.1278 | 7001.4632 |
| 0.9000 | 36.0000 | 20.0000 | 590.0000 | 0.6429 | 0.0575 | 7431.0201 |
| 0.9500 | 2.0000 | 0.0000 | 624.0000 | 1.0000 | 0.0032 | 7826.0870 |

Test set with the **fixed** threshold 0.59 (not tuned on the test set) versus the default 0.5:

| threshold | cost INR / 1000 orders | recall | precision | tp | fp | fn | tn |
|---|---|---|---|---|---|---|---|
| 0.5900 | 5474.4983 | 0.5732 | 0.2108 | 90.0000 | 337.0000 | 67.0000 | 1898.0000 |
| 0.5000 | 5556.0201 | 0.6943 | 0.1784 | 109.0000 | 502.0000 | 48.0000 | 1733.0000 |

Test PR-AUC of the chosen model = 0.3261 (no-skill 0.0656); ROC-AUC = 0.7937.

Confusion matrix on the test set at the chosen threshold:

|  | pred 0 | pred 1 |
|---|---|---|
| actual 0 (completed) | 1898 | 337 |
| actual 1 (cancelled) | 67 | 90 |

Confusion matrix on the test set at 0.5:

|  | pred 0 | pred 1 |
|---|---|---|
| actual 0 (completed) | 1733 | 502 |
| actual 1 (cancelled) | 48 | 109 |

## 15. Explanation with SHAP (XGBoost, tree explainer)

Global importance: the five features with the highest mean absolute SHAP value on the test set (log-odds units):

| rank | feature | mean |SHAP| |
|---|---|---|
| 1 | rider_load | 0.4837 |
| 2 | payment_mode_cod | 0.4283 |
| 3 | order_value_inr | 0.4128 |
| 4 | distance_km | 0.4128 |
| 5 | promo_used | 0.2223 |

Three test orders; base value + sum of SHAP values is asserted equal to the model's raw output (log-odds margin, `predict(X, output_margin=True)`) to within 1e-4:

**Order 106784 (highest predicted risk)**: predicted cancellation probability 0.954; base value 0.0839; sum of SHAP 2.9490; base + sum = 3.0329 = raw margin 3.0329.

| top feature | SHAP contribution | direction |
|---|---|---|
| distance_km | 0.9329 | raises risk |
| payment_mode_cod | 0.7022 | raises risk |
| rider_load | 0.4729 | raises risk |

Operations view: this order's cancellation risk is 95.4%, driven mainly by `distance_km` (up) and `payment_mode_cod` (up), so it deserves a proactive confirmation.

**Order 103292 (near the median)**: predicted cancellation probability 0.292; base value 0.0839; sum of SHAP -0.9700; base + sum = -0.8861 = raw margin -0.8861.

| top feature | SHAP contribution | direction |
|---|---|---|
| order_value_inr | -0.3631 | lowers risk |
| payment_mode_cod | -0.3520 | lowers risk |
| rider_load | -0.1592 | lowers risk |

Operations view: this order's cancellation risk is 29.2%, driven mainly by `order_value_inr` (down) and `payment_mode_cod` (down), so no extra action is needed.

**Order 100533 (lowest predicted risk)**: predicted cancellation probability 0.013; base value 0.0839; sum of SHAP -4.4128; base + sum = -4.3289 = raw margin -4.3289.

| top feature | SHAP contribution | direction |
|---|---|---|
| order_value_inr | -1.4877 | lowers risk |
| rider_load | -0.9771 | lowers risk |
| rating | -0.6862 | lowers risk |

Operations view: this order's cancellation risk is 1.3%, driven mainly by `order_value_inr` (down) and `rider_load` (down), so no extra action is needed.

## 16. Artefacts

`models/cancel_pipeline.joblib` = fitted **(e) XGBoost scale_pos_weight** pipeline (`build_features` is its first step, then preprocessing, then the model), size 0.051 MB. `models/cancel_threshold.json` holds the threshold 0.59. Serving rule: flag when `predict_proba[:, 1] >= threshold`. As with every model file, never load one from an untrusted source.
