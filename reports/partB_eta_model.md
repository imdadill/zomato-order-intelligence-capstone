# Part B, Stage 1: Delivery-time (ETA) regression

Produced by `scripts/partB_eta.py`. No model selection, tuning, early stopping or feature selection used the test set; the test set is evaluated once, for the single chosen model (`FINAL` row of `experiments/experiment_log.csv`).

## 1. Problem framing and baseline

- Target: `delivery_time_min` (minutes). Problem type: supervised regression. Success metric: RMSE in minutes (it punishes large misses, which are what customers remember).
- Baseline: predict the training-set mean (53.92 min) for every order. Baseline test RMSE (reporting figure) = **14.750 min**.
- Success criterion: final test RMSE must be at least 30 percent lower than the baseline, i.e. <= 10.325 min.
- **Result:** final test RMSE = **5.579 min** (from the `FINAL` row), a reduction of **62.2%**. Criterion MET.

## 2. Features and leakage register

`src/features.py::build_features(df, freq_counts)` (a) joins `restaurants.csv`, (b) extracts the hour and a peak flag (19 to 21 inclusive), (c) encodes the hour with sine and cosine, (d) frequency-encodes `restaurant_id` from `freq_counts` (a dictionary of training order counts; absent id gives 0), (e) builds interaction features (`dist_x_rain`, `dist_x_heavy`) and a binned feature (`dist_band`: short < 2 km, medium 2 to <5 km, long >= 5 km). It is the first step of every saved pipeline via `FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})`, so the counts travel inside the pickle. The counts use no target, so computing them once on the whole training set is acceptable.

Imputation (median / most frequent), scaling and one-hot encoding (unknown categories ignored) are fitted on training data only, inside the scikit-learn pipeline. Linear-family models use `OneHotEncoder(drop="first")`; tree models use the full one-hot encoding.

Design-matrix rank check (linear family, intercept column included): rank = **31**, number of columns = **31** (equal, so full column rank).

**Leakage register**

| column | decision | reason |
|---|---|---|
| order_id | excluded | identifier; carries no causal signal and would let a model memorise rows |
| customer_id | excluded | identifier (2-way high-cardinality ID); customer attributes are not part of the ETA feature set |
| restaurant_id | used only through frequency count + restaurant attributes | raw ID is not a feature; its training frequency (`rest_freq`) and the joined restaurant columns are |
| order_ts | transformed | raw timestamp is not used; only hour, peak flag and sin/cos of hour are derived |
| delivery_time_min | excluded | this is the target itself |
| cancelled | excluded | outcome of the order, unknown when the estimate is shown |
| refund_issued | excluded | recorded after the order outcome (leaky by construction) |
| prep_time_min | excluded | realised kitchen time is only observed after the restaurant has cooked the order, i.e. after the estimate is shown; the restaurant's `avg_prep_min` is known in advance and is used instead |
| rider_load | kept | the dispatch system knows the rider's current queue when the estimate is computed, so it is available at estimate time (serving API must supply it) |
| is_value_outlier | excluded | Part A flag, derived from basket value statistics; adds nothing for ETA |

## 3. Linear and distance-based models

Linear regression: CV RMSE = 5.4218. Three largest coefficients (by absolute value); numeric features are standardised, so numeric coefficients are minutes per one standard deviation; a dummy coefficient is a difference from the named baseline category:

| feature | coefficient | meaning |
|---|---|---|
| weather_heavy_rain | 14.1166 | minutes vs baseline category 'clear' of weather |
| distance_km | 11.2852 | minutes per +1 SD of distance_km (1 SD = 2.711) |
| weather_rain | 5.9300 | minutes vs baseline category 'clear' of weather |

k-nearest-neighbours (5-fold CV, shuffle, seed 42, odd k from 3 to 31). Best k = **13**.

| k | cv_rmse_mean |
|---|---|
| 3.0000 | 7.9882 |
| 5.0000 | 7.5441 |
| 7.0000 | 7.3868 |
| 9.0000 | 7.3062 |
| 11.0000 | 7.2677 |
| 13.0000 | 7.2548 |
| 15.0000 | 7.2607 |
| 17.0000 | 7.2703 |
| 19.0000 | 7.2825 |
| 21.0000 | 7.2929 |
| 23.0000 | 7.3026 |
| 25.0000 | 7.3237 |
| 27.0000 | 7.3445 |
| 29.0000 | 7.3665 |
| 31.0000 | 7.3835 |

## 4. Regularisation

Ridge: best alpha = 0.46416 (CV RMSE 5.4218); Lasso: best alpha = 0.016681 (CV RMSE 5.4187); ElasticNet: best alpha = 0.0013895, l1_ratio = 0.8 (CV RMSE 5.4211).

Ridge grid (10 log-spaced values):

| alpha | cv_rmse_mean |
|---|---|
| 0.001000 | 5.421759 |
| 0.004642 | 5.421759 |
| 0.021544 | 5.421759 |
| 0.100000 | 5.421758 |
| 0.464159 | 5.421756 |
| 2.154435 | 5.421807 |
| 10.000000 | 5.423181 |
| 46.415888 | 5.444706 |
| 215.443469 | 5.586585 |
| 1000.000000 | 5.943384 |

Lasso grid (10 log-spaced values):

| alpha | cv_rmse_mean |
|---|---|
| 0.000100 | 5.421688 |
| 0.000278 | 5.421561 |
| 0.000774 | 5.421218 |
| 0.002154 | 5.420372 |
| 0.005995 | 5.418909 |
| 0.016681 | 5.418741 |
| 0.046416 | 5.427098 |
| 0.129155 | 5.492005 |
| 0.359381 | 5.956414 |
| 1.000000 | 6.379051 |

ElasticNet grid (8 alphas x 3 l1_ratios):

| alpha | l1_ratio | cv_rmse_mean |
|---|---|---|
| 0.000100 | 0.200000 | 5.421743 |
| 0.000100 | 0.500000 | 5.421721 |
| 0.000100 | 0.800000 | 5.421700 |
| 0.000373 | 0.200000 | 5.421766 |
| 0.000373 | 0.500000 | 5.421649 |
| 0.000373 | 0.800000 | 5.421552 |
| 0.001389 | 0.200000 | 5.422661 |
| 0.001389 | 0.500000 | 5.421775 |
| 0.001389 | 0.800000 | 5.421097 |
| 0.005179 | 0.200000 | 5.433754 |
| 0.005179 | 0.500000 | 5.426340 |
| 0.005179 | 0.800000 | 5.421197 |
| 0.019307 | 0.200000 | 5.509229 |
| 0.019307 | 0.500000 | 5.470656 |
| 0.019307 | 0.800000 | 5.434101 |
| 0.071969 | 0.200000 | 5.725173 |
| 0.071969 | 0.500000 | 5.649338 |
| 0.071969 | 0.800000 | 5.541114 |
| 0.268270 | 0.200000 | 6.224622 |
| 0.268270 | 0.500000 | 6.051127 |
| 0.268270 | 0.800000 | 5.896059 |
| 1.000000 | 0.200000 | 8.101796 |
| 1.000000 | 0.500000 | 7.544721 |
| 1.000000 | 0.800000 | 6.824238 |

At its chosen strength Lasso sets **11** of 30 coefficients exactly to zero: `items`, `hour_sin`, `rest_freq`, `rating`, `payment_mode_cod`, `payment_mode_wallet`, `city_Delhi`, `city_Mumbai`, `city_Pune`, `cuisine_North Indian`, `cuisine_Pizza`. A zeroed dummy means that category is no different from its baseline category.

Why Lasso can do this and Ridge cannot: the L1 penalty (sum of absolute values) has a corner at zero, so the optimum can land exactly on zero for weak features; the L2 penalty of Ridge is smooth and only shrinks coefficients towards zero without reaching it.

## 5. Tree ensembles (ETA validation split: 80/20 random split of the training set, seed 42)

- Random forest (200 trees, min_samples_leaf 10, max_features 0.6) fitted on the 80% part: out-of-bag R-squared = **0.8379**; R-squared on the 20% ETA validation split = **0.8364**; (reporting only) test R-squared = 0.8336. OOB and validation figures are close, so the OOB score is a trustworthy internal estimate.
- XGBoost with early stopping (patience 30, evaluated on the same ETA validation split): best iteration = **186**. Early stopping is used only for this fit; models inside cross-validation use a fixed `n_estimators`.

Random forest, top 5 features by impurity importance and by permutation importance (validation split, 5 repeats):

| rank | impurity_feature | impurity_value | permutation_feature | permutation_value |
|---|---|---|---|---|
| 1 | distance_km | 0.5016 | distance_km | 0.6445 |
| 2 | dist_band_long | 0.1403 | avg_prep_min | 0.1965 |
| 3 | avg_prep_min | 0.1254 | weather_clear | 0.0573 |
| 4 | dist_band_short | 0.0465 | rider_load | 0.0374 |
| 5 | weather_clear | 0.0401 | dist_band_long | 0.0370 |

The two rankings can disagree because impurity importance is computed on training data and favours features with many split points (and splits credit between correlated features), while permutation importance measures the actual loss in held-out accuracy when a feature is shuffled.

## 6. Validation protocol, tuning and experiment tracking

Protocol: 5-fold CV (shuffle, seed 42) on the training set for every `cv_rmse_*`; `val_rmse` is the RMSE on the 20% ETA validation split for a fit on the other 80%; the test set is touched once. Tuning: exhaustive grid search (kNN, Ridge, Lasso, ElasticNet) and randomised search with 20 sampled configurations each (random forest, XGBoost). Every candidate is logged.
`experiments/experiment_log.csv` has 104 rows; `data_version` = SHA-256 of `data/train.csv` = `6562cc15e32b27fb224cf0a0f5969257d14c6c5bbd044721afbdfeaa6167a411`. Test columns are filled only in the `FINAL` row.

| model | runs | best_cv_rmse | best_val_rmse |
|---|---|---|---|
| lasso | 11 | 5.4187 | 5.4072 |
| elasticnet | 24 | 5.4211 | 5.4090 |
| ridge | 10 | 5.4218 | 5.4108 |
| linear_regression | 1 | 5.4218 | 5.4150 |
| xgboost_rs | 20 | 5.5038 | 5.4995 |
| xgboost | 1 | 5.5450 | 5.5216 |
| random_forest_rs | 20 | 5.8521 | 5.7563 |
| random_forest | 1 | 5.8573 | 5.7872 |
| knn | 15 | 7.2548 | 7.0600 |
| baseline_mean | 1 | 14.5551 | 14.3093 |

Chosen model (lowest cross-validated RMSE, test never consulted): **lasso**, run R033, params `{"alpha": 0.016681005372000592}`; CV RMSE 5.4187, validation RMSE 5.4072.

| run_id | model | val_rmse | test_rmse | test_mae | test_r2 |
|---|---|---|---|---|---|
| FINAL | lasso | 5.4072 | 5.5787 | 4.1476 | 0.8569 |

## 7. Residual and segment analysis (test set)

Residual (actual minus predicted): mean = 0.005, standard deviation = 5.579 minutes.

RMSE by city:

| city | n | rmse | resid_std |
|---|---|---|---|
| Bengaluru | 518 | 5.2805 | 5.2856 |
| Delhi | 450 | 5.4778 | 5.4818 |
| Hyderabad | 426 | 5.4307 | 5.4370 |
| Mumbai | 525 | 5.4207 | 5.4229 |
| Pune | 473 | 6.2552 | 6.2548 |

RMSE by distance band (cut points 2 km and 5 km; rows with missing distance are in their own row):

| band | n | rmse | resid_std |
|---|---|---|---|
| short (<2 km) | 535 | 4.1945 | 4.1974 |
| medium (2 to <5 km) | 1076 | 4.7714 | 4.7728 |
| long (>=5 km) | 690 | 5.6825 | 5.6852 |
| distance missing | 91 | 14.1635 | 14.1568 |

Error spread **widens** with distance (residual SD 4.20 / 4.77 / 5.69 for short / medium / long). So the estimate is best shown as a range (for example +/- a few minutes) that is wider for long-distance orders, not as a single exact number.

In plain terms: a typical estimate is off by about 4.1 minutes (MAE), and the RMSE is 5.6 minutes. Limitations: the model is least reliable for the 'distance missing' segment (RMSE 14.16) and its errors are highest in Pune (RMSE 6.26). It was trained on four months of synthetic data and cannot anticipate events it has never seen (festivals, strikes, extreme storms), and it does not use the realised prep time (`prep_time_min`) because that is unknown at estimate time.

## 8. Artefact

`models/eta_pipeline.joblib` (saved with `joblib.dump(..., compress=3)`): size = **0.003 MB** (< 25 MB), SHA-256 = `7ec7cb77fc1b43133dfe75e3b1cde62ecbba686c328b4e92ab18304f44522700`. It loads and predicts 5 test rows (asserted equal to the in-memory pipeline).

**Security note:** a joblib/pickle file can execute arbitrary code when loaded, so a model file must never be loaded from an untrusted source.
