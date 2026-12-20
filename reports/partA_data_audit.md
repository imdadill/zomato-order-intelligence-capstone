# Part A: Data foundation and statistical audit

All figures below are produced by `scripts/partA_clean_and_audit.py`. The 80/20 split (seed 42, stratified on `cancelled`) is made right after cleaning and before any statistic; IQR fences, medians, the weather mode, skewness, correlations, group means and every test statistic are computed from the **training set only**. The test set is never used to learn anything.

## 1. Cleaning-step log

| cleaning step | rows | missing cells (distance, prep, rider_load, weather) |
|---|---|---|
| 0 raw file | 12400 | 1245 |
| 1 remove exact duplicates | 12000 | 1200 |
| 2 standardise strings ('NA' -> missing) | 12000 | 1440 |
| 3 correct types (value, timestamp) | 12000 | 1440 |
| 4 remove impossible values | 11960 | 1437 |
| 5 flag IQR outliers (train fences; rows kept) | 11960 | 1437 |
| 6 impute (train medians/mode; train+test) | 11960 | 0 |

Cleaned row count: **11,960**. 400 duplicates were removed (step 1); the missing count rises by 240 when the text `NA` becomes a true missing value (step 2); 40 impossible rows are removed (step 4). Steps 5-6 are the outlier flag and the imputation of task 4 (row count there is train + test combined).

## 2. Split, outlier flags and imputation

- Train rows: 9,568; test rows: 2,392; cancellation rate train 0.0654, test 0.0656.
- IQR fences on `order_value_inr` (training set): Q1 = 404.0, Q3 = 1066.0, IQR = 662.0, lower = -589.0, upper = 2059.0.
- Rows flagged `is_value_outlier`: train = 124, test = 30. Flagged rows are kept (not removed, not capped) because Part C needs the extreme baskets.
- Imputation values learned on the training set: `distance_km` = 3.56, `prep_time_min` = 18.2, `rider_load` = 2.0, `weather` = clear. Missing values after imputation: 0 in both sets.
- `data/train.csv` and `data/test.csv` keep their missing values; `data/train_imputed.csv` and `data/test_imputed.csv` are fully imputed.

## 3. Merge with restaurants and customers (imputed training set)

Left joins used `indicator="_merge_restaurant"` and `indicator="_merge_customer"` (`customers.city` dropped before merging). Assertion passed: no `left_only` row in either indicator. Merged shape: 9568 rows x 27 columns.

### 3a. Mean delivery time, order count and cancellation rate by city and weather

| city | weather | mean_delivery_min | orders | cancel_rate |
|---|---|---|---|---|
| Bengaluru | clear | 51.6830 | 1332 | 0.0593 |
| Bengaluru | heavy_rain | 65.6164 | 140 | 0.1643 |
| Bengaluru | rain | 57.9879 | 420 | 0.0524 |
| Delhi | clear | 51.3877 | 1304 | 0.0521 |
| Delhi | heavy_rain | 64.7141 | 149 | 0.1342 |
| Delhi | rain | 57.2132 | 409 | 0.0465 |
| Hyderabad | clear | 51.4180 | 1249 | 0.0568 |
| Hyderabad | heavy_rain | 65.8387 | 119 | 0.1176 |
| Hyderabad | rain | 56.6504 | 365 | 0.0630 |
| Mumbai | clear | 51.4955 | 1502 | 0.0732 |
| Mumbai | heavy_rain | 64.6113 | 186 | 0.1344 |
| Mumbai | rain | 58.1499 | 431 | 0.0742 |
| Pune | clear | 51.6214 | 1372 | 0.0510 |
| Pune | heavy_rain | 67.6938 | 162 | 0.1605 |
| Pune | rain | 57.2152 | 428 | 0.0561 |

### 3b. Percentage of orders with delivery time above 60 minutes, by city

| city | pct_over_60 |
|---|---|
| Bengaluru | 30.2854 |
| Delhi | 30.7197 |
| Hyderabad | 29.1979 |
| Mumbai | 30.1085 |
| Pune | 30.0204 |

## 4. NumPy re-computation (no loops over rows)

Boolean masks and `np.bincount` over integer codes from `np.unique(..., return_inverse=True)` on the same merged, imputed training frame.

(a) Percentage above 60 minutes per city (NumPy):

| city | pct_over_60_numpy |
|---|---|
| Bengaluru | 30.2854 |
| Delhi | 30.7197 |
| Hyderabad | 29.1979 |
| Mumbai | 30.1085 |
| Pune | 30.0204 |

(b) 5 x 3 matrix of mean delivery time (rows = city, columns = weather):

| city | clear | heavy_rain | rain |
|---|---|---|---|
| Bengaluru | 51.6830 | 65.6164 | 57.9879 |
| Delhi | 51.3877 | 64.7141 | 57.2132 |
| Hyderabad | 51.4180 | 65.8387 | 56.6504 |
| Mumbai | 51.4955 | 64.6113 | 58.1499 |
| Pune | 51.6214 | 67.6938 | 57.2152 |

Maximum absolute difference vs the pandas tables: percentages = 3.55e-15, matrix = 1.07e-13 (both assert < 1e-6).

## 5. Exploratory analysis (training set)

### 5a. Skewness before and after a log transform

| column | skew_raw | skew_after_log |
|---|---|---|
| delivery_time_min | 0.7171 | -0.0892 |
| order_value_inr | 10.5761 | 0.6671 |

### 5b. Three features most correlated with `delivery_time_min` (Pearson r)

| feature | pearson_r |
|---|---|
| distance_km | 0.7820 |
| prep_time_min | 0.3703 |
| avg_prep_min | 0.3310 |

### 5c. Data-quality table

| dimension | defect_found | affected_rows_or_cells | fixed_by |
|---|---|---|---|
| accuracy | impossible values: items = 0 (25 rows), negative distance_km (15 rows) | 40 | step 4 |
| completeness | text 'NA' in weather (240 rows) plus empty cells in distance/prep/rider_load (1200 cells) | 1440 | step 2 (NA -> missing); remainder imputed in task 4 |
| consistency | dd/mm/YYYY timestamps (2400), non-canonical city strings (1438), values stored as text 'INR ...' (1200) | 5038 | steps 2 and 3 |
| timeliness | timestamps outside 2026-01-01..2026-04-30 or in the future: 0 outside window, 0 in future | 0 | none needed (valid 'none found' entry) |

## 6. Hypothesis tests (training set, alpha = 0.05)

### Test 1: clear vs rain delivery time

- Shapiro-Wilk on 500 random rows per group (seed 42): clear W = 0.9658, p = 2.175e-09; rain W = 0.9823, p = 9.232e-06. At least one group departs from normality, so the comparison uses **Mann-Whitney U**.
- H0: mean (or distribution location of) delivery time is the same in clear and rain weather. H1: it differs.
- Test statistic = 89128.5000, p-value = 3.996e-15, alpha = 0.05.
- Decision: rain orders take a significantly different time from clear-weather orders, so weather should be an input to the estimate.
- Type I error: concluding rain changes delivery time when it does not (we would wrongly pad ETAs for rain). Type II error: missing a real rain effect (customers get over-optimistic ETAs in the rain).

### Test 2: delivery time across the five cities

- Chosen test: **Kruskal-Wallis** (follows the step-1 normality result).
- H0: delivery time is the same in all five cities. H1: at least one city differs.
- Test statistic = 2.9936, p-value = 0.5589, alpha = 0.05.
- Decision: no significant city effect, so a single city-agnostic ETA logic is defensible and city need not drive the estimate.

### Test 3: payment mode vs cancellation (chi-square test of independence)

Observed frequencies:

| payment_mode | 0 | 1 |
|---|---|---|
| card | 1841 | 96 |
| cod | 1574 | 247 |
| upi | 4653 | 245 |
| wallet | 874 | 38 |

Expected frequencies under independence:

| payment_mode | 0 | 1 |
|---|---|---|
| card | 1810.2690 | 126.7310 |
| cod | 1701.8585 | 119.1415 |
| upi | 4577.5414 | 320.4586 |
| wallet | 852.3311 | 59.6689 |

- H0: payment mode and cancellation are independent. H1: they are associated.
- Chi-square = 182.2249, dof = 3, p-value = 2.917e-39, alpha = 0.05.
- Decision: cancellation rate depends on payment mode (cash on delivery stands out), so operations may target COD orders.
- A significant association does not prove causation: payment mode may proxy for other factors (customer type, order value, distance) that actually drive cancellation.

### Test 4: 95% confidence interval for mean delivery time

- n = 9568, x-bar = 53.917, s = 14.557; CI = x-bar +/- 1.96 * s / sqrt(n) = **[53.625, 54.208]** minutes.
- Interpretation: if we repeated the sampling many times, about 95% of intervals built this way would contain the true mean; it is not a 95% probability that this one interval does.

