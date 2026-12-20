"""Part A: clean, split, audit, merge, NumPy check, EDA and hypothesis tests.
Run from repo root:  PYTHONPATH=. python scripts/partA_clean_and_audit.py
Every statistic below is computed from the TRAINING set only (the test set is only cleaned/saved).
"""
import numpy as np
import pandas as pd
from scipy import stats

from src.cleaning import (load_raw, clean_orders, assert_clean, split_orders, flag_outliers,
                          impute_train_test, parse_order_ts, TS_MIN, TS_MAX, CITIES)

np.random.seed(42)
SEED = 42
OUT = []  # report lines


def md(df, floatfmt=4):
    cols = list(df.columns)
    lines = ["| " + " | ".join(str(c) for c in cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        cells = []
        for v in r:
            if isinstance(v, (float, np.floating)):
                cells.append(f"{v:.{floatfmt}f}")
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def w(text=""):
    OUT.append(text)


# ------------------------------------------------------------------ cleaning (tasks 2-3)
raw = load_raw()
log = []
clean = clean_orders(raw, log)
assert_clean(clean)
print("All cleaning assertions passed.")
print("Cleaned row count:", len(clean))

# ------------------------------------------------------------------ split + outliers + imputation (task 4)
train, test = split_orders(clean)
train, test, fences = flag_outliers(train, test)
train = train.reset_index(drop=True)
test = test.reset_index(drop=True)
train.to_csv("data/train.csv", index=False)
test.to_csv("data/test.csv", index=False)
n_tr_out, n_te_out = int(train.is_value_outlier.sum()), int(test.is_value_outlier.sum())
print(f"train rows {len(train)}, test rows {len(test)}; outliers flagged train={n_tr_out}, test={n_te_out}")

miss_cols = ["distance_km", "prep_time_min", "rider_load", "weather"]
log.append({"step": "5 flag IQR outliers (train fences; rows kept)", "rows": len(clean),
            "missing_cells": int(clean[miss_cols].isna().sum().sum())})
train_i, test_i, impute_stats = impute_train_test(train, test)
log.append({"step": "6 impute (train medians/mode; train+test)", "rows": len(train_i) + len(test_i),
            "missing_cells": int(train_i[miss_cols].isna().sum().sum() + test_i[miss_cols].isna().sum().sum())})
train_i.to_csv("data/train_imputed.csv", index=False)
test_i.to_csv("data/test_imputed.csv", index=False)
assert train_i[miss_cols].isna().sum().sum() == 0 and test_i[miss_cols].isna().sum().sum() == 0
print("Imputation values (from train):", impute_stats)

# ------------------------------------------------------------------ merge (task 5)
restaurants = pd.read_csv("data/restaurants.csv")
customers = pd.read_csv("data/customers.csv")
ti = pd.read_csv("data/train_imputed.csv", parse_dates=["order_ts"])
m = ti.merge(restaurants, on="restaurant_id", how="left", indicator="_merge_restaurant")
m = m.merge(customers.drop(columns=["city"]), on="customer_id", how="left", indicator="_merge_customer")
assert not (m["_merge_restaurant"] == "left_only").any(), "unmatched restaurants"
assert not (m["_merge_customer"] == "left_only").any(), "unmatched customers"
print("Merge OK: no left_only rows in either indicator; merged shape", m.shape)

city_weather = (m.groupby(["city", "weather"])
                .agg(mean_delivery_min=("delivery_time_min", "mean"), orders=("order_id", "count"),
                     cancel_rate=("cancelled", "mean")).reset_index())
over60 = (m.assign(over60=(m["delivery_time_min"] > 60))
          .groupby("city")["over60"].mean().mul(100).rename("pct_over_60").reset_index())
pivot = m.pivot_table(index="city", columns="weather", values="delivery_time_min", aggfunc="mean")

# ------------------------------------------------------------------ NumPy exercise (task 6)
dt = m["delivery_time_min"].to_numpy(dtype=float)
city_arr = m["city"].astype(str).to_numpy()
wx_arr = m["weather"].astype(str).to_numpy()
cities_u, c_idx = np.unique(city_arr, return_inverse=True)
wx_u, w_idx = np.unique(wx_arr, return_inverse=True)
nC, nW = len(cities_u), len(wx_u)
cnt_c = np.bincount(c_idx, minlength=nC)
pct_np = 100.0 * np.bincount(c_idx, weights=(dt > 60).astype(float), minlength=nC) / cnt_c
flat = c_idx * nW + w_idx
sum_cw = np.bincount(flat, weights=dt, minlength=nC * nW).reshape(nC, nW)
cnt_cw = np.bincount(flat, minlength=nC * nW).reshape(nC, nW)
mat_np = sum_cw / cnt_cw
assert mat_np.shape == (5, 3)
pct_pd = over60.set_index("city").loc[cities_u, "pct_over_60"].to_numpy()
mat_pd = pivot.loc[cities_u, wx_u].to_numpy()
d_pct = float(np.max(np.abs(pct_np - pct_pd)))
d_mat = float(np.max(np.abs(mat_np - mat_pd)))
assert d_pct < 1e-6 and d_mat < 1e-6
print(f"NumPy vs pandas max abs diff: pct>60 = {d_pct:.2e}, 5x3 matrix = {d_mat:.2e}")

# ------------------------------------------------------------------ EDA (task 7) - training set only
tr = ti
skew_rows = [
    ("delivery_time_min", stats.skew(tr.delivery_time_min), stats.skew(np.log(tr.delivery_time_min))),
    ("order_value_inr", stats.skew(tr.order_value_inr), stats.skew(np.log(tr.order_value_inr))),
]
skew_df = pd.DataFrame(skew_rows, columns=["column", "skew_raw", "skew_after_log"])
num_cols = [c for c in m.select_dtypes(include=[np.number]).columns
            if c not in ("order_id", "customer_id", "restaurant_id", "delivery_time_min", "is_value_outlier")]
corr = m[num_cols].corrwith(m["delivery_time_min"]).dropna()
top3 = corr.reindex(corr.abs().sort_values(ascending=False).index).head(3).rename("pearson_r").reset_index()
top3.columns = ["feature", "pearson_r"]

# data-quality table, computed on the de-duplicated raw frame (before cleaning step 2-4)
dd = raw.drop_duplicates().reset_index(drop=True)
n_items0 = int((dd["items"] == 0).sum())
n_negd = int((dd["distance_km"] < 0).sum())
n_acc = int(((dd["items"] == 0) | (dd["distance_km"] < 0)).sum())
n_na_text = int((dd["weather"] == "NA").sum())
n_empty = int(dd[["distance_km", "prep_time_min", "rider_load"]].isna().sum().sum())
n_dd = int(dd["order_ts"].astype(str).str.match(r"^\d{2}/\d{2}/\d{4}").sum())
canon = set(CITIES)
n_city_bad = int((~dd["city"].isin(canon)).sum())
n_val_text = int(dd["order_value_inr"].astype(str).str.contains("INR").sum())
ts_all = parse_order_ts(dd["order_ts"])
n_out_window = int(((ts_all < TS_MIN) | (ts_all > TS_MAX)).sum())
n_future = int((ts_all > pd.Timestamp("2026-12-20")).sum())
dq = pd.DataFrame([
    ("accuracy", f"impossible values: items = 0 ({n_items0} rows), negative distance_km ({n_negd} rows)", n_acc, "step 4"),
    ("completeness", f"text 'NA' in weather ({n_na_text} rows) plus empty cells in distance/prep/rider_load ({n_empty} cells)",
     n_na_text + n_empty, "step 2 (NA -> missing); remainder imputed in task 4"),
    ("consistency", f"dd/mm/YYYY timestamps ({n_dd}), non-canonical city strings ({n_city_bad}), values stored as text 'INR ...' ({n_val_text})",
     n_dd + n_city_bad + n_val_text, "steps 2 and 3"),
    ("timeliness", f"timestamps outside 2026-01-01..2026-04-30 or in the future: {n_out_window} outside window, {n_future} in future",
     n_out_window + n_future, "none needed (valid 'none found' entry)" if n_out_window + n_future == 0 else "assertion in task 3"),
], columns=["dimension", "defect_found", "affected_rows_or_cells", "fixed_by"])

# ------------------------------------------------------------------ hypothesis tests (task 8) - training set only
ALPHA = 0.05
rs = np.random.RandomState(SEED)
clear_s = tr.loc[tr.weather == "clear", "delivery_time_min"].sample(500, random_state=SEED)
rain_s = tr.loc[tr.weather == "rain", "delivery_time_min"].sample(500, random_state=SEED)
sw_c, p_sw_c = stats.shapiro(clear_s)
sw_r, p_sw_r = stats.shapiro(rain_s)
both_normal = (p_sw_c > ALPHA) and (p_sw_r > ALPHA)
if both_normal:
    t1_name = "independent two-sample t-test (Welch)"
    t1_stat, t1_p = stats.ttest_ind(clear_s, rain_s, equal_var=False)
else:
    t1_name = "Mann-Whitney U"
    t1_stat, t1_p = stats.mannwhitneyu(clear_s, rain_s, alternative="two-sided")
if both_normal:
    t2_name = "one-way ANOVA"
    groups = [g.to_numpy() for _, g in tr.groupby("city")["delivery_time_min"]]
    t2_stat, t2_p = stats.f_oneway(*groups)
else:
    t2_name = "Kruskal-Wallis"
    groups = [g.to_numpy() for _, g in tr.groupby("city")["delivery_time_min"]]
    t2_stat, t2_p = stats.kruskal(*groups)
ct = pd.crosstab(tr["payment_mode"], tr["cancelled"])
chi2, p_chi, dof, expected = stats.chi2_contingency(ct)
exp_df = pd.DataFrame(expected, index=ct.index, columns=ct.columns)
x = tr["delivery_time_min"].to_numpy()
n, xbar, s = len(x), x.mean(), x.std(ddof=1)
half = 1.96 * s / np.sqrt(n)
ci = (xbar - half, xbar + half)


def decision(p, reject_text, keep_text):
    return reject_text if p < ALPHA else keep_text


# ------------------------------------------------------------------ write report
log_df = pd.DataFrame(log).rename(columns={"step": "cleaning step", "rows": "rows", "missing_cells": "missing cells (distance, prep, rider_load, weather)"})
w("# Part A: Data foundation and statistical audit")
w()
w("All figures below are produced by `scripts/partA_clean_and_audit.py`. The 80/20 split (seed 42, stratified on `cancelled`) is made right after cleaning and before any statistic; "
  "IQR fences, medians, the weather mode, skewness, correlations, group means and every test statistic are computed from the **training set only**. The test set is never used to learn anything.")
w()
w("## 1. Cleaning-step log")
w()
w(md(log_df))
w()
w(f"Cleaned row count: **{len(clean):,}**. 400 duplicates were removed (step 1); the missing count rises by 240 when the text `NA` becomes a true missing value (step 2); "
  f"40 impossible rows are removed (step 4). Steps 5-6 are the outlier flag and the imputation of task 4 (row count there is train + test combined).")
w()
w("## 2. Split, outlier flags and imputation")
w()
w(f"- Train rows: {len(train):,}; test rows: {len(test):,}; cancellation rate train {train.cancelled.mean():.4f}, test {test.cancelled.mean():.4f}.")
w(f"- IQR fences on `order_value_inr` (training set): Q1 = {fences['q1']:.1f}, Q3 = {fences['q3']:.1f}, IQR = {fences['iqr']:.1f}, "
  f"lower = {fences['low']:.1f}, upper = {fences['high']:.1f}.")
w(f"- Rows flagged `is_value_outlier`: train = {n_tr_out}, test = {n_te_out}. Flagged rows are kept (not removed, not capped) because Part C needs the extreme baskets.")
w(f"- Imputation values learned on the training set: " + ", ".join(f"`{k}` = {v}" for k, v in impute_stats.items()) + ". Missing values after imputation: 0 in both sets.")
w("- `data/train.csv` and `data/test.csv` keep their missing values; `data/train_imputed.csv` and `data/test_imputed.csv` are fully imputed.")
w()
w("## 3. Merge with restaurants and customers (imputed training set)")
w()
w(f"Left joins used `indicator=\"_merge_restaurant\"` and `indicator=\"_merge_customer\"` (`customers.city` dropped before merging). "
  f"Assertion passed: no `left_only` row in either indicator. Merged shape: {m.shape[0]} rows x {m.shape[1]} columns.")
w()
w("### 3a. Mean delivery time, order count and cancellation rate by city and weather")
w()
w(md(city_weather))
w()
w("### 3b. Percentage of orders with delivery time above 60 minutes, by city")
w()
w(md(over60))
w()
w("## 4. NumPy re-computation (no loops over rows)")
w()
w("Boolean masks and `np.bincount` over integer codes from `np.unique(..., return_inverse=True)` on the same merged, imputed training frame.")
w()
w("(a) Percentage above 60 minutes per city (NumPy):")
w()
w(md(pd.DataFrame({"city": cities_u, "pct_over_60_numpy": pct_np})))
w()
w("(b) 5 x 3 matrix of mean delivery time (rows = city, columns = weather):")
w()
w(md(pd.DataFrame(mat_np, index=cities_u, columns=wx_u).reset_index().rename(columns={"index": "city"})))
w()
w(f"Maximum absolute difference vs the pandas tables: percentages = {d_pct:.2e}, matrix = {d_mat:.2e} (both assert < 1e-6).")
w()
w("## 5. Exploratory analysis (training set)")
w()
w("### 5a. Skewness before and after a log transform")
w()
w(md(skew_df))
w()
w("### 5b. Three features most correlated with `delivery_time_min` (Pearson r)")
w()
w(md(top3))
w()
w("### 5c. Data-quality table")
w()
w(md(dq))
w()
w("## 6. Hypothesis tests (training set, alpha = 0.05)")
w()
w("### Test 1: clear vs rain delivery time")
w()
w(f"- Shapiro-Wilk on 500 random rows per group (seed {SEED}): clear W = {sw_c:.4f}, p = {p_sw_c:.4g}; rain W = {sw_r:.4f}, p = {p_sw_r:.4g}. "
  f"{'Both look normal' if both_normal else 'At least one group departs from normality'}, so the comparison uses **{t1_name}**.")
w("- H0: mean (or distribution location of) delivery time is the same in clear and rain weather. H1: it differs.")
w(f"- Test statistic = {t1_stat:.4f}, p-value = {t1_p:.4g}, alpha = {ALPHA}.")
w(f"- Decision: {decision(t1_p, 'rain orders take a significantly different time from clear-weather orders, so weather should be an input to the estimate.', 'no significant difference between rain and clear orders was found in this sample.')}")
w(f"- Type I error: concluding rain changes delivery time when it does not (we would wrongly pad ETAs for rain). Type II error: missing a real rain effect (customers get over-optimistic ETAs in the rain).")
w()
w("### Test 2: delivery time across the five cities")
w()
w(f"- Chosen test: **{t2_name}** (follows the step-1 normality result).")
w("- H0: delivery time is the same in all five cities. H1: at least one city differs.")
w(f"- Test statistic = {t2_stat:.4f}, p-value = {t2_p:.4g}, alpha = {ALPHA}.")
w(f"- Decision: {decision(t2_p, 'cities differ significantly, so a city-specific adjustment might be considered.', 'no significant city effect, so a single city-agnostic ETA logic is defensible and city need not drive the estimate.')}")
w()
w("### Test 3: payment mode vs cancellation (chi-square test of independence)")
w()
w("Observed frequencies:")
w()
w(md(ct.reset_index().rename_axis(None, axis=1)))
w()
w("Expected frequencies under independence:")
w()
w(md(exp_df.reset_index().rename_axis(None, axis=1)))
w()
w("- H0: payment mode and cancellation are independent. H1: they are associated.")
w(f"- Chi-square = {chi2:.4f}, dof = {dof}, p-value = {p_chi:.4g}, alpha = {ALPHA}.")
w(f"- Decision: {decision(p_chi, 'cancellation rate depends on payment mode (cash on delivery stands out), so operations may target COD orders.', 'no evidence that cancellation depends on payment mode.')}")
w("- A significant association does not prove causation: payment mode may proxy for other factors (customer type, order value, distance) that actually drive cancellation.")
w()
w("### Test 4: 95% confidence interval for mean delivery time")
w()
w(f"- n = {n}, x-bar = {xbar:.3f}, s = {s:.3f}; CI = x-bar +/- 1.96 * s / sqrt(n) = **[{ci[0]:.3f}, {ci[1]:.3f}]** minutes.")
w("- Interpretation: if we repeated the sampling many times, about 95% of intervals built this way would contain the true mean; it is not a 95% probability that this one interval does.")
w()
OUTPATH = "reports/partA_data_audit.md"
with open(OUTPATH, "w") as f:
    f.write("\n".join(OUT) + "\n")
print(f"Report written: {OUTPATH}")
print("Test1:", t1_name, round(float(t1_stat), 4), float(t1_p))
print("Test2:", t2_name, round(float(t2_stat), 4), float(t2_p))
print("Test3: chi2", round(float(chi2), 4), "p", float(p_chi))
print("CI:", [round(float(c), 3) for c in ci])
