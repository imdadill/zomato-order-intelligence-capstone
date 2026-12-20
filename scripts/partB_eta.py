"""Part B, Stage 1: delivery-time (ETA) regression.
Run from repo root:  PYTHONPATH=. python scripts/partB_eta.py
Protocol: nothing is chosen on the test set; the test set is evaluated once for the single chosen model (FINAL row).
"""
import hashlib
import json
import os
import time

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.base import clone
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, RandomizedSearchCV, cross_validate
from sklearn.neighbors import KNeighborsRegressor

from src.features import (CATEGORICAL, NUMERIC, eta_val_split, make_freq_counts, make_pipeline)
from src.reporting import md

SEED = 42
np.random.seed(SEED)
T0 = time.time()
TARGET = "delivery_time_min"
CV = KFold(n_splits=5, shuffle=True, random_state=SEED)
SCORING = "neg_root_mean_squared_error"


def rmse(y, p):
    return float(np.sqrt(mean_squared_error(y, p)))


train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")
y_train, y_test = train[TARGET].to_numpy(), test[TARGET].to_numpy()
freq_counts = make_freq_counts(train)            # no target used; whole training set (stated in report)
tr80, val20 = eta_val_split(train)               # THE ETA validation split (80/20, seed 42)
y80, yval = tr80[TARGET].to_numpy(), val20[TARGET].to_numpy()
DATA_VERSION = hashlib.sha256(open("data/train.csv", "rb").read()).hexdigest()
print("train/test:", len(train), len(test), "| tr80/val20:", len(tr80), len(val20))
print("data_version (sha256 of data/train.csv):", DATA_VERSION)

# ------------------------------------------------------------------ task 1: baseline
base_pred_test = np.full(len(test), y_train.mean())
BASE_RMSE = rmse(y_test, base_pred_test)
TARGET_RMSE = 0.7 * BASE_RMSE
print(f"Baseline (train mean = {y_train.mean():.3f}) test RMSE = {BASE_RMSE:.4f}; 30% target: RMSE <= {TARGET_RMSE:.4f}")

# ------------------------------------------------------------------ experiment log helpers
rows, cands = [], []


def _json(p):
    return json.dumps({k.replace("model__", ""): (v.item() if hasattr(v, "item") else v) for k, v in p.items()},
                      sort_keys=True, default=str)


def add_row(name, pipe, params, cv_mean, cv_std, val, notes=""):
    rows.append(dict(run_id=f"R{len(rows) + 1:03d}", model=name, data_version=DATA_VERSION,
                     params_json=_json(params), cv_rmse_mean=cv_mean, cv_rmse_std=cv_std, val_rmse=val,
                     test_rmse=np.nan, test_mae=np.nan, test_r2=np.nan, notes=notes))
    cands.append((name, pipe, params))


def val_fit(pipe, params):
    m = clone(pipe).set_params(**params).fit(tr80, y80)
    return rmse(yval, m.predict(val20))


def eval_fixed(name, pipe, params=None, notes=""):
    params = params or {}
    p = clone(pipe).set_params(**params)
    cvres = cross_validate(p, train, y_train, cv=CV, scoring=SCORING, n_jobs=1)
    sc = -cvres["test_score"]
    v = val_fit(pipe, params)
    add_row(name, pipe, params, float(sc.mean()), float(sc.std()), v, notes)
    return float(sc.mean()), v


def run_search(name, pipe, grid, kind="grid", n_iter=None, notes=""):
    if kind == "grid":
        s = GridSearchCV(pipe, grid, cv=CV, scoring=SCORING, n_jobs=1, refit=True)
    else:
        s = RandomizedSearchCV(pipe, grid, n_iter=n_iter, cv=CV, scoring=SCORING, n_jobs=1,
                               random_state=SEED, refit=True)
    s.fit(train, y_train)
    res = s.cv_results_
    for i, params in enumerate(res["params"]):
        add_row(name, pipe, params, float(-res["mean_test_score"][i]), float(res["std_test_score"][i]),
                val_fit(pipe, params), f"{kind} search candidate; {notes}".strip("; "))
    print(f"[{name}] {kind} search best: {s.best_params_}  cv RMSE = {-s.best_score_:.4f}  ({time.time() - T0:.0f}s)")
    return s


def clean_names(names):
    return [n.split("__", 1)[1] for n in names]


# ------------------------------------------------------------------ baseline run
eval_fixed("baseline_mean", make_pipeline(DummyRegressor(strategy="mean"), freq_counts, True), notes="predict training mean")

# ------------------------------------------------------------------ task 3: linear regression + kNN
lin_pipe = make_pipeline(LinearRegression(), freq_counts, True)
eval_fixed("linear_regression", lin_pipe)
lin_full = clone(lin_pipe).fit(train, y_train)
Xd = lin_full[:-1].transform(train)
rank = int(np.linalg.matrix_rank(np.column_stack([np.ones(len(Xd)), Xd])))
print(f"Linear-family design matrix (with intercept): rank = {rank}, columns = {Xd.shape[1] + 1}")
assert rank == Xd.shape[1] + 1

feat_names = clean_names(lin_full.named_steps["prep"].get_feature_names_out())
prep_l = lin_full.named_steps["prep"]
ohe = prep_l.named_transformers_["cat"].named_steps["ohe"]
baseline_cat = {c: ohe.categories_[i][ohe.drop_idx_[i]] for i, c in enumerate(CATEGORICAL)}
sc_ = prep_l.named_transformers_["num"].named_steps["sc"]
num_sd = dict(zip(NUMERIC, sc_.scale_))
coefs = pd.Series(lin_full.named_steps["model"].coef_, index=feat_names)


def describe(feat):
    if feat in num_sd:
        return f"minutes per +1 SD of {feat} (1 SD = {num_sd[feat]:.3f})"
    for c in CATEGORICAL:
        if feat.startswith(c + "_"):
            return f"minutes vs baseline category '{baseline_cat[c]}' of {c}"
    return ""


top3 = coefs.reindex(coefs.abs().sort_values(ascending=False).index).head(3)
top3_df = pd.DataFrame({"feature": top3.index, "coefficient": top3.values, "meaning": [describe(f) for f in top3.index]})
print("Top-3 linear coefficients:\n", top3_df.to_string(index=False))

knn_pipe = make_pipeline(KNeighborsRegressor(), freq_counts, True)
knn_s = run_search("knn", knn_pipe, {"model__n_neighbors": list(range(3, 32, 2))}, "grid")
knn_tab = pd.DataFrame({"k": [p["model__n_neighbors"] for p in knn_s.cv_results_["params"]],
                        "cv_rmse_mean": -knn_s.cv_results_["mean_test_score"]})
best_k = knn_s.best_params_["model__n_neighbors"]

# ------------------------------------------------------------------ task 4: regularisation (grid search, log grids)
ridge_s = run_search("ridge", make_pipeline(Ridge(), freq_counts, True),
                     {"model__alpha": list(np.logspace(-3, 3, 10))}, "grid")
lasso_s = run_search("lasso", make_pipeline(Lasso(max_iter=20000), freq_counts, True),
                     {"model__alpha": list(np.logspace(-4, 0, 10))}, "grid")
enet_s = run_search("elasticnet", make_pipeline(ElasticNet(max_iter=20000), freq_counts, True),
                    {"model__alpha": list(np.logspace(-4, 0, 8)), "model__l1_ratio": [0.2, 0.5, 0.8]}, "grid")


def grid_table(s, keys):
    d = pd.DataFrame({**{k: [p[f"model__{k}"] for p in s.cv_results_["params"]] for k in keys},
                      "cv_rmse_mean": -s.cv_results_["mean_test_score"]})
    return d


lasso_best = lasso_s.best_estimator_
lcoef = pd.Series(lasso_best.named_steps["model"].coef_, index=clean_names(lasso_best.named_steps["prep"].get_feature_names_out()))
zeros = [f for f, c in lcoef.items() if abs(c) < 1e-12]
print(f"Lasso (alpha={lasso_s.best_params_['model__alpha']:.5f}) sets {len(zeros)} of {len(lcoef)} coefficients to zero: {zeros}")

# ------------------------------------------------------------------ task 5: tree ensembles (ETA validation split)
rf_kw = dict(n_estimators=200, min_samples_leaf=10, max_features=0.6, n_jobs=2, random_state=SEED)
rf_pipe_oob = make_pipeline(RandomForestRegressor(oob_score=True, **rf_kw), freq_counts, False).fit(tr80, y80)
rf_m = rf_pipe_oob.named_steps["model"]
rf_oob_r2 = float(rf_m.oob_score_)
rf_val_r2 = float(r2_score(yval, rf_pipe_oob.predict(val20)))
rf_test_r2 = float(r2_score(y_test, rf_pipe_oob.predict(test)))      # reporting figure only
print(f"RF: OOB R2 = {rf_oob_r2:.4f} | val R2 = {rf_val_r2:.4f} | (reporting) test R2 = {rf_test_r2:.4f}")
rf_names = clean_names(rf_pipe_oob.named_steps["prep"].get_feature_names_out())
imp_imp = pd.Series(rf_m.feature_importances_, index=rf_names).sort_values(ascending=False).head(5)
Xv_t = rf_pipe_oob[:-1].transform(val20)
pi = permutation_importance(rf_m, Xv_t, yval, n_repeats=5, random_state=SEED, n_jobs=2)
imp_perm = pd.Series(pi.importances_mean, index=rf_names).sort_values(ascending=False).head(5)
print("RF impurity top5:", dict(imp_imp.round(4)))
print("RF permutation top5:", dict(imp_perm.round(4)))
eval_fixed("random_forest", make_pipeline(RandomForestRegressor(**rf_kw), freq_counts, False),
           notes="fixed config used for OOB comparison")

pre_x = make_pipeline("passthrough", freq_counts, False)[:-1]
pre_x.fit(tr80, y80)
Xtr_t, Xval_t = pre_x.transform(tr80), pre_x.transform(val20)
xgb_es = xgb.XGBRegressor(n_estimators=1000, learning_rate=0.05, max_depth=4, subsample=0.8, colsample_bytree=0.8,
                          early_stopping_rounds=30, eval_metric="rmse", random_state=SEED, n_jobs=2, tree_method="hist")
xgb_es.fit(Xtr_t, y80, eval_set=[(Xval_t, yval)], verbose=False)
best_it = int(xgb_es.best_iteration)
print(f"XGBoost early stopping on the ETA validation split: best iteration = {best_it}, val RMSE = {rmse(yval, xgb_es.predict(Xval_t)):.4f}")
xgb_fixed_kw = dict(n_estimators=best_it + 1, learning_rate=0.05, max_depth=4, subsample=0.8, colsample_bytree=0.8,
                    random_state=SEED, n_jobs=2, tree_method="hist")   # NO early stopping inside cross-validation
eval_fixed("xgboost", make_pipeline(xgb.XGBRegressor(**xgb_fixed_kw), freq_counts, False),
           notes=f"n_estimators from early stopping (best_iteration={best_it}), early stopping not used inside CV")

# ------------------------------------------------------------------ task 6: randomised searches (>= 20 configs each)
rf_s = run_search("random_forest_rs", make_pipeline(RandomForestRegressor(n_jobs=2, random_state=SEED), freq_counts, False),
                  {"model__n_estimators": [60, 100, 150], "model__max_depth": [6, 8, 12, 16],
                   "model__min_samples_leaf": [5, 10, 20], "model__max_features": [0.4, 0.6, 1.0]}, "random", 20)
xgb_s = run_search("xgboost_rs", make_pipeline(xgb.XGBRegressor(random_state=SEED, n_jobs=2, tree_method="hist"), freq_counts, False),
                   {"model__n_estimators": [100, 200, 300], "model__max_depth": [2, 3, 4, 5],
                    "model__learning_rate": [0.05, 0.1], "model__subsample": [0.7, 0.9, 1.0],
                    "model__colsample_bytree": [0.6, 0.8, 1.0], "model__min_child_weight": [1, 5, 10]}, "random", 20)

# ------------------------------------------------------------------ choose ONE model by CV RMSE (test never used)
log = pd.DataFrame(rows)
assert len(log) >= 12
nb = log[log["model"] != "baseline_mean"]
ci = int(nb["cv_rmse_mean"].idxmin())
chosen_name, chosen_pipe, chosen_params = cands[ci]
chosen_row = rows[ci]
print(f"CHOSEN by lowest CV RMSE: {chosen_row['run_id']} {chosen_name} {chosen_row['params_json']} "
      f"(cv {chosen_row['cv_rmse_mean']:.4f}, val {chosen_row['val_rmse']:.4f})")

# refit on the whole training set and evaluate the test set ONCE
final = clone(chosen_pipe).set_params(**chosen_params).fit(train, y_train)
pred_test = final.predict(test)
F_RMSE, F_MAE, F_R2 = rmse(y_test, pred_test), float(mean_absolute_error(y_test, pred_test)), float(r2_score(y_test, pred_test))
reduction = 1 - F_RMSE / BASE_RMSE
print(f"FINAL test RMSE = {F_RMSE:.4f}, MAE = {F_MAE:.4f}, R2 = {F_R2:.4f}; reduction vs baseline = {100 * reduction:.1f}% "
      f"(target >= 30%: {'MET' if reduction >= 0.30 else 'NOT MET'})")
log = pd.concat([log, pd.DataFrame([dict(
    run_id="FINAL", model=chosen_name, data_version=DATA_VERSION, params_json=chosen_row["params_json"],
    cv_rmse_mean=chosen_row["cv_rmse_mean"], cv_rmse_std=chosen_row["cv_rmse_std"], val_rmse=chosen_row["val_rmse"],
    test_rmse=F_RMSE, test_mae=F_MAE, test_r2=F_R2,
    notes=f"refit on full training set; chosen from {chosen_row['run_id']} by lowest CV RMSE")])], ignore_index=True)
os.makedirs("experiments", exist_ok=True)
log.to_csv("experiments/experiment_log.csv", index=False)
cols = ["run_id", "model", "data_version", "params_json", "cv_rmse_mean", "cv_rmse_std", "val_rmse", "test_rmse", "test_mae", "test_r2", "notes"]
assert list(log.columns) == cols
assert log["test_rmse"].notna().sum() == 1 and log.loc[log["run_id"] == "FINAL", "test_rmse"].notna().all()
assert log["data_version"].nunique() == 1 and len(DATA_VERSION) == 64
print(f"experiment_log.csv: {len(log)} rows (incl. FINAL)")

# ------------------------------------------------------------------ task 7: residual and segment analysis (test)
res = y_test - pred_test
test_r = test.assign(pred=pred_test, resid=res)
band = pd.cut(test_r["distance_km"], bins=[0, 2, 5, np.inf], labels=["short (<2 km)", "medium (2 to <5 km)", "long (>=5 km)"], right=False)
test_r["band"] = band
by_city = test_r.groupby("city").apply(lambda g: pd.Series({"n": len(g), "rmse": rmse(g[TARGET], g["pred"]), "resid_std": g["resid"].std()}), include_groups=False).reset_index()
by_band = test_r[test_r["band"].notna()].groupby("band", observed=True).apply(
    lambda g: pd.Series({"n": len(g), "rmse": rmse(g[TARGET], g["pred"]), "resid_std": g["resid"].std()}), include_groups=False).reset_index()
miss = test_r[test_r["distance_km"].isna()]
by_band = pd.concat([by_band, pd.DataFrame([{"band": "distance missing", "n": len(miss), "rmse": rmse(miss[TARGET], miss["pred"]),
                                              "resid_std": miss["resid"].std()}])], ignore_index=True)
by_band["n"] = by_band["n"].astype(int)
by_city["n"] = by_city["n"].astype(int)
print("Residual mean/std:", round(float(res.mean()), 4), round(float(res.std()), 4))
print(by_city.to_string(index=False))
print(by_band.to_string(index=False))
widening = by_band.loc[by_band["band"].str.startswith("long"), "resid_std"].iloc[0] > by_band.loc[by_band["band"].str.startswith("short"), "resid_std"].iloc[0]

# ------------------------------------------------------------------ task 8: artefact
os.makedirs("models", exist_ok=True)
joblib.dump(final, "models/eta_pipeline.joblib", compress=3)
size_mb = os.path.getsize("models/eta_pipeline.joblib") / 1e6
sha = hashlib.sha256(open("models/eta_pipeline.joblib", "rb").read()).hexdigest()
assert size_mb < 25
loaded = joblib.load("models/eta_pipeline.joblib")
five = test.head(5)
pred5 = loaded.predict(five)
assert np.allclose(pred5, final.predict(five), atol=1e-9)
print(f"models/eta_pipeline.joblib: {size_mb:.3f} MB, sha256 = {sha}")
print("Predictions for 5 test rows:", np.round(pred5, 2).tolist(), "actual:", five[TARGET].tolist())

# ------------------------------------------------------------------ write the report
worst_band = by_band.loc[by_band["rmse"].idxmax()]
worst_city = by_city.loc[by_city["rmse"].idxmax()]
ridge_t, lasso_t = grid_table(ridge_s, ["alpha"]), grid_table(lasso_s, ["alpha"])
enet_t = grid_table(enet_s, ["alpha", "l1_ratio"])
runs_summary = log.groupby("model").agg(runs=("run_id", "count"), best_cv_rmse=("cv_rmse_mean", "min"),
                                        best_val_rmse=("val_rmse", "min")).reset_index().sort_values("best_cv_rmse")
leak = pd.DataFrame([
    ("order_id", "excluded", "identifier; carries no causal signal and would let a model memorise rows"),
    ("customer_id", "excluded", "identifier (2-way high-cardinality ID); customer attributes are not part of the ETA feature set"),
    ("restaurant_id", "used only through frequency count + restaurant attributes", "raw ID is not a feature; its training frequency (`rest_freq`) and the joined restaurant columns are"),
    ("order_ts", "transformed", "raw timestamp is not used; only hour, peak flag and sin/cos of hour are derived"),
    ("delivery_time_min", "excluded", "this is the target itself"),
    ("cancelled", "excluded", "outcome of the order, unknown when the estimate is shown"),
    ("refund_issued", "excluded", "recorded after the order outcome (leaky by construction)"),
    ("prep_time_min", "excluded", "realised kitchen time is only observed after the restaurant has cooked the order, i.e. after the estimate is shown; the restaurant's `avg_prep_min` is known in advance and is used instead"),
    ("rider_load", "kept", "the dispatch system knows the rider's current queue when the estimate is computed, so it is available at estimate time (serving API must supply it)"),
    ("is_value_outlier", "excluded", "Part A flag, derived from basket value statistics; adds nothing for ETA"),
], columns=["column", "decision", "reason"])
L = []


def w(s=""):
    L.append(s)


w("# Part B, Stage 1: Delivery-time (ETA) regression")
w()
w("Produced by `scripts/partB_eta.py`. No model selection, tuning, early stopping or feature selection used the test set; the test set is evaluated once, for the single chosen model (`FINAL` row of `experiments/experiment_log.csv`).")
w()
w("## 1. Problem framing and baseline")
w()
w(f"- Target: `delivery_time_min` (minutes). Problem type: supervised regression. Success metric: RMSE in minutes (it punishes large misses, which are what customers remember).")
w(f"- Baseline: predict the training-set mean ({y_train.mean():.2f} min) for every order. Baseline test RMSE (reporting figure) = **{BASE_RMSE:.3f} min**.")
w(f"- Success criterion: final test RMSE must be at least 30 percent lower than the baseline, i.e. <= {TARGET_RMSE:.3f} min.")
w(f"- **Result:** final test RMSE = **{F_RMSE:.3f} min** (from the `FINAL` row), a reduction of **{100 * reduction:.1f}%**. Criterion {'MET' if reduction >= 0.30 else 'NOT MET'}.")
w()
w("## 2. Features and leakage register")
w()
w("`src/features.py::build_features(df, freq_counts)` (a) joins `restaurants.csv`, (b) extracts the hour and a peak flag (19 to 21 inclusive), (c) encodes the hour with sine and cosine, (d) frequency-encodes `restaurant_id` from `freq_counts` (a dictionary of training order counts; absent id gives 0), "
  "(e) builds interaction features (`dist_x_rain`, `dist_x_heavy`) and a binned feature (`dist_band`: short < 2 km, medium 2 to <5 km, long >= 5 km). "
  "It is the first step of every saved pipeline via `FunctionTransformer(build_features, kw_args={\"freq_counts\": freq_counts})`, so the counts travel inside the pickle. The counts use no target, so computing them once on the whole training set is acceptable.")
w()
w("Imputation (median / most frequent), scaling and one-hot encoding (unknown categories ignored) are fitted on training data only, inside the scikit-learn pipeline. "
  "Linear-family models use `OneHotEncoder(drop=\"first\")`; tree models use the full one-hot encoding.")
w()
w(f"Design-matrix rank check (linear family, intercept column included): rank = **{rank}**, number of columns = **{Xd.shape[1] + 1}** (equal, so full column rank).")
w()
w("**Leakage register**")
w()
w(md(leak))
w()
w("## 3. Linear and distance-based models")
w()
w(f"Linear regression: CV RMSE = {log.loc[log['model']=='linear_regression','cv_rmse_mean'].iloc[0]:.4f}. Three largest coefficients (by absolute value); numeric features are standardised, so numeric coefficients are minutes per one standard deviation; a dummy coefficient is a difference from the named baseline category:")
w()
w(md(top3_df))
w()
w(f"k-nearest-neighbours (5-fold CV, shuffle, seed 42, odd k from 3 to 31). Best k = **{best_k}**.")
w()
w(md(knn_tab))
w()
w("## 4. Regularisation")
w()
w(f"Ridge: best alpha = {ridge_s.best_params_['model__alpha']:.5g} (CV RMSE {-ridge_s.best_score_:.4f}); Lasso: best alpha = {lasso_s.best_params_['model__alpha']:.5g} (CV RMSE {-lasso_s.best_score_:.4f}); "
  f"ElasticNet: best alpha = {enet_s.best_params_['model__alpha']:.5g}, l1_ratio = {enet_s.best_params_['model__l1_ratio']} (CV RMSE {-enet_s.best_score_:.4f}).")
w()
w("Ridge grid (10 log-spaced values):")
w()
w(md(ridge_t, 6))
w()
w("Lasso grid (10 log-spaced values):")
w()
w(md(lasso_t, 6))
w()
w("ElasticNet grid (8 alphas x 3 l1_ratios):")
w()
w(md(enet_t, 6))
w()
w(f"At its chosen strength Lasso sets **{len(zeros)}** of {len(lcoef)} coefficients exactly to zero: {', '.join('`'+z+'`' for z in zeros) if zeros else 'none'}. A zeroed dummy means that category is no different from its baseline category.")
w()
w("Why Lasso can do this and Ridge cannot: the L1 penalty (sum of absolute values) has a corner at zero, so the optimum can land exactly on zero for weak features; the L2 penalty of Ridge is smooth and only shrinks coefficients towards zero without reaching it.")
w()
w("## 5. Tree ensembles (ETA validation split: 80/20 random split of the training set, seed 42)")
w()
w(f"- Random forest (200 trees, min_samples_leaf 10, max_features 0.6) fitted on the 80% part: out-of-bag R-squared = **{rf_oob_r2:.4f}**; R-squared on the 20% ETA validation split = **{rf_val_r2:.4f}**; (reporting only) test R-squared = {rf_test_r2:.4f}. "
  f"OOB and validation figures are {'close, so the OOB score is a trustworthy internal estimate' if abs(rf_oob_r2 - rf_val_r2) < 0.02 else 'noticeably different'}.")
w(f"- XGBoost with early stopping (patience 30, evaluated on the same ETA validation split): best iteration = **{best_it}**. Early stopping is used only for this fit; models inside cross-validation use a fixed `n_estimators`.")
w()
w("Random forest, top 5 features by impurity importance and by permutation importance (validation split, 5 repeats):")
w()
w(md(pd.DataFrame({"rank": range(1, 6), "impurity_feature": imp_imp.index, "impurity_value": imp_imp.values,
                   "permutation_feature": imp_perm.index, "permutation_value": imp_perm.values}), 4))
w()
w("The two rankings can disagree because impurity importance is computed on training data and favours features with many split points (and splits credit between correlated features), while permutation importance measures the actual loss in held-out accuracy when a feature is shuffled.")
w()
w("## 6. Validation protocol, tuning and experiment tracking")
w()
w("Protocol: 5-fold CV (shuffle, seed 42) on the training set for every `cv_rmse_*`; `val_rmse` is the RMSE on the 20% ETA validation split for a fit on the other 80%; the test set is touched once. "
  "Tuning: exhaustive grid search (kNN, Ridge, Lasso, ElasticNet) and randomised search with 20 sampled configurations each (random forest, XGBoost). Every candidate is logged.")
w(f"`experiments/experiment_log.csv` has {len(log)} rows; `data_version` = SHA-256 of `data/train.csv` = `{DATA_VERSION}`. Test columns are filled only in the `FINAL` row.")
w()
w(md(runs_summary))
w()
w(f"Chosen model (lowest cross-validated RMSE, test never consulted): **{chosen_name}**, run {chosen_row['run_id']}, params `{chosen_row['params_json']}`; CV RMSE {chosen_row['cv_rmse_mean']:.4f}, validation RMSE {chosen_row['val_rmse']:.4f}.")
w()
w(md(log.loc[log["run_id"] == "FINAL", ["run_id", "model", "val_rmse", "test_rmse", "test_mae", "test_r2"]], 4))
w()
w("## 7. Residual and segment analysis (test set)")
w()
w(f"Residual (actual minus predicted): mean = {res.mean():.3f}, standard deviation = {res.std():.3f} minutes.")
w()
w("RMSE by city:")
w()
w(md(by_city))
w()
w("RMSE by distance band (cut points 2 km and 5 km; rows with missing distance are in their own row):")
w()
w(md(by_band))
w()
w(f"Error spread {'**widens** with distance' if widening else 'does **not** widen with distance in these bands'} (residual SD {by_band['resid_std'].iloc[0]:.2f} / {by_band['resid_std'].iloc[1]:.2f} / {by_band['resid_std'].iloc[2]:.2f} for short / medium / long). "
  f"So the estimate is best shown as a range (for example +/- a few minutes) that is wider for long-distance orders, not as a single exact number.")
w()
w(f"In plain terms: a typical estimate is off by about {F_MAE:.1f} minutes (MAE), and the RMSE is {F_RMSE:.1f} minutes. "
  f"Limitations: the model is least reliable for the '{worst_band['band']}' segment (RMSE {worst_band['rmse']:.2f}) and its errors are highest in {worst_city['city']} (RMSE {worst_city['rmse']:.2f}). "
  f"It was trained on four months of synthetic data and cannot anticipate events it has never seen (festivals, strikes, extreme storms), and it does not use the realised prep time (`prep_time_min`) because that is unknown at estimate time.")
w()
w("## 8. Artefact")
w()
w(f"`models/eta_pipeline.joblib` (saved with `joblib.dump(..., compress=3)`): size = **{size_mb:.3f} MB** (< 25 MB), SHA-256 = `{sha}`. It loads and predicts 5 test rows (asserted equal to the in-memory pipeline).")
w()
w("**Security note:** a joblib/pickle file can execute arbitrary code when loaded, so a model file must never be loaded from an untrusted source.")
with open("reports/partB_eta_model.md", "w") as f:
    f.write("\n".join(L) + "\n")
print(f"Report written: reports/partB_eta_model.md   (total {time.time() - T0:.0f}s)")
