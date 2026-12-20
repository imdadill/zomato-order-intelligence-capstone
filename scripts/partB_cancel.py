"""Part B, Stage 2: cancellation-risk classifier for a rare event.
Run from repo root:  PYTHONPATH=. python scripts/partB_cancel.py
Protocol: no model selection / tuning / threshold choice uses the test set (it is only used to report).
"""
import json
import os
import time

import joblib
import numpy as np
import pandas as pd
import shap
import xgboost as xgb
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score, make_scorer, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text

from src.features import CATEGORICAL, NUMERIC, build_features, make_freq_counts, make_pipeline, make_preprocessor
from src.reporting import md

SEED = 42
np.random.seed(SEED)
T0 = time.time()
TARGET = "cancelled"
COST_FN, COST_FP = 120.0, 15.0          # INR
CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")
y_tr, y_te = train[TARGET].to_numpy(), test[TARGET].to_numpy()
fc = make_freq_counts(train)
L = []


def w(s=""):
    L.append(s)


def prf_from_cm(cm):
    tn, fp, fn, tp = cm.ravel()
    p = tp / (tp + fp) if (tp + fp) else 0.0
    r = tp / (tp + fn) if (tp + fn) else 0.0
    f = 2 * p * r / (p + r) if (p + r) else 0.0
    return p, r, f


def metrics_at(y, proba, thr):
    pred = (proba >= thr).astype(int)
    cm = confusion_matrix(y, pred, labels=[0, 1])
    p, r, f = prf_from_cm(cm)
    tn, fp, fn, tp = cm.ravel()
    cost = (COST_FN * fn + COST_FP * fp) / len(y) * 1000
    return dict(threshold=thr, tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp), precision=p, recall=r, f1=f, cost_per_1000=cost)


def cm_md(cm):
    return md(pd.DataFrame(cm, index=["actual 0 (completed)", "actual 1 (cancelled)"], columns=["pred 0", "pred 1"]).reset_index().rename(columns={"index": ""}))


# ------------------------------------------------------------------ task 9: framing and imbalance diagnostics
pos_tr, pos_te = int(y_tr.sum()), int(y_te.sum())
rate_tr, rate_te = y_tr.mean(), y_te.mean()
dummy = DummyClassifier(strategy="most_frequent").fit(train, y_tr)
dummy_acc = float((dummy.predict(test) == y_te).mean())
noskill_pr = float(rate_te)
print(f"Train: {len(train)} orders, {pos_tr} cancelled ({100 * rate_tr:.2f}%); test: {len(test)} orders, {pos_te} cancelled ({100 * rate_te:.2f}%)")
print(f"'Never cancelled' dummy accuracy (test) = {dummy_acc:.4f}; no-skill PR-AUC = positive rate = {noskill_pr:.4f}")

w("# Part B, Stage 2: Cancellation-risk classifier")
w()
w("Produced by `scripts/partB_cancel.py`. Business costs: a missed cancellation (false negative) costs INR 120; a flag on an order that would have completed (false positive) costs INR 15. "
  "No selection, tuning or threshold choice uses the test set.")
w()
w("## 9. Framing and imbalance diagnostics")
w()
w("Positive class = `cancelled == 1` (the order gets cancelled).")
w()
w(md(pd.DataFrame({"set": ["train", "test"], "orders": [len(train), len(test)], "cancelled (1)": [pos_tr, pos_te],
                   "completed (0)": [len(train) - pos_tr, len(test) - pos_te], "positive rate": [rate_tr, rate_te]})))
w()
w(f"A dummy that always predicts 'never cancelled' scores accuracy **{dummy_acc:.4f}** on the test set, and a no-skill classifier has a precision-recall AUC equal to the positive rate, **{noskill_pr:.4f}**.")
w()
w("Accuracy is a poor headline metric because 93 to 94 percent of orders are never cancelled, so a model that catches no cancellation at all still looks excellent. ROC-AUC is also flattering for a rare class because the false-positive rate divides by the huge number of negatives, "
  "so many false alarms barely move it; the precision-recall AUC looks only at the positive class (how many flagged orders are real and how many real ones are found), and its no-skill level is the positive rate, so any gain is visible.")
w()

# ------------------------------------------------------------------ task 10: leakage audit
LEAK = ["refund_issued", "delivery_time_min"]


def leak_frame(df):
    f = build_features(df, fc)
    for c in LEAK:
        f[c] = df[c].to_numpy()
    return f


leak_pipe = Pipeline([
    ("features", FunctionTransformer(leak_frame)),
    ("prep", ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), NUMERIC + LEAK),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("ohe", OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False))]), CATEGORICAL)])),
    ("model", LogisticRegression(max_iter=2000))]).fit(train, y_tr)
leak_auc = float(roc_auc_score(y_te, leak_pipe.predict_proba(test)[:, 1]))
print(f"Leakage demo: LR WITH refund_issued + delivery_time_min -> test ROC-AUC = {leak_auc:.4f}")
w("## 10. Leakage audit with evidence")
w()
w(f"A plain logistic regression trained **with** `refund_issued` and `delivery_time_min` as features reaches a test ROC-AUC of **{leak_auc:.4f}** (reporting figure). That is unrealistically high: "
  "`refund_issued` is recorded after the outcome (it equals 1 for every cancelled order by construction), and `delivery_time_min` is only known after delivery (for a cancelled order it is not a real delivery). "
  "Neither exists at order time, so both are removed and everything below uses the leak-free feature set of Stage 1.")
w()
w("Leakage register (additions for order-time prediction; the Stage 1 register still applies):")
w()
w(md(pd.DataFrame([
    ("refund_issued", "excluded", "set after the order outcome; equals 1 for every cancellation (target leakage)"),
    ("delivery_time_min", "excluded", "realised only after delivery; not available when risk must be scored"),
    ("cancelled", "target", "the label being predicted"),
    ("prep_time_min", "excluded", "realised kitchen time is unknown at order time (same decision as Stage 1); restaurant `avg_prep_min` is used instead"),
    ("rider_load", "kept", "known to dispatch when the order is scored (same decision as Stage 1)"),
    ("order_id, customer_id, is_value_outlier", "excluded", "identifier / derived flag, no order-time signal"),
], columns=["column", "decision", "reason"])))
w()

# ------------------------------------------------------------------ task 11: logistic regression
lr_def = make_pipeline(LogisticRegression(max_iter=2000), fc, True).fit(train, y_tr)
p_def = lr_def.predict_proba(test)[:, 1]
cm_def = confusion_matrix(y_te, (p_def >= 0.5).astype(int), labels=[0, 1])
pr_d, rc_d, f1_d = prf_from_cm(cm_def)
pred_def = (p_def >= 0.5).astype(int)
assert np.isclose(pr_d, precision_score(y_te, pred_def, zero_division=0)) and np.isclose(rc_d, recall_score(y_te, pred_def, zero_division=0)) \
    and np.isclose(f1_d, f1_score(y_te, pred_def, zero_division=0))
print("Hand-computed precision/recall/F1 equal the library values (default LR):", round(pr_d, 4), round(rc_d, 4), round(f1_d, 4))

lr_bal = make_pipeline(LogisticRegression(max_iter=2000, class_weight="balanced"), fc, True).fit(train, y_tr)
p_bal = lr_bal.predict_proba(test)[:, 1]
pred_bal = (p_bal >= 0.5).astype(int)
cm_bal = confusion_matrix(y_te, pred_bal, labels=[0, 1])
pr_b, rc_b, f1_b = prf_from_cm(cm_bal)
assert np.isclose(pr_b, precision_score(y_te, pred_bal)) and np.isclose(rc_b, recall_score(y_te, pred_bal)) and np.isclose(f1_b, f1_score(y_te, pred_bal))
print("Hand-computed precision/recall/F1 equal the library values (balanced LR):", round(pr_b, 4), round(rc_b, 4), round(f1_b, 4))
idx5 = np.argsort(-p_def)[:5]
five = pd.DataFrame({"order_id": test.loc[idx5, "order_id"].to_numpy(), "actual": y_te[idx5],
                     "predicted class (0.5)": pred_def[idx5], "predicted probability": p_def[idx5]})
w("## 11. Logistic regression")
w()
w("Default settings, threshold 0.5 (test set):")
w()
w(cm_md(cm_def))
w()
w(f"Precision = {pr_d:.4f}, recall = {rc_d:.4f}, F1 = {f1_d:.4f}. Computed by hand from the confusion-matrix cells and asserted equal to the scikit-learn values.")
w()
w("Class predictions versus predicted probabilities for the five test orders with the highest predicted risk: the model gives a probability, and the 0.5 cut-off turns it into a class, which hides how much risk is present.")
w()
w(md(five))
w()
w("With class weights inversely proportional to class frequency (`class_weight=\"balanced\"`), threshold 0.5:")
w()
w(cm_md(cm_bal))
w()
w(f"Precision = {pr_b:.4f}, recall = {rc_b:.4f}, F1 = {f1_b:.4f} (hand-computed values asserted equal to the library's). Weighting trades precision for much higher recall.")
w()

# ------------------------------------------------------------------ task 12: five approaches, resampling inside the CV loop
ratio = float((y_tr == 0).sum() / (y_tr == 1).sum())
imb_smote = ImbPipeline([
    ("features", FunctionTransformer(build_features, kw_args={"freq_counts": fc})),
    ("prep", make_preprocessor(True)),
    ("smote", SMOTE(random_state=SEED)),
    ("model", LogisticRegression(max_iter=2000))])
approaches = {
    "(a) LR default": make_pipeline(LogisticRegression(max_iter=2000), fc, True),
    "(b) LR class weights": make_pipeline(LogisticRegression(max_iter=2000, class_weight="balanced"), fc, True),
    "(c) LR + SMOTE (inside folds)": imb_smote,
    "(d) RF class weights": make_pipeline(RandomForestClassifier(n_estimators=200, min_samples_leaf=10, class_weight="balanced_subsample",
                                                                  n_jobs=2, random_state=SEED), fc, False),
    "(e) XGBoost scale_pos_weight": make_pipeline(xgb.XGBClassifier(n_estimators=200, max_depth=3, learning_rate=0.05, subsample=0.8,
                                                                     colsample_bytree=0.8, scale_pos_weight=ratio, eval_metric="logloss",
                                                                     random_state=SEED, n_jobs=2, tree_method="hist"), fc, False),
}
scoring = {"precision": make_scorer(precision_score, zero_division=0), "recall": make_scorer(recall_score, zero_division=0),
           "f1": make_scorer(f1_score, zero_division=0), "pr_auc": "average_precision", "roc_auc": "roc_auc"}
rows = []
for name, pipe in approaches.items():
    r = cross_validate(clone(pipe), train, y_tr, cv=CV, scoring=scoring, n_jobs=1)
    rows.append(dict(approach=name, precision=r["test_precision"].mean(), recall=r["test_recall"].mean(), f1=r["test_f1"].mean(),
                     pr_auc=r["test_pr_auc"].mean(), pr_auc_std=r["test_pr_auc"].std(), roc_auc=r["test_roc_auc"].mean()))
    print(f"  CV {name}: PR-AUC {rows[-1]['pr_auc']:.4f} +/- {rows[-1]['pr_auc_std']:.4f}, ROC {rows[-1]['roc_auc']:.4f}, "
          f"P {rows[-1]['precision']:.3f} R {rows[-1]['recall']:.3f} F1 {rows[-1]['f1']:.3f}  ({time.time() - T0:.0f}s)")
cvt = pd.DataFrame(rows)
best_i = int(cvt["pr_auc"].idxmax())
best_name = cvt.loc[best_i, "approach"]
srt = cvt.sort_values("pr_auc", ascending=False).reset_index(drop=True)
gap = float(srt.loc[0, "pr_auc"] - srt.loc[1, "pr_auc"])
near_tie = gap < float(srt.loc[0, "pr_auc_std"])
print(f"BEST by mean CV PR-AUC: {best_name}; gap to runner-up ({srt.loc[1, 'approach']}) = {gap:.4f}; fold SD of best = {srt.loc[0, 'pr_auc_std']:.4f}; near-tie = {near_tie}")
w("## 12. Resampling inside the validation loop")
w()
w("Stratified 5-fold cross-validation on the training set (`shuffle=True`, `random_state=42`), the same folds for every approach. "
  "SMOTE is applied only inside each training fold through an `imblearn.pipeline.Pipeline` (the validation fold and the test set are never oversampled). Its structure:")
w()
w("```")
w("ImbPipeline([('features', FunctionTransformer(build_features, kw_args={'freq_counts': ...})),")
w("              ('prep', make_preprocessor(linear=True)),")
w("              ('smote', SMOTE(random_state=42)),     # runs ONLY on the training part of each fold")
w("              ('model', LogisticRegression(max_iter=2000))])")
w("```")
w()
w(f"XGBoost uses `scale_pos_weight = {ratio:.3f}` (negatives / positives of the training labels). Note: SMOTE interpolates the one-hot dummy columns, so synthetic rows have fractional dummies; this is a known limitation of plain SMOTE with categorical data.")
w()
w(md(cvt.rename(columns={"pr_auc": "PR-AUC (mean)", "pr_auc_std": "PR-AUC (fold SD)", "roc_auc": "ROC-AUC (mean)"})))
w()
w(f"Best by mean cross-validated precision-recall AUC: **{best_name}** ({cvt.loc[best_i, 'pr_auc']:.4f}). "
  + (f"The gap to the runner-up ({srt.loc[1, 'approach']}, {srt.loc[1, 'pr_auc']:.4f}) is {gap:.4f}, smaller than one fold standard deviation ({srt.loc[0, 'pr_auc_std']:.4f}), so this is a **near-tie**; I still pick by the stated criterion."
     if near_tie else f"The gap to the runner-up ({srt.loc[1, 'approach']}) is {gap:.4f}, larger than one fold standard deviation ({srt.loc[0, 'pr_auc_std']:.4f}), so it is a clear winner."))
w()

# ------------------------------------------------------------------ task 13: decision tree and pruning
pre_t = make_pipeline("passthrough", fc, False)[:-1].fit(train, y_tr)
Xtr_t, Xte_t = pre_t.transform(train), pre_t.transform(test)
fnames = [n.split("__", 1)[1] for n in pre_t.named_steps["prep"].get_feature_names_out()]
full_tree = DecisionTreeClassifier(criterion="gini", random_state=SEED).fit(Xtr_t, y_tr)
pr_tr_full = float(average_precision_score(y_tr, full_tree.predict_proba(Xtr_t)[:, 1]))
pr_te_full = float(average_precision_score(y_te, full_tree.predict_proba(Xte_t)[:, 1]))
gs = GridSearchCV(DecisionTreeClassifier(criterion="gini", random_state=SEED),
                  {"max_depth": [2, 3, 4], "min_samples_leaf": [50, 100, 200]}, cv=CV, scoring="average_precision").fit(Xtr_t, y_tr)
pruned = gs.best_estimator_
pr_tr_pr = float(average_precision_score(y_tr, pruned.predict_proba(Xtr_t)[:, 1]))
pr_te_pr = float(average_precision_score(y_te, pruned.predict_proba(Xte_t)[:, 1]))
p1 = y_tr.mean()
gini_hand = 1 - (p1 ** 2 + (1 - p1) ** 2)
assert abs(gini_hand - pruned.tree_.impurity[0]) < 1e-9 and abs(gini_hand - full_tree.tree_.impurity[0]) < 1e-9
print(f"Root Gini by hand = {gini_hand:.10f}; library = {pruned.tree_.impurity[0]:.10f} (assert < 1e-9 passed)")
print(f"Tree full depth {full_tree.get_depth()}: PR-AUC train {pr_tr_full:.4f} / test {pr_te_full:.4f} | pruned {gs.best_params_}: train {pr_tr_pr:.4f} / test {pr_te_pr:.4f}")
w("## 13. Interpretable tree and pruning")
w()
w(md(pd.DataFrame({"tree": [f"unpruned (depth {full_tree.get_depth()}, {full_tree.get_n_leaves()} leaves)", f"pruned {gs.best_params_} ({pruned.get_n_leaves()} leaves)"],
                   "train PR-AUC": [pr_tr_full, pr_tr_pr], "test PR-AUC": [pr_te_full, pr_te_pr],
                   "train - test gap": [pr_tr_full - pr_te_full, pr_tr_pr - pr_te_pr]})))
w()
w(f"The unpruned tree memorises the training data (train PR-AUC {pr_tr_full:.3f}) but generalises poorly (test {pr_te_full:.3f}); pruning (chosen by 5-fold CV PR-AUC over depth 2 to 4 and minimum leaf size 50, 100, 200) "
  f"shrinks the gap from {pr_tr_full - pr_te_full:.3f} to {pr_tr_pr - pr_te_pr:.3f}.")
w()
w(f"Root-node Gini impurity by hand: 1 - (p0^2 + p1^2) = **{gini_hand:.10f}**, equal to the library value {pruned.tree_.impurity[0]:.10f} (asserted to within 1e-9).")
w()
w("Rules of the pruned tree (depth <= 4):")
w()
w("```")
w(export_text(pruned, feature_names=fnames, max_depth=4))
w("```")
w()

# ------------------------------------------------------------------ task 14: threshold tuning by business cost
chosen_pipe = approaches[best_name]
oof = cross_val_predict(clone(chosen_pipe), train, y_tr, cv=CV, method="predict_proba", n_jobs=1)[:, 1]
grid = np.round(np.arange(0.05, 0.9501, 0.01), 2)
sweep = pd.DataFrame([metrics_at(y_tr, oof, t) for t in grid])
best_thr = float(sweep.loc[sweep["cost_per_1000"].idxmin(), "threshold"])   # idxmin -> lowest threshold on ties
chosen_full = clone(chosen_pipe).fit(train, y_tr)
p_test = chosen_full.predict_proba(test)[:, 1]
m_thr, m_05 = metrics_at(y_te, p_test, best_thr), metrics_at(y_te, p_test, 0.5)
pr_auc_test_chosen = float(average_precision_score(y_te, p_test))
roc_auc_test_chosen = float(roc_auc_score(y_te, p_test))
print(f"Chosen model: {best_name}; threshold from training out-of-fold cost sweep = {best_thr:.2f} "
      f"(OOF cost {sweep['cost_per_1000'].min():.1f} INR/1000)")
print(f"TEST @ {best_thr:.2f}: cost {m_thr['cost_per_1000']:.1f} INR/1000, recall {m_thr['recall']:.3f}, precision {m_thr['precision']:.3f}, "
      f"TP/FP/FN/TN = {m_thr['tp']}/{m_thr['fp']}/{m_thr['fn']}/{m_thr['tn']}")
print(f"TEST @ 0.50: cost {m_05['cost_per_1000']:.1f} INR/1000, recall {m_05['recall']:.3f}, precision {m_05['precision']:.3f}")
os.makedirs("models", exist_ok=True)
json.dump({"threshold": best_thr, "model": best_name, "cost_fn_inr": COST_FN, "cost_fp_inr": COST_FP,
           "chosen_on": "training out-of-fold predictions (5-fold stratified, seed 42)",
           "oof_cost_inr_per_1000_orders": float(sweep["cost_per_1000"].min())}, open("models/cancel_threshold.json", "w"), indent=1)
w("## 14. Threshold tuning by business cost")
w()
w(f"Chosen model (task 12): **{best_name}**. Out-of-fold predicted probabilities on the training set (5-fold stratified, seed 42) were swept from 0.05 to 0.95 in steps of 0.01. "
  f"Expected cost = (120 x FN + 15 x FP) / orders x 1000, in INR per 1,000 orders. The lowest-cost threshold (lowest value on ties) is **{best_thr:.2f}**, saved in `models/cancel_threshold.json`. "
  "(For a well-calibrated model the theoretical optimum is 15 / (120 + 15) = 0.111.)")
w()
w("Cost sweep (every 5th step shown; the full sweep is computed in the script):")
w()
w(md(sweep.iloc[::5][["threshold", "tp", "fp", "fn", "precision", "recall", "cost_per_1000"]]))
w()
w(f"Test set with the **fixed** threshold {best_thr:.2f} (not tuned on the test set) versus the default 0.5:")
w()
w(md(pd.DataFrame([{"threshold": best_thr, **{k: m_thr[k] for k in ["cost_per_1000", "recall", "precision", "tp", "fp", "fn", "tn"]}},
                   {"threshold": 0.5, **{k: m_05[k] for k in ["cost_per_1000", "recall", "precision", "tp", "fp", "fn", "tn"]}}])
         .rename(columns={"cost_per_1000": "cost INR / 1000 orders"})))
w()
w(f"Test PR-AUC of the chosen model = {pr_auc_test_chosen:.4f} (no-skill {noskill_pr:.4f}); ROC-AUC = {roc_auc_test_chosen:.4f}.")
w()
w("Confusion matrix on the test set at the chosen threshold:")
w()
w(cm_md(np.array([[m_thr["tn"], m_thr["fp"]], [m_thr["fn"], m_thr["tp"]]])))
w()
w("Confusion matrix on the test set at 0.5:")
w()
w(cm_md(np.array([[m_05["tn"], m_05["fp"]], [m_05["fn"], m_05["tp"]]])))
w()

# ------------------------------------------------------------------ task 15: SHAP on the tree model (XGBoost)
xgb_pipe = clone(approaches["(e) XGBoost scale_pos_weight"]).fit(train, y_tr)
xmodel = xgb_pipe.named_steps["model"]
Xte_x = xgb_pipe[:-1].transform(test)
xnames = [n.split("__", 1)[1] for n in xgb_pipe.named_steps["prep"].get_feature_names_out()]
expl = shap.TreeExplainer(xmodel)
sv = np.asarray(expl.shap_values(Xte_x))
base = float(np.ravel(expl.expected_value)[0])
margin = xmodel.predict(Xte_x, output_margin=True)
proba_x = xmodel.predict_proba(Xte_x)[:, 1]
glob = pd.Series(np.abs(sv).mean(axis=0), index=xnames).sort_values(ascending=False).head(5)
order = np.argsort(proba_x)
pick = {"highest predicted risk": int(order[-1]), "near the median": int(order[len(order) // 2]), "lowest predicted risk": int(order[0])}
w("## 15. Explanation with SHAP (XGBoost, tree explainer)")
w()
w("Global importance: the five features with the highest mean absolute SHAP value on the test set (log-odds units):")
w()
w(md(pd.DataFrame({"rank": range(1, 6), "feature": glob.index, "mean |SHAP|": glob.values})))
w()
w("Three test orders; base value + sum of SHAP values is asserted equal to the model's raw output (log-odds margin, `predict(X, output_margin=True)`) to within 1e-4:")
w()
for label, i in pick.items():
    total = base + sv[i].sum()
    assert abs(total - margin[i]) < 1e-4, "SHAP additivity failed"
    top = pd.Series(sv[i], index=xnames).reindex(pd.Series(sv[i], index=xnames).abs().sort_values(ascending=False).index).head(3)
    print(f"SHAP order {test.loc[i, 'order_id']} ({label}): base {base:.4f} + sum {sv[i].sum():.4f} = {total:.4f} vs margin {margin[i]:.4f} OK")
    w(f"**Order {test.loc[i, 'order_id']} ({label})**: predicted cancellation probability {proba_x[i]:.3f}; base value {base:.4f}; sum of SHAP {sv[i].sum():.4f}; "
      f"base + sum = {total:.4f} = raw margin {margin[i]:.4f}.")
    w()
    w(md(pd.DataFrame({"top feature": top.index, "SHAP contribution": top.values,
                       "direction": ["raises risk" if v > 0 else "lowers risk" for v in top.values]})))
    w()
    f1n, f2n = top.index[0], top.index[1]
    sentence = (f"Operations view: this order's cancellation risk is {proba_x[i] * 100:.1f}%, driven mainly by `{f1n}` ({'up' if top.iloc[0] > 0 else 'down'}) "
                f"and `{f2n}` ({'up' if top.iloc[1] > 0 else 'down'}), so " +
                ("it deserves a proactive confirmation." if proba_x[i] >= best_thr else "no extra action is needed."))
    w(sentence)
    w()

# ------------------------------------------------------------------ task 16: save final pipeline
joblib.dump(chosen_full, "models/cancel_pipeline.joblib", compress=3)
size_mb = os.path.getsize("models/cancel_pipeline.joblib") / 1e6
assert size_mb < 25
back = joblib.load("models/cancel_pipeline.joblib")
assert np.allclose(back.predict_proba(test.head(5))[:, 1], chosen_full.predict_proba(test.head(5))[:, 1])
first_step = back.steps[0][0]
assert first_step == "features"
print(f"models/cancel_pipeline.joblib saved ({size_mb:.3f} MB); first step = '{first_step}' (build_features); models/cancel_threshold.json saved")
w("## 16. Artefacts")
w()
w(f"`models/cancel_pipeline.joblib` = fitted **{best_name}** pipeline (`build_features` is its first step, then preprocessing, then the model), size {size_mb:.3f} MB. "
  f"`models/cancel_threshold.json` holds the threshold {best_thr:.2f}. Serving rule: flag when `predict_proba[:, 1] >= threshold`. As with every model file, never load one from an untrusted source.")
with open("reports/partB_cancel_risk.md", "w") as f:
    f.write("\n".join(L) + "\n")
print(f"Report written: reports/partB_cancel_risk.md   (total {time.time() - T0:.0f}s)")
