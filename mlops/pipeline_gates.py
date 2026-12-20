"""Release gates (Part E task 3). Each gate returns (passed, reasons); the script exits non-zero on failure.

Run:  PYTHONPATH=. python mlops/pipeline_gates.py
Deliberate failure demo:  PYTHONPATH=. python mlops/pipeline_gates.py --constant-column distance_km

The 5 percent minority-share threshold is a configurable argument (MIN_MINORITY_SHARE) because for a naturally rare
event (about 6.5 percent cancellations here) a fixed high bar would block a perfectly healthy dataset; it is a floor
against a nearly empty positive class, not a demand for balance.
"""
import argparse
import json
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from src.features import CATEGORICAL, NUMERIC, build_features, make_freq_counts

MIN_MINORITY_SHARE = 0.05
EXPECTED_FEATURES = len(NUMERIC) + len(CATEGORICAL)      # columns produced by build_features
RMSE_IMPROVEMENT = 0.30
PR_AUC_MULTIPLE = 2.0


def data_quality_gate(train, cancel_pipe, min_minority=MIN_MINORITY_SHARE):
    reasons, ok = [], True
    feats = build_features(train, make_freq_counts(train))
    # 1. no missing values after the pipeline's imputation
    Xt = cancel_pipe[:-1].transform(train)
    n_nan = int(np.isnan(np.asarray(Xt, dtype=float)).sum())
    if n_nan:
        ok = False
        reasons.append(f"FAIL: {n_nan} missing values remain after the pipeline's imputation")
    else:
        reasons.append("PASS: no missing values after the pipeline's imputation")
    # 2. exact expected feature count
    if feats.shape[1] != EXPECTED_FEATURES:
        ok = False
        reasons.append(f"FAIL: {feats.shape[1]} engineered features, expected exactly {EXPECTED_FEATURES}")
    else:
        reasons.append(f"PASS: {feats.shape[1]} engineered features (expected {EXPECTED_FEATURES})")
    model_in = getattr(cancel_pipe.steps[-1][1], "n_features_in_", Xt.shape[1])
    if Xt.shape[1] != model_in:
        ok = False
        reasons.append(f"FAIL: transformed width {Xt.shape[1]} != model input width {model_in}")
    else:
        reasons.append(f"PASS: transformed width {Xt.shape[1]} equals the model's input width")
    # 3. binary target
    vals = set(pd.Series(train["cancelled"]).dropna().unique().tolist())
    if not vals <= {0, 1} or len(vals) != 2:
        ok = False
        reasons.append(f"FAIL: `cancelled` is not binary (values {sorted(vals)})")
    else:
        reasons.append("PASS: `cancelled` is binary (0 and 1 present)")
    # 4. no constant feature
    const = [c for c in feats.columns if feats[c].nunique(dropna=True) <= 1]
    if const:
        ok = False
        reasons.append(f"FAIL: constant feature column(s): {const}")
    else:
        reasons.append("PASS: no constant feature")
    # 5. minority share
    share = float(train["cancelled"].mean())
    share = min(share, 1 - share)
    if share < min_minority:
        ok = False
        reasons.append(f"FAIL: minority-class share {share:.3f} < {min_minority:.2f}")
    else:
        reasons.append(f"PASS: minority-class share {share:.3f} >= {min_minority:.2f}")
    return ok, reasons


def model_gate(train, test, eta_pipe, cancel_pipe):
    reasons, ok = [], True
    pred = eta_pipe.predict(test)
    rmse = float(np.sqrt(np.mean((test["delivery_time_min"].to_numpy() - pred) ** 2)))
    base = float(np.sqrt(np.mean((test["delivery_time_min"].to_numpy() - train["delivery_time_min"].mean()) ** 2)))
    red = 1 - rmse / base
    if red < RMSE_IMPROVEMENT:
        ok = False
        reasons.append(f"FAIL: ETA RMSE {rmse:.3f} is only {100 * red:.1f}% below baseline {base:.3f} (need >= 30%)")
    else:
        reasons.append(f"PASS: ETA RMSE {rmse:.3f} is {100 * red:.1f}% below baseline {base:.3f} (need >= 30%)")
    proba = cancel_pipe.predict_proba(test)[:, 1]
    if np.isnan(proba).any():
        ok = False
        reasons.append("FAIL: NaN in predicted probabilities")
    else:
        reasons.append("PASS: no NaN in predicted probabilities")
    prauc, rate = float(average_precision_score(test["cancelled"], proba)), float(test["cancelled"].mean())
    if prauc < PR_AUC_MULTIPLE * rate:
        ok = False
        reasons.append(f"FAIL: cancel PR-AUC {prauc:.3f} < 2 x positive rate {rate:.3f}")
    else:
        reasons.append(f"PASS: cancel PR-AUC {prauc:.3f} >= 2 x positive rate ({2 * rate:.3f})")
    return ok, reasons


def output_gate(test, eta_pipe, cancel_pipe, threshold):
    reasons, ok = [], True
    labels = (cancel_pipe.predict_proba(test)[:, 1] >= threshold).astype(int)
    if not set(np.unique(labels)) <= {0, 1}:
        ok = False
        reasons.append("FAIL: cancel-risk labels outside {0, 1}")
    else:
        reasons.append("PASS: cancel-risk labels are only 0 or 1")
    eta = eta_pipe.predict(test)
    if not (eta > 0).all():
        ok = False
        reasons.append(f"FAIL: {int((eta <= 0).sum())} non-positive ETA predictions")
    else:
        reasons.append("PASS: all ETA predictions are positive")
    return ok, reasons


def run_all(train_path="data/train.csv", test_path="data/test.csv", constant_column=None, verbose=True):
    train, test = pd.read_csv(train_path), pd.read_csv(test_path)
    if constant_column:
        train[constant_column] = train[constant_column].iloc[0]       # deliberate defect for the failing demo
        print(f"[demo] column '{constant_column}' forced to a constant in an in-memory copy of the training data")
    eta_pipe = joblib.load("models/eta_pipeline.joblib")
    cancel_pipe = joblib.load("models/cancel_pipeline.joblib")
    thr = json.load(open("models/cancel_threshold.json"))["threshold"]
    results = {"data-quality gate": data_quality_gate(train, cancel_pipe),
               "model gate": model_gate(train, test, eta_pipe, cancel_pipe),
               "output gate": output_gate(test, eta_pipe, cancel_pipe, thr)}
    all_ok = True
    for name, (ok, reasons) in results.items():
        if verbose:
            print(f"== {name}: {'PASS' if ok else 'FAIL'}")
            for r in reasons:
                print("   ", r)
        all_ok &= ok
    if verbose:
        print("ALL GATES PASSED" if all_ok else "RELEASE BLOCKED: at least one gate failed")
    return all_ok, results


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="data/train.csv")
    ap.add_argument("--test", default="data/test.csv")
    ap.add_argument("--constant-column", default=None)
    a = ap.parse_args()
    ok, _ = run_all(a.train, a.test, a.constant_column)
    sys.exit(0 if ok else 1)
