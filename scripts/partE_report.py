"""Part E: drift, fairness, privacy, human-oversight bands, model cards, decision records and the Part E report.
Run from repo root (after scripts/partE_verify.py):  PYTHONPATH=. python scripts/partE_report.py
"""
import contextlib
import io
import json
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from mlops import drift
from mlops.pipeline_gates import run_all
from src.reporting import md

SEED = 42
np.random.seed(SEED)
COST_FN, COST_FP = 120.0, 15.0
os.makedirs("docs", exist_ok=True)

train, test = pd.read_csv("data/train.csv"), pd.read_csv("data/test.csv")
eta_pipe = joblib.load("models/eta_pipeline.joblib")
cancel_pipe = joblib.load("models/cancel_pipeline.joblib")
cfg = json.load(open("models/cancel_threshold.json"))
THR = float(cfg["threshold"])
L = []


def w(s=""):
    L.append(s)


# ------------------------------------------------------------------ gates (embedded verbatim)
def capture(**kw):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        ok, _ = run_all(**kw)
    return ok, buf.getvalue()


ok_pass, out_pass = capture()
ok_fail, out_fail = capture(constant_column="distance_km")
assert ok_pass and not ok_fail

# ------------------------------------------------------------------ drift
d_unshift = drift.compare(train, test)
shifted, n_heavy_before, n_relabel, n_target = drift.shifted_copy(test)
d_shift = drift.compare(train, shifted)
assert (d_unshift["PSI"] <= 0.2).all()
assert d_shift.loc[d_shift["feature"] == "distance_km", "PSI"].iloc[0] > 0.2
print("Drift: unshifted max PSI", round(float(d_unshift["PSI"].max()), 4), "| shifted distance_km PSI",
      round(float(d_shift.loc[d_shift['feature'] == 'distance_km', 'PSI'].iloc[0]), 3),
      "| weather PSI", round(float(d_shift.iloc[-1]['PSI']), 3))

# ------------------------------------------------------------------ fairness by city (chosen threshold, test set)
proba = cancel_pipe.predict_proba(test)[:, 1]
test = test.assign(proba=proba, flag=(proba >= THR).astype(int))
rows = []
for city, g in test.groupby("city"):
    y, f = g["cancelled"].to_numpy(), g["flag"].to_numpy()
    tp, fp = int(((f == 1) & (y == 1)).sum()), int(((f == 1) & (y == 0)).sum())
    pos, neg = int((y == 1).sum()), int((y == 0).sum())
    rows.append({"city": city, "orders": len(g), "actual cancellations": pos, "selection rate": f.mean(),
                 "TPR": tp / pos if pos else np.nan, "FPR": fp / neg if neg else np.nan, "precision": tp / (tp + fp) if (tp + fp) else 0.0})
fair = pd.DataFrame(rows)
dp_diff = float(fair["selection rate"].max() - fair["selection rate"].min())
eo_diff = float(fair["TPR"].max() - fair["TPR"].min())
sel_ratio = float(fair["selection rate"].min() / fair["selection rate"].max())
print(f"Fairness: DP diff {dp_diff:.3f}, EO diff {eo_diff:.3f}, selection ratio {sel_ratio:.3f}")

# ------------------------------------------------------------------ oversight bands from the Part B cost sweep
CV = StratifiedKFold(5, shuffle=True, random_state=SEED)
oof = cross_val_predict(clone(cancel_pipe), train, train["cancelled"].to_numpy(), cv=CV, method="predict_proba", n_jobs=1)[:, 1]
ytr = train["cancelled"].to_numpy()
t_mid = THR
t_high = None
for t in np.round(np.arange(0.05, 0.96, 0.01), 2):
    sel = oof >= t
    if sel.sum() >= 30 and ytr[sel].mean() >= 0.5:
        t_high = float(t)
        break
if t_high is None or t_high <= t_mid:
    t_high = float(np.round(min(0.95, t_mid + 0.15), 2))
MSG_COST, CALL_COST = 3.0, 15.0     # message cost is an ASSUMPTION; INR 15 is the brief's confirmation-call cost
band = np.where(proba < t_mid, "low", np.where(proba < t_high, "mid", "high"))
n = len(test)
bands = []
for name, label, action, unit in [("low", f"p < {t_mid:.2f}", "no action", 0.0),
                                  ("mid", f"{t_mid:.2f} <= p < {t_high:.2f}", "proactive confirmation message", MSG_COST),
                                  ("high", f"p >= {t_high:.2f}", "human support call", CALL_COST)]:
    m = band == name
    canc = int(test.loc[m, "cancelled"].sum())
    bands.append({"band": label, "action": action, "orders per 1,000": 1000 * m.sum() / n,
                  "expected cancellations per 1,000": 1000 * canc / n,
                  "action cost INR per 1,000 orders": 1000 * m.sum() / n * unit,
                  "missed-cancellation cost INR per 1,000 (if no action)": 1000 * canc / n * COST_FN})
bands_df = pd.DataFrame(bands)

# ------------------------------------------------------------------ privacy classification of every column
DI, QI, NI = "direct identifier", "quasi-identifier", "non-identifying"
priv = {
    "orders.csv": {"order_id": (DI, "record key that links to one person's order"), "customer_id": (DI, "stable pseudonymous id of a person"),
                   "restaurant_id": (NI, "business entity, not a person"), "order_ts": (QI, "exact time narrows who could have ordered"),
                   "city": (QI, "location attribute usable in linkage"), "items": (NI, "basket size, weak signal"),
                   "order_value_inr": (QI, "extreme baskets are rare enough to single someone out"), "distance_km": (QI, "proxy for the customer's location"),
                   "prep_time_min": (NI, "kitchen measurement"), "rider_load": (NI, "operational measurement"), "weather": (NI, "public environmental fact"),
                   "payment_mode": (NI, "coarse category"), "promo_used": (NI, "binary flag"), "delivery_time_min": (NI, "operational outcome"),
                   "cancelled": (NI, "operational outcome"), "refund_issued": (NI, "operational outcome")},
    "restaurants.csv": {c: (NI, "business attribute") for c in ["restaurant_id", "cuisine", "rating", "avg_prep_min", "price_tier"]},
    "customers.csv": {"customer_id": (DI, "stable pseudonymous id of a person"), "city": (QI, "location attribute"),
                      "monthly_orders": (QI, "behavioural pattern that can re-identify in combination"),
                      "avg_order_value_inr": (QI, "behavioural pattern"), "promo_share": (QI, "behavioural pattern"),
                      "late_night_share": (QI, "behavioural pattern revealing routines")},
    "interactions.csv": {"user_id": (DI, "id of a person in the rating panel"), "restaurant_id": (NI, "business entity"),
                         "rating": (QI, "a person's set of ratings is a re-identifiable taste profile")},
    "tickets.csv": {"ticket_id": (DI, "record key"), "text": (DI, "free text can contain names, phone numbers or addresses"), "category": (NI, "label")},
    "anomaly_truth.csv": {"order_id": (DI, "record key of an order")},
    "help_center.json": {"doc_id": (NI, "policy identifier"), "text": (NI, "public policy text")},
    "golden_set.json": {"question": (NI, "synthetic test question"), "expected_doc_id": (NI, "policy identifier")},
}
prows = []
for fname, cols in priv.items():
    path = f"data/{fname}"
    actual = list(pd.read_csv(path, nrows=1).columns) if fname.endswith(".csv") else list(json.load(open(path))[0].keys())
    assert set(actual) == set(cols), f"{fname}: classification does not cover exactly {actual}"
    for c in actual:
        prows.append({"file": fname, "column / key": c, "class": cols[c][0], "reason": cols[c][1]})
priv_df = pd.DataFrame(prows)

# ------------------------------------------------------------------ metrics for model cards
log = pd.read_csv("experiments/experiment_log.csv")
final = log[log["run_id"] == "FINAL"].iloc[0]
eta_pred = eta_pipe.predict(test)
res = test["delivery_time_min"].to_numpy() - eta_pred
tc = test.assign(res=res)
eta_city = tc.groupby("city")["res"].apply(lambda s: float(np.sqrt((s ** 2).mean()))).rename("RMSE (min)").reset_index()
bands_eta = pd.cut(tc["distance_km"], [0, 2, 5, np.inf], labels=["short (<2 km)", "medium (2 to <5 km)", "long (>=5 km)"], right=False)
eta_band = tc.groupby(bands_eta, observed=True)["res"].apply(lambda s: float(np.sqrt((s ** 2).mean()))).rename("RMSE (min)").reset_index()
eta_band.columns = ["distance band", "RMSE (min)"]
prauc = float(average_precision_score(test["cancelled"], proba))
yt, ft = test["cancelled"].to_numpy(), test["flag"].to_numpy()
fn, fp = int(((ft == 0) & (yt == 1)).sum()), int(((ft == 1) & (yt == 0)).sum())
cost = (COST_FN * fn + COST_FP * fp) / len(test) * 1000
tp = int(((ft == 1) & (yt == 1)).sum())
prec, rec = tp / max(tp + fp, 1), tp / max(tp + fn, 1)


def card_eta():
    return "\n".join([
        "# Model card: ETA (delivery-time) regression", "",
        "## Intended use", "Show a customer a delivery-time estimate at order time. Not intended for rider payment, performance management or any decision about individuals.", "",
        "## Model", f"`models/eta_pipeline.joblib`: scikit-learn pipeline (`build_features` -> imputation/scaling/one-hot -> `{final['model']}`), params `{final['params_json']}`.", "",
        "## Training data", f"`data/train.csv` ({len(train):,} synthetic orders, Jan to Apr 2026, five cities). Features known at order time only; `prep_time_min`, `cancelled`, `refund_issued` excluded (leakage register in `reports/partB_eta_model.md`).", "",
        "## Metrics", f"Test RMSE {final['test_rmse']:.3f} min, MAE {final['test_mae']:.3f} min, R-squared {final['test_r2']:.3f} (baseline RMSE 14.75, a reduction of {100 * (1 - final['test_rmse'] / 14.7496):.1f}%).", "",
        "By city (test RMSE):", "", md(eta_city), "", "By distance band:", "", md(eta_band), "",
        "## Limitations", "Trained on synthetic data; errors are larger for long distances and for orders with a missing distance (imputed with the training median, test RMSE about 14 min); no knowledge of events outside the data (festivals, strikes).", "",
        "## Ethical considerations", "The estimate affects customer expectations and, indirectly, rider workload. It uses no personal attributes. Show it as a range for long distances rather than a promise, and review per-city error regularly.", ""])


def card_cancel():
    return "\n".join([
        "# Model card: cancellation-risk classifier", "",
        "## Intended use", "Score an order at placement so operations can confirm shaky orders proactively. A flag triggers a confirmation message or call; it must never be used to refuse service or penalise a customer.", "",
        "## Model", f"`models/cancel_pipeline.joblib` ({cfg['model']}), decision threshold {THR:.2f} from `models/cancel_threshold.json`, chosen on training out-of-fold predictions by business cost (INR 120 per missed cancellation, INR 15 per unnecessary flag).", "",
        "## Training data", f"`data/train.csv` ({len(train):,} synthetic orders, {100 * train['cancelled'].mean():.2f}% cancelled). Leak-free feature set: `refund_issued`, `delivery_time_min`, `prep_time_min` excluded.", "",
        "## Metrics (test set)", f"PR-AUC {prauc:.3f} (no-skill {test['cancelled'].mean():.3f}); at threshold {THR:.2f}: precision {prec:.3f}, recall {rec:.3f}, cost INR {cost:.0f} per 1,000 orders.", "",
        "By city at the chosen threshold:", "", md(fair), "",
        "## Limitations", "Low precision (most flags are false alarms) because the signal is weak and the event is rare; probabilities are not calibrated because of class weighting; per-city positive counts are small (about 20 to 40), so city comparisons are noisy; trained on synthetic data.", "",
        "## Ethical considerations", "The model uses city, payment mode and order attributes, not personal traits, but city can act as a proxy for socio-economic factors. Fairness gaps are reported in `reports/partE_serving_and_responsible_ai.md`; the action on a flag is deliberately mild (a confirmation message).", ""])


open("docs/model_card_eta.md", "w").write(card_eta())
open("docs/model_card_cancel_risk.md", "w").write(card_cancel())

decisions = f"""# Decision records and risk register

## DR-1: Exclude `prep_time_min` from the ETA and cancellation features
- **Context:** realised kitchen time is the strongest operational signal, but it is only observed after the restaurant cooks the order, i.e. after the estimate is shown.
- **Decision:** exclude it and use the restaurant's historical `avg_prep_min` instead; keep `rider_load`, which dispatch knows when scoring.
- **Consequence:** slightly higher error than an oracle that knows the true prep time, but training and serving use the same information, so there is no hidden leakage. The API therefore does not ask for `prep_time_min`.

## DR-2: Choose the cancellation threshold by business cost on out-of-fold predictions
- **Context:** accuracy is meaningless at a 6.5 percent positive rate, and a missed cancellation (INR 120) costs eight times an unnecessary flag (INR 15).
- **Decision:** sweep 0.05 to 0.95 on training out-of-fold probabilities, pick the lowest expected cost ({THR:.2f}), freeze it in `models/cancel_threshold.json`.
- **Consequence:** the test set is never used for the choice; the threshold is high because the class-weighted model inflates probabilities, so it must be re-derived whenever the model is retrained.

## DR-3: One saved pipeline per model, with `build_features` as its first step
- **Context:** training-serving skew is a common production failure.
- **Decision:** both pipelines embed `build_features` (with the training restaurant counts) via `FunctionTransformer`; the API only calls `pipeline.predict`.
- **Consequence:** API and offline predictions agree to floating-point precision (asserted in `tests/api_checks.py`); the price is that the API needs the `src` package on the path.

## DR-4: Store no personal identifiers in prediction logs
- **Context:** logs are useful for monitoring but spread widely and live long.
- **Decision:** log only timestamp, model version, endpoint, prediction, confidence and latency; never the request body or identifiers.
- **Consequence:** individual predictions cannot be traced to a customer, which limits debugging; monitoring relies on aggregates and drift statistics instead.

## Risk register
| Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|
| Input drift (for example longer distances, more heavy rain) | medium | high | PSI and KS monitoring in `mlops/drift.py`; retrain when PSI > 0.2 |
| Poor precision causes alert fatigue for operations | high | medium | threshold by cost; mild action band for the middle risk range |
| Unequal flag rates across cities | medium | medium | fairness table per release; consider per-city thresholds |
| Prompt injection or unsafe content in the support assistant | medium | high | two-level input guard, similarity-threshold refusal, output masking |
| Loading a tampered model file | low | high | load models only from this repository; verify the SHA-256 in the reports |
| Models trained on synthetic data used on real traffic | high if misused | high | state clearly in the model cards; retrain on real data before any use |
"""
open("docs/decisions.md", "w").write(decisions)

# ------------------------------------------------------------------ latency summary (written by partE_verify.py)
lat = json.load(open("docs/loadtest_summary.json")) if os.path.exists("docs/loadtest_summary.json") else None

w("# Part E: Serving, MLOps, monitoring and responsible AI")
w()
w("Generated by `scripts/partE_report.py`. API evidence (test run, 20 log lines, container commands) is in `docs/verification_log.md`.")
w()
w("## 1. API and packaging")
w()
w("`app/main.py` (FastAPI) exposes `GET /`, `GET /health`, `GET /info`, `POST /predict/eta`, `POST /predict/cancel-risk` and `POST /support/ask`. Request bodies are validated with Pydantic (for example `items >= 1`, `weather` in {clear, rain, heavy_rain}). "
  "Both models are loaded once at start-up. The service only calls the saved pipelines, whose first step is `build_features` with the training restaurant counts inside it, so training and serving cannot drift apart. "
  "`/support/ask` applies the input guard, retrieval, the similarity-threshold guard and the output guard. The `Dockerfile` uses a slim Python base, installs `requirements.txt` before copying the code and starts Uvicorn on 0.0.0.0:8000.")
w()
w("## 2. Release gates")
w()
w("`mlops/pipeline_gates.py` implements a data-quality gate, a model gate and an output gate and exits non-zero on failure. The 5 percent minority-share threshold is a configurable argument and is set to a floor, not a balance target, because a naturally rare event (about 6.5 percent here) would be blocked by a high fixed bar.")
w()
w("Passing run (`PYTHONPATH=. python mlops/pipeline_gates.py`, exit status 0):")
w()
w("```")
w(out_pass.rstrip())
w("```")
w()
w("Deliberately failing run (`--constant-column distance_km`, exit status 1):")
w()
w("```")
w(out_fail.rstrip())
w("```")
w()
w("## 3. Logging and monitoring")
w()
w("Every prediction request appends one JSON line to `logs/predictions.jsonl` (timestamp, model version, endpoint, prediction, confidence, latency in ms; never the request body or personal data). `mlops/monitoring.py` keeps a counter (total predictions and errors), a gauge (share of the last 100 cancel-risk predictions that were flagged) and a latency distribution.")
w()
if lat:
    w(f"Latency over {lat['n']} simulated requests through the test client: P50 = {lat['p50']:.2f} ms, P95 = {lat['p95']:.2f} ms, P99 = {lat['p99']:.2f} ms; errors = {lat['errors']}; flagged share of the last 100 cancel-risk predictions = {lat['flagged_share_last_100']:.2f}.")
else:
    w("(Run `scripts/partE_verify.py` first to fill in the latency figures.)")
w()
w("The P99 matters more than the average because the average hides the slowest 1 percent of requests, which are the ones customers actually notice and which can break time-outs.")
w()
w("## 4. Drift detection")
w()
w("Reference = `data/train.csv`. Weather uses four categories (missing is its own category). Flags: PSI < 0.1 no drift, 0.1 to 0.2 monitor, > 0.2 significant drift. `promo_used` has two distinct values, its quantile edges collapse to a single bin, so its PSI is 0 by definition.")
w()
w("(a) Reference vs `data/test.csv`:")
w()
w(md(d_unshift))
w()
w(f"(b) Reference vs a shifted copy of the test set (`distance_km` + 4; other weather values, including missing, randomly relabelled `heavy_rain` with seed 42 until it is exactly 25 percent: {n_heavy_before} of {len(test)} rows were already heavy rain, {n_relabel} relabelled, target {n_target}):")
w()
w(md(d_shift))
w()
w("Retraining rule: retrain and re-run all gates when any model feature has PSI above 0.2 for two consecutive weekly checks, or when live PR-AUC of the cancellation model falls below twice the positive rate. A PSI between 0.1 and 0.2 triggers a review, not an automatic retrain.")
w()
w("## 5. Responsible AI")
w()
w("### 5a. Fairness by city (cancel-risk model, threshold %.2f, test set)" % THR)
w()
w(md(fair))
w()
w(f"Demographic parity difference (max minus min selection rate) = **{dp_diff:.3f}**; equal-opportunity difference (max minus min true-positive rate) = **{eo_diff:.3f}**; selection ratio (lowest / highest selection rate) = **{sel_ratio:.3f}** "
  f"({'below 0.80: FLAGGED' if sel_ratio < 0.8 else 'not below 0.80'}).")
w()
w(f"Interpretation: with only {int(fair['actual cancellations'].min())} to {int(fair['actual cancellations'].max())} real cancellations per city in the test set, the true-positive rates are very noisy, so a gap of this size cannot be called proven unfairness or fairness. "
  "The model does not use any personal attribute, but city can still carry differences in distance and weather, which legitimately change cancellation risk. "
  "Mitigation: set a separate threshold per city so that selection rates are closer; the trade-off is a higher expected cost overall (the cost-optimal single threshold is given up) and the risk of treating cities differently, so it should be reviewed with more data first.")
w()
w("### 5b. Privacy classification of every column")
w()
w(md(priv_df))
w()
w("**Pseudonymisation** replaces identifiers with a reversible or linkable token (for example a salted hash) so records can still be linked by whoever holds the key; **anonymisation** irreversibly removes the ability to identify a person even in combination with other data. "
  "Decision: prediction logs store **no identifiers at all**. If an identifier were ever needed for debugging, only a salted hash with a rotating salt (pseudonymised, short retention) would be acceptable, because the log only needs aggregates.")
w()
w("### 5c. Documentation")
w()
w("`docs/model_card_eta.md`, `docs/model_card_cancel_risk.md` and `docs/decisions.md` (four decision records and a risk register) are in the repository.")
w()
w("### 5d. Human oversight policy")
w()
w(f"Band edges come from the Part B Stage 2 cost sweep: the lower edge is the cost-optimal threshold ({t_mid:.2f}); the upper edge ({t_high:.2f}) is the lowest threshold at which at least half of the flagged training out-of-fold orders were real cancellations. "
  f"Volumes are per 1,000 test orders. **Assumption:** a proactive message costs INR {MSG_COST:.0f} (not given in the brief); a human call uses the brief's INR {CALL_COST:.0f} confirmation-call cost; a missed cancellation costs INR {COST_FN:.0f}.")
w()
w(md(bands_df, 1))
w()
open("reports/partE_serving_and_responsible_ai.md", "w").write("\n".join(L) + "\n")
print("Report written: reports/partE_serving_and_responsible_ai.md; docs/model_card_eta.md, docs/model_card_cancel_risk.md, docs/decisions.md")
