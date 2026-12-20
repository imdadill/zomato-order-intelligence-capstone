"""Drift detection (Part E task 5): two-sample KS test and Population Stability Index."""
import numpy as np
import pandas as pd
from scipy import stats

SEED = 42
NUMERIC_INPUTS = ["items", "order_value_inr", "distance_km", "prep_time_min", "rider_load", "promo_used"]
NOT_MODEL_FEATURE = {"prep_time_min"}          # excluded by the leakage register (unknown at order time)
WEATHER_CATS = ["clear", "rain", "heavy_rain", "missing"]
EPS = 1e-4


def psi_from_shares(expected, actual):
    e, a = np.asarray(expected, float), np.asarray(actual, float)
    e, a = np.where(e == 0, EPS, e), np.where(a == 0, EPS, a)
    return float(np.sum((a - e) * np.log(a / e)))


def numeric_psi(ref, cur, bins=10):
    """PSI with bin edges at reference quantiles; duplicate edges dropped. Returns (psi, bins_used)."""
    ref, cur = pd.Series(ref).dropna().to_numpy(float), pd.Series(cur).dropna().to_numpy(float)
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) <= 2:                        # collapses to a single bin: PSI is 0 by definition
        return 0.0, 1
    edges[0], edges[-1] = -np.inf, np.inf
    e = np.histogram(ref, bins=edges)[0] / len(ref)
    a = np.histogram(cur, bins=edges)[0] / len(cur)
    return psi_from_shares(e, a), len(edges) - 1


def weather_shares(s):
    s = s.fillna("missing")
    return np.array([(s == c).mean() for c in WEATHER_CATS])


def flag(psi):
    return "no drift" if psi < 0.1 else ("monitor" if psi <= 0.2 else "significant drift")


def compare(ref, cur):
    rows = []
    for c in NUMERIC_INPUTS:
        r, k = ref[c].dropna(), cur[c].dropna()
        ks = stats.ks_2samp(r, k)
        psi, nb = numeric_psi(r, k)
        rows.append({"feature": c + (" (not a model feature)" if c in NOT_MODEL_FEATURE else ""), "KS statistic": float(ks.statistic),
                     "KS p-value": float(ks.pvalue), "PSI": psi, "bins used": nb, "flag": flag(psi)})
    wpsi = psi_from_shares(weather_shares(ref["weather"]), weather_shares(cur["weather"]))
    rows.append({"feature": "weather (clear, rain, heavy_rain, missing)", "KS statistic": np.nan, "KS p-value": np.nan,
                 "PSI": wpsi, "bins used": len(WEATHER_CATS), "flag": flag(wpsi)})
    return pd.DataFrame(rows)


def shifted_copy(test):
    """distance_km + 4, and weather relabelled to heavy_rain until it is exactly 25 percent of rows."""
    d = test.copy()
    d["distance_km"] = d["distance_km"] + 4
    n = len(d)
    target = int(round(0.25 * n))
    current = int((d["weather"] == "heavy_rain").sum())
    need = max(0, target - current)
    rng = np.random.default_rng(SEED)
    candidates = d.index[d["weather"] != "heavy_rain"].to_numpy()      # includes rows with missing weather
    pick = rng.choice(candidates, size=need, replace=False)
    d.loc[pick, "weather"] = "heavy_rain"
    assert int((d["weather"] == "heavy_rain").sum()) == target
    return d, current, need, target
