"""Feature engineering shared by training AND serving (Part B Stage 1 task 2).

build_features(df, freq_counts) is always the FIRST step of every saved pipeline:
    FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})
so training-set restaurant counts travel inside the pickled pipeline (no training-serving skew).
"""
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

SEED = 42
ROOT = Path(__file__).resolve().parents[1]

NUMERIC = ["distance_km", "rider_load", "items", "order_value_inr", "promo_used",
           "hour_sin", "hour_cos", "peak", "rest_freq", "rating", "avg_prep_min",
           "price_tier", "dist_x_rain", "dist_x_heavy"]
CATEGORICAL = ["weather", "payment_mode", "city", "cuisine", "dist_band"]
# raw columns the serving API must supply (prep_time_min is deliberately NOT needed)
RAW_INPUT_COLS = ["order_ts", "restaurant_id", "city", "items", "order_value_inr", "distance_km",
                  "rider_load", "weather", "payment_mode", "promo_used"]
DIST_BINS = [0, 2, 5, np.inf]            # short < 2 km, medium 2-5 km, long > 5 km
DIST_LABELS = ["short", "medium", "long"]


@lru_cache(maxsize=1)
def _restaurants():
    return pd.read_csv(ROOT / "data" / "restaurants.csv")


def build_features(df, freq_counts):
    """Raw order rows -> model feature frame. Uses no target and no post-order columns."""
    df = df.copy()
    out = df.merge(_restaurants(), on="restaurant_id", how="left")  # (a) join restaurants
    out.index = df.index
    ts = pd.to_datetime(out["order_ts"])
    hour = ts.dt.hour                                               # (b) hour + peak flag (19-21)
    out["peak"] = ((hour >= 19) & (hour <= 21)).astype(int)
    out["hour_sin"] = np.sin(2 * np.pi * hour / 24)                 # (c) cyclical hour
    out["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    out["rest_freq"] = out["restaurant_id"].map(freq_counts).fillna(0).astype(float)  # (d) frequency encoding
    rain = out["weather"].eq("rain").astype(float)
    heavy = out["weather"].eq("heavy_rain").astype(float)
    out["dist_x_rain"] = out["distance_km"] * rain                  # (e) interaction features
    out["dist_x_heavy"] = out["distance_km"] * heavy
    band = pd.cut(out["distance_km"], bins=DIST_BINS, labels=DIST_LABELS, right=False)  # binned feature
    out["dist_band"] = band.astype(object).where(band.notna(), np.nan)
    for c in CATEGORICAL:
        out[c] = out[c].astype(object).where(out[c].notna(), np.nan)
    return out[NUMERIC + CATEGORICAL]


def make_freq_counts(train):
    return {int(k): int(v) for k, v in train["restaurant_id"].value_counts().to_dict().items()}


def make_preprocessor(linear):
    """Imputation + scaling + one-hot, fitted on training data only. linear=True -> drop='first'."""
    num = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())])
    cat = Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                    ("ohe", OneHotEncoder(drop="first" if linear else None,
                                          handle_unknown="ignore", sparse_output=False))])
    return ColumnTransformer([("num", num, NUMERIC), ("cat", cat, CATEGORICAL)])


def make_pipeline(model, freq_counts, linear):
    return Pipeline([
        ("features", FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})),
        ("prep", make_preprocessor(linear)),
        ("model", model),
    ])


def eta_val_split(train):
    """The ONE ETA validation split used everywhere: 80/20 random split of the training set."""
    return train_test_split(train, test_size=0.2, random_state=SEED)
