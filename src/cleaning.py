"""Part A cleaning utilities: cleaning, assertions, train/test split, outlier flag, imputation.

Every statistic (IQR fences, medians, mode) is learned from the TRAINING set only.
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

SEED = 42
CITIES = ["Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"]
MISSING_COLS = ["distance_km", "prep_time_min", "rider_load", "weather"]
NUMERIC_IMPUTE = ["distance_km", "prep_time_min", "rider_load"]
TS_MIN = pd.Timestamp("2026-01-01 00:00")
TS_MAX = pd.Timestamp("2026-04-30 23:59")


def load_raw(path="data/orders.csv"):
    # keep_default_na=False keeps the text 'NA' until cleaning step 2; genuinely empty cells stay missing
    return pd.read_csv(path, keep_default_na=False, na_values=[""])


def _missing_cells(df):
    return int(df[MISSING_COLS].isna().sum().sum())


def _log(log, step, df):
    if log is not None:
        log.append({"step": step, "rows": len(df), "missing_cells": _missing_cells(df)})


def parse_order_ts(s):
    """Parse each of the two formats with its own explicit format string."""
    s = s.astype(str).str.strip()
    year_first = s.str.match(r"^\d{4}-\d{2}-\d{2} ")
    out = pd.Series(pd.NaT, index=s.index, dtype="datetime64[ns]")
    out.loc[year_first] = pd.to_datetime(s[year_first], format="%Y-%m-%d %H:%M")
    out.loc[~year_first] = pd.to_datetime(s[~year_first], format="%d/%m/%Y %H:%M")
    return out


def clean_orders(df, log=None):
    """Apply cleaning steps 1-4 in order; append (step, rows, missing_cells) to `log` after each."""
    df = df.copy()
    _log(log, "0 raw file", df)

    # step 1: exact duplicates, keep first
    df = df.drop_duplicates(keep="first").reset_index(drop=True)
    _log(log, "1 remove exact duplicates", df)

    # step 2: standardise strings
    for c in df.select_dtypes(include=["object", "string"]).columns:
        df[c] = df[c].where(df[c].isna(), df[c].astype(str).str.strip())
    df["city"] = df["city"].str.title().replace({"Bangalore": "Bengaluru"})
    df["weather"] = df["weather"].mask(df["weather"] == "NA", np.nan)
    _log(log, "2 standardise strings ('NA' -> missing)", df)

    # step 3: correct types
    df["order_value_inr"] = (df["order_value_inr"].astype(str)
                             .str.replace("INR", "", regex=False)
                             .str.replace(",", "", regex=False)
                             .str.strip().astype(float))
    df["order_ts"] = parse_order_ts(df["order_ts"])
    _log(log, "3 correct types (value, timestamp)", df)

    # step 4: impossible values (items == 0, negative distance). Outlier baskets are NOT touched.
    bad = (df["items"] == 0) | (df["distance_km"] < 0)
    df = df.loc[~bad].reset_index(drop=True)
    _log(log, "4 remove impossible values", df)
    return df


def assert_clean(df):
    """Fail loudly if the cleaned data violates any Part A rule."""
    assert not df.duplicated().sum(), "duplicate rows remain"
    assert set(df["city"].unique()) == set(CITIES), f"unexpected cities: {sorted(df['city'].unique())}"
    assert (df["items"] >= 1).all(), "items < 1 found"
    assert (df["distance_km"].dropna() > 0).all(), "non-positive distance found"
    assert df["order_ts"].notna().all(), "unparsed timestamps"
    assert df["order_ts"].between(TS_MIN, TS_MAX).all(), "timestamp outside 2026-01-01..2026-04-30"
    assert pd.api.types.is_numeric_dtype(df["order_value_inr"]), "order_value_inr not numeric"
    return True


def split_orders(df):
    return train_test_split(df, test_size=0.2, random_state=SEED, stratify=df["cancelled"])


def flag_outliers(train, test):
    """IQR fences from TRAIN only; flag (never drop or cap) in both sets."""
    q1, q3 = train["order_value_inr"].quantile([0.25, 0.75])
    iqr = q3 - q1
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    train, test = train.copy(), test.copy()
    for d in (train, test):
        d["is_value_outlier"] = ((d["order_value_inr"] < lo) | (d["order_value_inr"] > hi)).astype(int)
    return train, test, {"q1": q1, "q3": q3, "iqr": iqr, "low": lo, "high": hi}


def impute_train_test(train, test):
    """Medians (numeric) and mode (weather) from TRAIN only, applied to both."""
    train, test = train.copy(), test.copy()
    stats = {c: float(train[c].median()) for c in NUMERIC_IMPUTE}
    stats["weather"] = train["weather"].mode().iloc[0]
    for d in (train, test):
        for c, v in stats.items():
            d[c] = d[c].fillna(v)
    assert train[MISSING_COLS].isna().sum().sum() == 0
    assert test[MISSING_COLS].isna().sum().sum() == 0
    return train, test, stats
