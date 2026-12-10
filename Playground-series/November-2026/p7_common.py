"""Shared loader for the round 7 experiments (parent / sibling features).

Reads train.csv, test.csv and the original 20,000-row dataset as text, finds each numeric column's printed precision,
and returns every numeric value as an exact integer (value x 10^decimals), so values are compared as numbers at the
printed precision and never as formatted strings or binary floats.
"""
import os

import numpy as np
import pandas as pd

ORIG = "data/original/credit_card_fraud_2026.csv"
CACHE = "pool/p7_int.pkl"
CAT = ["merchant_category", "card_type", "auth_method", "channel", "device_type"]
BOOL = ["is_foreign_transaction", "is_new_merchant", "used_vpn", "ip_country_mismatch", "billing_shipping_mismatch",
        "is_ai_generated_scam_attempt"]


def _decimals(s):
    """Largest number of digits after the decimal point in a text column."""
    frac = s.str.split(".", n=1, expand=True)
    if frac.shape[1] < 2:
        return 0
    f = frac[1].fillna("").str.rstrip("0")          # '3233.0' is printed with one decimal but carries none
    return int(f.str.len().max())


def load(verbose=True):
    if os.path.exists(CACHE):
        return pd.read_pickle(CACHE)
    tr = pd.read_csv("train.csv", dtype=str)
    te = pd.read_csv("test.csv", dtype=str)
    og = pd.read_csv(ORIG, dtype=str)
    feats = [c for c in tr.columns if c not in ("id", "is_fraud")]
    assert feats == [c for c in te.columns if c != "id"] and set(feats) == set(og.columns) - {"transaction_id", "is_fraud"}
    num = [c for c in feats if c not in CAT + BOOL]
    out = {"features": feats, "num": num, "decimals": {}, "y": tr["is_fraud"].astype(float).astype(np.int8).values,
           "y_orig": og["is_fraud"].astype(float).astype(np.int8).values,
           "train_id": tr["id"].astype(np.int64).values, "test_id": te["id"].astype(np.int64).values}
    frames = {"train": tr, "test": te, "orig": og}
    ints = {k: pd.DataFrame(index=np.arange(len(v))) for k, v in frames.items()}
    for c in num:
        dec = {k: _decimals(v[c]) for k, v in frames.items()}
        d = max(dec.values())
        out["decimals"][c] = {"scale_decimals": d, **dec}
        for k, v in frames.items():
            x = v[c].astype(np.float64) * 10 ** d
            r = np.round(x)
            assert np.abs(x - r).max() < 1e-6, (c, k)          # every value is exact at the printed precision
            ints[k][c] = r.astype(np.int64)
    for c in CAT:
        cats = pd.Categorical(pd.concat([v[c] for v in frames.values()])).categories
        for k, v in frames.items():
            ints[k][c] = pd.Categorical(v[c], categories=cats).codes.astype(np.int64)
    for c in BOOL:
        for k, v in frames.items():
            assert set(v[c].unique()) <= {"True", "False"}, (c, k)
            ints[k][c] = (v[c] == "True").astype(np.int64)
    for k in ints:
        ints[k] = ints[k][feats]
    out.update(ints)
    out["decimal_cols"] = [c for c in num if out["decimals"][c]["scale_decimals"] > 0]
    pd.to_pickle(out, CACHE)
    if verbose:
        print("cached", CACHE)
    return out
