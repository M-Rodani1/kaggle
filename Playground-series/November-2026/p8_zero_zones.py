"""Final round, Part B: the published "zero-fraud zone" rules (Z1-Z4), tested honestly against the pool4 stack.

Run:  .venv/bin/python p8_zero_zones.py      (writes pool/p8_zero_zones.json)

Rules are taken verbatim from wenimohamed/s6e11-structural-zero-fraud-rules-eda and the notebooks
"[S6E11] 39,149 Zero-Fraud Rows (Z1-Z4) & Risk EDA" and "S6E11 Zero Fraud Zones and Rank Extrapolation" (identical
definitions). No new rules are searched for.

1. Coverage: rows and frauds per rule in train, the frauds the stack's nested out-of-fold probabilities predict there,
   the Poisson probability of seeing zero, the same at the base rate, and coverage on test.
2. Nested test, decided in advance: inside outer fold k a rule is KEPT only if, on the 4 training folds, it covers
   >= 1,000 rows (>= 16.7 frauds expected at the base rate) and contains zero frauds. Kept rules' rows in fold k are pushed
   below every other row of fold k (their own order is preserved); the AUC change of fold k is measured.
   The union of Z1-Z4 is the primary test (it is what both public notebooks apply); single rules are also reported.
Rule: a gain counts only at >= 2 standard errors with >= 4 of 5 folds higher.
"""
import json

import numpy as np
import pandas as pd
from scipy.stats import poisson, rankdata
from sklearn.metrics import roc_auc_score

MIN_ROWS = 1000
tr, te = pd.read_csv("train.csv"), pd.read_csv("test.csv")
y = tr["is_fraud"].astype(int).values
ref = np.load("pool/pool6_baseline.npz")
logit, fold_id = ref["oof_logit"].astype(np.float64), ref["fold_id"]
p = 1 / (1 + np.exp(-logit))
test_logit = ref["test_logit_folds"].astype(np.float64).mean(axis=0)
p_test = 1 / (1 + np.exp(-test_logit))
base = y.mean()


def as_bool(s):
    return s.astype(str).str.lower().isin(["true", "1", "1.0"]).values


def zones(df):
    mrs, vel = df["merchant_risk_score"].values, df["velocity_score"].values
    clean = ((df["cvv_retry_count"].values == 0) & (df["prior_disputes"].values == 0)
             & ~as_bool(df["is_new_merchant"]) & ~as_bool(df["is_foreign_transaction"]) & ~as_bool(df["used_vpn"])
             & ~as_bool(df["ip_country_mismatch"]) & ~as_bool(df["billing_shipping_mismatch"]) & ~as_bool(df["is_ai_generated_scam_attempt"]))
    z = {"Z1": mrs < 13.1, "Z2": (vel <= 4.1) & (mrs <= 20.0), "Z3": clean & (vel <= 4.1) & (mrs <= 33.8), "Z4": clean & (vel <= 6.0) & (mrs <= 25.0)}
    z["union"] = z["Z1"] | z["Z2"] | z["Z3"] | z["Z4"]
    return z, clean


Ztr, clean_tr = zones(tr)
Zte, _ = zones(te)
RULES = ["Z1", "Z2", "Z3", "Z4", "union"]
pct = rankdata(logit) / len(logit)                 # stack's out-of-fold percentile rank
out = {"min_rows": MIN_ROWS, "coverage": {}, "nested": {}}

print("=== 1. Coverage (train: pool4 stack's nested out-of-fold probabilities; test: its test predictions) ===")
print(f"{'rule':6s} {'train rows':>10s} {'frauds':>6s} {'exp. stack':>10s} {'P(0|stack)':>10s} {'exp. base':>9s} {'P(0|base)':>9s} "
      f"{'stack pct':>9s} {'test rows':>9s} {'test %':>7s} {'test exp.':>9s}")
for r in RULES:
    m, mt = Ztr[r], Zte[r]
    e_st, e_b = float(p[m].sum()), float(base * m.sum())
    c = dict(train_rows=int(m.sum()), train_share=float(m.mean()), frauds=int(y[m].sum()), expected_stack=e_st, p_zero_stack=float(poisson.pmf(0, e_st)),
             expected_base=e_b, p_zero_base=float(poisson.pmf(0, e_b)), median_stack_pct=float(np.median(pct[m])), max_stack_pct=float(pct[m].max()),
             test_rows=int(mt.sum()), test_share=float(mt.mean()), test_expected_stack=float(p_test[mt].sum()), mean_p_train=float(p[m].mean()), mean_p_test=float(p_test[mt].mean()))
    out["coverage"][r] = c
    print(f"{r:6s} {c['train_rows']:10,d} {c['frauds']:6d} {e_st:10.2f} {c['p_zero_stack']:10.3f} {e_b:9.1f} {c['p_zero_base']:9.1e} "
          f"{c['median_stack_pct']:9.3f} {c['test_rows']:9,d} {100 * c['test_share']:6.2f}% {c['test_expected_stack']:9.2f}")

# how the thresholds sit relative to the frauds (they were read off bins computed on all of train)
fr = y == 1
mrs, vel = tr["merchant_risk_score"].values, tr["velocity_score"].values
edge = {"Z1: lowest merchant_risk_score among frauds": float(mrs[fr].min()),
        "Z2: lowest merchant_risk_score among frauds with velocity <= 4.1": float(mrs[fr & (vel <= 4.1)].min()),
        "Z2: lowest velocity_score among frauds with merchant_risk <= 20.0": float(vel[fr & (mrs <= 20.0)].min()),
        "Z3: lowest merchant_risk_score among clean frauds with velocity <= 4.1": float(mrs[fr & clean_tr & (vel <= 4.1)].min()),
        "Z4: lowest merchant_risk_score among clean frauds with velocity <= 6.0": float(mrs[fr & clean_tr & (vel <= 6.0)].min()),
        "Z4: lowest velocity_score among clean frauds with merchant_risk <= 25.0": float(vel[fr & clean_tr & (mrs <= 25.0)].min())}
out["fraud_edges"] = edge
print("\nWhere the nearest frauds sit (thresholds: Z1 mrs < 13.1; Z2 vel <= 4.1, mrs <= 20.0; Z3 mrs <= 33.8; Z4 vel <= 6.0, mrs <= 25.0):")
for k, v in edge.items():
    print(f"   {k:72s} {v}")

print("\n=== 2. Nested test: confirm on the 4 training folds, push down on the scored fold ===")
base_fold = np.array([roc_auc_score(y[fold_id == k], logit[fold_id == k]) for k in range(5)])
for r in RULES:
    res = {"kept": [], "train_rows": [], "train_frauds": [], "fold_auc": [], "diff": [], "pushed_rows": [], "pushed_frauds": [],
           "pushed_expected_stack": []}
    for k in range(5):
        trm, va = fold_id != k, fold_id == k
        m = Ztr[r]
        n_tr, f_tr = int((m & trm).sum()), int(y[m & trm].sum())
        keep = n_tr >= MIN_ROWS and f_tr == 0
        s = logit[va].copy()
        mv = m[va]
        if keep and mv.any():
            s[mv] = s[mv] - (s.max() - s[mv].min()) - 1.0        # every covered row below every uncovered row, own order kept
        a = roc_auc_score(y[va], s)
        res["kept"].append(bool(keep)); res["train_rows"].append(n_tr); res["train_frauds"].append(f_tr)
        res["fold_auc"].append(float(a)); res["diff"].append(float(a - base_fold[k]))
        res["pushed_rows"].append(int(mv.sum()) if keep else 0); res["pushed_frauds"].append(int(y[va][mv].sum()) if keep else 0)
        res["pushed_expected_stack"].append(float(p[va][mv].sum()) if keep else 0.0)
    d = np.array(res["diff"])
    sd = float(d.std(ddof=1) / np.sqrt(5))
    up = int((d > 0).sum())
    res.update(mean=float(d.mean()), se=sd, t=float(d.mean() / sd) if sd > 0 else 0.0, folds_up=up, passes=bool(d.mean() > 0 and d.mean() >= 2 * sd and up >= 4))
    out["nested"][r] = res
    print(f"{r:6s} kept in folds {sum(res['kept'])}/5 | training-fold frauds {res['train_frauds']} | pushed rows {res['pushed_rows']} | "
          f"pushed frauds {res['pushed_frauds']} (stack expected {sum(res['pushed_expected_stack']):.2f})")
    print(f"       fold AUCs {' '.join(f'{x:.5f}' for x in res['fold_auc'])} | diff {' '.join(f'{x:+.6f}' for x in d)} | mean {d.mean():+.7f} | "
          f"SE {sd:.7f} | mean/SE {res['t']:.1f} | folds up {up}/5 | passes: {'YES' if res['passes'] else 'no'}")
print(f"\nbaseline fold AUCs {' '.join(f'{x:.5f}' for x in base_fold)}")
json.dump(out, open("pool/p8_zero_zones.json", "w"), indent=1)
print("saved pool/p8_zero_zones.json")
