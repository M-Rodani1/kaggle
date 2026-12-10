"""Final round, Part B diagnostics: is the zero-fraud union really fraud-free, or only selected to look so?

Run:  .venv/bin/python p8_zero_zones_diag.py     (writes pool/p8_zero_zones_diag.json)

The nested test in p8_zero_zones.py cannot detect threshold selection: the published thresholds were read off all of
train, so every fold has zero frauds by construction. Three checks that do not search for new rules:
 1. Calibration of the stack in the same score range: rows OUTSIDE the union whose stack percentile matches the union's
    (matched by percentile decile within the union's range): observed vs expected frauds. If the stack over-predicts
    there, "0 observed vs 4.1 expected" inside the union is not evidence of a structural zero.
 2. Cells of the published 2D grid (wenimohamed risk_regime_2d_grid.csv) adjacent to the zones: are frauds rare there too?
 3. What pushing the union down would do if the union were NOT special: labels inside the union redrawn from the stack's
    own probabilities (2,000 draws per fold); distribution of the AUC change against the gain if it is truly fraud-free.
"""
import json

import numpy as np
import pandas as pd
from scipy.stats import poisson, rankdata
from sklearn.metrics import roc_auc_score

import p8_zero_zones as Z                     # reuses the rule definitions and the stack's out-of-fold logits

y, logit, fold_id, p = Z.y, Z.logit, Z.fold_id, Z.p
U = Z.Ztr["union"]
pct = rankdata(logit) / len(logit)
out = {}

print("\n=== D1. Stack calibration in the union's score range, outside the union ===")
lo, hi = np.quantile(pct[U], [0.0, 1.0])
edges = np.quantile(pct[U], np.linspace(0, 1, 11))
w_obs = w_exp = 0.0
rows = []
for a, b in zip(edges[:-1], edges[1:]):
    n_in = ((pct >= a) & (pct <= b) & U).sum()
    m_out = (pct >= a) & (pct <= b) & ~U
    if m_out.sum() == 0:
        continue
    scale = n_in / m_out.sum()                 # reweight outside rows to the union's percentile distribution
    o, e = y[m_out].sum() * scale, p[m_out].sum() * scale
    w_obs += o; w_exp += e
    rows.append((float(a), float(b), int(n_in), int(m_out.sum()), int(y[m_out].sum()), float(p[m_out].sum())))
for a, b, n_in, n_out, f, e in rows:
    print(f"   pct {a:.4f}-{b:.4f}: union rows {n_in:6d} | outside rows {n_out:7d}, frauds {f:4d}, stack expected {e:7.2f}")
print(f"   reweighted to the union's {U.sum():,} rows: outside rows show {w_obs:.2f} frauds where the stack expects {w_exp:.2f}"
      f" (ratio {w_obs / w_exp:.2f}); inside the union: 0 observed, {p[U].sum():.2f} expected")
out["calibration"] = dict(bins=rows, reweighted_observed=w_obs, reweighted_expected=w_exp, ratio=w_obs / w_exp,
                          union_expected=float(p[U].sum()), p_zero_if_ratio=float(poisson.pmf(0, p[U].sum() * w_obs / w_exp)))
print(f"   probability of 0 frauds in the union if the stack is miscalibrated there by the same ratio: {out['calibration']['p_zero_if_ratio']:.3f}")

print("\n=== D2. The published 2D grid next to the zones ===")
g = pd.read_csv("pool/weni_zero/risk_regime_2d_grid.csv")
g["mrs_lo"] = g["mrs_bin"].str.extract(r"\(([-0-9.]+),")[0].astype(float)
g["vel_lo"] = g["vel_bin"].str.extract(r"\(([-0-9.]+),")[0].astype(float)
g = g.sort_values(["all_clean_flags", "mrs_lo", "vel_lo"])
low = g[(g["mrs_lo"] < 34) & (g["vel_lo"] < 8)]
print(low[["all_clean_flags", "mrs_bin", "vel_bin", "n_rows", "n_frauds", "fraud_rate"]].to_string(index=False))
out["grid_low"] = low[["all_clean_flags", "mrs_bin", "vel_bin", "n_rows", "n_frauds"]].to_dict("records")
nz = low[low["n_frauds"] == 0]
out["grid_zero_cells"] = int(len(nz))
out["grid_cells_considered"] = int(len(g))
print(f"   cells with zero frauds among all {len(g)} grid cells: {int((g['n_frauds'] == 0).sum())}; "
      f"cells with 1-3 frauds: {int(g['n_frauds'].between(1, 3).sum())}")
mrs = Z.tr["merchant_risk_score"].values
out["rows_at_13_1"] = dict(rows=int((mrs == 13.1).sum()), frauds=int(y[mrs == 13.1].sum()))
print(f"   rows with merchant_risk_score exactly 13.1 (just outside Z1's strict '< 13.1'): {out['rows_at_13_1']['rows']}, frauds {out['rows_at_13_1']['frauds']}")

print("\n=== D3. Pushing the union down if it is NOT fraud-free (union labels redrawn from the stack's probabilities) ===")
rng = np.random.default_rng(0)
N = 2000
res = []
for k in range(5):
    va = fold_id == k
    yk, sk, uk, pk = y[va].copy(), logit[va], U[va], p[va]
    pushed = sk.copy()
    pushed[uk] = pushed[uk] - (sk.max() - sk[uk].min()) - 1.0
    true_gain = roc_auc_score(yk, pushed) - roc_auc_score(yk, sk)
    sims = np.empty(N)
    idx_u = np.where(uk)[0]
    for i in range(N):
        ys = yk.copy()
        ys[idx_u] = rng.random(len(idx_u)) < pk[idx_u]
        sims[i] = roc_auc_score(ys, pushed) - roc_auc_score(ys, sk)
    res.append(dict(fold=k, gain_if_zero=float(true_gain), null_mean=float(sims.mean()), null_p05=float(np.quantile(sims, 0.05)),
                    null_p95=float(np.quantile(sims, 0.95)), null_share_positive=float((sims > 0).mean()),
                    expected_union_frauds=float(pk[uk].sum())))
    print(f"   fold {k}: gain if fraud-free {true_gain:+.6f} | if NOT special: mean {sims.mean():+.6f}, 90% range [{np.quantile(sims, 0.05):+.6f}, "
          f"{np.quantile(sims, 0.95):+.6f}], share > 0 {np.mean(sims > 0):.2f} | union frauds expected {pk[uk].sum():.2f}")
out["push_null"] = res
print(f"   mean over folds: gain if fraud-free {np.mean([r['gain_if_zero'] for r in res]):+.6f}; if not special {np.mean([r['null_mean'] for r in res]):+.6f}")
json.dump(out, open("pool/p8_zero_zones_diag.json", "w"), indent=1)
print("saved pool/p8_zero_zones_diag.json")
