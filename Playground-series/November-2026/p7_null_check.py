"""Round 7, stage 2 companion: is the number of rows sharing SEVERAL exact decimal values with one source row above chance?

Null: every decimal column is shuffled independently across the competition rows (marginal value frequencies kept, joint
structure destroyed), then the same matching is repeated.   Run:  .venv/bin/python p7_null_check.py
"""
import itertools
import json

import numpy as np

import p7_common

D = p7_common.load()
DEC, TR, TE, OG = D["decimal_cols"], D["train"], D["test"], D["orig"]
n_tr, n_og = len(TR), len(OG)
rng = np.random.default_rng(0)
Qv = {c: np.concatenate([TR[c].values, TE[c].values]) for c in DEC}
nq = len(Qv[DEC[0]])


def expand(qkeys, rk_sorted, order):
    lo, hi = np.searchsorted(rk_sorted, qkeys, "left"), np.searchsorted(rk_sorted, qkeys, "right")
    cnt = hi - lo
    qpos = np.repeat(np.arange(len(qkeys)), cnt)
    return qpos, order[np.repeat(lo, cnt) + np.arange(cnt.sum()) - np.repeat(np.cumsum(cnt) - cnt, cnt)]


def parents(vals, sample):
    """Share of sampled rows whose best original row shares exactly 1, 2, 3+ decimal values."""
    keys = []
    for c in DEC:
        order = np.argsort(OG[c].values, kind="stable")
        qp, r = expand(vals[c][sample], OG[c].values[order], order)
        keys.append(qp.astype(np.int64) * n_og + r)
    uk, cn = np.unique(np.concatenate(keys), return_counts=True)
    mx = np.zeros(len(sample))
    np.maximum.at(mx, uk // n_og, cn)
    return [float((mx >= t).mean()) for t in (2, 3, 4)]


def siblings(vals):
    """Ordered (row, training row) pairs sharing exactly 2, 3, 4+ decimal values."""
    keys = []
    for ca, cb in itertools.combinations(DEC, 2):
        mult = int(vals[cb].max()) + 1
        qk = vals[ca] * mult + vals[cb]
        rk = qk[:n_tr]
        order = np.argsort(rk, kind="stable")
        qp, r = expand(qk, rk[order], order)
        keep = qp != r
        keys.append(qp[keep].astype(np.int64) * n_tr + r[keep])
    _, hits = np.unique(np.concatenate(keys), return_counts=True)
    return [int((hits == 1).sum()), int((hits == 3).sum()), int((hits >= 6).sum())]


sample = rng.choice(nq, 200000, replace=False)
obs_p, obs_s = parents(Qv, sample), siblings(Qv)
null_p, null_s = [], []
for i in range(5):
    sh = {c: rng.permutation(Qv[c]) for c in DEC}
    null_p.append(parents(sh, sample))
    null_s.append(siblings(sh))
    print(f"null run {i + 1} done", flush=True)
null_p, null_s = np.array(null_p), np.array(null_s)
print("\n(a) share of rows whose best original row shares at least k decimal values (200,000 sampled rows)")
for j, k in enumerate((2, 3, 4)):
    print(f"   k >= {k}: observed {obs_p[j]:.5f} | null mean {null_p[:, j].mean():.5f} (sd {null_p[:, j].std():.5f}) | ratio {obs_p[j] / max(null_p[:, j].mean(), 1e-12):.2f}")
print("(b) ordered (row, training row) pairs sharing exactly k decimal values")
for j, k in enumerate(("2", "3", "4+")):
    print(f"   k = {k}: observed {obs_s[j]:,} | null mean {null_s[:, j].mean():,.0f} (sd {null_s[:, j].std():,.0f}) | ratio {obs_s[j] / max(null_s[:, j].mean(), 1e-12):.2f}")
json.dump({"parents_obs": obs_p, "parents_null": null_p.tolist(), "siblings_obs": obs_s, "siblings_null": null_s.tolist()}, open("pool/p7_stage2_null.json", "w"), indent=1)
