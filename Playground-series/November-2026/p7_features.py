"""Round 7, stage 2: "parent" features (matches against the original 20,000 rows) and "sibling" features (training rows
sharing several exact decimal values), built the same way for train and test.

Run:  .venv/bin/python p7_features.py       (writes pool/p7_feat_a.npz, pool/p7_feat_b.npz, pool/p7_stage2.json)

All values are compared as exact integers at the printed precision (p7_common).
(a) uses the original dataset's labels only: external, so no nesting.
(b) uses training labels and follows nested_te's nesting: inside outer fold k, training rows take their features from
    an inner 5-fold split (reference = the other inner folds), the scored fold and test rows use all outer-training rows.
"""
import itertools
import json
import time

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

import p7_common

T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:6.1f}s]", *a, flush=True)


D = p7_common.load()
y, yo = D["y"].astype(np.float64), D["y_orig"].astype(np.float64)
TR, TE, OG = D["train"], D["test"], D["orig"]
n_tr, n_te, n_og = len(TR), len(TE), len(OG)
DEC = D["decimal_cols"]
FEATS = D["features"]
Q = pd.concat([TR, TE], ignore_index=True)                       # query rows: train then test
nq = len(Q)
folds = list(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(n_tr), D["y"]))
fold_id = np.empty(n_tr, dtype=np.int8)
for k, (_, va) in enumerate(folds):
    fold_id[va] = k
out = {}


def expand(qkeys, rkeys_sorted, r_order):
    """All (query position, reference row) pairs with equal keys. rkeys_sorted is sorted; r_order maps back to reference rows."""
    lo, hi = np.searchsorted(rkeys_sorted, qkeys, "left"), np.searchsorted(rkeys_sorted, qkeys, "right")
    cnt = hi - lo
    qpos = np.repeat(np.arange(len(qkeys)), cnt)
    off = np.arange(cnt.sum()) - np.repeat(np.cumsum(cnt) - cnt, cnt)
    return qpos, r_order[np.repeat(lo, cnt) + off]


# ====================================================================== (a) parents in the original data
log("(a) parent features against the original rows")
og_sorted, og_order, idf_tab = {}, {}, {}
for c in DEC:
    v = OG[c].values
    og_order[c] = np.argsort(v, kind="stable")
    og_sorted[c] = v[og_order[c]]
    vc = pd.Series(v).value_counts()
    idf_tab[c] = np.log(n_og / vc)                               # rarity of the value inside the original
OGA = OG[FEATS].values
A_NAMES = ["a_dec_match_max", "a_best_idf", "a_second_idf", "a_margin", "a_best_label", "a_vote_idf", "a_n_cand_rate", "a_n_unseen",
           "a_all_match_best", "a_n_cand2", "a_vote2"]
A = np.zeros((nq, len(A_NAMES)), dtype=np.float32)
prior_o = yo.mean()
CH = 50000
n_pairs_total = 0
for s in range(0, nq, CH):
    e = min(s + CH, nq)
    keys, wts, seen = [], [], np.zeros(e - s, dtype=np.int16)
    for c in DEC:
        qv = Q[c].values[s:e]
        qp, r = expand(qv, og_sorted[c], og_order[c])
        keys.append(qp.astype(np.int64) * n_og + r)
        wts.append(idf_tab[c].reindex(qv[qp]).values)
        seen += np.isin(qv, og_sorted[c]).astype(np.int16)
    keys, wts = np.concatenate(keys), np.concatenate(wts)
    uk, inv = np.unique(keys, return_inverse=True)               # one entry per (row, original row) candidate
    sc = np.bincount(inv, weights=wts)                           # rarity-weighted match score
    cn = np.bincount(inv)                                        # number of decimal columns matched
    qp, r = uk // n_og, uk % n_og
    n_pairs_total += len(uk)
    m = e - s
    # sort candidates by row, then by score descending
    o = np.lexsort((-sc, qp))
    qp, r, sc, cn = qp[o], r[o], sc[o], cn[o]
    first = np.r_[True, qp[1:] != qp[:-1]]
    rank = np.arange(len(qp)) - np.maximum.accumulate(np.where(first, np.arange(len(qp)), 0))
    best = np.full(m, -1)
    best[qp[rank == 0]] = r[rank == 0]
    f = np.zeros((m, len(A_NAMES)))
    f[:, 0] = np.bincount(qp, weights=None, minlength=m) * 0
    np.maximum.at(f[:, 0], qp, cn)
    f[qp[rank == 0], 1] = sc[rank == 0]
    f[qp[rank == 1], 2] = sc[rank == 1]
    f[:, 3] = f[:, 1] - f[:, 2]
    has = best >= 0
    f[:, 4] = np.where(has, yo[np.maximum(best, 0)], prior_o)
    sw = np.bincount(qp, weights=sc, minlength=m)
    f[:, 5] = (np.bincount(qp, weights=sc * yo[r], minlength=m) + prior_o) / (sw + 1.0)        # rarity-weighted label vote, shrunk to the prior
    f[:, 6] = np.bincount(qp, minlength=m) / n_og
    f[:, 7] = len(DEC) - seen
    qa = Q[FEATS].values[s:e]
    f[:, 8] = np.where(has, (qa == OGA[np.maximum(best, 0)]).sum(axis=1), 0)
    two = cn >= 2
    n2 = np.bincount(qp[two], minlength=m)
    f[:, 9] = n2
    f[:, 10] = (np.bincount(qp[two], weights=yo[r[two]], minlength=m) + 5 * prior_o) / (n2 + 5)
    A[s:e] = f
    if (s // CH) % 5 == 0:
        log(f"   rows {s:>7d}-{e:>7d} done, {len(uk):,} candidate pairs in this chunk")
A_tr, A_te = A[:n_tr], A[n_tr:]
cov = {"any candidate": (A[:, 6] > 0), ">=2 decimal values with one original row": (A[:, 0] >= 2), ">=3": (A[:, 0] >= 3), ">=4": (A[:, 0] >= 4), ">=5": (A[:, 0] >= 5)}
print(f"\n(a) {n_pairs_total:,} (row, original row) candidate pairs; original fraud rate {prior_o:.4f}")
print(f"{'coverage':46s} {'train':>9s} {'test':>9s} {'fraud rate (train)':>19s}")
out["a_coverage"] = {}
for k_, mk in cov.items():
    out["a_coverage"][k_] = dict(train=float(mk[:n_tr].mean()), test=float(mk[n_tr:].mean()), fraud=float(y[mk[:n_tr]].mean()) if mk[:n_tr].any() else None)
    print(f"{k_:46s} {mk[:n_tr].mean():9.4f} {mk[n_tr:].mean():9.4f} {y[mk[:n_tr]].mean() if mk[:n_tr].any() else float('nan'):19.4f}")
print("distribution of a_dec_match_max (largest number of decimal values shared with one original row), train / test:")
for v in range(7):
    print(f"   {v}: {np.mean(A_tr[:, 0] == v):.4f} / {np.mean(A_te[:, 0] == v):.4f}" + (f"   fraud rate {y[A_tr[:, 0] == v].mean():.4f}" if (A_tr[:, 0] == v).any() else ""))
print(f"{'feature':20s} {'AUC (train)':>11s} {'mean train':>11s} {'mean test':>10s}")
out["a_auc"] = {}
for j, nm in enumerate(A_NAMES):
    a_ = roc_auc_score(y, A_tr[:, j])
    out["a_auc"][nm] = dict(auc=float(a_), mean_train=float(A_tr[:, j].mean()), mean_test=float(A_te[:, j].mean()))
    print(f"{nm:20s} {a_:11.5f} {A_tr[:, j].mean():11.4f} {A_te[:, j].mean():10.4f}")
np.savez("pool/p7_feat_a.npz", train=A_tr, test=A_te, names=np.array(A_NAMES))
log("(a) saved")

# ====================================================================== (b) siblings among competition training rows
log("(b) sibling pairs: rows sharing >= 2 exact decimal values, via the 15 column pairs")
keys = []
for ca, cb in itertools.combinations(DEC, 2):
    mult = int(max(TR[cb].max(), TE[cb].max())) + 1
    rk = TR[ca].values * mult + TR[cb].values
    qk = Q[ca].values * mult + Q[cb].values
    order = np.argsort(rk, kind="stable")
    qp, r = expand(qk, rk[order], order)
    keep = qp != r                                              # a training row is never its own sibling
    keys.append(qp[keep].astype(np.int64) * n_tr + r[keep])
    log(f"   {ca} + {cb}: {keep.sum():,} pairs")
keys = np.concatenate(keys)
uk, hits = np.unique(keys, return_counts=True)                  # a pair sharing m values is hit C(m, 2) times
del keys
shared = np.select([hits == 1, hits == 3, hits == 6, hits == 10, hits == 15], [2, 3, 4, 5, 6]).astype(np.int8)
assert (shared > 0).all()
pq, pr = (uk // n_tr).astype(np.int64), (uk % n_tr).astype(np.int64)
del uk
print(f"\n(b) {len(pq):,} ordered (row, training row) pairs share >= 2 decimal values; by number shared: "
      + ", ".join(f"{m}: {int((shared == m).sum()):,}" for m in range(2, 7)))
out["b_pairs"] = {int(m): int((shared == m).sum()) for m in range(2, 7)}

B_NAMES = ["b_n2_rate", "b_rate2", "b_n3_rate", "b_rate3", "b_max_shared"]
SM = 10.0                                                       # shrinkage of the sibling fraud rates towards the reference fraud rate
B_train = np.zeros((5, n_tr, len(B_NAMES)), dtype=np.float32)   # [outer fold k] features of every training row as used inside fold k
B_test = np.zeros((5, n_te, len(B_NAMES)), dtype=np.float32)
q_is_test = pq >= n_tr
yr = y[pr]
for k, (tr, va) in enumerate(folds):
    inner = np.full(n_tr, -1, dtype=np.int8)                    # inner fold of each outer-training row (same scheme as nested_te: seed = fold)
    for j, (_, iva) in enumerate(StratifiedKFold(5, shuffle=True, random_state=k).split(tr, D["y"][tr])):
        inner[tr[iva]] = j
    ref_ok = fold_id[pr] != k                                   # references are outer-training rows only
    q_tr_idx = np.where(q_is_test, 0, pq)
    q_in_train = ~q_is_test & (fold_id[q_tr_idx] != k)
    use = ref_ok & (~q_in_train | (inner[q_tr_idx] != inner[pr]))   # training queries: reference = the other inner folds only
    # size of each query's reference set and its fraud rate
    n_ref_full, prior_full = len(tr), y[tr].mean()
    inner_size = np.bincount(inner[tr], minlength=5)
    inner_pos = np.bincount(inner[tr], weights=y[tr], minlength=5)
    n_ref = np.full(nq, n_ref_full, dtype=np.float64)
    prior = np.full(nq, prior_full)
    rows_tr = np.arange(n_tr)[fold_id != k]
    n_ref[rows_tr] = n_ref_full - inner_size[inner[rows_tr]]
    prior[rows_tr] = (y[tr].sum() - inner_pos[inner[rows_tr]]) / n_ref[rows_tr]
    q_, y_, m_ = pq[use], yr[use], shared[use]
    n2, f2 = np.bincount(q_, minlength=nq), np.bincount(q_, weights=y_, minlength=nq)
    t3 = m_ >= 3
    n3, f3 = np.bincount(q_[t3], minlength=nq), np.bincount(q_[t3], weights=y_[t3], minlength=nq)
    mx = np.zeros(nq)
    np.maximum.at(mx, q_, m_)
    F = np.column_stack([n2 / n_ref * 1e5, (f2 + SM * prior) / (n2 + SM), n3 / n_ref * 1e5, (f3 + SM * prior) / (n3 + SM), mx])
    B_train[k], B_test[k] = F[:n_tr], F[n_tr:]
    log(f"   outer fold {k}: {use.sum():,} usable pairs | share of rows with a sibling: inner (training rows) {np.mean(n2[rows_tr] > 0):.4f}, "
        f"scored fold {np.mean(n2[va] > 0):.4f}, test {np.mean(n2[n_tr:] > 0):.4f} | siblings per 100k reference rows: "
        f"inner {F[rows_tr, 0].mean():.3f}, scored fold {F[va, 0].mean():.3f}, test {F[n_tr:, 0].mean():.3f}")

# honest out-of-fold view of each sibling feature: every training row as it is seen when its own fold is scored
B_oof = np.zeros((n_tr, len(B_NAMES)), dtype=np.float32)
for k, (tr, va) in enumerate(folds):
    B_oof[va] = B_train[k][va]
print(f"\n{'coverage (scored-fold view)':46s} {'train':>9s} {'test':>9s} {'fraud rate (train)':>19s}")
out["b_coverage"] = {}
for lab, j, thr in [("any sibling sharing >= 2 values", 4, 2), ("any sibling sharing >= 3 values", 4, 3), ("any sibling sharing >= 4 values", 4, 4)]:
    mk, mt = B_oof[:, j] >= thr, B_test.mean(axis=0)[:, j] >= thr
    mt = (B_test[:, :, j] >= thr).mean()
    out["b_coverage"][lab] = dict(train=float(mk.mean()), test=float(mt), fraud=float(y[mk].mean()) if mk.any() else None)
    print(f"{lab:46s} {mk.mean():9.4f} {mt:9.4f} {y[mk].mean() if mk.any() else float('nan'):19.4f}")
print(f"{'feature':20s} {'AUC (train OOF)':>15s} {'mean inner':>11s} {'mean scored':>12s} {'mean test':>10s}")
out["b_auc"] = {}
for j, nm in enumerate(B_NAMES):
    a_ = roc_auc_score(y, B_oof[:, j])
    inner_mean = float(np.mean([B_train[k][fold_id != k, j].mean() for k in range(5)]))
    out["b_auc"][nm] = dict(auc=float(a_), mean_inner=inner_mean, mean_scored=float(B_oof[:, j].mean()), mean_test=float(B_test[:, :, j].mean()))
    print(f"{nm:20s} {a_:15.5f} {inner_mean:11.4f} {B_oof[:, j].mean():12.4f} {B_test[:, :, j].mean():10.4f}")
np.savez("pool/p7_feat_b.npz", train=B_train, test=B_test, oof=B_oof, names=np.array(B_NAMES))
json.dump(out, open("pool/p7_stage2.json", "w"), indent=1)
log("(b) saved; pool/p7_stage2.json written")
