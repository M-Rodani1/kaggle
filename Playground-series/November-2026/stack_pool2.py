"""Wider stack for S6E11 (successor of stack_pool.py, which is left untouched).

Stage 3 (default):   .venv/bin/python stack_pool2.py            -> config comparison + nested selection
Stage 4 (--final):   .venv/bin/python stack_pool2.py --final    -> leave-one-group-out, weights, submission_pool2.csv

Needs pool/accepted_oof.npy, pool/accepted_test.npy, pool/accepted_names.json from pool/validate_pool.py.
"""
import json
import os
import sys
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

POOL = "pool"
FINAL = "--final" in sys.argv
N_JOBS = 6
C_GRID = [0.001, 0.003, 0.01, 0.03, 0.1]
INPUTS = ["rank", "raw"]
BASELINE = 0.95199
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:7.1f}s]", *a, flush=True)


train = pd.read_csv("train.csv", usecols=["id", "is_fraud"])
test_ids = pd.read_csv("test.csv", usecols=["id"])["id"].values
y = train["is_fraud"].astype(int).values
n_train, n_test = len(y), len(test_ids)
folds = list(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(n_train), y))


def rank_logit(v):
    r = pd.Series(v).rank(pct=True).values
    r = np.clip(r, 1e-6, 1 - 1e-6)
    return np.log(r / (1 - r))


def raw_logit(v, is_logit):
    """Probabilities -> logits (clip 1e-6). Members already published as logits/log-odds stay as they are."""
    v = np.asarray(v, dtype=np.float64)
    if is_logit:
        return v
    p = np.clip(v, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


# ------------------------------------------------------------------ members
names, group, tier, auc1 = [], {}, {}, {}
cols = {"rank": [], "raw": []}        # float32 train columns
tcols = {"rank": [], "raw": []}       # float32 test columns


def add(name, oof, test, grp, tr):
    oof, test = np.asarray(oof, dtype=np.float64), np.asarray(test, dtype=np.float64)
    assert oof.shape == (n_train,) and test.shape == (n_test,), f"{name}: wrong length"
    assert np.isfinite(oof).all() and np.isfinite(test).all(), f"{name}: has missing values"
    is_logit = min(oof.min(), test.min()) < 0 or max(oof.max(), test.max()) > 1
    names.append(name)
    group[name], tier[name], auc1[name] = grp, tr, roc_auc_score(y, oof)
    cols["rank"].append(rank_logit(oof).astype(np.float32))
    tcols["rank"].append(rank_logit(test).astype(np.float32))
    cols["raw"].append(raw_logit(oof, is_logit).astype(np.float32))
    tcols["raw"].append(raw_logit(test, is_logit).astype(np.float32))


# 1. the current 27 (exactly as in stack_pool.py)
for n in ["ag_full", "ag_freq", "mlp", "E5_te_digits", "E6_glm_trees"]:
    o = pd.read_csv(f"oof_{n}.csv")
    t = pd.read_csv(f"test_{n}.csv" if os.path.exists(f"test_{n}.csv") else f"submission_{n}.csv")
    assert (o["id"].values == train["id"].values).all() and (t["id"].values == test_ids).all(), n
    add(n, o["is_fraud"], t["is_fraud"], "own", "cur27")
bank = f"{POOL}/bank"
man = pd.read_csv(f"{bank}/manifest.csv")
for n in man.loc[man["core"], "name"]:
    add(f"bank_{n}", np.load(f"{bank}/oof_{n}.npy"), np.load(f"{bank}/test_{n}.npy"), "bank", "cur27")
add("gpt2_masaya", np.load(f"{POOL}/gpt2/oof.npy"), np.load(f"{POOL}/gpt2/test.npy"), "gpt2_masaya", "cur27")
add("lm_megayak", np.load(f"{POOL}/lm/lm_oof.npy"), np.load(f"{POOL}/lm/lm_test.npy"), "lm_megayak", "cur27")
log(f"current members: {len(names)}")

# 2. accepted new public members (validated by pool/validate_pool.py)
acc = json.load(open(f"{POOL}/accepted_names.json"))
A_oof, A_test = np.load(f"{POOL}/accepted_oof.npy", mmap_mode="r"), np.load(f"{POOL}/accepted_test.npy", mmap_mode="r")
for j, (n, g) in enumerate(zip(acc["names"], acc["groups"])):
    add(n.split("|")[0] if n.startswith("alex_") else n, A_oof[:, j], A_test[:, j], g, "new")
alex_label = {n.split("|")[0]: n.split("|")[1] for n in acc["names"] if n.startswith("alex_")}
log(f"+ accepted new members: {len(names)}")

# 3. the other 50 bank members, de-duplicated (Spearman > 0.999 with a member already in -> dropped)
bank_fold = pd.read_csv(f"{bank}/folds.csv")
assert (bank_fold["id"].values == train["id"].values).all()
for k, (_, va) in enumerate(folds):
    assert (bank_fold["fold"].values[va] == k).all(), "bank folds differ from the shared split"


def zrank(col):  # standardised ranks; dot product of two = Spearman correlation
    r = pd.Series(col).rank().values
    r = r - r.mean()
    return r / np.sqrt((r ** 2).sum())


Z = [zrank(c) for c in cols["rank"]]
extra = man.loc[~man["core"]].sort_values("oof_auc", ascending=False)
bank_dropped = []
for n in extra["name"]:
    o, t = np.load(f"{bank}/oof_{n}.npy"), np.load(f"{bank}/test_{n}.npy")
    z = zrank(o)
    rho = np.array([z @ zz for zz in Z])
    j = int(rho.argmax())
    if rho[j] > 0.999:
        bank_dropped.append((n, names[j], float(rho[j])))
        continue
    add(f"bank_{n}", o, t, "bank", "bank_extra")
    Z.append(z)
del Z
log(f"+ extra bank members after dedup: {len(names)}  (dropped {len(bank_dropped)} of {len(extra)} as near-duplicates)")

X = {k: np.column_stack(v) for k, v in cols.items()}       # float32, n_train x n_members
XT = {k: np.column_stack(v) for k, v in tcols.items()}
del cols, tcols
idx = {n: i for i, n in enumerate(names)}
log(f"matrices: {X['rank'].shape}, {X['rank'].nbytes / 1e6:.0f} MB each")

SETS = {
    "a": [n for n in names if tier[n] == "cur27"],
    "b": [n for n in names if tier[n] in ("cur27", "new")],
    "c": list(names),
}


# ------------------------------------------------------------------ stacker
def fit_predict(inp, C, ci, tr, predict_rows, want_test=False):
    """Fit the L2 logistic stacker on rows tr, return decision values on predict_rows (+ test, + coefficients)."""
    lr = LogisticRegression(C=C, tol=1e-8, max_iter=200, solver="newton-cholesky")
    lr.fit(X[inp][np.ix_(tr, ci)].astype(np.float64), y[tr])
    out = lr.decision_function(X[inp][np.ix_(predict_rows, ci)].astype(np.float64))
    if want_test:
        return out, lr.decision_function(XT[inp][:, ci].astype(np.float64)), lr.coef_[0].copy()
    return out


def stack_cv(members, inp="rank", C=0.01, want_test=False):
    """5-fold nested CV of the stack with one fixed setting. Returns pooled AUC (+ fold AUCs, test mean, coefs)."""
    ci = [idx[n] for n in members]
    res = Parallel(n_jobs=5, backend="threading")(
        delayed(fit_predict)(inp, C, ci, tr, va, want_test) for tr, va in folds)
    oof = np.zeros(n_train)
    for (tr, va), r in zip(folds, res):
        oof[va] = r[0] if want_test else r
    fa = [roc_auc_score(y[va], oof[va]) for _, va in folds]
    if want_test:
        return roc_auc_score(y, oof), fa, np.mean([r[1] for r in res], axis=0), np.mean([r[2] for r in res], axis=0), oof
    return roc_auc_score(y, oof), fa


def nested_select(members):
    """Outer 5 folds; inside each outer training part an inner 5-fold CV picks (input, C); refit, score outer fold."""
    ci = [idx[n] for n in members]
    jobs, keys = [], []
    for k, (tr, va) in enumerate(folds):
        inner = list(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(len(tr)), y[tr]))
        for inp in INPUTS:
            for C in C_GRID:
                for itr, iva in inner:
                    jobs.append(delayed(fit_predict)(inp, C, ci, tr[itr], tr[iva]))
                    keys.append((k, inp, C, tr[iva]))
    log(f"  inner CV: {len(jobs)} fits ...")
    res = Parallel(n_jobs=N_JOBS, backend="threading", verbose=5)(jobs)
    inner_oof = {}
    for (k, inp, C, rows), r in zip(keys, res):
        inner_oof.setdefault((k, inp, C), np.full(n_train, np.nan))[rows] = r
    table = pd.DataFrame(index=pd.MultiIndex.from_product([INPUTS, C_GRID], names=["input", "C"]), columns=range(5), dtype=float)
    for (k, inp, C), v in inner_oof.items():
        m = ~np.isnan(v)
        table.loc[(inp, C), k] = roc_auc_score(y[m], v[m])
    chosen = [table[k].idxmax() for k in range(5)]
    oof = np.zeros(n_train)
    res = Parallel(n_jobs=5, backend="threading")(
        delayed(fit_predict)(chosen[k][0], chosen[k][1], ci, tr, va, True) for k, (tr, va) in enumerate(folds))
    for (tr, va), r in zip(folds, res):
        oof[va] = r[0]
    fa = [roc_auc_score(y[va], oof[va]) for _, va in folds]
    # pooled AUC needs one common scale; if folds chose different settings, rank within fold before pooling
    same = len(set(chosen)) == 1
    pooled_src = oof if same else np.concatenate([pd.Series(oof[va]).rank(pct=True).values for _, va in folds])
    pooled_y = y if same else np.concatenate([y[va] for _, va in folds])
    return roc_auc_score(pooled_y, pooled_src), fa, chosen, table, res


RES_PATH = f"{POOL}/stage3_results.json"
fmt = lambda fa: " ".join(f"{a:.5f}" for a in fa)

if not FINAL:
    out = {"n_members": {k: len(v) for k, v in SETS.items()}, "bank_dropped": bank_dropped}
    print("\n=== Configuration comparison (rank-logit inputs, C=0.01, nested 5-fold CV) ===")
    print(f"{'config':52s} {'members':>7s} {'AUC':>8s} {'vs a':>9s}   fold AUCs")
    desc = {"a": "a. current 27 members", "b": "b. + accepted new members, bank core only",
            "c": "c. + accepted new members, all bank (after dedup)"}
    for k in "abc":
        s, fa = stack_cv(SETS[k])
        out[k] = {"auc": s, "folds": fa}
        print(f"{desc[k]:52s} {len(SETS[k]):7d} {s:.5f} {s - out['a']['auc']:+.5f}   {fmt(fa)}", flush=True)
        if k == "a":
            ok = abs(s - BASELINE) < 5e-5
            print(f"   reproduces {BASELINE}: {'YES' if ok else 'NO'} (difference {s - BASELINE:+.6f})", flush=True)
    best = "c" if out["c"]["auc"] > out["b"]["auc"] else "b"
    out["best_set"] = best
    print(f"\nbest of b/c: {best}")

    print(f"\n=== Plain (non-nested) grid on config {best}: each setting scored on the outer folds directly ===")
    grid = {}
    for inp in INPUTS:
        for C in C_GRID:
            s, fa = stack_cv(SETS[best], inp, C)
            grid[f"{inp}|{C}"] = s
            print(f"  input={inp:5s} C={C:<6} AUC {s:.5f}   {fmt(fa)}", flush=True)
    out["plain_grid"] = grid
    pbest = max(grid, key=grid.get)
    print(f"  plain best: {pbest}  AUC {grid[pbest]:.5f}  (optimistic: the setting was picked on the folds it is scored on)")

    print(f"\n=== True nested selection on config {best}: (input, C) picked by inner 5-fold CV in each outer fold ===")
    s, fa, chosen, table, _ = nested_select(SETS[best])
    print("inner-CV AUC per outer fold (rows = setting, columns = outer fold):")
    print(table.round(5).to_string())
    print("chosen per outer fold:", chosen)
    print(f"NESTED-SELECTED AUC {s:.5f}   fold AUCs {fmt(fa)}   mean of folds {np.mean(fa):.5f}")
    print(f"vs baseline {BASELINE}: {s - BASELINE:+.5f};  plain best {grid[pbest]:.5f} -> optimism {grid[pbest] - s:+.5f}")
    out.update(nested_auc=s, nested_folds=fa, chosen=[list(c) for c in chosen],
               inner_table={f"{i}|{c}": table.loc[(i, c)].tolist() for i, c in table.index})
    json.dump(out, open(RES_PATH, "w"), indent=1)
    log(f"saved {RES_PATH}")

else:
    st3 = json.load(open(RES_PATH))
    members = SETS[st3["best_set"]]
    # The inner CV picked raw/0.003, raw/0.003, rank/0.003, rank/0.01, rank/0.003 across the outer folds: a tie
    # within ~0.00001. One fixed setting is used for the final stack: rank-logit (immune to the scale difference
    # between refit and fold-mean test predictions) with C=0.01 (plain best, same as stack_pool.py).
    inp, C = "rank", 0.01
    print("inner-CV choices per outer fold were:", st3["chosen"], f"-> fixed final setting {inp}, C={C}")
    print(f"\n=== Final configuration: set {st3['best_set']} ({len(members)} members), input={inp}, C={C} ===")
    score, fa, test_dec, coef, oof = stack_cv(members, inp, C, want_test=True)
    print(f"nested CV AUC {score:.5f}  (baseline {BASELINE}, {score - BASELINE:+.5f})   fold AUCs {fmt(fa)}")

    print("\nLeave one group out (AUC change when a whole source dataset is removed):")
    logo = {}
    for g in sorted(set(group[n] for n in members)):
        keep = [n for n in members if group[n] != g]
        s, _ = stack_cv(keep, inp, C)
        logo[g] = s
        print(f"  without {g:12s} ({len(members) - len(keep):3d} members)  {s:.5f}  ({s - score:+.5f})", flush=True)

    ci = [idx[n] for n in members]
    sd = X[inp][:, ci].std(axis=0)
    w = pd.DataFrame({"member": members, "group": [group[n] for n in members], "coef": coef, "coef_x_std": coef * sd,
                      "single_auc": [auc1[n] for n in members]})
    w["label"] = w["member"].map(alex_label).fillna("")
    w = w.reindex(w["coef_x_std"].abs().sort_values(ascending=False).index)
    print("\nTop 15 members by stack weight (mean coefficient of the 5 fold stackers x input std):")
    print(w.head(15).round(5).to_string(index=False))
    print("\nWeight share by group (sum of |coef x std|):")
    print((w.assign(a=w["coef_x_std"].abs()).groupby("group")["a"].sum() / w["coef_x_std"].abs().sum()).sort_values(ascending=False).round(3).to_string())

    sub = pd.DataFrame({"id": test_ids, "is_fraud": 1 / (1 + np.exp(-test_dec))})
    sub.to_csv("submission_pool2.csv", index=False)
    w.to_csv(f"{POOL}/final_weights.csv", index=False)
    json.dump({"set": st3["best_set"], "n_members": len(members), "input": inp, "C": C, "auc": score, "folds": fa, "logo": logo},
              open(f"{POOL}/stage4_results.json", "w"), indent=1)
    if os.path.exists("submission_pool.csv"):
        old = pd.read_csv("submission_pool.csv")
        print(f"\nSpearman of new test predictions vs submission_pool.csv: {sub['is_fraud'].corr(old['is_fraud'], method='spearman'):.5f}")
    print(f"saved submission_pool2.csv ({len(sub)} rows, mean {sub['is_fraud'].mean():.5f}, NaN {int(sub['is_fraud'].isna().sum())})")
    log("done")
