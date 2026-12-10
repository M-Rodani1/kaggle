"""Wider stack, round 4: the 149 members of stack_pool3.py plus the sources validated by pool/validate_pool4.py.

Stage 3 (default):  .venv/bin/python stack_pool4.py           -> configs a/b/c, leave-one-group-out, top weights
Stage 4 (--final):  .venv/bin/python stack_pool4.py --final   -> submission_pool4.csv from the best configuration

Same stacker as before: rank-logit inputs, L2 logistic regression C=0.01 (newton-cholesky), nested 5-fold CV on
StratifiedKFold(5, shuffle=True, random_state=42). Existing files are not modified.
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
C_REG = 0.01
BASE_149 = 0.95222
FINAL = "--final" in sys.argv
RES = f"{POOL}/pool4_results.json"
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


def zrank(col):
    r = pd.Series(col).rank().values
    r = r - r.mean()
    return r / np.sqrt((r ** 2).sum())


names, group, tier, auc1 = [], {}, {}, {}
cols, tcols = [], []


def add(name, oof, test, grp, tr):
    oof, test = np.asarray(oof, dtype=np.float64), np.asarray(test, dtype=np.float64)
    assert oof.shape == (n_train,) and test.shape == (n_test,), f"{name}: wrong length"
    assert np.isfinite(oof).all() and np.isfinite(test).all(), f"{name}: has missing values"
    assert name not in group, name
    names.append(name)
    group[name], tier[name], auc1[name] = grp, tr, roc_auc_score(y, oof)
    cols.append(rank_logit(oof).astype(np.float32))
    tcols.append(rank_logit(test).astype(np.float32))


# ------------------------------------------------------------------ the 149 members of stack_pool3 (same order)
for n in ["ag_full", "ag_freq", "mlp", "E5_te_digits", "E6_glm_trees"]:
    o = pd.read_csv(f"oof_{n}.csv")
    t = pd.read_csv(f"test_{n}.csv" if os.path.exists(f"test_{n}.csv") else f"submission_{n}.csv")
    assert (o["id"].values == train["id"].values).all() and (t["id"].values == test_ids).all(), n
    add(n, o["is_fraud"], t["is_fraud"], "own", "cur")
bank = f"{POOL}/bank"
man = pd.read_csv(f"{bank}/manifest.csv")
for n in man.loc[man["core"], "name"]:
    add(f"bank_{n}", np.load(f"{bank}/oof_{n}.npy"), np.load(f"{bank}/test_{n}.npy"), "bank", "cur")
add("gpt2_masaya", np.load(f"{POOL}/gpt2/oof.npy"), np.load(f"{POOL}/gpt2/test.npy"), "gpt2_masaya", "cur")
add("lm_megayak", np.load(f"{POOL}/lm/lm_oof.npy"), np.load(f"{POOL}/lm/lm_test.npy"), "lm_megayak", "cur")
acc = json.load(open(f"{POOL}/accepted_names.json"))
A_oof, A_test = np.load(f"{POOL}/accepted_oof.npy", mmap_mode="r"), np.load(f"{POOL}/accepted_test.npy", mmap_mode="r")
for j, (n, g) in enumerate(zip(acc["names"], acc["groups"])):
    add(n.split("|")[0] if n.startswith("alex_") else n, A_oof[:, j], A_test[:, j], g, "cur")
label = {n.split("|")[0]: n.split("|")[1] for n in acc["names"] if n.startswith("alex_")}
Z = [zrank(c) for c in cols]
for n in man.loc[~man["core"]].sort_values("oof_auc", ascending=False)["name"]:
    o = np.load(f"{bank}/oof_{n}.npy")
    z = zrank(o)
    if max(z @ zz for zz in Z) > 0.999:
        continue
    add(f"bank_{n}", o, np.load(f"{bank}/test_{n}.npy"), "bank", "cur")
    Z.append(z)
del Z
o, t = pd.read_csv("oof_gpt2_own.csv"), pd.read_csv("test_gpt2_own.csv")
assert (o["id"].values == train["id"].values).all() and (t["id"].values == test_ids).all()
add("gpt2_own", o["is_fraud"], t["is_fraud"], "gpt2_own", "cur")
assert len(names) == 149, len(names)
log("rebuilt the 149 members of stack_pool3")

# ------------------------------------------------------------------ new members accepted by pool/validate_pool4.py
acc4 = json.load(open(f"{POOL}/accepted4_names.json"))
B_oof, B_test = np.load(f"{POOL}/accepted4_oof.npy", mmap_mode="r"), np.load(f"{POOL}/accepted4_test.npy", mmap_mode="r")
for j, (n, g, s) in enumerate(zip(acc4["names"], acc4["groups"], acc4["split"])):
    add(n, B_oof[:, j], B_test[:, j], g, "new_shared" if s == "shared" else "new_other")
log(f"+ new members: {sum(t == 'new_shared' for t in tier.values())} on the shared split, "
    f"{sum(t == 'new_other' for t in tier.values())} on another split -> {len(names)} in all")

X, XT = np.column_stack(cols), np.column_stack(tcols)
del cols, tcols
idx = {n: i for i, n in enumerate(names)}
SETS = {"a": [n for n in names if tier[n] == "cur"],
        "b": [n for n in names if tier[n] in ("cur", "new_shared")],
        "c": list(names)}
DESC = {"a": "a. current 149 members", "b": "b. a + new members on the shared 5-fold split", "c": "c. b + other-split members"}


def fit_predict(ci, tr, va):
    lr = LogisticRegression(C=C_REG, tol=1e-8, max_iter=200, solver="newton-cholesky")
    lr.fit(X[np.ix_(tr, ci)].astype(np.float64), y[tr])
    return (lr.decision_function(X[np.ix_(va, ci)].astype(np.float64)),
            lr.decision_function(XT[:, ci].astype(np.float64)), lr.coef_[0].copy())


def stack_cv(members):
    ci = [idx[n] for n in members]
    res = Parallel(n_jobs=5, backend="threading")(delayed(fit_predict)(ci, tr, va) for tr, va in folds)
    oof = np.zeros(n_train)
    for (tr, va), r in zip(folds, res):
        oof[va] = r[0]
    fa = np.array([roc_auc_score(y[va], oof[va]) for _, va in folds])
    return roc_auc_score(y, oof), fa, np.mean([r[1] for r in res], axis=0), np.mean([r[2] for r in res], axis=0)


fmt = lambda a: " ".join(f"{x:.5f}" for x in a)
dfmt = lambda a: " ".join(f"{x:+.5f}" for x in a)
se = lambda d: float(np.std(d, ddof=1) / np.sqrt(len(d)))

if not FINAL:
    out = {"n": {k: len(v) for k, v in SETS.items()}}
    print("\n=== Nested CV (rank-logit, C=0.01) ===")
    R = {}
    for k in "abc":
        s, fa, _, coef = stack_cv(SETS[k])
        R[k] = (s, fa, coef)
        line = f"{DESC[k]:48s} {len(SETS[k]):4d}  {s:.5f}   {fmt(fa)}"
        if k == "a":
            line += f"\n   reproduces {BASE_149}: {'YES' if abs(s - BASE_149) < 5e-6 else 'NO'} (difference {s - BASE_149:+.6f})"
        else:
            d = fa - R["a"][1]
            line += (f"\n   vs a: pooled {s - R['a'][0]:+.5f} | per fold {dfmt(d)} | mean {d.mean():+.5f} | SE {se(d):.5f} | "
                     f"mean/SE {d.mean() / se(d):.1f} | folds up {int((d > 0).sum())}/5")
        if k == "c":
            d = fa - R["b"][1]
            line += f"\n   vs b: pooled {s - R['b'][0]:+.5f} | per fold {dfmt(d)} | mean {d.mean():+.5f} | SE {se(d):.5f} | mean/SE {d.mean() / se(d):.1f}"
        print(line, flush=True)
        out[k] = {"auc": s, "folds": fa.tolist()}
    best = max("abc", key=lambda k: R[k][0])
    out["best"] = best
    members = SETS[best]
    score, fa_best, coef = R[best]
    print(f"\nbest configuration: {best} ({len(members)} members, {score:.5f})")

    print(f"\n=== Leave one group out on config {best} (group = source) ===")
    logo = {}
    for g in sorted(set(group[n] for n in members)):
        keep = [n for n in members if group[n] != g]
        s, fa, _, _ = stack_cv(keep)
        d = fa - fa_best
        logo[g] = {"members": len(members) - len(keep), "auc": s, "change": s - score, "fold_change": d.tolist(), "se": se(d)}
        print(f"  without {g:13s} ({len(members) - len(keep):3d} members)  {s:.5f}  ({s - score:+.5f})  SE {se(d):.5f}", flush=True)
    newg = sorted(set(group[n] for n in members if tier[n] != "cur"))
    if best != "a":
        s, fa, _, _ = stack_cv([n for n in members if group[n] != "sameer" and group[n] != "sadam" or tier[n] == "cur"])
        print(f"  (check) without the new sameer + sadam v6 members only: {s:.5f} ({s - score:+.5f})")
    out["logo"] = logo

    ci = [idx[n] for n in members]
    w = pd.DataFrame({"member": members, "group": [group[n] for n in members], "tier": [tier[n] for n in members], "coef": coef,
                      "coef_x_std": coef * X[:, ci].std(axis=0), "single_auc": [auc1[n] for n in members]})
    w["label"] = w["member"].map(label).fillna("")
    w = w.reindex(w["coef_x_std"].abs().sort_values(ascending=False).index).reset_index(drop=True)
    w.insert(0, "rank", np.arange(1, len(w) + 1))
    print("\nTop 15 members by stack weight (mean coefficient of the 5 fold stackers x input std):")
    print(w.head(15).round(5).to_string(index=False))
    share = w.assign(a=w["coef_x_std"].abs()).groupby("group")["a"].sum() / w["coef_x_std"].abs().sum()
    print("\nWeight share by group (sum of |coef x std|):")
    print(share.sort_values(ascending=False).round(3).to_string())
    w.to_csv(f"{POOL}/pool4_weights.csv", index=False)
    out["weight_share"] = share.to_dict()
    json.dump(out, open(RES, "w"), indent=1)
    log(f"saved {RES}")
else:
    st = json.load(open(RES))
    members = SETS[st["best"]]
    score, fa, test_dec, _ = stack_cv(members)
    assert abs(score - st[st["best"]]["auc"]) < 1e-6, (score, st[st["best"]]["auc"])
    print(f"\n=== Final: config {st['best']} ({len(members)} members), nested CV AUC {score:.5f}   {fmt(fa)} ===")
    sub = pd.DataFrame({"id": test_ids, "is_fraud": 1 / (1 + np.exp(-test_dec))})
    sub.to_csv("submission_pool4.csv", index=False)
    print(f"saved submission_pool4.csv ({len(sub)} rows, mean {sub['is_fraud'].mean():.5f}, NaN {int(sub['is_fraud'].isna().sum())})")
    cmp = {}
    for f in ["submission_pool3.csv", "submission_pool2.csv", "submission_pool.csv"]:
        if os.path.exists(f):
            old = pd.read_csv(f)
            assert (old["id"].values == test_ids).all()
            cmp[f] = float(sub["is_fraud"].corr(old["is_fraud"], method="spearman"))
            print(f"Spearman with {f}: {cmp[f]:.5f}")
    st["final"] = {"config": st["best"], "members": len(members), "auc": score, "folds": fa.tolist(), "spearman": cmp,
                   "mean_pred": float(sub["is_fraud"].mean())}
    json.dump(st, open(RES, "w"), indent=1)
    log("done")
