"""Final round, Part A: ONE configuration declared in advance.

  a. the 212 members of stack_pool4.py config c (must reproduce 0.95264)
  e. a + every honest member accepted in rounds 5, 6 and 7 (pool/accepted5/6/7_*, already de-duplicated)

Default run: nested CV for a and e and the fixed decision rule.   --final: saves pool/pool9_stack_test.npz (e's test logits)
ONLY if e passed. Same stacker as before: rank-logit inputs, L2 logistic regression C=0.01 (newton-cholesky), nested 5-fold
CV on StratifiedKFold(5, shuffle=True, random_state=42). Rule: a gain only at >= 2 standard errors AND >= 4 of 5 folds higher.
No other subset is scored. Existing files are not modified.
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
BASE_212 = 0.95264
FINAL = "--final" in sys.argv
RES = f"{POOL}/pool9_results.json"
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

# ------------------------------------------------------------------ round 4 members (stack_pool4 config c) -> 212
acc4 = json.load(open(f"{POOL}/accepted4_names.json"))
B_oof, B_test = np.load(f"{POOL}/accepted4_oof.npy", mmap_mode="r"), np.load(f"{POOL}/accepted4_test.npy", mmap_mode="r")
for j, (n, g) in enumerate(zip(acc4["names"], acc4["groups"])):
    add(n, B_oof[:, j], B_test[:, j], g, "cur")
assert len(names) == 212, len(names)
log("rebuilt the 212 members of stack_pool4 (config c)")

# ------------------------------------------------------------------ accepted members of rounds 5, 6 and 7
for rr in (5, 6, 7):
    accr = json.load(open(f"{POOL}/accepted{rr}_names.json"))
    Ro, Rt = np.load(f"{POOL}/accepted{rr}_oof.npy", mmap_mode="r"), np.load(f"{POOL}/accepted{rr}_test.npy", mmap_mode="r")
    for j, (n, g) in enumerate(zip(accr["names"], accr["groups"])):
        add(f"r{rr}:{n.split('|')[0] if n.startswith('alex_') else n}", Ro[:, j], Rt[:, j], g, f"r{rr}")
    log(f"+ {len(accr['names'])} round {rr} members")
X, XT = np.column_stack(cols), np.column_stack(tcols)
del cols, tcols
idx = {n: i for i, n in enumerate(names)}
SETS = {"a": [n for n in names if tier[n] == "cur"], "e": list(names)}
assert len(SETS["a"]) == 212 and len(SETS["e"]) == 346, {k: len(v) for k, v in SETS.items()}
DESC = {"a": "a. current 212 members", "e": "e. a + all accepted members of rounds 5, 6, 7"}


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
    return roc_auc_score(y, oof), fa, np.array([r[1] for r in res]), np.mean([r[2] for r in res], axis=0), oof


fmt = lambda a: " ".join(f"{x:.5f}" for x in a)
dfmt = lambda a: " ".join(f"{x:+.5f}" for x in a)
se = lambda d: float(np.std(d, ddof=1) / np.sqrt(len(d)))

if not FINAL:
    out = {"n": {k: len(v) for k, v in SETS.items()}}
    print("\n=== Nested CV (rank-logit, C=0.01) ===")
    sa, fa_a, _, _, _ = stack_cv(SETS["a"])
    print(f"{DESC['a']:48s} {len(SETS['a']):4d}  {sa:.5f}   {fmt(fa_a)}")
    print(f"   reproduces {BASE_212}: {'YES' if abs(sa - BASE_212) < 5e-6 else 'NO'} (difference {sa - BASE_212:+.6f})", flush=True)
    se_, fa_e, _, coef, _ = stack_cv(SETS["e"])
    d = fa_e - fa_a
    s_, up = se(d), int((d > 0).sum())
    ok = bool(d.mean() > 0 and d.mean() >= 2 * s_ and up >= 4)
    print(f"{DESC['e']:48s} {len(SETS['e']):4d}  {se_:.5f}   {fmt(fa_e)}")
    print(f"   vs a: pooled {se_ - sa:+.5f} | per fold {dfmt(d)} | mean {d.mean():+.6f} | SE {s_:.6f} | mean/SE {d.mean() / s_:.1f} | folds up {up}/5 | "
          f"passes the rule: {'YES' if ok else 'no'}")
    out["a"], out["e"] = {"auc": sa, "folds": fa_a.tolist()}, {"auc": se_, "folds": fa_e.tolist(), "fold_diff": d.tolist(), "mean": float(d.mean()),
                                                               "se": s_, "t": float(d.mean() / s_), "folds_up": up, "passes": ok, "pooled_diff": se_ - sa}
    ci = [idx[n] for n in SETS["e"]]
    w = pd.DataFrame({"member": SETS["e"], "group": [group[n] for n in SETS["e"]], "tier": [tier[n] for n in SETS["e"]], "coef": coef,
                      "coef_x_std": coef * X[:, ci].std(axis=0), "single_auc": [auc1[n] for n in SETS["e"]]})
    w = w.reindex(w["coef_x_std"].abs().sort_values(ascending=False).index).reset_index(drop=True)
    w.insert(0, "rank", np.arange(1, len(w) + 1))
    w.to_csv(f"{POOL}/pool9_weights_e.csv", index=False)
    share = (w.assign(a=w["coef_x_std"].abs()).groupby("tier")["a"].sum() / w["coef_x_std"].abs().sum()).to_dict()
    out["weight_share_by_tier"] = share
    print("weight share by tier in e:", {k: round(v, 3) for k, v in share.items()})
    print("top round 7 members by weight:")
    print(w[w["tier"] == "r7"].head(8).round(5).to_string(index=False))
    json.dump(out, open(RES, "w"), indent=1)
    log(f"saved {RES}")
else:
    st = json.load(open(RES))
    if not st["e"]["passes"]:
        print("\nConfiguration e did not pass the rule: no stack output is saved.")
        sys.exit(0)
    s, fa, test_k, _, oof = stack_cv(SETS["e"])
    np.savez(f"{POOL}/pool9_stack_test.npz", oof_logit=oof.astype(np.float32), test_logit_folds=test_k.astype(np.float32), fold_auc=fa, auc=s)
    log("saved pool/pool9_stack_test.npz")
