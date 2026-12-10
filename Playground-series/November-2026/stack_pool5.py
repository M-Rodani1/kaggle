"""Wider stack, round 5: the 212 members of stack_pool4.py (config c) plus the sources validated by pool/validate_pool5.py.

Stage 3 (default):  .venv/bin/python stack_pool5.py           -> configs a/b, leave-one-group-out for the new sources, top weights
Stage 4 (--final):  .venv/bin/python stack_pool5.py --final   -> submission_pool5.csv from config b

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
BASE_212 = 0.95264
FINAL = "--final" in sys.argv
RES = f"{POOL}/pool5_results.json"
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

# ------------------------------------------------------------------ round 5 members accepted by pool/validate_pool5.py
acc5 = json.load(open(f"{POOL}/accepted5_names.json"))
D_oof, D_test = np.load(f"{POOL}/accepted5_oof.npy", mmap_mode="r"), np.load(f"{POOL}/accepted5_test.npy", mmap_mode="r")
RENAME = {"alexchilton": "alexchilton_new", "demidov": "demidov_nov17"}     # keep the new members of old sources as their own group
flagged = []
for j, (n, g, nt) in enumerate(zip(acc5["names"], acc5["groups"], acc5["notes"])):
    nm = n.split("|")[0] if n.startswith("alex_") else n
    if n.startswith("alex_"):
        label[nm] = n.split("|")[1]
    add(nm, D_oof[:, j], D_test[:, j], RENAME.get(g, g), "new5")
    if nt:
        flagged.append(nm)
log(f"+ {len(acc5['names'])} round 5 members -> {len(names)} in all ({len(flagged)} flagged: early stopping on the scored fold)")

X, XT = np.column_stack(cols), np.column_stack(tcols)
del cols, tcols
idx = {n: i for i, n in enumerate(names)}
SETS = {"a": [n for n in names if tier[n] == "cur"], "b": list(names)}
DESC = {"a": "a. current 212 members (stack_pool4 config c)", "b": "b. a + accepted round 5 members"}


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


def versus(s, fa, s0, fa0, what):
    d = fa - fa0
    return (f"   vs {what}: pooled {s - s0:+.5f} | per fold {dfmt(d)} | mean {d.mean():+.5f} | SE {se(d):.5f} | "
            f"mean/SE {d.mean() / se(d):.1f} | folds up {int((d > 0).sum())}/5")


if not FINAL:
    out = {"n": {k: len(v) for k, v in SETS.items()}, "flagged": flagged}
    print("\n=== Nested CV (rank-logit, C=0.01) ===")
    sa, fa_a, _, _ = stack_cv(SETS["a"])
    print(f"{DESC['a']:48s} {len(SETS['a']):4d}  {sa:.5f}   {fmt(fa_a)}")
    print(f"   reproduces {BASE_212}: {'YES' if abs(sa - BASE_212) < 5e-6 else 'NO'} (difference {sa - BASE_212:+.6f})", flush=True)
    sb, fa_b, _, coef = stack_cv(SETS["b"])
    print(f"{DESC['b']:48s} {len(SETS['b']):4d}  {sb:.5f}   {fmt(fa_b)}")
    print(versus(sb, fa_b, sa, fa_a, "a"), flush=True)
    out["a"], out["b"] = {"auc": sa, "folds": fa_a.tolist()}, {"auc": sb, "folds": fa_b.tolist()}
    s2, fa2, _, _ = stack_cv([n for n in SETS["b"] if n not in flagged])
    print(f"{'b without the ' + str(len(flagged)) + ' flagged members':48s} {len(SETS['b']) - len(flagged):4d}  {s2:.5f}   {fmt(fa2)}")
    print(versus(s2, fa2, sa, fa_a, "a"))
    print(versus(s2, fa2, sb, fa_b, "b"), flush=True)
    out["b_unflagged"] = {"auc": s2, "folds": fa2.tolist(), "n": len(SETS["b"]) - len(flagged)}

    members = SETS["b"]
    print("\n=== Leave one new source out of config b ===")
    logo = {}
    for g in sorted(set(group[n] for n in members if tier[n] == "new5")):
        keep = [n for n in members if not (group[n] == g and tier[n] == "new5")]
        s, fa, _, _ = stack_cv(keep)
        d = fa - fa_b
        logo[g] = {"members": len(members) - len(keep), "auc": s, "change": s - sb, "fold_change": d.tolist(), "se": se(d)}
        print(f"  without {g:16s} ({len(members) - len(keep):2d} members)  {s:.5f}  ({s - sb:+.5f})  per fold {dfmt(d)}  SE {se(d):.5f}", flush=True)
    print("\n=== Add one new source alone to config a ===")
    alone = {}
    for g in sorted(logo):
        s, fa, _, _ = stack_cv(SETS["a"] + [n for n in members if group[n] == g and tier[n] == "new5"])
        d = fa - fa_a
        alone[g] = {"auc": s, "change": s - sa, "fold_change": d.tolist(), "se": se(d)}
        print(f"  a + {g:16s} {s:.5f}  ({s - sa:+.5f})  per fold {dfmt(d)}  SE {se(d):.5f}", flush=True)
    out["logo"], out["alone"] = logo, alone

    ci = [idx[n] for n in members]
    w = pd.DataFrame({"member": members, "group": [group[n] for n in members], "tier": [tier[n] for n in members], "coef": coef,
                      "coef_x_std": coef * X[:, ci].std(axis=0), "single_auc": [auc1[n] for n in members]})
    w["label"] = w["member"].map(label).fillna("")
    w = w.reindex(w["coef_x_std"].abs().sort_values(ascending=False).index).reset_index(drop=True)
    w.insert(0, "rank", np.arange(1, len(w) + 1))
    print("\nTop 15 members by stack weight (config b):")
    print(w.head(15).round(5).to_string(index=False))
    print("\nRound 5 members by weight:")
    print(w[w["tier"] == "new5"].head(12).round(5).to_string(index=False))
    share = w.assign(a=w["coef_x_std"].abs()).groupby("group")["a"].sum() / w["coef_x_std"].abs().sum()
    print("\nWeight share of the new sources:", {g: round(float(share[g]), 3) for g in sorted(logo)})
    w.to_csv(f"{POOL}/pool5_weights.csv", index=False)
    out["weight_share"] = share.to_dict()
    json.dump(out, open(RES, "w"), indent=1)
    log(f"saved {RES}")
else:
    st = json.load(open(RES))
    members = SETS["b"]
    score, fa, test_dec, _ = stack_cv(members)
    assert abs(score - st["b"]["auc"]) < 1e-6, (score, st["b"]["auc"])
    print(f"\n=== Final: config b ({len(members)} members), nested CV AUC {score:.5f}   {fmt(fa)} ===")
    sub = pd.DataFrame({"id": test_ids, "is_fraud": 1 / (1 + np.exp(-test_dec))})
    sub.to_csv("submission_pool5.csv", index=False)
    print(f"saved submission_pool5.csv ({len(sub)} rows, mean {sub['is_fraud'].mean():.5f}, NaN {int(sub['is_fraud'].isna().sum())})")
    cmp = {}
    for f in ["submission_pool4.csv", "submission_pool3.csv", "submission_pool2.csv"]:
        if os.path.exists(f):
            old = pd.read_csv(f)
            assert (old["id"].values == test_ids).all()
            cmp[f] = float(sub["is_fraud"].corr(old["is_fraud"], method="spearman"))
            print(f"Spearman with {f}: {cmp[f]:.5f}")
    st["final"] = {"config": "b", "members": len(members), "auc": score, "folds": fa.tolist(), "spearman": cmp,
                   "mean_pred": float(sub["is_fraud"].mean())}
    json.dump(st, open(RES, "w"), indent=1)
    log("done")
