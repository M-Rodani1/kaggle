"""Round 6: the 212 members of stack_pool4.py (config c), with the round 5 and round 6 accepted members as options.

Stage 3 (default):  .venv/bin/python stack_pool8.py           -> configs a-d, the fixed decision rule, leave-one-source-out
Stage 4 (--final):  .venv/bin/python stack_pool8.py --final   -> submission_pool8.csv, ONLY if a configuration passed the rule

Same stacker as before: rank-logit inputs, L2 logistic regression C=0.01 (newton-cholesky), nested 5-fold CV on
StratifiedKFold(5, shuffle=True, random_state=42). Rule fixed in advance: a configuration is a gain only if its mean
per-fold difference vs (a) is >= 2 standard errors AND >= 4 of 5 folds are higher. Existing files are not modified.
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
RES = f"{POOL}/pool8_results.json"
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

# ------------------------------------------------------------------ round 5 and round 6 accepted members
acc5 = json.load(open(f"{POOL}/accepted5_names.json"))
D_oof, D_test = np.load(f"{POOL}/accepted5_oof.npy", mmap_mode="r"), np.load(f"{POOL}/accepted5_test.npy", mmap_mode="r")
for j, (n, g) in enumerate(zip(acc5["names"], acc5["groups"])):
    nm = n.split("|")[0] if n.startswith("alex_") else n
    add(nm, D_oof[:, j], D_test[:, j], {"alexchilton": "alexchilton_r5", "demidov": "demidov_nov17"}.get(g, g), "r5")
acc6 = json.load(open(f"{POOL}/accepted6_names.json"))
E_oof, E_test = np.load(f"{POOL}/accepted6_oof.npy", mmap_mode="r"), np.load(f"{POOL}/accepted6_test.npy", mmap_mode="r")
family = {}
for j, (n, g, f) in enumerate(zip(acc6["names"], acc6["groups"], acc6["family"])):
    nm = n.split("|")[0] if n.startswith("alex_") else n
    if n.startswith("alex_"):
        label[nm] = n.split("|")[1]
    add(nm, E_oof[:, j], E_test[:, j], {"alexchilton": "alexchilton_r6"}.get(g, g), "r6")
    family[nm] = f
assert all(d is None for d in acc6["dup_round5"]), "a round 6 member duplicates a round 5 member: prune before config d"
log(f"+ {len(acc5['names'])} round 5 and {len(acc6['names'])} round 6 members -> {len(names)} in all; "
    f"round 6 neural nets: {[n for n in family if family[n] == 'neural net']}")

X, XT = np.column_stack(cols), np.column_stack(tcols)
del cols, tcols
idx = {n: i for i, n in enumerate(names)}
CUR = [n for n in names if tier[n] == "cur"]
R5, R6 = [n for n in names if tier[n] == "r5"], [n for n in names if tier[n] == "r6"]
SETS = {"a": CUR, "b": CUR + R6, "c": CUR + [n for n in R6 if family[n] == "neural net"], "d": CUR + R5 + R6}
DESC = {"a": "a. current 212 members", "b": "b. a + all accepted round 6 members", "c": "c. a + round 6 neural-net members only",
        "d": "d. a + round 5 + round 6 accepted members"}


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


def judge(fa, fa0):
    d = fa - fa0
    s_, up = se(d), int((d > 0).sum())
    return dict(fold_diff=d.tolist(), mean=float(d.mean()), se=s_, t=float(d.mean() / s_) if s_ > 0 else 0.0, folds_up=up,
                passes=bool(d.mean() > 0 and d.mean() >= 2 * s_ and up >= 4))


if not FINAL:
    out = {"n": {k: len(v) for k, v in SETS.items()}, "neural": [n for n in family if family[n] == "neural net"]}
    print("\n=== Nested CV (rank-logit, C=0.01) ===")
    R = {}
    for k in "abcd":
        s, fa, _, coef = stack_cv(SETS[k])
        R[k] = (s, fa, coef)
        out[k] = {"auc": s, "folds": fa.tolist()}
        print(f"{DESC[k]:46s} {len(SETS[k]):4d}  {s:.5f}   {fmt(fa)}")
        if k == "a":
            print(f"   reproduces {BASE_212}: {'YES' if abs(s - BASE_212) < 5e-6 else 'NO'} (difference {s - BASE_212:+.6f})", flush=True)
        else:
            j = judge(fa, R["a"][1])
            out[k].update(j, pooled_diff=s - R["a"][0])
            print(f"   vs a: pooled {s - R['a'][0]:+.5f} | per fold {dfmt(j['fold_diff'])} | mean {j['mean']:+.6f} | SE {j['se']:.6f} | mean/SE {j['t']:.1f} | "
                  f"folds up {j['folds_up']}/5 | passes the rule: {'YES' if j['passes'] else 'no'}", flush=True)
    passed = [k for k in "bcd" if out[k]["passes"]]
    out["passed"] = passed
    print(f"\nConfigurations passing the rule (mean >= 2 SE and >= 4 of 5 folds higher): {passed if passed else 'none'}")

    sb, fa_b = R["b"][0], R["b"][1]
    print("\n=== Round 6 sources: left out of config b, and added alone to config a ===")
    logo = {}
    for g in sorted(set(group[n] for n in R6)):
        mem = [n for n in R6 if group[n] == g]
        s1, f1, _, _ = stack_cv([n for n in SETS["b"] if n not in mem])
        s2, f2, _, _ = stack_cv(CUR + mem)
        logo[g] = dict(members=len(mem), without_auc=s1, without_change=s1 - sb, without_fold_change=(f1 - fa_b).tolist(), without_se=se(f1 - fa_b),
                       alone_auc=s2, alone_change=s2 - R["a"][0], alone=judge(f2, R["a"][1]))
        print(f"  {g:15s} ({len(mem):2d} members)  b without it {s1:.5f} ({s1 - sb:+.5f}, SE {se(f1 - fa_b):.5f})  |  a plus it alone {s2:.5f} "
              f"({s2 - R['a'][0]:+.5f}; per fold {dfmt(logo[g]['alone']['fold_diff'])}; mean/SE {logo[g]['alone']['t']:.1f}; up {logo[g]['alone']['folds_up']}/5)", flush=True)
    out["logo"] = logo

    for k in "bd":
        members, coef = SETS[k], R[k][2]
        ci = [idx[n] for n in members]
        w = pd.DataFrame({"member": members, "group": [group[n] for n in members], "tier": [tier[n] for n in members], "family": [family.get(n, "") for n in members],
                          "coef": coef, "coef_x_std": coef * X[:, ci].std(axis=0), "single_auc": [auc1[n] for n in members]})
        w = w.reindex(w["coef_x_std"].abs().sort_values(ascending=False).index).reset_index(drop=True)
        w.insert(0, "rank", np.arange(1, len(w) + 1))
        w.to_csv(f"{POOL}/pool8_weights_{k}.csv", index=False)
        if k == "b":
            print("\nRound 6 members by weight in config b (top 10):")
            print(w[w["tier"] == "r6"].head(10).round(5).to_string(index=False))
            share = w.assign(a=w["coef_x_std"].abs()).groupby("tier")["a"].sum() / w["coef_x_std"].abs().sum()
            out["weight_share_r6_in_b"] = float(share.get("r6", 0.0))
            print(f"weight share of all round 6 members in config b: {out['weight_share_r6_in_b']:.3f}")
    json.dump(out, open(RES, "w"), indent=1)
    log(f"saved {RES}")
else:
    st = json.load(open(RES))
    if not st["passed"]:
        print("\nNo configuration passed the rule: no submission is written.")
        sys.exit(0)
    best = max(st["passed"], key=lambda k: st[k]["auc"])
    members = SETS[best]
    score, fa, test_dec, _ = stack_cv(members)
    assert abs(score - st[best]["auc"]) < 1e-6
    print(f"\n=== Final: config {best} ({len(members)} members), nested CV AUC {score:.5f}   {fmt(fa)} ===")
    sub = pd.DataFrame({"id": test_ids, "is_fraud": 1 / (1 + np.exp(-test_dec))})
    sub.to_csv("submission_pool8.csv", index=False)
    print(f"saved submission_pool8.csv ({len(sub)} rows, mean {sub['is_fraud'].mean():.5f}, NaN {int(sub['is_fraud'].isna().sum())})")
    cmp = {}
    for f in ["submission_pool4.csv", "submission_pool3.csv"]:
        old = pd.read_csv(f)
        assert (old["id"].values == test_ids).all()
        cmp[f] = float(sub["is_fraud"].corr(old["is_fraud"], method="spearman"))
        print(f"Spearman with {f}: {cmp[f]:.5f}")
    st["final"] = {"config": best, "members": len(members), "auc": score, "folds": fa.tolist(), "spearman": cmp, "mean_pred": float(sub["is_fraud"].mean())}
    json.dump(st, open(RES, "w"), indent=1)
    log("done")
