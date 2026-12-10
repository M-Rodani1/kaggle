"""stack_pool2's final stack (148 members, rank-logit, C=0.01) plus my own GPT-2 target-first member.

Run:  .venv/bin/python stack_pool3.py
The 148 members are built exactly as in stack_pool2.py (which is left untouched); gpt2_own is added last as its
own group. Writes submission_pool3.csv, pool/pool3_results.json, pool/pool3_weights.csv.
"""
import json
import os
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import f_oneway
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

POOL = "pool"
INP_C = 0.01
BASE_148 = 0.95220
NEW = "gpt2_own"
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:7.1f}s]", *a, flush=True)


train = pd.read_csv("train.csv", usecols=["id", "is_fraud"])
test_ids = pd.read_csv("test.csv", usecols=["id"])["id"].values
y = train["is_fraud"].astype(int).values
n_train, n_test = len(y), len(test_ids)
folds = list(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(n_train), y))
my_fold = np.empty(n_train, dtype=np.int8)
for k, (_, va) in enumerate(folds):
    my_fold[va] = k


def rank_logit(v):
    r = pd.Series(v).rank(pct=True).values
    r = np.clip(r, 1e-6, 1 - 1e-6)
    return np.log(r / (1 - r))


def zrank(col):  # standardised ranks; dot product of two = Spearman correlation
    r = pd.Series(col).rank().values
    r = r - r.mean()
    return r / np.sqrt((r ** 2).sum())


names, group, auc1, raw_oof = [], {}, {}, {}
cols, tcols = [], []


def add(name, oof, test, grp):
    oof, test = np.asarray(oof, dtype=np.float64), np.asarray(test, dtype=np.float64)
    assert oof.shape == (n_train,) and test.shape == (n_test,), f"{name}: wrong length"
    assert np.isfinite(oof).all() and np.isfinite(test).all(), f"{name}: has missing values"
    names.append(name)
    group[name], auc1[name] = grp, roc_auc_score(y, oof)
    cols.append(rank_logit(oof).astype(np.float32))
    tcols.append(rank_logit(test).astype(np.float32))


# ------------------------------------------------------------------ the 148 members of stack_pool2 (same order)
for n in ["ag_full", "ag_freq", "mlp", "E5_te_digits", "E6_glm_trees"]:
    o = pd.read_csv(f"oof_{n}.csv")
    t = pd.read_csv(f"test_{n}.csv" if os.path.exists(f"test_{n}.csv") else f"submission_{n}.csv")
    assert (o["id"].values == train["id"].values).all() and (t["id"].values == test_ids).all(), n
    add(n, o["is_fraud"], t["is_fraud"], "own")
bank = f"{POOL}/bank"
man = pd.read_csv(f"{bank}/manifest.csv")
for n in man.loc[man["core"], "name"]:
    add(f"bank_{n}", np.load(f"{bank}/oof_{n}.npy"), np.load(f"{bank}/test_{n}.npy"), "bank")
add("gpt2_masaya", np.load(f"{POOL}/gpt2/oof.npy"), np.load(f"{POOL}/gpt2/test.npy"), "gpt2_masaya")
add("lm_megayak", np.load(f"{POOL}/lm/lm_oof.npy"), np.load(f"{POOL}/lm/lm_test.npy"), "lm_megayak")
acc = json.load(open(f"{POOL}/accepted_names.json"))
A_oof, A_test = np.load(f"{POOL}/accepted_oof.npy", mmap_mode="r"), np.load(f"{POOL}/accepted_test.npy", mmap_mode="r")
for j, (n, g) in enumerate(zip(acc["names"], acc["groups"])):
    add(n.split("|")[0] if n.startswith("alex_") else n, A_oof[:, j], A_test[:, j], g)
Z = [zrank(c) for c in cols]
for n in man.loc[~man["core"]].sort_values("oof_auc", ascending=False)["name"]:
    o = np.load(f"{bank}/oof_{n}.npy")
    z = zrank(o)
    if max(z @ zz for zz in Z) > 0.999:
        continue
    add(f"bank_{n}", o, np.load(f"{bank}/test_{n}.npy"), "bank")
    Z.append(z)
assert len(names) == 148, f"expected the 148 members of stack_pool2, got {len(names)}"
log(f"rebuilt the {len(names)} members of stack_pool2")

# ------------------------------------------------------------------ step 1: validate gpt2_own
print(f"\n=== 1. Validation of {NEW} ===")
o, t = pd.read_csv(f"oof_{NEW}.csv"), pd.read_csv(f"test_{NEW}.csv")
V = {}
V["columns"] = list(o.columns) == ["id", "is_fraud"] and list(t.columns) == ["id", "is_fraud"]
V["oof_rows"], V["test_rows"] = len(o), len(t)
V["length_ok"] = len(o) == n_train and len(t) == n_test
V["oof_nan"], V["test_nan"] = int((~np.isfinite(o["is_fraud"])).sum()), int((~np.isfinite(t["is_fraud"])).sum())
V["id_order_ok"] = V["length_ok"] and bool((o["id"].values == train["id"].values).all() and (t["id"].values == test_ids).all())
assert V["columns"] and V["length_ok"] and V["id_order_ok"] and V["oof_nan"] == 0 and V["test_nan"] == 0, V
go, gt = o["is_fraud"].values.astype(np.float64), t["is_fraud"].values.astype(np.float64)
V["oof_range"], V["test_range"] = [float(go.min()), float(go.max())], [float(gt.min()), float(gt.max())]
V["oof_mean"], V["test_mean"] = float(go.mean()), float(gt.mean())
V["auc"] = roc_auc_score(y, go)
V["fold_aucs"] = [roc_auc_score(y[va], go[va]) for _, va in folds]
print(f"columns ok {V['columns']} | rows {V['oof_rows']} / {V['test_rows']} (ok {V['length_ok']}) | NaN/inf {V['oof_nan']} / {V['test_nan']} | id order ok {V['id_order_ok']}")
print(f"value range OOF [{go.min():.3g}, {go.max():.4f}] test [{gt.min():.3g}, {gt.max():.4f}] | mean OOF {go.mean():.5f} test {gt.mean():.5f} (fraud rate {y.mean():.5f})")
print(f"pooled OOF AUC {V['auc']:.5f} | fold AUCs {' '.join(f'{a:.5f}' for a in V['fold_aucs'])} | leakage check (> 0.957): {'FAIL' if V['auc'] > 0.957 else 'ok'}")
for ref in ["lm_megayak", "gpt2_masaya"]:
    i = names.index(ref)
    fa = [roc_auc_score(y[va], cols[i][va]) for _, va in folds]
    print(f"   for comparison {ref:12s} {auc1[ref]:.5f} | {' '.join(f'{a:.5f}' for a in fa)}")

# shared-fold test: does the member shift by fold along MY split, relative to a 10-fold member (no alignment)?
ctrl = pd.read_csv(f"{POOL}/sadam/pair_oof_v6_glm10.csv")
assert (ctrl["id"].values == train["id"].values).all()
ctrl_rl = rank_logit(ctrl["is_fraud"].values)
ctrl2 = rank_logit(pd.read_csv(f"{POOL}/sadam/pair_oof_v6_gb_lgb.csv")["is_fraud"].values)


def fold_F(rl):
    d = rl - ctrl_rl
    return float(f_oneway(*[d[my_fold == k] for k in range(5)]).statistic)


g_rl = rank_logit(go)
V["fold_F"] = fold_F(g_rl)
V["fold_F_refs"] = {"10-fold control (sadam_v6_gb_lgb)": fold_F(ctrl2),
                    "lm_megayak (same recipe, verified split)": fold_F(cols[names.index("lm_megayak")].astype(np.float64)),
                    "gpt2_masaya (verified split)": fold_F(cols[names.index("gpt2_masaya")].astype(np.float64))}
print(f"shared-fold test, ANOVA F across my folds (about 1 = not on my split): {NEW} F = {V['fold_F']:.0f}")
for k, v in V["fold_F_refs"].items():
    print(f"   {k:42s} F = {v:.1f}")

zg = zrank(go)
rho = np.array([zg @ zz for zz in Z])
best_bank = max((n for n in names if group[n] == "bank"), key=auc1.get)
V["spearman"] = {"lm_megayak": float(rho[names.index("lm_megayak")]), "gpt2_masaya": float(rho[names.index("gpt2_masaya")]),
                 f"best bank member ({best_bank}, AUC {auc1[best_bank]:.5f})": float(rho[names.index(best_bank)])}
j = int(rho.argmax())
V["max_spearman"] = [names[j], float(rho[j])]
print("Spearman (OOF) with:")
for k, v in V["spearman"].items():
    print(f"   {k:50s} {v:.5f}")
print(f"   highest with any of the 148: {names[j]} {rho[j]:.5f} -> duplicate check (> 0.999): {'FAIL' if rho[j] > 0.999 else 'ok'}")
print(f"   for scale: lm_megayak vs gpt2_masaya {Z[names.index('lm_megayak')] @ Z[names.index('gpt2_masaya')]:.5f}")
t_rho = zrank(gt) @ zrank(np.load(f"{POOL}/lm/lm_test.npy"))
V["test_spearman_lm_megayak"] = float(t_rho)
print(f"test-row sanity: Spearman with lm_megayak on test {t_rho:.5f} (on OOF {V['spearman']['lm_megayak']:.5f})")
assert V["auc"] <= 0.957 and rho[j] <= 0.999, "member fails validation"
del Z

add(NEW, go, gt, NEW)
X, XT = np.column_stack(cols), np.column_stack(tcols)
del cols, tcols
idx = {n: i for i, n in enumerate(names)}
ALL = list(names)
OLD = [n for n in names if n != NEW]


# ------------------------------------------------------------------ stacker (same as stack_pool2: rank-logit, C=0.01)
def fit_predict(ci, tr, va):
    lr = LogisticRegression(C=INP_C, tol=1e-8, max_iter=200, solver="newton-cholesky")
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


fmt = lambda fa: " ".join(f"{a:.5f}" for a in fa)
dfmt = lambda fa: " ".join(f"{a:+.5f}" for a in fa)

print("\n=== 2. Nested CV: 148 members vs 148 + gpt2_own (rank-logit, C=0.01) ===")
sa, fa_a, _, _ = stack_cv(OLD)
print(f"a. 148 members             {sa:.5f}   {fmt(fa_a)}")
print(f"   reproduces {BASE_148}: {'YES' if abs(sa - BASE_148) < 5e-6 else 'NO'} (difference {sa - BASE_148:+.6f})", flush=True)
sb, fa_b, test_dec, coef = stack_cv(ALL)
d = fa_b - fa_a
se = d.std(ddof=1) / np.sqrt(len(d))
print(f"b. 148 + {NEW}        {sb:.5f}   {fmt(fa_b)}")
print(f"b - a pooled {sb - sa:+.5f} | per fold {dfmt(d)} | mean {d.mean():+.5f} | standard error {se:.5f} | mean/SE {d.mean() / se:.1f} | folds improved {int((d > 0).sum())}/5")

print("\n=== 3. Language-model ablations on (b) ===")
LMS = [NEW, "lm_megayak", "gpt2_masaya"]
abl = {}
for label, drop in [(f"without {g}", [g]) for g in LMS] + [("without all three language models", LMS)]:
    s, fa, _, _ = stack_cv([n for n in ALL if group[n] not in drop])
    dd = fa - fa_b
    abl[label] = {"auc": s, "change": s - sb, "fold_change": dd.tolist(), "se": float(dd.std(ddof=1) / np.sqrt(5))}
    print(f"  {label:36s} {s:.5f}  ({s - sb:+.5f})   per fold {dfmt(dd)}   SE {abl[label]['se']:.5f}", flush=True)

ci = [idx[n] for n in ALL]
w = pd.DataFrame({"member": ALL, "group": [group[n] for n in ALL], "coef": coef, "coef_x_std": coef * X[:, ci].std(axis=0),
                  "single_auc": [auc1[n] for n in ALL]})
w = w.reindex(w["coef_x_std"].abs().sort_values(ascending=False).index).reset_index(drop=True)
w.insert(0, "rank", np.arange(1, len(w) + 1))
print("\nTop 10 members by stack weight (mean coefficient of the 5 fold stackers x input std):")
print(w.head(10).round(5).to_string(index=False))
row = w[w["member"] == NEW].iloc[0]
print(f"\n{NEW}: weight {row['coef_x_std']:+.5f} (coef {row['coef']:+.5f}), rank {int(row['rank'])} of {len(w)}")
old_w = pd.read_csv(f"{POOL}/final_weights.csv").set_index("member")["coef_x_std"]
for n in ["lm_megayak", "gpt2_masaya"]:
    r2 = w[w["member"] == n].iloc[0]
    print(f"{n}: weight {r2['coef_x_std']:+.5f}, rank {int(r2['rank'])} (was {old_w[n]:+.5f} in the 148-member stack)")

print("\n=== 4. Submission ===")
sub = pd.DataFrame({"id": test_ids, "is_fraud": 1 / (1 + np.exp(-test_dec))})
sub.to_csv("submission_pool3.csv", index=False)
rho2 = sub["is_fraud"].corr(pd.read_csv("submission_pool2.csv")["is_fraud"], method="spearman")
print(f"saved submission_pool3.csv ({len(sub)} rows, mean {sub['is_fraud'].mean():.5f}, NaN {int(sub['is_fraud'].isna().sum())}); "
      f"Spearman with submission_pool2.csv {rho2:.5f}")
w.to_csv(f"{POOL}/pool3_weights.csv", index=False)
json.dump({"validation": V, "a": {"auc": sa, "folds": fa_a.tolist()}, "b": {"auc": sb, "folds": fa_b.tolist()},
           "diff": {"pooled": sb - sa, "folds": d.tolist(), "mean": float(d.mean()), "se": float(se)}, "ablations": abl,
           "weight": {"coef_x_std": float(row["coef_x_std"]), "coef": float(row["coef"]), "rank": int(row["rank"]), "of": len(w)},
           "lm_weights": {n: {"weight": float(w[w.member == n].coef_x_std.iloc[0]), "rank": int(w[w.member == n]["rank"].iloc[0]),
                              "weight_in_148": float(old_w[n])} for n in ["lm_megayak", "gpt2_masaya"]},
           "spearman_sub2": float(rho2)}, open(f"{POOL}/pool3_results.json", "w"), indent=1)
log("done")
