"""Stage 2 (round 6): validate the sources added on 2026-11-18 against the current 212-member stack.

Run from the project root:  .venv/bin/python -I pool/validate_pool6.py
Same rules as pool/validate_pool5.py (round 4's checks, the 0.008 gate, and the strict leaderboard-tuning rejection).
Also records, for each accepted member, its closest round 5 member, so that config d (212 + round 5 + round 6) can drop near-duplicates.
Writes pool/validation6.csv, pool/accepted6_oof.npy, pool/accepted6_test.npy, pool/accepted6_names.json
"""
import glob
import json
import os
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.stats import f_oneway, rankdata
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

P = "pool"
GATE = 0.008
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:6.1f}s]", *a, flush=True)


tr_full = pd.read_csv("train.csv")
train_ids = tr_full["id"].values
test_ids = pd.read_csv("test.csv", usecols=["id"])["id"].values
y = tr_full["is_fraud"].astype(int).values
n_train, n_test = len(y), len(test_ids)
folds = list(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(n_train), y))
my_fold = np.empty(n_train, dtype=np.int8)
for k, (_, va) in enumerate(folds):
    my_fold[va] = k
f10 = np.empty(n_train, dtype=np.int8)       # StratifiedKFold(10, seed 42): each shared fold split in half
for k, (_, va) in enumerate(StratifiedKFold(10, shuffle=True, random_state=42).split(np.zeros(n_train), y)):
    f10[va] = k


def rank_logit(v):
    r = np.clip(rankdata(v) / len(v), 1e-6, 1 - 1e-6)
    return np.log(r / (1 - r))


def zrank(v):
    r = rankdata(v).astype(np.float64)
    r -= r.mean()
    return (r / np.sqrt((r ** 2).sum())).astype(np.float32)


def fold_check(their_fold):
    their_fold = np.asarray(their_fold)
    if len(their_fold) != n_train:
        return "mismatch"
    pairs = pd.DataFrame({"a": my_fold, "b": their_fold}).drop_duplicates()
    return "verified" if len(pairs) == 5 and pairs["a"].nunique() == 5 and pairs["b"].nunique() == 5 else "mismatch"


# fold-free reference: a LightGBM fitted on all rows, predicting in-sample
Xf = tr_full.drop(columns=["id", "is_fraud"])
for c in Xf.columns:
    if Xf[c].dtype == object or Xf[c].dtype == bool:
        Xf[c] = Xf[c].astype("category")
g_rl = rank_logit(lgb.LGBMClassifier(n_estimators=400, learning_rate=0.05, num_leaves=15, verbosity=-1, n_jobs=8,
                                     random_state=0).fit(Xf, y).predict_proba(Xf)[:, 1])
del Xf, tr_full
log("in-sample reference fitted")


def fold_F(v):
    d = rank_logit(v) - g_rl
    F5 = f_oneway(*[d[my_fold == k] for k in range(5)]).statistic
    d2 = d - pd.Series(d).groupby(my_fold).transform("mean").values
    F10 = f_oneway(*[d2[f10 == k] for k in range(10)]).statistic
    return float(F5), float(F10)


# ------------------------------------------------------------------ the 212 members already in (as in stack_pool4.py config c)
E = {}
for n in ["ag_full", "ag_freq", "mlp", "E5_te_digits", "E6_glm_trees"]:
    E[n] = pd.read_csv(f"oof_{n}.csv")["is_fraud"].values
bman = pd.read_csv(f"{P}/bank/manifest.csv")
for n in bman.loc[bman["core"], "name"]:
    E[f"bank_{n}"] = np.load(f"{P}/bank/oof_{n}.npy")
E["gpt2_masaya"] = np.load(f"{P}/gpt2/oof.npy")
E["lm_megayak"] = np.load(f"{P}/lm/lm_oof.npy")
acc1 = json.load(open(f"{P}/accepted_names.json"))
A1 = np.load(f"{P}/accepted_oof.npy", mmap_mode="r")
for j, n in enumerate(acc1["names"]):
    E[n.split("|")[0] if n.startswith("alex_") else n] = np.asarray(A1[:, j])
ZE, E_names = [zrank(v) for v in E.values()], list(E)
for n in bman.loc[~bman["core"]].sort_values("oof_auc", ascending=False)["name"]:
    o = np.load(f"{P}/bank/oof_{n}.npy")
    z = zrank(o)
    if max(float(z @ zz) for zz in ZE) > 0.999:
        continue
    E[f"bank_{n}"] = o
    ZE.append(z)
    E_names.append(f"bank_{n}")
for nm, v in [("gpt2_own", pd.read_csv("oof_gpt2_own.csv")["is_fraud"].values)]:
    E[nm] = v
    ZE.append(zrank(v))
    E_names.append(nm)
acc4 = json.load(open(f"{P}/accepted4_names.json"))
A4 = np.load(f"{P}/accepted4_oof.npy", mmap_mode="r")
for j, n in enumerate(acc4["names"]):
    E[n] = np.asarray(A4[:, j])
    ZE.append(zrank(E[n]))
    E_names.append(n)
assert len(E_names) == 212, len(E_names)
E_auc = {k: roc_auc_score(y, v) for k, v in E.items()}
ZE = np.column_stack(ZE)
del E
log(f"{len(E_names)} existing members loaded; best existing AUC {max(E_auc.values()):.5f}")

# ------------------------------------------------------------------ candidates
C = []


def cand(name, group, oof, test, kind, split="?", doc="", flag="", lb="", note="", stated=None, fam=""):
    C.append(dict(name=name, group=group, oof=oof, test=test, kind=kind, split=split, doc=doc, flag=flag, lb=lb, note=note, stated=stated, fam=fam))


# --- busyaprime: 52 own members in one matrix (column order = manifest.csv), plus a TabM pair
bm = pd.read_csv(f"{P}/busya/manifest.csv")
bo, bt = np.load(f"{P}/busya/oof.npy", mmap_mode="r"), np.load(f"{P}/busya/test.npy", mmap_mode="r")
assert bo.shape == (n_train, len(bm)) and bt.shape == (n_test, len(bm))
for j, r in bm.iterrows():
    cand(f"busya_{r['name']}", "busya", np.asarray(bo[:, j]), np.asarray(bt[:, j]), "not stated", "doc-shared",
         "dataset page: SKF(5, shuffle, rs=42)", stated=float(r["oof_auc"]), fam=r["family"])
cand("busya_tabm", "busya", np.load(f"{P}/busya/tabm_oof.npy"), np.load(f"{P}/busya/tabm_test.npy"), "not stated", "doc-shared",
     "dataset page: same folds, early stopping on an inner 10% of the training fold", stated=0.937314, fam="neural net")

# --- megayak RealMLP member (rank means of 8 seeds)
cand("mega_realmlp_8seed", "megayak_mlp", np.load(f"{P}/megayak_mlp/mlp_oof.npy"), np.load(f"{P}/megayak_mlp/mlp_test.npy"),
     "rank mean of fold average and refit", "doc-shared", "README: SKF(5, shuffle, rs=42), last-epoch model", fam="neural net")

# --- alexchilton, re-downloaded: only keys that are new since the round 5 copy
old = json.load(open(f"{P}/alexchilton2/oof_manifest.json"))
new = json.load(open(f"{P}/alexchilton3/oof_manifest.json"))
for k, v in new.items():
    if k not in old:
        cand(f"alex_{k[:8]}|{v['name']}", "alexchilton", np.load(f"{P}/alexchilton3/oof_{k}.npy"), np.load(f"{P}/alexchilton3/test_{k}.npy"),
             "refit" if "full refit" in v["name"] else "fold mean", "doc-shared", "dataset page: 5-fold SKF rs=42", stated=v["oof_auc"], fam="GBDT")

# --- mzishran notebook: three GBDTs
for m in ["xgb", "lgb", "cat"]:
    cand(f"mzi_{m}", "mzishran", np.load(f"{P}/mzishran/oof_{m}.npy"), np.load(f"{P}/mzishran/test_preds_{m}.npy"), "fold mean", "?",
         "notebook source: N_SPLITS 5, SEED 42", fam="GBDT")

# --- dhananjayk2609 part 3: only its stack and mix are shipped
for m, what in [("18_wide_stack", "logistic stack of 256 public members"), ("18_wide_mix", "mix of that stack with other stacks")]:
    cand(f"dhan_{m}", "dhan_part3", np.load(f"{P}/dhan_part3/oof/{m}_oof.npy"), np.load(f"{P}/dhan_part3/oof/{m}_test.npy"), "stack", "doc-shared",
         "log: folds 5, seed 42", flag=what)
log(f"{len(C)} candidates loaded")

# ------------------------------------------------------------------ per-candidate checks
ref_oof_z, ref_test_z = zrank(np.load(f"{P}/bank/oof_gb_bag10.npy")), zrank(np.load(f"{P}/bank/test_gb_bag10.npy"))
rows = []
for c in C:
    r = dict(name=c["name"], group=c["group"], test_kind=c["kind"], split_doc=c["split"], doc=c["doc"], stated_auc=c["stated"], note=c["note"])
    oof, test = c["oof"], c["test"]
    ok_oof = oof is not None and np.shape(oof) == (n_train,) and np.isfinite(oof).all()
    if ok_oof:
        r["auc"] = roc_auc_score(y, oof)
    reason = ""
    if c["lb"]:
        reason = "leaderboard: " + c["lb"]
    elif c["flag"]:
        reason = "stack/blend: " + c["flag"]
    elif test is None:
        reason = "no test: OOF file has no matching test predictions"
    elif not ok_oof or np.shape(test) != (n_test,) or not np.isfinite(test).all():
        reason = f"rows: wrong length or NaN/inf ({np.shape(oof)}/{np.shape(test)})"
    if ok_oof and test is not None and np.shape(test) == (n_test,) and np.isfinite(test).all():
        oof, test = np.asarray(oof, dtype=np.float64), np.asarray(test, dtype=np.float64)
        r["value_type"] = "logit" if (oof.min() < 0 or oof.max() > 1) else "prob"
        r["fold_aucs"] = " ".join(f"{roc_auc_score(y[va], oof[va]):.5f}" for _, va in folds)
        r["auc_minus_stated"] = r["auc"] - c["stated"] if c["stated"] else np.nan
        zo = zrank(oof)
        c["z"] = zo
        r["rho_oof_ref"], r["rho_test_ref"] = float(zo @ ref_oof_z), float(zrank(test) @ ref_test_z)
        r["F5"], r["F10in5"] = fold_F(oof)
        if c["split"] == "verified":
            split = "shared (fold file)"
        elif r["F5"] >= 10 and r["F10in5"] < 5:
            split = "shared (unverified folds)"
        elif r["F5"] >= 10:
            split = "other split"
        else:
            split = "unclear"
        r["split"] = split
        if not reason:
            if r["auc"] > 0.957:
                reason = f"leakage: OOF AUC {r['auc']:.5f} > 0.957"
            elif r["rho_test_ref"] < r["rho_oof_ref"] - 0.05:
                reason = f"rows: test order suspect (Spearman vs reference {r['rho_test_ref']:.3f} on test, {r['rho_oof_ref']:.3f} on OOF)"
            elif split == "unclear":
                reason = f"folds: split cannot be established (F5 = {r['F5']:.1f})"
    r["reason"] = reason
    rows.append(r)
V = pd.DataFrame(rows)
log("basic checks done")

best = max(max(E_auc.values()), V.loc[V["reason"] == "", "auc"].max())
gate = best - GATE
V.loc[(V["reason"] == "") & (V["auc"] < gate), "reason"] = f"gate: OOF AUC more than {GATE} below the best member ({best:.5f})"
log(f"best member AUC {best:.5f} -> gate at {gate:.5f}")

kept_z, kept_names = [], []
for phase in ["shared", "other"]:
    order = V[(V["reason"] == "") & V["split"].fillna("").str.startswith(phase)].sort_values("auc", ascending=False, kind="stable").index
    for i in order:
        z_ = C[i]["z"]
        rho_e = z_ @ ZE
        j = int(rho_e.argmax())
        bname, brho = E_names[j], float(rho_e[j])
        if kept_z:
            rho_k = z_ @ np.column_stack(kept_z)
            j2 = int(rho_k.argmax())
            if rho_k[j2] > brho:
                bname, brho = kept_names[j2], float(rho_k[j2])
        V.loc[i, "max_rho"], V.loc[i, "max_rho_with"] = brho, bname
        if brho > 0.999:
            oa = E_auc.get(bname)
            if oa is None:
                oa = float(V.loc[V["name"] == bname, "auc"].iloc[0])
            note = " (candidate AUC is higher; member already in is kept)" if V.loc[i, "auc"] > oa + 1e-9 else ""
            V.loc[i, "reason"] = f"duplicate: Spearman {brho:.5f} with {bname} (AUC {oa:.5f}){note}"
        else:
            kept_z.append(z_)
            kept_names.append(V.loc[i, "name"])
log("duplicate check done")

acc5 = json.load(open(f"{P}/accepted5_names.json"))
A5 = np.load(f"{P}/accepted5_oof.npy", mmap_mode="r")
Z5 = np.column_stack([zrank(np.asarray(A5[:, j])) for j in range(A5.shape[1])])
auc5 = [roc_auc_score(y, np.asarray(A5[:, j])) for j in range(A5.shape[1])]
dup5 = []
for i in V.index[V["reason"] == ""]:
    rho5 = C[i]["z"] @ Z5
    j = int(rho5.argmax())
    V.loc[i, "max_rho_round5"], V.loc[i, "max_rho_round5_with"] = float(rho5[j]), acc5["names"][j]
    dup5.append({"round5": acc5["names"][j], "rho": float(rho5[j]), "round5_auc": float(auc5[j])} if rho5[j] > 0.999 else None)
V["status"] = np.where(V["reason"] == "", "accepted", "rejected")
V.loc[V["status"] == "accepted", "status"] = "accepted: " + V["split"]
V["reason_class"] = V["reason"].str.split(":").str[0].replace("", "-")
V.to_csv(f"{P}/validation6.csv", index=False)
acc = V[V["status"].str.startswith("accepted")]
np.save(f"{P}/accepted6_oof.npy", np.column_stack([np.asarray(C[i]["oof"], dtype=np.float32) for i in acc.index]))
np.save(f"{P}/accepted6_test.npy", np.column_stack([np.asarray(C[i]["test"], dtype=np.float32) for i in acc.index]))
json.dump({"names": acc["name"].tolist(), "groups": acc["group"].tolist(),
           "split": ["shared" if s.startswith("accepted: shared") else "other" for s in acc["status"]], "notes": acc["note"].tolist(), "family": [C[i]["fam"] for i in acc.index],
           "auc": acc["auc"].tolist(), "dup_round5": dup5},
          open(f"{P}/accepted6_names.json", "w"), indent=1)

g = lambda r, k: r[k] if k in r and pd.notna(r[k]) else float("nan")
for _, r in V.iterrows():
    print(f"{r['name'][:40]:40s} {g(r, 'auc'):.5f} d={g(r, 'auc_minus_stated'):+.5f} F5={g(r, 'F5'):8.1f} F10={g(r, 'F10in5'):6.1f} "
          f"rt-ro={g(r, 'rho_test_ref') - g(r, 'rho_oof_ref'):+.3f} mx={g(r, 'max_rho'):.4f} | {r['status'][:34]:34s} | {str(r['reason'])[:90]}{' | NOTE ' + r['note'][:40] if r['note'] else ''}")
print("\ncandidates", len(V))
print(V["status"].value_counts().to_string())
print("\nrejected per reason:")
print(V[V["status"] == "rejected"]["reason_class"].value_counts().to_string())
print("\nper source:")
print(pd.crosstab(V["group"], V["status"].str.replace("accepted: ", "acc ")).to_string())
log(f"saved pool/validation6.csv and accepted6 matrices: {len(acc)} members")
