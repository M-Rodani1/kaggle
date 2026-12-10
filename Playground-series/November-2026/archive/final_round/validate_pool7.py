"""Final round (round 7): validate the sources added on 2026-11-27.

Run from the project root:  .venv/bin/python -I pool/validate_pool7.py
Same rules as pool/validate_pool6.py (round 4's checks, the 0.008 gate, the strict leaderboard-tuning rejection).
Two changes, both required by the single configuration declared for this round (212 + rounds 5, 6, 7):
  - near-duplicates are checked against the 212 members AND the accepted members of rounds 5 and 6;
  - members documented as trained on a different honest split (e.g. 20 folds, or a 3-fold + holdout design) are
    "other split" even when the fold test shows no structure (round 4's rule; round 5-6 code only inferred it from F).
Writes pool/validation7.csv, pool/accepted7_oof.npy, pool/accepted7_test.npy, pool/accepted7_names.json
"""
import os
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
for rr in (5, 6):
    accr = json.load(open(f"{P}/accepted{rr}_names.json"))
    Ar = np.load(f"{P}/accepted{rr}_oof.npy", mmap_mode="r")
    for j, n in enumerate(accr["names"]):
        nm = f"r{rr}:{n}"
        E[nm] = np.asarray(Ar[:, j])
        ZE.append(zrank(E[nm]))
        E_names.append(nm)
assert len(E_names) == 278, len(E_names)
E_auc = {k: roc_auc_score(y, v) for k, v in E.items()}
ZE = np.column_stack(ZE)
del E
log(f"{len(E_names)} existing members loaded; best existing AUC {max(E_auc.values()):.5f}")

# ------------------------------------------------------------------ candidates
C = []


def cand(name, group, oof, test, kind, split="?", doc="", flag="", lb="", note="", stated=None, fam=""):
    C.append(dict(name=name, group=group, oof=oof, test=test, kind=kind, split=split, doc=doc, flag=flag, lb=lb, note=note, stated=stated, fam=fam))


def csv_col(path, col, ids):
    d = pd.read_csv(path)
    assert (d["id"].values == ids).all(), path
    return d[col].values


# --- xiffly: 11 members (margins)
import re
for d in sorted(glob.glob(f"{P}/xiffly/models/*")):
    nm = os.path.basename(d)
    cfgt = open(f"{d}/config.yaml").read()
    st = float(re.search(r"oof_roc_auc: ([0-9.]+)", cfgt).group(1))
    z = np.load(f"{d}/predictions.npz")
    twenty = "20 folds" in cfgt or "partition" in cfgt or "#1" in cfgt
    fam = "CatBoost" if "catboost" in nm else "GLM" if "posterior" in nm else "XGBoost"
    cand(f"xif_{nm}", "xiffly", z["oof_margin"], z["test_margin"], "not stated", "doc-other" if twenty else "?",
         "config: 20 folds, own partition" if twenty else "config: 5 outer folds", stated=st, fam=fam)

# --- next2060: OOF csv with fold column; refit test for the GLM-boosts (README recommends it)
o, t = pd.read_csv(f"{P}/next2060/oof.csv"), pd.read_csv(f"{P}/next2060/test.csv")
assert (o["id"].values == train_ids).all() and (t["id"].values == test_ids).all()
n_status = fold_check(o["fold"].values)
for m, tc, st, fam in [("glmboost", "glmboost_refit3", 0.95073, "GLM-start booster"), ("glmboost_pair", "glmboost_pair_refit3", 0.95086, "GLM-start booster"),
                       ("realmlp", "realmlp", 0.95003, "neural net")]:
    cand(f"n2060_{m}", "next2060", o[m].values, t[tc].values, "refit" if "refit" in tc else "fold mean", n_status, "fold column", stated=st, fam=fam,
         note="early stopping on the scored fold (README: about +0.00002)" if m != "realmlp" else "")

# --- bizziberri: csv with fold column
o, t = pd.read_csv(f"{P}/bizziberri/oof.csv"), pd.read_csv(f"{P}/bizziberri/test.csv")
assert (o["id"].values == train_ids).all() and (t["id"].values == test_ids).all()
b_status = fold_check(o["fold"].values)
for m in [c for c in o.columns if c not in ("id", "fold", "is_fraud")]:
    cand(f"bizz_{m}", "bizziberri", o[m].values, t[m].values, "not stated", b_status, "fold column",
         fam="GLM" if m == "glm" else "GLM-start booster" if "glmboost" in m else "shallow GBDT")

# --- wenimohamed pack
ws = pd.read_csv(f"{P}/weni_pack/model_summary.csv").set_index("model_name")
for m in ws.index:
    cand(f"weni_{m[5:]}", "weni", np.load(f"{P}/weni_pack/oof_{m}.npy"), np.load(f"{P}/weni_pack/test_{m}.npy"), "not stated", "doc-shared",
         "summary: 5-fold StratifiedKFold", stated=float(ws.loc[m, "oof_roc_auc"]),
         fam="neural net" if ("realmlp" in m or "tabm" in m) else "GLM" if "glm" in m else "GBDT")

# --- mayankraaz: 3 folds on an 80% development subset + 20% holdout predicted by those fold models; test = refits
z = np.load(f"{P}/mayankraaz/training_bundle.npz")
pos = pd.Series(np.arange(n_train), index=train_ids)
dv, hd = pos[z["dev_ids"]].values, pos[z["hold_ids"]].values
assert len(np.unique(np.r_[dv, hd])) == n_train and (z["test_ids"] == test_ids).all()
for j, m in enumerate(["raw_small_trees", "digit_logistic", "digit_small_trees"]):
    oof = np.full(n_train, np.nan)
    oof[dv], oof[hd] = z["oof"][:, j], z["hold"][:, j]
    cand(f"mayank_{m}", "mayankraaz", oof, z["test"][:, j], "refit", "doc-other",
         "manifest: 3 folds on an 80% subset (seed 2026), holdout predicted by those models", fam="GLM" if "logistic" in m else "shallow GBDT")
cand("mayank_frozen_selection", "mayankraaz", csv_col(f"{P}/mayankraaz/independent_train_predictions.csv", "prediction", train_ids),
     csv_col(f"{P}/mayankraaz/independent_test_predictions.csv", pd.read_csv(f"{P}/mayankraaz/independent_test_predictions.csv", nrows=1).columns[-1], test_ids),
     "blend", "doc-other", "", flag="frozen weighted blend of the three models")

# --- Vladimir Demidov (yekenot): RealMLP 24 Nov run, TabM
for folder, nm, fam in [("demidov_pytabkit_nov24", "dem_realmlp_pytabkit_nov24", "neural net"), ("demidov_tabm", "dem_tabm_pytabkit", "neural net")]:
    cand(nm, "demidov", csv_col(f"{P}/{folder}/oof_preds.csv", "is_fraud", train_ids), csv_col(f"{P}/{folder}/submission.csv", "is_fraud", test_ids),
         "fold mean", "?", "log: 5 folds", fam=fam)

# --- muhakabartay and its copy (ieemai2026115034609)
for folder, grp in [("muhakabartay", "muhakabartay"), ("ieemai_own", "ieemai_own")]:
    for d in sorted(glob.glob(f"{P}/{folder}/runs/*")):
        mt = json.load(open(f"{d}/meta.json"))
        cand(f"{grp[:6]}_{os.path.basename(d)}", grp, np.load(f"{d}/oof.npy"), np.load(f"{d}/test.npy"), "not stated", "doc-shared", "notebook: honest 5-fold",
             stated=float(mt["cv"]), fam="neural net" if mt["model"] == "realmlp" else "GLM" if mt["model"] == "glm" else "GLM-start booster" if mt.get("offset") == "glm" else "shallow GBDT",
             note="iterations or epochs chosen on the scored fold (meta: es = val)" if mt.get("es") == "val" else "")

# --- mikhailnaumov XGB, liamob96 XGB
cand("naumov_xgb2_12", "naumov", np.load(f"{P}/naumov/XGB2_12_oof.npy"), np.load(f"{P}/naumov/XGB2_12_test.npy"), "not stated", "?", "", fam="GBDT")
lo = pd.read_csv(f"{P}/liam_xgb/oof.csv")
assert (lo["id"].values == train_ids).all()
cand("liam_xgb", "liam_xgb", lo["prediction"].values, csv_col(f"{P}/liam_xgb/submission.csv", "is_fraud", test_ids), "not stated", fold_check(lo["fold"].values),
     "fold column", fam="GBDT")

# --- hongbotrn: per-model OOF only; test exists only for the final blend
hp = pd.read_parquet(f"{P}/hongbotrn/s6e11_outputs/oof_predictions.parquet")
assert (hp["id"].values == train_ids).all()
for m in [c for c in hp.columns if c != "id"]:
    cand(f"hong_{m}", "hongbotrn", hp[m].values, None, "", "?", "", flag="blend" if m.startswith("blend") else "")

# --- duyton193 RealMLP
for m in ["realmlp_exact_digit_te", "realmlp_v15"]:
    cand(f"duy_{m}", "duyton", np.load(f"{P}/duyton/realmlp_exact_digit_te/oof_{m}.npy"), np.load(f"{P}/duyton/realmlp_exact_digit_te/test_{m}.npy"),
         "not stated", "?", "", fam="neural net")

# --- ieemai2026115034609 GPU ensemble: 13 pairs (oof as logits, test as probabilities: rank-based inputs are unaffected)
for f in sorted(glob.glob(f"{P}/ieemai_gpu/oof_*.csv")):
    m = os.path.basename(f)[4:-4]
    cand(f"ieg_{m}", "ieemai_gpu", csv_col(f, "is_fraud", train_ids), csv_col(f"{P}/ieemai_gpu/test_{m}.csv", "is_fraud", test_ids), "not stated", "?", "",
         fam="neural net" if "mlp" in m else "GLM" if ("glm" in m or "logistic" in m) else "GBDT")

# --- kiza123123 experiments 04-11: base models only (meta / ens / hc / best are blends or selections)
for d in sorted(glob.glob(f"{P}/kiza_exp*")):
    for f in sorted(glob.glob(f"{d}/oof_exp*.npy")):
        m = os.path.basename(f)[4:-4]
        tf = next((g for g in [f"{d}/test_{m}_refit.npy", f"{d}/test_{m}.npy", f"{d}/test_{m}_cv.npy"] if os.path.exists(g)), None)
        sel = any(m.endswith(s) for s in ("_meta", "_ens", "_hc", "_best", "_final"))
        cand(f"kiza_{m}", "kiza", np.load(f), np.load(tf) if tf else None, "refit" if tf and tf.endswith("_refit.npy") else "not stated",
             "doc-other" if "10f" in m else "?", "10 folds" if "10f" in m else "", flag="blend or selection of this notebook's models" if sel else "",
             fam="neural net" if any(s in m for s in ("realmlp", "tabm", "resnet", "dcnv2", "fm")) else "GLM" if ("logreg" in m or "glm_joint" in m) else "GBDT")
log(f"{len(C)} candidates loaded; fold files: next2060 {n_status}, bizziberri {b_status}")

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
        elif c["split"] == "doc-other":
            split = "other split"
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

V["status"] = np.where(V["reason"] == "", "accepted", "rejected")
V.loc[V["status"] == "accepted", "status"] = "accepted: " + V["split"]
V["reason_class"] = V["reason"].str.split(":").str[0].replace("", "-")
V.to_csv(f"{P}/validation7.csv", index=False)
acc = V[V["status"].str.startswith("accepted")]
np.save(f"{P}/accepted7_oof.npy", np.column_stack([np.asarray(C[i]["oof"], dtype=np.float32) for i in acc.index]))
np.save(f"{P}/accepted7_test.npy", np.column_stack([np.asarray(C[i]["test"], dtype=np.float32) for i in acc.index]))
json.dump({"names": acc["name"].tolist(), "groups": acc["group"].tolist(),
           "split": ["shared" if s.startswith("accepted: shared") else "other" for s in acc["status"]], "notes": acc["note"].tolist(), "family": [C[i]["fam"] for i in acc.index],
           "auc": acc["auc"].tolist()},
          open(f"{P}/accepted7_names.json", "w"), indent=1)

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
log(f"saved pool/validation7.csv and accepted7 matrices: {len(acc)} members")
