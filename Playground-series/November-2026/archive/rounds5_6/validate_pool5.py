"""Stage 2 (round 5): validate the sources added on 2026-11-17 against the current 212-member stack.

Run from the project root:  .venv/bin/python -I pool/validate_pool5.py
Round 4's rules (pool/validate_pool4.py) plus one strict rule: any file tuned, steered or blended using public
leaderboard scores is rejected (reason class "leaderboard").
Fold test: as corrected in round 4, against an in-sample LightGBM reference that has no fold structure.
Writes pool/validation5.csv, pool/accepted5_oof.npy, pool/accepted5_test.npy, pool/accepted5_names.json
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


def cand(name, group, oof, test, kind, split="?", doc="", flag="", lb="", note="", stated=None):
    """flag: stack/blend description -> rejected. lb: leaderboard-tuning evidence -> rejected (strict rule).
    split: 'verified' (fold file matches) / 'doc-shared' / '?'. note: kept in the table, does not reject."""
    C.append(dict(name=name, group=group, oof=oof, test=test, kind=kind, split=split, doc=doc, flag=flag, lb=lb, note=note, stated=stated))


def npy(path):
    return np.load(path) if os.path.exists(path) else None


def sub_csv(path):
    if not os.path.exists(path):
        return None
    t = pd.read_csv(path)
    assert (t["id"].values == test_ids).all(), path
    return t[[c for c in t.columns if c != "id"][0]].values


# --- dariushafshar GPU members (README: same split as the library) and the 9-model library (fold file)
gman = pd.read_csv(f"{P}/dariush_gpu/manifest.csv").set_index("member")
for m in gman.index:
    cand(f"dar_{m}", "dariush", np.load(f"{P}/dariush_gpu/oof_{m}.npy"), np.load(f"{P}/dariush_gpu/test_{m}.npy"), "fold mean",
         "doc-shared", "README: SKF(5, shuffle, rs=42), fixed epochs", stated=gman.loc[m, "oof_auc"])
lman = pd.read_csv(f"{P}/dariush_golem/manifest.csv").set_index("member")
d_status = fold_check(np.load(f"{P}/dariush_golem/folds_seed42.npy"))
for m in lman.index:
    es = "early stopping on the held-out" in str(lman.loc[m, "early_stopping"])
    cand(f"dar_lib_{m}", "dariush", np.load(f"{P}/dariush_golem/oof_{m}.npy"), np.load(f"{P}/dariush_golem/test_{m}.npy"), "fold mean",
         d_status, "folds_seed42.npy", note="early-stops on the scored fold (disclosed by author, mildly optimistic)" if es else "",
         stated=lman.loc[m, "oof_auc"])

# --- alexchilton, re-downloaded: only the keys that are new since round 1
old = json.load(open(f"{P}/alexchilton/oof_manifest.json"))
new = json.load(open(f"{P}/alexchilton2/oof_manifest.json"))
for k, v in new.items():
    if k not in old:
        cand(f"alex_{k[:8]}|{v['name']}", "alexchilton", np.load(f"{P}/alexchilton2/oof_{k}.npy"), np.load(f"{P}/alexchilton2/test_{k}.npy"),
             "refit" if "full refit" in v["name"] else "fold mean", "doc-shared", "dataset page: 5-fold SKF rs=42", stated=v["oof_auc"])

# --- amanatar vault: every file comes from a bundle built around public scores
av = f"{P}/amanatar_vault"
a_status = fold_check(np.load(f"{av}/folds_skf5_seed42.npy"))
LB_VAULT = "README reports a public LB score per file; weights set by hand with 'probe-protected' directions against a frozen public-score baseline"
for m, what in [("sovereign_dediluted_0952572", "stack of public members"), ("newton_cholesky_12stream", "12-stream logistic meta-stack"),
                ("trigen_native_logodds_hybrid", "hand-weighted fusion of megayak's and masaya's LMs"), ("s24_chimera_bpe_synergy", "276-pair BPE chain")]:
    cand(f"ama_{m}", "amanatar", np.load(f"{av}/oof_{m}.npy"), np.load(f"{av}/test_{m}.npy"), "stack/fusion", a_status, "folds file",
         lb=f"{what}; {LB_VAULT}")
z = np.load(f"{av}/order_statistic_7way_vetoes_oof_test.npz")
for j, cn in enumerate(z["column_names"]):
    cand(f"ama_veto_{cn}", "amanatar", z["oof_vetoes"][:, j], z["test_vetoes"][:, j], "derived", a_status, "", lb=f"veto signal derived from the bundle's stacks; {LB_VAULT}")
z = np.load(f"{av}/orthogonal_control_variates_oof_test.npz")
for j, cn in enumerate(z["column_names"]):
    cand(f"ama_orth_{cn}", "amanatar", z["oof_r_orth"][:, j], z["test_r_orth"][:, j], "derived", a_status, "", lb=f"control variate (residual of a stack); {LB_VAULT}")
for f in sorted(glob.glob(f"{av}/sub_*.csv")):
    cand(f"ama_{os.path.basename(f)[:-4]}", "amanatar", None, sub_csv(f), "submission", "", "",
         lb="reference submission named by its public LB score; no OOF")
z = np.load(f"{P}/amanatar_simplex/s6e11_sovereign_095423_vault.npz")
assert (z["y_train"] == y).all() and (z["test_ids"] == test_ids).all()
s_status = fold_check(z["folds_skf5_seed42"])
audit = pd.read_csv(f"{P}/amanatar_simplex/s6e11_landmark_audit_metrics.csv").set_index("Name")
for k in [f for f in z.files if f.startswith("oof_")]:
    m = k[4:]
    what = ("consensus blend of public members" if m.startswith("P") else "differential vector derived from a 94-model stack" if m.startswith("v_")
            else "stack ('private-LB fortress')")
    cand(f"ama_{m}", "amanatar", z[k], z[f"test_{m}"], "blend", s_status, "folds in npz",
         lb=f"{what}; audit table lists a public LB score for it ({audit['Public_LB'].get('oof_' + m, audit['Public_LB'].get(m, 'n/a'))})")
for k in [f for f in z.files if f.startswith("test_") and f"oof_{f[5:]}" not in z.files and f != "test_ids"]:
    cand(f"ama_{k}", "amanatar", None, z[k], "submission", "", "", lb="public-frontier test file named by its public LB score; no OOF")
cand("ama_sub_sovereign_3vertex_simplex_apex", "amanatar", None, sub_csv(f"{P}/amanatar_simplex/sub_sovereign_3vertex_simplex_apex.csv"),
     "submission", "", "", lb="simplex of three public-LB 0.95423 submissions; no OOF")

# --- davutkursun: oof_bank.csv / test files (id + fold columns)
ob, tb = pd.read_csv(f"{P}/davut/artifacts/oof_bank.csv"), pd.read_csv(f"{P}/davut/artifacts/test_bank.csv")
assert (ob["id"].values == train_ids).all() and (tb["id"].values == test_ids).all()
dv_status = fold_check(ob["fold"].values)
for m in [c for c in ob.columns if c not in ("id", "fold")]:
    rf = f"{P}/davut/artifacts/test_{m}_refit.csv"
    cand(f"dav_{m}", "davut", ob[m].values, sub_csv(rf) if os.path.exists(rf) else tb[m].values, "refit" if os.path.exists(rf) else "fold mean",
         dv_status, "fold column in oof_bank.csv")

# --- kiza123123
for m in ["C1_sh_xgb", "C2_sh_lgb1", "C3_sh_lgb2", "C4_pair_xgb_lgb1", "C5_pair_xgb_lgb2", "C6_pair_lgb1_lgb2", "C7_trio"]:
    cand(f"kiza_039_{m}", "kiza", np.load(f"{P}/kiza_039/oof_candidate_predictions/oof_{m}.npy"),
         npy(f"{P}/kiza_039/test_candidate_predictions/test_{m}.npy"), "fold mean", "doc-shared", "log: seed 42, 5 outer folds, nested",
         flag="weighted blend of this notebook's base models" if ("pair" in m or "trio" in m) else "")
cand("kiza_039_nested_selected", "kiza", np.load(f"{P}/kiza_039/oof_exp039.npy"), np.load(f"{P}/kiza_039/test_exp039.npy"), "fold mean",
     "doc-shared", "", note="per-fold selected candidate (C1 in all folds)")
cand("kiza_036_tabm", "kiza", np.load(f"{P}/kiza_036/oof_exp036.npy"), np.load(f"{P}/kiza_036/test_exp036.npy"), "fold mean", "doc-shared",
     "log: canonical 5-fold split, seed 42", stated=0.946292831366316)
cand("kiza_035_resnet_fusion", "kiza", np.load(f"{P}/kiza_035/oof_exp035.npy"), np.load(f"{P}/kiza_035/test_exp035.npy"), "blend", "doc-shared", "",
     flag="weighted fusion of resnet + sh_lgb + sh_xgb (weights fitted on OOF)")
cand("kiza_032_catboost_digit_blend", "kiza", np.load(f"{P}/kiza_032/oof_exp032.npy"), np.load(f"{P}/kiza_032/test_exp032.npy"), "blend", "doc-shared", "",
     flag="weighted blend (sh_xgb 0.5, sh_lgb_b 0.25, xgb_deep 0.25)")
cand("kiza_031_digit_trees_ensemble", "kiza", np.load(f"{P}/kiza_031/oof_preds.npy"), np.load(f"{P}/kiza_031/test_preds.npy"), "blend", "doc-shared", "",
     flag="hill-climbing blend of three shallow-tree models")

# --- shivamgravity: OOF .npy, test only as submission CSVs
SH = [("triple", "oof_triple_lgb", "triple_glm_joint_te_lgb_submission", ""), ("triple", "oof_triple_xgb", "triple_glm_joint_te_xgb_submission", ""),
      ("triple", "oof_triple_cb", "triple_glm_joint_te_cb_submission", ""), ("triple", "oof_triple_glm", None, ""),
      ("triple", "oof_triple_blend", "triple_glm_joint_te_blend_submission", "weighted blend (29.5% XGB + 57.6% LGB + 13.0% CatBoost)"),
      ("dual", "oof_dual_margin_lgb", "dual_margin_te_lgb_submission", ""), ("dual", "oof_dual_margin_xgb", "dual_margin_te_xgb_submission", ""),
      ("dual", "oof_dual_margin_glm", None, ""), ("dual", "oof_dual_margin_blend", "dual_margin_te_blend_submission", "blend of this notebook's models"),
      ("digit", "oof_lgb3_digit_te", "glm_digit_te_lgb_submission", ""), ("digit", "oof_xgb_glm_digit_te", "glm_digit_te_xgb_submission", ""),
      ("digit", "oof_glm_digit_te", None, ""), ("digit", "oof_blend_digit_te", "glm_digit_te_blend_submission", "blend of this notebook's models"),
      ("xgbglm", "oof_xgb_glm_boost", "xgb_glm_boost_submission", ""), ("glmboost", "oof_glm_boost", "glm_boost_submission", ""),
      ("ens", "oof_catboost", None, ""), ("ens", "oof_lightgbm", None, ""), ("ens", "oof_logistic_regression", None, ""), ("ens", "oof_xgboost", None, "")]
for folder, o, t, fl in SH:
    cand(f"shv_{folder}|{o[4:]}", "shivam", np.load(f"{P}/shivam_{folder}/{o}.npy"), sub_csv(f"{P}/shivam_{folder}/{t}.csv") if t else None,
         "fold mean (submission csv)", "?", "log: 5 folds, seed not stated", flag=fl)

# --- yekenot RealMLP PyTabKit, version re-run on 17 Nov
o, t = pd.read_csv(f"{P}/demidov_pytabkit_nov17/oof_preds.csv"), pd.read_csv(f"{P}/demidov_pytabkit_nov17/submission.csv")
assert (o["id"].values == train_ids).all() and (t["id"].values == test_ids).all()
cand("dem_realmlp_pytabkit_nov17", "demidov", o["is_fraud"].values, t["is_fraud"].values, "fold mean", "?", "log: 5 folds", stated=0.95031)

# --- liamob96: only blends are shipped
z = np.load(f"{P}/liam_hill/ens002/predictions.npz")
assert (z["train_id"] == train_ids).all() and (z["test_id"] == test_ids).all()
l_status = fold_check(z["fold"])
cand("liam_hill_crossfit", "liam", z["crossfit_oof"], z["hill_test"], "blend", l_status, "fold array", flag="cross-fitted hill-climb blend of 52 models")
cand("liam_control_4model", "liam", z["control_oof"], z["control_test"], "blend", l_status, "fold array", flag="equal blend of 4 models")

# --- sameershaikh27 baseline: per-model OOF but test only for blends
sb = pd.read_csv(f"{P}/sameer_baseline/oof.csv")
assert (sb["id"].values == train_ids).all()
for m in ["lgbm", "xgb", "cat"]:
    cand(f"sam_baseline|{m}", "sameer", sb[m].values, None, "", "doc-shared", "")
log(f"{len(C)} candidates loaded; fold files: dariush {d_status}, amanatar {a_status}/{s_status}, davut {dv_status}, liam {l_status}")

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

V["status"] = np.where(V["reason"] == "", "accepted", "rejected")
V.loc[V["status"] == "accepted", "status"] = "accepted: " + V["split"]
V["reason_class"] = V["reason"].str.split(":").str[0].replace("", "-")
V.to_csv(f"{P}/validation5.csv", index=False)
acc = V[V["status"].str.startswith("accepted")]
np.save(f"{P}/accepted5_oof.npy", np.column_stack([np.asarray(C[i]["oof"], dtype=np.float32) for i in acc.index]))
np.save(f"{P}/accepted5_test.npy", np.column_stack([np.asarray(C[i]["test"], dtype=np.float32) for i in acc.index]))
json.dump({"names": acc["name"].tolist(), "groups": acc["group"].tolist(),
           "split": ["shared" if s.startswith("accepted: shared") else "other" for s in acc["status"]], "notes": acc["note"].tolist()},
          open(f"{P}/accepted5_names.json", "w"), indent=1)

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
log(f"saved pool/validation5.csv and accepted5 matrices: {len(acc)} members")
