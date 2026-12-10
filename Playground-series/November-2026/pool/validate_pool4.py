"""Stage 2 (round 4): validate the sources added on 2026-11-15 against the current 149-member stack.

Run from the project root:  .venv/bin/python -I pool/validate_pool4.py
Same checks as pool/validate_pool.py with one rule changed: members on a different honest out-of-fold split
(e.g. 10-fold) are ACCEPTED and flagged "other split". New gate: OOF AUC more than 0.008 below the best member -> dropped.
Writes pool/validation4.csv, pool/accepted4_oof.npy, pool/accepted4_test.npy, pool/accepted4_names.json
"""
import glob
import json
import os
import time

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


train = pd.read_csv("train.csv", usecols=["id", "is_fraud"])
train_ids = train["id"].values
test_ids = pd.read_csv("test.csv", usecols=["id"])["id"].values
y = train["is_fraud"].astype(int).values
n_train, n_test = len(y), len(test_ids)
folds = list(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(n_train), y))
my_fold = np.empty(n_train, dtype=np.int8)
for k, (_, va) in enumerate(folds):
    my_fold[va] = k


def rank_logit(v):
    r = rankdata(v) / len(v)
    r = np.clip(r, 1e-6, 1 - 1e-6)
    return np.log(r / (1 - r)).astype(np.float32)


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


# ------------------------------------------------------------------ the 149 members already in (as in stack_pool3.py)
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
E["gpt2_own"] = pd.read_csv("oof_gpt2_own.csv")["is_fraud"].values
ZE.append(zrank(E["gpt2_own"]))
E_names.append("gpt2_own")
assert len(E_names) == 149, len(E_names)
E_auc = {k: roc_auc_score(y, v) for k, v in E.items()}
ZE = np.column_stack(ZE)
del E
log(f"{len(E_names)} existing members loaded; best existing AUC {max(E_auc.values()):.5f}")

# stated AUCs: goodpjw2008's member list (owner:name -> AUC), used to cross-check row order
stated_list = pd.read_csv(f"{P}/series/wide_lm_stack_members.csv").drop_duplicates("member").set_index("member")["auc"].to_dict()

# ------------------------------------------------------------------ candidates
C = []


def cand(name, group, oof, test, kind, split="?", doc="", flag="", key=None, stated=None):
    """split: 'verified' (fold file matches), 'doc-shared' (documented 5-fold seed 42, no fold file),
    'doc-other' (documented different split), '?' (undocumented)."""
    C.append(dict(name=name, group=group, oof=oof, test=test, kind=kind, split=split, doc=doc, flag=flag,
                  stated=stated if stated is not None else stated_list.get(key)))


def npy(path):
    return np.load(path) if os.path.exists(path) else None


# megayak notebook output: oof_<m>.npy, refit_<m>.npy (full refit) -- log shows 5 folds
for f in sorted(glob.glob(f"{P}/megayak_nb/oof_*.npy")):
    m = os.path.basename(f)[4:-4]
    cand(f"mega_{m}", "megayak_nb", np.load(f), npy(f"{P}/megayak_nb/refit_{m}.npy"), "refit", "doc-shared",
         "notebook log: 5 folds", key=f"megayak:{m}")

# lazyyeou notebook output: preds/<m>_oof.npy + <m>_full.npy, folds.csv
lf = pd.read_csv(f"{P}/lazyyeou/folds.csv")
assert (lf["id"].values == train_ids).all()
lz_status = fold_check(lf["fold"].values)
for f in sorted(glob.glob(f"{P}/lazyyeou/preds/*_oof.npy")):
    m = os.path.basename(f)[:-8]
    cand(f"lazy_{m}", "lazyyeou", np.load(f), npy(f"{P}/lazyyeou/preds/{m}_full.npy"), "refit", lz_status, "folds.csv", key=f"lazyyeou:{m}")

# nilanjansaha123 notebook output
for f in sorted(glob.glob(f"{P}/nilanjan/preds/*_oof.npy")):
    m = os.path.basename(f)[:-8]
    cand(f"nil_{m}", "nilanjan", np.load(f), npy(f"{P}/nilanjan/preds/{m}_full.npy"), "refit", "?", "no fold information",
         key=f"nilanjansaha123:{m}")


# sameershaikh27 member notebooks: oof.csv / test_preds.csv, one column per member
def sameer(folder, members, split, doc, test_suffix="_full", blends=()):
    o, t = pd.read_csv(f"{P}/{folder}/oof.csv"), pd.read_csv(f"{P}/{folder}/test_preds.csv")
    assert (o["id"].values == train_ids).all() and (t["id"].values == test_ids).all() and (o["is_fraud"].values == y).all()
    for m in members:
        tc = {"bag": "bag_full"}.get(m, m + test_suffix)
        nm = f"{folder[7:]}_bag" if m == "bag" else m
        sp, dc = (split[m], doc[m]) if isinstance(split, dict) else (split, doc)
        cand(f"sam_{folder[7:]}|{m}", "sameer", o[m].values, t[tc].values if tc in t.columns else None,
             "refit" if test_suffix == "_full" else "fold mean", sp, dc,
             flag="blend of this notebook's members" if m in blends else "", key=f"sameershaikh27:{nm}")


sameer("sameer_gb10", ["gb10_s0", "gb10_s1", "bag"], "doc-other", "notebook log: 10 folds")
sameer("sameer_gb", ["gb_s0", "gb_s1", "gb_s2", "bag"], "doc-shared", "notebook log: 5 folds")
sameer("sameer_dcnn", ["dcnn_s42", "dcnn_s7", "bag"], "doc-shared", "notebook log: 5 folds")
sameer("sameer_trees", ["lgb_dig_s20", "lgb_dig_s100", "xgb_dig_d2", "lgb_raw_l4", "blend"], "doc-shared", "notebook log: 5 folds",
       test_suffix="", blends=("blend",))
sameer("sameer_realmlp", ["lgb_dig_s20", "lgb_dig_s100", "xgb_dig_d2", "lgb_raw_l4", "realmlp_dig", "realmlp_raw", "glm_dig", "blend"],
       "doc-shared", "notebook log: 5 folds", test_suffix="", blends=("blend",))
sd_members = ["seed_42", "seed_1", "seed_2", "seed_3", "seed_4", "avg5", "fold10"] + [f"b_seed_{s}" for s in (42, 1, 2, 3, 4)] + ["avgB"]
sd_split = {m: ("doc-other" if (m == "fold10" or m.startswith("b_") or m == "avgB") else "doc-shared") for m in sd_members}
sd_doc = {m: ("fold_log.csv: 10 folds" if sd_split[m] == "doc-other" else "fold_log.csv: 5 folds") for m in sd_members}
sameer("sameer_seeds", sd_members, sd_split, sd_doc, test_suffix="")

# Vladimir Demidov's two RealMLP notebooks
for folder, key in [("demidov_pytorch", None), ("demidov_pytabkit", "yekenot:realmlp")]:
    o, t = pd.read_csv(f"{P}/{folder}/oof_preds.csv"), pd.read_csv(f"{P}/{folder}/submission.csv")
    assert (o["id"].values == train_ids).all() and (t["id"].values == test_ids).all()
    cand(f"dem_realmlp_{folder[8:]}", "demidov", o["is_fraud"].values, t["is_fraud"].values, "fold mean", "?", "notebook log: 5 folds, seed not stated", key=key)

# queyrusi digit CNN dataset: ids + folds inside the npz
for fn, key in [("predictions", "queyrusi:predictions_oof"), ("gen_predictions", "queyrusi:gen_predictions_oof")]:
    z = np.load(f"{P}/digitcnn/{fn}.npz")
    assert (z["ids_train"] == train_ids).all() and (z["ids_test"] == test_ids).all()
    cand(f"quey_{fn}", "queyrusi", z["oof"], z["test"], "fold mean of rank averages", fold_check(z["folds"]), "folds array in npz", key=key)

# goodpjw2008 extra language models
cand("lm7_goodpjw", "goodpjw_lm", np.load(f"{P}/lm7/lm7_oof_5fold.npy"), np.load(f"{P}/lm7/lm7_test_5fold.npy"), "fold mean",
     "doc-shared", "README: SKF(5, shuffle, rs=42)", stated=0.949448)
cand("gpt2_s2026_goodpjw", "goodpjw_lm", np.load(f"{P}/gpt2_s2026/gpt2_s2026_oof_5fold.npy"), np.load(f"{P}/gpt2_s2026/gpt2_s2026_test_5fold.npy"),
     "fold mean", "doc-shared", "README: SKF(5, shuffle, rs=42)", stated=0.950140)
cand("megalm_frozen_nov12", "goodpjw_lm", np.load(f"{P}/lm7/megalm_oof_sha181c.npy"), np.load(f"{P}/lm7/megalm_test_sha3168.npy"),
     "fold mean", "doc-shared", "frozen copy of megayak's LM", key="megayak:lm")

# goodpjw2008 series artifacts: <m>_oof.npy with <m>_full.npy (refit) or <m>_test.npy (fold mean)
for f in sorted(glob.glob(f"{P}/series/*_oof.npy")):
    m = os.path.basename(f)[:-8]
    full, tst = npy(f"{P}/series/{m}_full.npy"), npy(f"{P}/series/{m}_test.npy")
    cand(f"ser_{m}", "series", np.load(f), full if full is not None else tst, "refit" if full is not None else "fold mean",
         "doc-shared", "same author and split as the OOF bank", key=f"goodpjw2008:{m}")
for m in ["wide_stack", "wide_lm_stack"]:
    cand(f"ser_{m}_nested", "series", np.load(f"{P}/series/{m}_nested.npy"), np.load(f"{P}/series/{m}_test.npy"), "stack",
         "doc-shared", "", flag="goodpjw2008's own wide stack of ~200 public members")

# malyshevdanil pooled stack v9: 32-column bank
mm = json.load(open(f"{P}/malyshev_v9/pool_manifest.json"))
mz = np.load(f"{P}/malyshev_v9/pool_bank.npz")
assert (mz["y"] == y).all()
for j, m in enumerate(mm["names"]):
    cand(f"mv9_{m}", "malyshev_v9", mz["oof"][:, j], mz["test"][:, j], "refit / fold mean (per manifest)", "doc-shared",
         f"manifest: fold_seed {mm['fold_seed']}, n_folds {mm['n_folds']}", key=f"malyshevdanil:{m}", stated=mm["provenance"][m].get("auc"))

# stacks published as members elsewhere
cand("masaya_public_stack_v10", "masaya_stack", np.load(f"{P}/masaya_stack_v10/oof.npy"), np.load(f"{P}/masaya_stack_v10/test.npy"), "stack",
     fold_check(np.load(f"{P}/masaya_stack_v10/fold_ids.npy")), "fold_ids.npy", flag="7-member logistic stack (README: do not feed back into a stack)",
     key="masayakawamata:s6e11-public-stack-v10-outputs")
sw = pd.read_csv(f"{P}/sameer_wide/oof.csv")
cand("sameer_wide_nested_winner", "sameer", sw["nested_winner"].values, pd.read_csv(f"{P}/sameer_wide/submission.csv")["is_fraud"].values,
     "stack", "doc-shared", "", flag="sameershaikh27's wide pooled stack of public banks")

# the three 10-fold sadam members rejected in round 1
for m in ["v6_gb_lgb", "v6_gb_xgb", "v6_glm10"]:
    o, t = pd.read_csv(f"{P}/sadam/pair_oof_{m}.csv"), pd.read_csv(f"{P}/sadam/pair_test_{m}.csv")
    assert (o["id"].values == train_ids).all() and (t["id"].values == test_ids).all()
    cand(f"sadam_{m}", "sadam", o["is_fraud"].values, t["is_fraud"].values, "refit", "doc-other", "README: 10 folds", key=f"sadamtorres:{m}")
log(f"{len(C)} candidates loaded; lazyyeou folds {lz_status}")

# ------------------------------------------------------------------ per-candidate checks
ref_oof_z, ref_test_z = zrank(np.load(f"{P}/bank/oof_gb_bag10.npy")), zrank(np.load(f"{P}/bank/test_gb_bag10.npy"))
ctrl_rl = rank_logit(next(c for c in C if c["name"] == "sadam_v6_glm10")["oof"])     # 10-fold reference
ctrl5_rl = rank_logit(np.load(f"{P}/bank/oof_glm_dl_s50_bag.npy"))                   # shared-split reference

rows = []
for c in C:
    r = dict(name=c["name"], group=c["group"], test_kind=c["kind"], split_doc=c["split"], doc=c["doc"], stated_auc=c["stated"])
    oof, test = c["oof"], c["test"]
    reason = ""
    if test is None:
        reason = "no test: OOF file has no matching test predictions"
    elif np.shape(oof) != (n_train,) or np.shape(test) != (n_test,):
        reason = f"rows: wrong length {np.shape(oof)}/{np.shape(test)}"
    elif not (np.isfinite(oof).all() and np.isfinite(test).all()):
        reason = f"rows: NaN/inf ({int((~np.isfinite(oof)).sum())} oof, {int((~np.isfinite(test)).sum())} test)"
    if reason:
        r["reason"] = reason
        if oof is not None and np.shape(oof) == (n_train,) and np.isfinite(oof).all():
            r["auc"] = roc_auc_score(y, oof)
        rows.append(r)
        continue
    oof, test = np.asarray(oof, dtype=np.float64), np.asarray(test, dtype=np.float64)
    r["value_type"] = "logit" if (oof.min() < 0 or oof.max() > 1) else "prob"
    r["auc"] = roc_auc_score(y, oof)
    r["fold_aucs"] = " ".join(f"{roc_auc_score(y[va], oof[va]):.5f}" for _, va in folds)
    r["auc_minus_stated"] = r["auc"] - c["stated"] if c["stated"] else np.nan
    zo = zrank(oof)
    c["z"] = zo
    r["rho_oof_ref"], r["rho_test_ref"] = float(zo @ ref_oof_z), float(zrank(test) @ ref_test_z)
    rl = rank_logit(oof)
    # F against a 10-fold reference: large -> the member shifts by fold along the shared split (it is on it)
    r["fold_F"] = float(f_oneway(*[(rl - ctrl_rl)[my_fold == k] for k in range(5)]).statistic)
    # F against a shared-split reference: large for any member, on the split or not (sanity only)
    r["fold_F_vs5"] = float(f_oneway(*[(rl - ctrl5_rl)[my_fold == k] for k in range(5)]).statistic)
    if c["split"] == "verified":
        split = "shared (fold file)"
    elif c["split"] == "doc-other":
        split = "other split"
    elif r["fold_F"] >= 10:
        split = "shared (unverified folds)"
    elif r["fold_F"] < 5:
        split = "other split" if c["split"] == "?" else "other split (documentation says shared!)"
    else:
        split = "unclear"
    r["split"] = split
    if c["flag"]:
        reason = "stack/blend: " + c["flag"]
    elif r["auc"] > 0.957:
        reason = f"leakage: OOF AUC {r['auc']:.5f} > 0.957"
    elif r["rho_test_ref"] < r["rho_oof_ref"] - 0.05:
        reason = f"rows: test order suspect (Spearman vs reference {r['rho_test_ref']:.3f} on test, {r['rho_oof_ref']:.3f} on OOF)"
    elif split == "unclear" or "!" in split:
        reason = f"folds: split cannot be established (F = {r['fold_F']:.1f})"
    r["reason"] = reason
    rows.append(r)
V = pd.DataFrame(rows)
log("basic checks done")

# AUC gate: more than 0.008 below the best member (existing or passing candidate)
best = max(max(E_auc.values()), V.loc[V["reason"] == "", "auc"].max())
gate = best - GATE
V.loc[(V["reason"] == "") & (V["auc"] < gate), "reason"] = f"gate: OOF AUC more than {GATE} below the best member ({best:.5f})"
log(f"best member AUC {best:.5f} -> gate at {gate:.5f}")

# near-duplicates: shared-split candidates first (so config b is a subset of config c), then other-split ones;
# within each pass in descending AUC, so the higher-AUC twin is the one kept
kept_z, kept_names = [], []
for phase in ["shared", "other"]:
    order = V[(V["reason"] == "") & V["split"].str.startswith(phase)].sort_values("auc", ascending=False, kind="stable").index
    for i in order:
        z = C[i]["z"]
        rho_e = z @ ZE
        j = int(rho_e.argmax())
        bname, brho = E_names[j], float(rho_e[j])
        if kept_z:
            rho_k = z @ np.column_stack(kept_z)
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
            kept_z.append(z)
            kept_names.append(V.loc[i, "name"])
log("duplicate check done")

V["status"] = np.where(V["reason"] == "", "accepted", "rejected")
V.loc[V["status"] == "accepted", "status"] = "accepted: " + V["split"]
V["reason_class"] = V["reason"].str.split(":").str[0].replace("", "-")
V.to_csv(f"{P}/validation4.csv", index=False)

acc = V[V["status"].str.startswith("accepted")]
np.save(f"{P}/accepted4_oof.npy", np.column_stack([np.asarray(C[i]["oof"], dtype=np.float32) for i in acc.index]))
np.save(f"{P}/accepted4_test.npy", np.column_stack([np.asarray(C[i]["test"], dtype=np.float32) for i in acc.index]))
json.dump({"names": acc["name"].tolist(), "groups": acc["group"].tolist(),
           "split": ["shared" if s.startswith("accepted: shared") else "other" for s in acc["status"]]},
          open(f"{P}/accepted4_names.json", "w"), indent=1)

for _, r in V.iterrows():
    print(f"{r['name'][:34]:34s} {r.get('auc', np.nan):.5f} d={r.get('auc_minus_stated', np.nan):+.5f} F={r.get('fold_F', np.nan):8.1f} "
          f"rt-ro={r.get('rho_test_ref', np.nan) - r.get('rho_oof_ref', np.nan):+.3f} mx={r.get('max_rho', np.nan):.4f} | {r['status'][:36]:36s} | {str(r['reason'])[:95]}")
print("\ncandidates", len(V))
print(V["status"].value_counts().to_string())
print("\nrejected per reason:")
print(V[V["status"] == "rejected"]["reason_class"].value_counts().to_string())
print("\nper source:")
print(pd.crosstab(V["group"], V["status"].str.replace("accepted: ", "acc ").str.replace(" (fold file)", "/file").str.replace(" (unverified folds)", "/unverified")).to_string())
low = {k: v for k, v in E_auc.items() if v < gate}
print(f"\nexisting members below the gate (kept, so that the 149 baseline stays intact): { {k: round(v, 5) for k, v in low.items()} }")
log(f"saved pool/validation4.csv and accepted4 matrices: {len(acc)} members")
