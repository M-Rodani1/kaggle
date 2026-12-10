"""Stage 2: validate every public candidate member before it may enter the stack.

Run from the project root:  .venv/bin/python -I pool/validate_pool.py
Writes pool/validation.csv, pool/accepted_oof.npy, pool/accepted_test.npy, pool/accepted_names.json
"""
import glob
import json
import os
import re
import time

import numpy as np
import pandas as pd
from scipy.stats import f_oneway, rankdata
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

P = "pool"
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
log(f"train {n_train}, test {n_test}, fraud rate {y.mean():.5f}")


def rank_logit(v):
    r = rankdata(v) / len(v)
    r = np.clip(r, 1e-6, 1 - 1e-6)
    return np.log(r / (1 - r)).astype(np.float32)


def by_id(ids, values, target_ids):
    """Align values to target id order. Returns None if the id sets differ."""
    ids = np.asarray(ids)
    if len(ids) == len(target_ids) and (ids == target_ids).all():
        return np.asarray(values, dtype=np.float64)
    s = pd.Series(np.asarray(values, dtype=np.float64), index=ids)
    if s.index.has_duplicates or set(ids) != set(target_ids):
        return None
    return s.reindex(target_ids).values


# ---------------------------------------------------------------- candidates
# each: name, group, oof, test, stated (pooled AUC or None), folds ("verified"/"unverified"/"mismatch"/text),
#       kind (test kind), flag (pre-set rejection reason from the documentation, or "")
C = []


def cand(name, group, oof, test, stated=None, fold_status="unverified", kind="", flag="", stated_folds=None):
    C.append(dict(name=name, group=group, oof=oof, test=test, stated=stated, fold_status=fold_status,
                  kind=kind, flag=flag, stated_folds=stated_folds))


def fold_check(their_fold):
    their_fold = np.asarray(their_fold)
    if len(their_fold) != n_train:
        return "mismatch"
    if (their_fold == my_fold).all():
        return "verified"
    # same partition under different fold numbers (e.g. 1-5 instead of 0-4) is still the same split
    pairs = pd.DataFrame({"a": my_fold, "b": their_fold}).drop_duplicates()
    return "verified" if len(pairs) == 5 and pairs["a"].nunique() == 5 and pairs["b"].nunique() == 5 else "mismatch"


# --- alexchilton: no fold file
man = json.load(open(f"{P}/alexchilton/oof_manifest.json"))
for key, m in man.items():
    kind = "refit" if "full refit" in m["name"] else "fold mean"
    cand(f"alex_{key[:8]}|{m['name']}", "alexchilton", np.load(f"{P}/alexchilton/oof_{key}.npy"),
         np.load(f"{P}/alexchilton/test_{key}.npy"), m["oof_auc"], "unverified", kind)
log("loaded alexchilton", len(man))

# --- sadam: csv with ids, no fold file; v6_* are 10-fold per README
sadam_stated = dict(v4_lgb_tuned=0.95041, v4_xgb_tuned=0.95032, v4_lgb_h10=0.95028, v4_cat_tuned=0.95007,
                    tabpfn_100k=0.94883, tabpfn_50k=0.94835, raw_lgb=0.94794, raw_xgb=0.94691, raw_cat=0.94670,
                    v5_glm=0.94993, v6_gb_lgb=0.95094, v6_gb_xgb=0.95077, v6_glm10=0.95037)
for f in sorted(glob.glob(f"{P}/sadam/pair_oof_*.csv")):
    m = os.path.basename(f)[len("pair_oof_"):-4]
    o, t = pd.read_csv(f), pd.read_csv(f"{P}/sadam/pair_test_{m}.csv")
    oo, tt = by_id(o["id"], o["is_fraud"], train_ids), by_id(t["id"], t["is_fraud"], test_ids)
    ten = m.startswith("v6_")
    cand(f"sadam_{m}", "sadam", oo, tt, sadam_stated.get(m), "mismatch (README: 10 folds)" if ten else "unverified",
         "refit" if ten else "fold mean")
log("loaded sadam")

# --- wguesdon: npz with ids + folds.csv
wf = pd.read_csv(f"{P}/wguesdon/folds.csv")
w_status = fold_check(by_id(wf["id"], wf["fold"], train_ids))
wman = json.load(open(f"{P}/wguesdon/manifest.json"))
for m in wman["base_models"]:
    z = np.load(f"{P}/wguesdon/{m}.npz")
    oof = z["seed_oof"].mean(axis=1) if "seed_oof" in z.files else z["oof"]
    cand(f"wg_{m}", "wguesdon", by_id(z["train_id"], oof, train_ids), by_id(z["test_id"], z["fold_test"].mean(axis=0), test_ids),
         wman["scores"][m]["pooled"], w_status, "fold mean (5 vectors averaged)", stated_folds=wman["scores"][m]["folds"])
z = np.load(f"{P}/wguesdon/oof_stack_reference.npz")
cand("wg_oof_stack_reference", "wguesdon", by_id(z["train_id"], z["stack_oof"], train_ids),
     by_id(z["test_id"], z["stack_test"], test_ids), wman["scores"]["oof_stack"]["pooled"], w_status, "stack",
     flag="stack of its own 7 base members; manifest says not fully nested")
log("loaded wguesdon, folds", w_status)

# --- mathson: npy + fold_ids.npy; stated AUCs parsed from README table
m_status = fold_check(np.load(f"{P}/mathson/fold_ids.npy"))
m_stated = {}
for line in open(f"{P}/mathson/README.md"):
    mm = re.match(r"\| `(\w+)` \|.*\| (0\.\d+) \| ([\d. ]+) \|", line)
    if mm:
        m_stated[mm.group(1)] = (float(mm.group(2)), [float(x) for x in mm.group(3).split()])
for f in sorted(glob.glob(f"{P}/mathson/oof_*.npy")):
    m = os.path.basename(f)[4:-4]
    st = m_stated.get(m, (None, None))
    cand(f"mc_{m}", "mathson", np.load(f), np.load(f"{P}/mathson/test_{m}.npy"), st[0], m_status, "fold mean", stated_folds=st[1])
log("loaded mathson, folds", m_status)

# --- malyshev: per-fold npz, assemble OOF by valid_index
for m in sorted({os.path.basename(f).rsplit("_fold", 1)[0] for f in glob.glob(f"{P}/malyshev/fold_predictions/*.npz")}):
    oof = np.full(n_train, np.nan)
    tests, status, sf = [], "verified", []
    for k in range(5):
        z = np.load(f"{P}/malyshev/fold_predictions/{m}_fold{k}.npz")
        if not np.array_equal(np.sort(z["valid_index"]), folds[k][1]):
            status = "mismatch"
        oof[z["valid_index"]] = z["valid"]
        tests.append(z["test"])
        sf.append(json.load(open(f"{P}/malyshev/fold_predictions/{m}_fold{k}.json"))["auc"])
    cand(f"mal_{m}", "malyshev", oof, np.mean(tests, axis=0), None, status, "fold mean (5 vectors averaged)", stated_folds=sf)
log("loaded malyshev")

# --- tabpack: csv with id + fold
o, t = pd.read_csv(f"{P}/tabpack/oof_tabpack.csv"), pd.read_csv(f"{P}/tabpack/test_tabpack.csv")
prov = json.load(open(f"{P}/tabpack/provenance.json"))
cand("tabpack", "tabpack", by_id(o["id"], o["is_fraud"], train_ids), by_id(t["id"], t["is_fraud"], test_ids),
     prov["standalone_oof_auc"], fold_check(by_id(o["id"], o["fold"], train_ids)), "fold mean (5 refits)",
     stated_folds=prov["fold_auc"])
log("loaded tabpack")

# --- subodh: npy, fold column in train_fe.csv
sf = pd.read_csv(f"{P}/subodh/train_fe.csv", usecols=["id", "fold"])
s_status = fold_check(by_id(sf["id"], sf["fold"], train_ids))
sub_stated = dict(xg=0.94669, xg_fe=0.94787, cat=0.94540, cat_fe=0.94651, lgb_fe=0.94794, lgb=0.94679,
                  mlp=0.94542, mlp_fe=0.94666, ada_fe=0.94442, ada=0.94327, stack=0.95064)
for f in sorted(glob.glob(f"{P}/subodh/*_oof.npy")):
    m = os.path.basename(f)[:-8]
    cand(f"sub_{m}", "subodh", np.load(f), np.load(f"{P}/subodh/{m}_preds.npy"), sub_stated.get(m), s_status,
         "stack" if m == "stack" else "fold mean",
         flag="stack of 7 models taken from another author's public notebook (aphoristicartist)" if m == "stack" else "")
log("loaded subodh, folds", s_status)
log(f"{len(C)} candidates")

# ---------------------------------------------------------------- existing 27 (for the duplicate check)
E = {}
for nme in ["ag_full", "ag_freq", "mlp", "E5_te_digits", "E6_glm_trees"]:
    E[nme] = pd.read_csv(f"oof_{nme}.csv")["is_fraud"].values
bman = pd.read_csv(f"{P}/bank/manifest.csv")
bf = pd.read_csv(f"{P}/bank/folds.csv")
log("bank folds vs mine:", fold_check(by_id(bf["id"], bf["fold"], train_ids)))
for nme in bman.loc[bman["core"], "name"]:
    E[f"bank_{nme}"] = np.load(f"{P}/bank/oof_{nme}.npy")
E["gpt2_masaya"] = np.load(f"{P}/gpt2/oof.npy")
E["lm_megayak"] = np.load(f"{P}/lm/lm_oof.npy")
log("gpt2 folds vs mine:", fold_check(np.load(f"{P}/gpt2/fold_ids.npy")))
E_names = list(E)
E_auc = {k: roc_auc_score(y, v) for k, v in E.items()}
log(f"{len(E)} existing members loaded")


def zrank(v):
    r = rankdata(v).astype(np.float64)
    r -= r.mean()
    return (r / np.sqrt((r ** 2).sum())).astype(np.float64)


ZE = np.column_stack([zrank(E[k]) for k in E_names])
ref_oof_z = zrank(np.load(f"{P}/bank/oof_gb_bag10.npy"))
ref_test_z = zrank(np.load(f"{P}/bank/test_gb_bag10.npy"))
# 10-fold member = reference whose own fold effects are NOT aligned with the 5 shared folds
ctrl = next(c for c in C if c["name"] == "sadam_v6_glm10")
ctrl_rl = rank_logit(ctrl["oof"])

# ---------------------------------------------------------------- per-candidate checks
rows = []
for c in C:
    r = dict(name=c["name"], group=c["group"], test_kind=c["kind"], fold_status=c["fold_status"], stated_auc=c["stated"])
    oof, test = c["oof"], c["test"]
    reason = ""
    if oof is None or test is None:
        reason = "rows: ids do not match train/test"
    elif np.shape(oof) != (n_train,) or np.shape(test) != (n_test,):
        reason = f"rows: wrong length {np.shape(oof)}/{np.shape(test)}"
    elif not (np.isfinite(oof).all() and np.isfinite(test).all()):
        reason = f"rows: NaN/inf ({int((~np.isfinite(oof)).sum())} oof, {int((~np.isfinite(test)).sum())} test)"
    if reason:
        r["reason"] = reason
        rows.append(r)
        continue
    oof, test = np.asarray(oof, dtype=np.float64), np.asarray(test, dtype=np.float64)
    r["value_type"] = "logit" if (oof.min() < 0 or oof.max() > 1) else "prob"
    r["auc"] = roc_auc_score(y, oof)
    fa = [roc_auc_score(y[va], oof[va]) for _, va in folds]
    r["fold_aucs"] = " ".join(f"{a:.5f}" for a in fa)
    r["auc_minus_stated"] = r["auc"] - c["stated"] if c["stated"] else np.nan
    r["max_fold_diff_vs_stated"] = max(abs(a - b) for a, b in zip(fa, c["stated_folds"])) if c["stated_folds"] else np.nan
    zo = zrank(oof)
    r["rho_oof_ref"] = float(zo @ ref_oof_z)
    r["rho_test_ref"] = float(zrank(test) @ ref_test_z)
    # fold-effect F: do the candidate's rank-logits shift by fold along MY fold assignment?
    d = rank_logit(oof) - ctrl_rl
    r["fold_F"] = float(f_oneway(*[d[my_fold == k] for k in range(5)]).statistic)
    c["z"] = zo
    if c["fold_status"].startswith("mismatch"):
        reason = "folds: not on the shared 5-fold split"
    elif c["flag"]:
        reason = "stack/blend: " + c["flag"]
    elif r["auc"] > 0.957:
        reason = f"leakage: OOF AUC {r['auc']:.5f} > 0.957"
    elif c["stated"] and abs(r["auc_minus_stated"]) > 3e-4:
        reason = f"folds/rows: measured AUC differs from stated by {r['auc_minus_stated']:+.5f}"
    elif r["rho_test_ref"] < r["rho_oof_ref"] - 0.05:
        reason = f"rows: test order suspect (Spearman vs reference {r['rho_test_ref']:.3f} on test, {r['rho_oof_ref']:.3f} on OOF)"
    r["reason"] = reason
    rows.append(r)
log("basic checks done")

# ---------------------------------------------------------------- near-duplicate check (Spearman > 0.999)
# existing 27 are already in; candidates enter in descending OOF AUC, so the higher-AUC twin is the one kept
V = pd.DataFrame(rows)
order = V[V["reason"] == ""].sort_values("auc", ascending=False).index
kept_z, kept_names = [], []
for i in order:
    z = C[i]["z"]
    rho_e = ZE.T @ z
    j = int(rho_e.argmax())
    best_name, best_rho = E_names[j], float(rho_e[j])
    if kept_z:
        rho_k = np.column_stack(kept_z).T @ z
        j2 = int(rho_k.argmax())
        if rho_k[j2] > best_rho:
            best_name, best_rho = kept_names[j2], float(rho_k[j2])
    V.loc[i, "max_rho"], V.loc[i, "max_rho_with"] = best_rho, best_name
    if best_rho > 0.999:
        other_auc = E_auc.get(best_name)
        if other_auc is None:
            other_auc = float(V.loc[V["name"] == best_name, "auc"].iloc[0])
        note = " (candidate AUC is higher, existing member kept so the 27 stay intact)" if V.loc[i, "auc"] > other_auc else ""
        V.loc[i, "reason"] = f"duplicate: Spearman {best_rho:.5f} with {best_name} (AUC {other_auc:.5f}){note}"
    else:
        kept_z.append(z)
        kept_names.append(V.loc[i, "name"])
log("duplicate check done")

V["status"] = np.where(V["reason"] == "", "accepted", "rejected")
V.loc[(V["status"] == "accepted") & (V["fold_status"] == "unverified"), "status"] = "accepted (unverified folds)"
V["reason_class"] = V["reason"].str.split(":").str[0].replace("", "-")
V.to_csv(f"{P}/validation.csv", index=False)

acc = V[V["status"].str.startswith("accepted")]
np.save(f"{P}/accepted_oof.npy", np.column_stack([np.asarray(C[i]["oof"], dtype=np.float32) for i in acc.index]))
np.save(f"{P}/accepted_test.npy", np.column_stack([np.asarray(C[i]["test"], dtype=np.float32) for i in acc.index]))
json.dump({"names": acc["name"].tolist(), "groups": acc["group"].tolist()}, open(f"{P}/accepted_names.json", "w"), indent=1)

pd.set_option("display.width", 250, "display.max_rows", 200, "display.max_colwidth", 90)
show = V[["name", "auc", "stated_auc", "fold_status", "fold_F", "rho_test_ref", "max_rho", "status", "reason"]].copy()
print(show.round(5).to_string())
print("\ncandidates", len(V))
print(V["status"].value_counts().to_string())
print("\nrejected per reason:")
print(V[V["status"] == "rejected"]["reason_class"].value_counts().to_string())
print("\nper group:")
print(pd.crosstab(V["group"], V["status"]).to_string())
log("saved pool/validation.csv and accepted matrices", acc.shape[0], "members")
