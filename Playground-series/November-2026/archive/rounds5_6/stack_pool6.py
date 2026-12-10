"""Non-linear stackers on the 212 members of stack_pool4.py (config c), measured by nested CV.

  .venv/bin/python stack_pool6.py --stage 1    baseline: logistic stack, reference out-of-fold logits
  .venv/bin/python stack_pool6.py --stage 2    candidates A-D with inner-only selection (about 17 minutes)
  .venv/bin/python stack_pool6.py --stage 3    comparison table and the fixed decision rule
  .venv/bin/python stack_pool6.py --stage 4    out-of-fold vs test sanity check
No candidate passed the rule, so this script writes no submission.

Baseline stacker: rank-logit inputs, L2 logistic regression C=0.01 (newton-cholesky), nested 5-fold CV on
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

# ------------------------------------------------------------------ round 4 members -> the 212 of stack_pool4 config c
acc4 = json.load(open(f"{POOL}/accepted4_names.json"))
B_oof, B_test = np.load(f"{POOL}/accepted4_oof.npy", mmap_mode="r"), np.load(f"{POOL}/accepted4_test.npy", mmap_mode="r")
for j, (n, g) in enumerate(zip(acc4["names"], acc4["groups"])):
    add(n, B_oof[:, j], B_test[:, j], g, "cur")
assert len(names) == 212, len(names)
X, XT = np.column_stack(cols), np.column_stack(tcols)        # float32 rank-logit columns
del cols, tcols
log(f"rebuilt the 212 members: X {X.shape} {X.dtype}, XT {XT.shape}")

STAGE = int(sys.argv[sys.argv.index("--stage") + 1]) if "--stage" in sys.argv else 1
N_JOBS = 12
REF = f"{POOL}/pool6_baseline.npz"
fmt = lambda a: " ".join(f"{x:.5f}" for x in a)
dfmt = lambda a: " ".join(f"{x:+.5f}" for x in a)
se = lambda d: float(np.std(d, ddof=1) / np.sqrt(len(d)))
fold_id = np.empty(n_train, dtype=np.int8)
for k, (_, va) in enumerate(folds):
    fold_id[va] = k


def fit_lr(tr):
    """The round 4 stacker, fitted on rows tr."""
    lr = LogisticRegression(C=C_REG, tol=1e-8, max_iter=200, solver="newton-cholesky")
    lr.fit(X[tr].astype(np.float64), y[tr])
    return lr


def lr_logit(lr, M):
    return lr.decision_function(M.astype(np.float64))


if STAGE == 1:
    print("\n=== Stage 1: baseline logistic stack on the 212 members ===")
    res = Parallel(n_jobs=5, backend="threading")(delayed(fit_lr)(tr) for tr, va in folds)
    oof = np.zeros(n_train)
    test_k = np.zeros((5, n_test))
    for k, ((tr, va), lr) in enumerate(zip(folds, res)):
        oof[va] = lr_logit(lr, X[va])
        test_k[k] = lr_logit(lr, XT)
    fa = np.array([roc_auc_score(y[va], oof[va]) for _, va in folds])
    s = roc_auc_score(y, oof)
    print(f"nested CV AUC {s:.5f}   fold AUCs {fmt(fa)}")
    print(f"reproduces {BASE_212}: {'YES' if abs(s - BASE_212) < 5e-6 else 'NO'} (difference {s - BASE_212:+.6f})")
    r4 = json.load(open(f"{POOL}/pool4_results.json"))["c"]
    print(f"round 4 fold AUCs      {fmt(r4['folds'])}   max abs difference {np.abs(fa - np.array(r4['folds'])).max():.2e}")
    test_mean = test_k.mean(axis=0)
    sub4 = pd.read_csv("submission_pool4.csv")
    p4 = 1 / (1 + np.exp(-test_mean))
    print(f"test logits vs submission_pool4.csv: max abs probability difference {np.abs(p4 - sub4['is_fraud'].values).max():.2e}")
    print(f"out-of-fold logit: mean {oof.mean():.4f}, sd {oof.std():.4f}; mean probability {(1 / (1 + np.exp(-oof))).mean():.5f} (fraud rate {y.mean():.5f})")
    np.savez(REF, oof_logit=oof.astype(np.float32), test_logit_folds=test_k.astype(np.float32), fold_auc=fa, auc=s, fold_id=fold_id,
             names=np.array(names))
    log(f"saved {REF}")


# ====================================================================== Stage 2: non-linear candidates
# Nesting, for outer fold k (scored) and inner fold d (one of the other four):
#   L1[k]      logistic stack fitted on the 4 folds without k            -> init of fold k and of test (= stage 1 reference)
#   L2[{k,d}]  logistic stack fitted on the 3 folds without k, d         -> inner out-of-fold logit of fold d (and, by symmetry, of k)
#   L3[{k,d,i}] logistic stack fitted on the 2 folds without k, d, i     -> one level deeper, for the inner models' training rows
# Outer model for k : trains on the 4 folds != k, init = L2[{k,i}] on fold i (inner OOF);        scores fold k from init L1[k].
# Inner model {k,d} : trains on the 3 folds != k,d, init = L3[{k,d,i}] on fold i (one level deeper); evaluated on fold d from init L2[{k,d}].
#   The same inner model serves outer k (evaluated on d) and outer d (evaluated on k): 10 fits per setting instead of 20.
# Tree count and setting for outer fold k are chosen on the mean inner AUC over the 4 inner folds d; fold k is never used.
CAND = f"{POOL}/pool6_candidates.npz"
S2 = f"{POOL}/pool6_stage2.json"
SETTINGS = {
    "A": [dict(num_leaves=nl, feature_fraction=cf, learning_rate=0.02, min_child_samples=200, lambda_l2=1.0) for nl in (4, 8) for cf in (0.2, 0.4)],
    "B": [dict(num_leaves=nl, feature_fraction=0.3, learning_rate=lr_, min_child_samples=500, lambda_l2=10.0) for lr_ in (0.02, 0.01) for nl in (4, 8)],
}
SETTINGS["C"] = SETTINGS["B"]
BUDGET = {"A": 800, "B": 600, "C": 600}
W_GRID = [0.0, 0.25, 0.5, 0.75, 1.0]
sname = lambda p: f"leaves={p['num_leaves']} colsample={p['feature_fraction']} lr={p['learning_rate']}"


def rankpct(v):
    return pd.Series(v).rank(pct=True).values


if STAGE == 2:
    import itertools
    import lightgbm as lgb

    ref = np.load(REF)
    rows = [np.where(fold_id == k)[0] for k in range(5)]
    pair = lambda a, b: tuple(sorted((a, b)))

    # ---- logistic logits at the three nesting levels
    log("fitting the nested logistic stacks (10 on 3 folds, 10 on 2 folds) ...")
    pairs, triples = list(itertools.combinations(range(5), 2)), list(itertools.combinations(range(5), 3))

    def lr_excl(excl):
        tr = np.where(~np.isin(fold_id, excl))[0]
        lr = fit_lr(tr)
        return {f: lr_logit(lr, X[rows[f]]) for f in excl}

    L2 = dict(zip(pairs, Parallel(n_jobs=5, backend="threading")(delayed(lr_excl)(p) for p in pairs)))
    L3 = dict(zip(triples, Parallel(n_jobs=5, backend="threading")(delayed(lr_excl)(t) for t in triples)))
    L1 = {k: ref["oof_logit"][rows[k]].astype(np.float64) for k in range(5)}
    L1_test = ref["test_logit_folds"].astype(np.float64)
    inner_lr_auc = np.array([[roc_auc_score(y[rows[d]], L2[pair(k, d)][d]) if d != k else np.nan for d in range(5)] for k in range(5)])
    log(f"inner logistic AUC (mean over the 4 inner folds) per outer fold: {fmt(np.nanmean(inner_lr_auc, axis=1))}")

    # ---- raw features for candidate C (text columns as categories, coded on the union of train and test values: no labels involved)
    raw_tr, raw_te = pd.read_csv("train.csv").drop(columns=["id", "is_fraud"]), pd.read_csv("test.csv").drop(columns=["id"])
    assert list(raw_tr.columns) == list(raw_te.columns) and raw_tr.shape[1] == 24
    cat_cols = [c for c in raw_tr.columns if raw_tr[c].dtype == object]
    for c in raw_tr.columns:
        if c in cat_cols:
            cats = pd.Categorical(pd.concat([raw_tr[c], raw_te[c]])).categories
            raw_tr[c], raw_te[c] = pd.Categorical(raw_tr[c], categories=cats).codes, pd.Categorical(raw_te[c], categories=cats).codes
    FEAT = {"A": (X, XT, []), "B": (X, XT, [])}
    FEAT["C"] = (np.hstack([X, raw_tr.values.astype(np.float32)]), np.hstack([XT, raw_te.values.astype(np.float32)]),
                 [212 + list(raw_tr.columns).index(c) for c in cat_cols])
    log(f"candidate C adds {raw_tr.shape[1]} raw columns ({len(cat_cols)} categorical: {cat_cols})")
    del raw_tr, raw_te

    def params(p):
        return dict(objective="binary", bagging_fraction=0.5, bagging_freq=1, num_threads=N_JOBS, verbosity=-1, metric="auc", seed=0,
                    max_bin=255, **p)

    out, store = {}, {}
    for cand in ["A", "B", "C"]:
        M, MT, cat_idx = FEAT[cand]
        resid = cand != "A"
        full = lgb.Dataset(M, label=y, categorical_feature=cat_idx, free_raw_data=False, params={"max_bin": 255, "verbosity": -1}).construct()
        nS, T = len(SETTINGS[cand]), BUDGET[cand]
        curve = np.full((nS, 5, 5, T + 1), np.nan)            # [setting, outer k, inner d, trees]; index 0 = no trees
        boosters = {}
        print(f"\n=== Candidate {cand}: {'LightGBM residual on the logistic logit' if resid else 'LightGBM alone'}"
              f"{' + 24 raw features' if cand == 'C' else ''}; {nS} settings, up to {T} trees ===", flush=True)
        for s, p in enumerate(SETTINGS[cand]):
            t0 = time.time()
            for (a, b) in pairs:                                # inner model trained on the 3 folds without a, b
                tr_f = [f for f in range(5) if f not in (a, b)]
                tr = np.concatenate([rows[f] for f in tr_f])
                init_tr = np.concatenate([L3[tuple(sorted((a, b, f)))][f] for f in tr_f]) if resid else None
                dtr = lgb.Dataset(M[tr], label=y[tr], init_score=init_tr, reference=full)
                vs = [lgb.Dataset(M[rows[f]], label=y[rows[f]], init_score=L2[(a, b)][f] if resid else None, reference=full) for f in (a, b)]
                rec = {}
                boosters[(s, a, b)] = lgb.train(params(p), dtr, num_boost_round=T, valid_sets=vs, valid_names=["fa", "fb"],
                                                callbacks=[lgb.record_evaluation(rec)])
                for (k, d, nm) in [(b, a, "fa"), (a, b, "fb")]:       # evaluated on fold a -> serves outer b; on fold b -> serves outer a
                    curve[s, k, d, 1:] = rec[nm]["auc"]
                    curve[s, k, d, 0] = roc_auc_score(y[rows[d]], L2[(a, b)][d]) if resid else 0.5
            mc = np.nanmean(curve[s], axis=1)                   # [outer k, trees]
            log(f"  {cand}{s + 1} {sname(p)}: inner fits done in {time.time() - t0:.0f}s | best trees per outer fold {mc.argmax(axis=1).tolist()} "
                f"| inner AUC {fmt(mc.max(axis=1))}")
        mcurve = np.nanmean(curve, axis=2)                      # [setting, outer k, trees]
        T_star, s_star = mcurve.argmax(axis=2), mcurve.max(axis=2)          # [setting, outer k]
        chosen = s_star.argmax(axis=0)                          # setting chosen for each outer fold, on inner AUC only

        # ---- outer refits: every setting, with its own inner-chosen tree count
        oof_s, test_s = np.zeros((nS, n_train)), np.zeros((nS, 5, n_test))
        corr_oof_s, corr_test_s = np.zeros((nS, n_train)), np.zeros((nS, 5, n_test))
        for s, p in enumerate(SETTINGS[cand]):
            for k in range(5):
                tr_f = [f for f in range(5) if f != k]
                tr = np.concatenate([rows[f] for f in tr_f])
                nt = int(T_star[s, k])
                init_k, init_t = (L1[k], L1_test[k]) if resid else (0.0, 0.0)
                if nt > 0:
                    init_tr = np.concatenate([L2[pair(k, f)][f] for f in tr_f]) if resid else None      # inner out-of-fold logits
                    bst = lgb.train(params(p), lgb.Dataset(M[tr], label=y[tr], init_score=init_tr, reference=full), num_boost_round=nt)
                    ck, ct = bst.predict(M[rows[k]], raw_score=True), bst.predict(MT, raw_score=True)
                else:
                    ck, ct = np.zeros(len(rows[k])), np.zeros(n_test)
                oof_s[s, rows[k]], test_s[s, k] = init_k + ck, init_t + ct
                corr_oof_s[s, rows[k]], corr_test_s[s, k] = ck, ct
            log(f"  {cand}{s + 1} outer refits done: fold AUCs {fmt([roc_auc_score(y[rows[k]], oof_s[s, rows[k]]) for k in range(5)])}")
        nested = np.zeros(n_train)
        nested_test, nested_corr, nested_corr_test = np.zeros((5, n_test)), np.zeros(n_train), np.zeros((5, n_test))
        inner_pred = {}                                         # chosen setting's inner predictions, for candidate D
        for k in range(5):
            s = int(chosen[k])
            nested[rows[k]], nested_test[k] = oof_s[s, rows[k]], test_s[s, k]
            nested_corr[rows[k]], nested_corr_test[k] = corr_oof_s[s, rows[k]], corr_test_s[s, k]
            for d in range(5):
                if d == k:
                    continue
                a, b = pair(k, d)
                nt = int(T_star[s, k])
                c = boosters[(s, a, b)].predict(M[rows[d]], raw_score=True, num_iteration=nt) if nt > 0 else np.zeros(len(rows[d]))
                inner_pred[(k, d)] = (L2[(a, b)][d] if resid else 0.0) + c
        fa = np.array([roc_auc_score(y[rows[k]], nested[rows[k]]) for k in range(5)])
        print(f"  nested {cand}: chosen setting per outer fold {[f'{cand}{int(s) + 1}' for s in chosen]}, trees {[int(T_star[chosen[k], k]) for k in range(5)]}")
        print(f"  nested {cand}: pooled AUC {roc_auc_score(y, nested):.5f} | fold AUCs {fmt(fa)}", flush=True)
        out[cand] = dict(settings=[sname(p) for p in SETTINGS[cand]], params=SETTINGS[cand], budget=T, T_star=T_star.tolist(), inner_auc=s_star.tolist(),
                         chosen=chosen.tolist(), outer_fold_auc_per_setting=[[roc_auc_score(y[rows[k]], oof_s[s, rows[k]]) for k in range(5)] for s in range(nS)],
                         outer_pooled_per_setting=[roc_auc_score(y, oof_s[s]) for s in range(nS)], nested_fold_auc=fa.tolist(),
                         nested_auc=roc_auc_score(y, nested), inner_auc_chosen=[float(s_star[chosen[k], k]) for k in range(5)],
                         hit_budget=bool((T_star == T).any()))
        store[cand] = dict(oof=nested, test=nested_test, corr=nested_corr, corr_test=nested_corr_test, inner=inner_pred)
        del boosters, full

    # ---- Candidate D: rank-mean of the logistic stack and the best of A-C (best = highest inner AUC, per outer fold)
    print("\n=== Candidate D: rank-mean of the logistic stack and the best of A-C ===")
    best_c = [max("ABC", key=lambda c: out[c]["inner_auc_chosen"][k]) for k in range(5)]
    D = {"D_fixed": np.zeros(n_train), "D_inner": np.zeros(n_train)}
    D_test = {"D_fixed": np.zeros((5, n_test)), "D_inner": np.zeros((5, n_test))}
    w_inner, w_table = [], []
    for k in range(5):
        c = best_c[k]
        sc = []
        for w in W_GRID:
            sc.append(np.mean([roc_auc_score(y[rows[d]], w * rankpct(store[c]["inner"][(k, d)]) + (1 - w) * rankpct(L2[pair(k, d)][d]))
                               for d in range(5) if d != k]))
        w_table.append(sc)
        wk = W_GRID[int(np.argmax(sc))]
        w_inner.append(wk)
        for nm, w in [("D_fixed", 0.5), ("D_inner", wk)]:
            D[nm][rows[k]] = w * rankpct(store[c]["oof"][rows[k]]) + (1 - w) * rankpct(L1[k])
            D_test[nm][k] = w * rankpct(store[c]["test"][k]) + (1 - w) * rankpct(L1_test[k])
        print(f"  outer fold {k}: best of A-C on inner AUC = {c} | inner AUC by weight on {c} " + " ".join(f"{w}:{s_:.5f}" for w, s_ in zip(W_GRID, sc)) + f" -> weight {wk}")
    for nm in D:
        fa = np.array([roc_auc_score(y[rows[k]], D[nm][rows[k]]) for k in range(5)])
        out[nm] = dict(best_of_ABC=best_c, weights=[0.5] * 5 if nm == "D_fixed" else w_inner, w_grid=W_GRID, inner_auc_by_weight=w_table,
                       nested_fold_auc=fa.tolist(), nested_auc=roc_auc_score(y, D[nm]))
        print(f"  nested {nm}: weights {out[nm]['weights']} | pooled AUC (ranks within fold) {out[nm]['nested_auc']:.5f} | fold AUCs {fmt(fa)}")
    out["baseline"] = dict(nested_fold_auc=ref["fold_auc"].tolist(), nested_auc=float(ref["auc"]), inner_auc=np.nanmean(inner_lr_auc, axis=1).tolist())
    json.dump(out, open(S2, "w"), indent=1)
    np.savez(CAND, **{f"oof_{c}": store[c]["oof"].astype(np.float32) for c in "ABC"}, **{f"test_{c}": store[c]["test"].astype(np.float32) for c in "ABC"},
             **{f"corr_{c}": store[c]["corr"].astype(np.float32) for c in "BC"}, **{f"corr_test_{c}": store[c]["corr_test"].astype(np.float32) for c in "BC"},
             **{f"oof_{nm}": D[nm].astype(np.float32) for nm in D}, **{f"test_{nm}": D_test[nm].astype(np.float32) for nm in D})
    log(f"saved {S2} and {CAND}")


# ====================================================================== Stage 3: comparison and decision rule
# Rule fixed in advance: a candidate is a gain only if mean per-fold difference >= 2 standard errors AND >= 4 of 5 folds are higher.
S3 = f"{POOL}/pool6_stage3.json"
LABEL = {"A": "A. LightGBM alone", "B": "B. residual on the logistic logit", "C": "C. B + 24 raw features",
         "D_fixed": "D. rank-mean with best of A-C, weight 0.5", "D_inner": "D. rank-mean, weight chosen on inner split"}
if STAGE == 3:
    r2 = json.load(open(S2))
    base = np.array(r2["baseline"]["nested_fold_auc"])
    print("\n=== Stage 3: nested CV on the same 5 outer folds ===")
    print(f"{'stacker':46s} {'AUC':>8s}   fold AUCs")
    print(f"{'baseline: logistic regression C=0.01':46s} {r2['baseline']['nested_auc']:.5f}   {fmt(base)}")
    res = {}
    for c in LABEL:
        print(f"{LABEL[c]:46s} {r2[c]['nested_auc']:.5f}   {fmt(r2[c]['nested_fold_auc'])}")
    print(f"\n{'candidate vs baseline':46s} {'pooled':>9s}   per-fold difference                          {'mean':>9s} {'SE':>8s} {'mean/SE':>7s} up  passes")
    for c in LABEL:
        d = np.array(r2[c]["nested_fold_auc"]) - base
        s_, up = se(d), int((d > 0).sum())
        ok = bool(d.mean() >= 2 * s_ and up >= 4 and d.mean() > 0)
        res[c] = dict(pooled_diff=r2[c]["nested_auc"] - r2["baseline"]["nested_auc"], fold_diff=d.tolist(), mean=float(d.mean()), se=s_,
                      t=float(d.mean() / s_), folds_up=up, passes=ok)
        print(f"{LABEL[c]:46s} {res[c]['pooled_diff']:+.5f}   {dfmt(d)}   {d.mean():+.6f} {s_:.6f} {d.mean() / s_:7.1f} {up}/5 {'YES' if ok else 'no'}")
    passed = [c for c in res if res[c]["passes"]]
    print(f"\nCandidates passing the rule (mean >= 2 SE and >= 4 of 5 folds higher): {passed if passed else 'none'}")
    json.dump({"rule": "mean >= 2 SE and >= 4/5 folds higher", "results": res, "passed": passed}, open(S3, "w"), indent=1)
    log(f"saved {S3}")


# ====================================================================== Stage 4: test-side sanity check (run for the record; no candidate passed)
S4 = f"{POOL}/pool6_stage4.json"
if STAGE == 4:
    ref, cd = np.load(REF), np.load(CAND)
    sig = lambda v: 1 / (1 + np.exp(-v))
    sub4 = pd.read_csv("submission_pool4.csv")["is_fraud"].values
    Q = [0.001, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 0.999]
    out = {}
    print("\n=== Stage 4: out-of-fold vs test ===")
    print(f"train fraud rate {y.mean():.5f}")
    series = {"baseline": (ref["oof_logit"].astype(np.float64), ref["test_logit_folds"].astype(np.float64).mean(axis=0))}
    for c in "ABC":
        series[c] = (cd[f"oof_{c}"].astype(np.float64), cd[f"test_{c}"].astype(np.float64).mean(axis=0))
    print(f"\n{'stacker':10s} {'mean p OOF':>10s} {'mean p test':>11s} {'shift':>9s} | Spearman(test, submission_pool4)")
    for c, (o, t) in series.items():
        rho = float(pd.Series(t).corr(pd.Series(sub4), method="spearman"))
        out[c] = dict(mean_oof=float(sig(o).mean()), mean_test=float(sig(t).mean()), spearman_pool4=rho,
                      q_oof=np.quantile(o, Q).tolist(), q_test=np.quantile(t, Q).tolist())
        print(f"{c:10s} {out[c]['mean_oof']:10.5f} {out[c]['mean_test']:11.5f} {out[c]['mean_test'] - out[c]['mean_oof']:+9.5f} | {rho:.6f}")
    for nm in ["D_fixed", "D_inner"]:
        rho = float(pd.Series(cd[f"test_{nm}"].astype(np.float64).mean(axis=0)).corr(pd.Series(sub4), method="spearman"))
        out[nm] = dict(spearman_pool4=rho)
        print(f"{nm:10s} {'(ranks)':>10s} {'(ranks)':>11s} {'':9s} | {rho:.6f}")
    print("\nQuantiles of the stack output (logit scale), out-of-fold / test / difference")
    print(f"{'quantile':10s} " + " ".join(f"{q:>8}" for q in Q))
    for c, (o, t) in series.items():
        qo, qt = np.array(out[c]["q_oof"]), np.array(out[c]["q_test"])
        print(f"{c + ' OOF':10s} " + " ".join(f"{v:8.3f}" for v in qo))
        print(f"{c + ' test':10s} " + " ".join(f"{v:8.3f}" for v in qt))
        print(f"{'  diff':10s} " + " ".join(f"{v:+8.3f}" for v in qt - qo))
    print("\nTree correction of the residual stackers, relative to the logistic logit (sd of the logistic logit: "
          f"OOF {series['baseline'][0].std():.3f}, test {series['baseline'][1].std():.3f})")
    print(f"{'':4s} {'side':5s} {'mean':>9s} {'sd':>8s} {'mean|c|':>8s} {'p99|c|':>8s} {'max|c|':>8s} {'sd/sd(logit)':>12s} {'corr(c, logit)':>14s}")
    for c in "BC":
        co, ct_folds = cd[f"corr_{c}"].astype(np.float64), cd[f"corr_test_{c}"].astype(np.float64)
        ct = ct_folds.mean(axis=0)
        lo, lt = series["baseline"]
        out[c]["corr"] = {}
        for side, v, l in [("OOF", co, lo), ("test", ct, lt)]:
            st = dict(mean=float(v.mean()), sd=float(v.std()), mean_abs=float(np.abs(v).mean()), p99_abs=float(np.quantile(np.abs(v), 0.99)),
                      max_abs=float(np.abs(v).max()), rel_sd=float(v.std() / l.std()), corr_logit=float(np.corrcoef(v, l)[0, 1]) if v.std() > 0 else float("nan"))
            out[c]["corr"][side] = st
            print(f"{c:4s} {side:5s} {st['mean']:+9.5f} {st['sd']:8.5f} {st['mean_abs']:8.5f} {st['p99_abs']:8.5f} {st['max_abs']:8.5f} {st['rel_sd']:12.5f} {st['corr_logit']:14.3f}")
        # per fold model: the same model's correction on its scored fold and on test
        pf = [(float(co[fold_id == k].std()), float(ct_folds[k].std())) for k in range(5)]
        out[c]["corr"]["per_fold_sd"] = pf
        print(f"     per fold model, sd of correction (scored fold / test): " + "  ".join(f"{a:.4f}/{b:.4f}" for a, b in pf))
    json.dump(out, open(S4, "w"), indent=1)
    log(f"saved {S4}")
