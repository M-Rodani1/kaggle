"""Round 7, stage 3: do the parent / sibling features explain anything the 212-member stack misses?

Run:  .venv/bin/python p7_residual_test.py     (writes pool/p7_stage3.json)

On the shared 5 folds, a small LightGBM is trained on ONLY the new features, starting from the stack's nested
out-of-fold logit (pool/pool6_baseline.npz). For outer fold k:
  - it trains on the 4 other folds; the number of trees and the setting are chosen on an inner split of those 4 folds
    (leave-one-fold-out, mean inner AUC; zero trees is allowed); fold k is never used for any choice;
  - sibling features (b) are the fold-k versions from p7_features.py: training rows from an inner split, fold k from all
    outer-training rows.
Rule fixed in advance: a gain counts only if the mean per-fold difference is >= 2 standard errors AND >= 4 of 5 folds are higher.
"""
import json
import time

import lightgbm as lgb
import numpy as np
from sklearn.metrics import roc_auc_score

import p7_common

T0 = time.time()
BUDGET = 400
SETTINGS = [dict(num_leaves=4), dict(num_leaves=8)]
BASE = dict(objective="binary", learning_rate=0.02, min_child_samples=500, feature_fraction=0.8, bagging_fraction=0.5, bagging_freq=1,
            lambda_l2=10.0, num_threads=12, verbosity=-1, metric="auc", seed=0)


def log(*a):
    print(f"[{time.time() - T0:6.1f}s]", *a, flush=True)


D = p7_common.load()
y = D["y"].astype(np.float64)
ref = np.load("pool/pool6_baseline.npz")
logit, fold_id, base_auc = ref["oof_logit"].astype(np.float64), ref["fold_id"], ref["fold_auc"]
rows = [np.where(fold_id == k)[0] for k in range(5)]
fa, fb = np.load("pool/p7_feat_a.npz"), np.load("pool/p7_feat_b.npz")
A, B = fa["train"], fb["train"]                                  # A: [n, 11]   B: [fold k, n, 5]
names = {"a": list(fa["names"]), "b": list(fb["names"])}
stored = base_auc.copy()
base_auc = np.array([roc_auc_score(y[rows[k]], logit[rows[k]]) for k in range(5)])      # recomputed from the saved float32 logits (the init_score used here)
assert np.abs(base_auc - stored).max() < 1e-6, np.abs(base_auc - stored).max()
fmt = lambda a: " ".join(f"{x:.5f}" for x in a)
dfmt = lambda a: " ".join(f"{x:+.5f}" for x in a)


def feats(which, k):
    if which == "a":
        return A
    if which == "b":
        return B[k]
    return np.hstack([A, B[k]])


out = {"baseline_fold_auc": base_auc.tolist(), "settings": [dict(BASE, **s) for s in SETTINGS], "budget": BUDGET, "runs": {}}
print(f"baseline (stack alone): {roc_auc_score(y, logit):.5f}   fold AUCs {fmt(base_auc)}")
for which, label in [("a", "(a) parent features only"), ("b", "(b) sibling features only"), ("ab", "(a) + (b)")]:
    print(f"\n=== {label} ===")
    res = {"settings": []}
    T_star, s_star = np.zeros((len(SETTINGS), 5), dtype=int), np.zeros((len(SETTINGS), 5))
    fold_auc = np.zeros((len(SETTINGS), 5))
    corr_sd = np.zeros((len(SETTINGS), 5))
    imp = {}
    for s, st in enumerate(SETTINGS):
        p = dict(BASE, **st)
        for k in range(5):
            M = feats(which, k)
            inner_f = [f for f in range(5) if f != k]
            curve = np.zeros((len(inner_f), BUDGET + 1))
            for j, d in enumerate(inner_f):                      # inner split: hold out one of the 4 training folds
                tr = np.concatenate([rows[f] for f in inner_f if f != d])
                rec = {}
                lgb.train(p, lgb.Dataset(M[tr], label=y[tr], init_score=logit[tr]), num_boost_round=BUDGET,
                          valid_sets=[lgb.Dataset(M[rows[d]], label=y[rows[d]], init_score=logit[rows[d]])], valid_names=["v"],
                          callbacks=[lgb.record_evaluation(rec)])
                curve[j, 0], curve[j, 1:] = roc_auc_score(y[rows[d]], logit[rows[d]]), rec["v"]["auc"]
            mc = curve.mean(axis=0)
            T_star[s, k], s_star[s, k] = int(mc.argmax()), mc.max()
            inner_base = mc[0]
            tr = np.concatenate([rows[f] for f in inner_f])
            if T_star[s, k] > 0:
                bst = lgb.train(p, lgb.Dataset(M[tr], label=y[tr], init_score=logit[tr]), num_boost_round=int(T_star[s, k]))
                c = bst.predict(M[rows[k]], raw_score=True)
                g = bst.feature_importance("gain")
                nm = names["a"] + names["b"] if which == "ab" else names[which]
                for n_, g_ in zip(nm, g):
                    imp[n_] = imp.get(n_, 0.0) + float(g_)
            else:
                c = np.zeros(len(rows[k]))
            fold_auc[s, k] = roc_auc_score(y[rows[k]], logit[rows[k]] + c)
            corr_sd[s, k] = c.std()
            res.setdefault("inner_gain", {}).setdefault(str(s), []).append(float(mc.max() - inner_base))
        d = fold_auc[s] - base_auc
        se = d.std(ddof=1) / np.sqrt(5)
        print(f"  leaves={st['num_leaves']}: trees per fold {T_star[s].tolist()} | inner gain per fold {dfmt(res['inner_gain'][str(s)])} | fold AUCs {fmt(fold_auc[s])}"
              f" | diff {dfmt(d)} | mean {d.mean():+.6f} SE {se:.6f}")
        res["settings"].append(dict(num_leaves=st["num_leaves"], trees=T_star[s].tolist(), fold_auc=fold_auc[s].tolist(), diff=d.tolist(),
                                    mean=float(d.mean()), se=float(se), inner_gain=res["inner_gain"][str(s)], corr_sd=corr_sd[s].tolist()))
        log(f"  {which} leaves={st['num_leaves']} done")
    chosen = s_star.argmax(axis=0)                               # setting per outer fold, on inner AUC only
    nested = np.array([fold_auc[chosen[k], k] for k in range(5)])
    d = nested - base_auc
    se = d.std(ddof=1) / np.sqrt(5)
    up = int((d > 0).sum())
    t = float(d.mean() / se) if se > 0 else 0.0
    ok = bool(d.mean() > 0 and d.mean() >= 2 * se and up >= 4)
    res.update(chosen=[int(c) for c in chosen], chosen_trees=[int(T_star[chosen[k], k]) for k in range(5)], nested_fold_auc=nested.tolist(),
               diff=d.tolist(), mean=float(d.mean()), se=float(se), t=t, folds_up=up, passes=ok,
               corr_sd=[float(corr_sd[chosen[k], k]) for k in range(5)],
               top_gain=sorted(imp.items(), key=lambda kv: -kv[1])[:6])
    print(f"  NESTED: setting per fold (leaves) {[SETTINGS[c]['num_leaves'] for c in chosen]}, trees {res['chosen_trees']}")
    print(f"  NESTED: fold AUCs {fmt(nested)} | diff vs stack {dfmt(d)} | mean {d.mean():+.6f} | SE {se:.6f} | mean/SE {t:.1f} | folds up {up}/5 | passes: {'YES' if ok else 'no'}")
    print(f"  size of the correction (sd, logit scale) per fold: {' '.join(f'{v:.4f}' for v in res['corr_sd'])}  (stack logit sd {logit.std():.2f})")
    if imp:
        tot = sum(imp.values())
        print("  gain share of the features used: " + ", ".join(f"{n_} {g_ / tot:.2f}" for n_, g_ in res["top_gain"]))
    out["runs"][which] = res
passed = [w for w, r in out["runs"].items() if r["passes"]]
out["passed"] = passed
print(f"\nRuns passing the rule (mean >= 2 SE and >= 4 of 5 folds higher): {passed if passed else 'none'}")
json.dump(out, open("pool/p7_stage3.json", "w"), indent=1)
log("saved pool/p7_stage3.json")
