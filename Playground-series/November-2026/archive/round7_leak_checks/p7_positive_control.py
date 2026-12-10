import numpy as np, lightgbm as lgb, json, warnings
from sklearn.metrics import roc_auc_score
import p7_common
warnings.filterwarnings("ignore")
D = p7_common.load(); y = D["y"].astype(float)
ref = np.load("pool/pool6_baseline.npz"); logit = ref["oof_logit"].astype(float); fold_id = ref["fold_id"]
rows = [np.where(fold_id == k)[0] for k in range(5)]
base = np.array([roc_auc_score(y[r], logit[r]) for r in rows])
rng = np.random.default_rng(1)
P = dict(objective="binary", learning_rate=0.02, min_child_samples=500, feature_fraction=0.8, bagging_fraction=0.5, bagging_freq=1, lambda_l2=10.0,
         num_threads=12, verbosity=-1, metric="auc", seed=0, num_leaves=4)
res = {}
for shift in [0.1, 0.2, 0.4]:
    z = (rng.normal(size=len(y)) + shift * y).astype(np.float32).reshape(-1, 1)     # planted signal, independent of the stack given the label
    M = np.hstack([z, rng.normal(size=(len(y), 4)).astype(np.float32)])            # plus 4 pure-noise columns
    fa, trees = [], []
    for k in range(5):
        inner = [f for f in range(5) if f != k]; curve = np.zeros((4, 401))
        for j, d in enumerate(inner):
            tr = np.concatenate([rows[f] for f in inner if f != d]); rec = {}
            lgb.train(P, lgb.Dataset(M[tr], label=y[tr], init_score=logit[tr]), 400, valid_sets=[lgb.Dataset(M[rows[d]], label=y[rows[d]], init_score=logit[rows[d]])],
                      valid_names=["v"], callbacks=[lgb.record_evaluation(rec)])
            curve[j, 0] = roc_auc_score(y[rows[d]], logit[rows[d]]); curve[j, 1:] = rec["v"]["auc"]
        T = int(curve.mean(0).argmax()); trees.append(T)
        tr = np.concatenate([rows[f] for f in inner])
        c = lgb.train(P, lgb.Dataset(M[tr], label=y[tr], init_score=logit[tr]), T).predict(M[rows[k]], raw_score=True) if T else 0
        fa.append(roc_auc_score(y[rows[k]], logit[rows[k]] + c))
    d = np.array(fa) - base; se = d.std(ddof=1) / np.sqrt(5)
    res[shift] = dict(feature_auc=float(roc_auc_score(y, z[:, 0])), trees=trees, diff=d.tolist(), mean=float(d.mean()), se=float(se), t=float(d.mean() / se), up=int((d > 0).sum()))
    print(f"planted shift {shift}: feature AUC {res[shift]['feature_auc']:.4f} | trees {trees} | diff " + " ".join(f"{x:+.5f}" for x in d) + f" | mean {d.mean():+.6f} SE {se:.6f} mean/SE {d.mean()/se:.1f} up {res[shift]['up']}/5", flush=True)
json.dump(res, open("pool/p7_stage3_control.json", "w"), indent=1)
