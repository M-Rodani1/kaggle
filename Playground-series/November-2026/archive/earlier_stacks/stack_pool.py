import os
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score

POOL = "pool"  # folder holding the downloaded public datasets

train = pd.read_csv("train.csv", usecols=["id", "is_fraud"])
test_ids = pd.read_csv("test.csv", usecols=["id"])["id"].values
y = train["is_fraud"].astype(int).values
n_train, n_test = len(y), len(test_ids)

oof_cols, test_cols, group = {}, {}, {}


def rank_logit(v):
    r = pd.Series(v).rank(pct=True).values
    r = np.clip(r, 1e-6, 1 - 1e-6)
    return np.log(r / (1 - r))


def add(name, oof, test, grp):
    oof, test = np.asarray(oof, dtype=float), np.asarray(test, dtype=float)
    assert oof.shape == (n_train,) and test.shape == (n_test,), f"{name}: wrong length"
    assert not np.isnan(oof).any() and not np.isnan(test).any(), f"{name}: has missing values"
    oof_cols[name], test_cols[name], group[name] = rank_logit(oof), rank_logit(test), grp


# 1. Your own models (CSV files with an id column)
own = ["ag_full", "ag_freq", "mlp", "E5_te_digits", "E6_glm_trees"]
for n in own:
    o = pd.read_csv(f"oof_{n}.csv")
    t_path = f"test_{n}.csv" if os.path.exists(f"test_{n}.csv") else f"submission_{n}.csv"
    t = pd.read_csv(t_path)
    assert (o["id"].values == train["id"].values).all() and (t["id"].values == test_ids).all(), n
    add(n, o["is_fraud"], t["is_fraud"], "own")

# 2. goodpjw2008's OOF bank: only the 'core' members (one per recipe, no near-copies)
bank = f"{POOL}/bank"
man = pd.read_csv(f"{bank}/manifest.csv")
for n in man.loc[man["core"], "name"]:
    add(f"bank_{n}", np.load(f"{bank}/oof_{n}.npy"), np.load(f"{bank}/test_{n}.npy"), "bank")

# 3. masayakawamata's GPT-2 target-first classifier
add("gpt2_masaya", np.load(f"{POOL}/gpt2/oof.npy"), np.load(f"{POOL}/gpt2/test.npy"), "gpt2_masaya")

# 4. megayak's target-first language model
add("lm_megayak", np.load(f"{POOL}/lm/lm_oof.npy"), np.load(f"{POOL}/lm/lm_test.npy"), "lm_megayak")

X = pd.DataFrame(oof_cols)
X_test = pd.DataFrame(test_cols)
names = list(X.columns)
print(f"{len(names)} members:", pd.Series(group).value_counts().to_dict())

print("\nBest single members:")
singles = pd.Series({n: roc_auc_score(y, X[n]) for n in names}).sort_values(ascending=False)
print(singles.head(10).round(5).to_string())
print("Your own:")
print(singles[[n for n in names if group[n] == "own"]].round(5).to_string())

folds = list(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(n_train), y))


def stack_cv(cols, C=0.01):
    oof = np.zeros(n_train)
    test_pred = np.zeros(n_test)
    for tr, va in folds:
        lr = LogisticRegression(C=C, tol=1e-8, max_iter=200, solver="newton-cholesky")
        lr.fit(X.iloc[tr][cols], y[tr])
        oof[va] = lr.decision_function(X.iloc[va][cols])
        test_pred += lr.decision_function(X_test[cols]) / len(folds)
    return roc_auc_score(y, oof), test_pred


score, test_pred = stack_cv(names)
print(f"\nStack of all {len(names)}: {score:.5f}")

print("\nLeave one group out (what the stack loses without each group):")
for g in sorted(set(group.values())):
    s, _ = stack_cv([n for n in names if group[n] != g])
    print(f"  without {g:12s} {s:.5f}  ({s - score:+.5f})")

pd.DataFrame({"id": test_ids, "is_fraud": 1 / (1 + np.exp(-test_pred))}).to_csv("submission_pool.csv", index=False)
print("\nsaved submission_pool.csv")
