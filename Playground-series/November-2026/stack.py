import os
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score

# Models to stack. Each needs oof_<name>.csv and test_<name>.csv (or submission_<name>.csv).
names = [
    "ag_full",
    "ag_freq",
    "mlp",
    "E2_4leaves",
    "E5_te_digits",
    "E6_glm",
    "E6_glm_trees",
]

train = pd.read_csv("train.csv", usecols=["id", "is_fraud"])
y = train["is_fraud"].astype(int).values
test_ids = None


def load_pair(name):
    oof = pd.read_csv(f"oof_{name}.csv")
    test_path = f"test_{name}.csv" if os.path.exists(f"test_{name}.csv") else f"submission_{name}.csv"
    test = pd.read_csv(test_path)
    assert (oof["id"].values == train["id"].values).all(), f"{name}: OOF rows out of order"
    return oof["is_fraud"], test


def rank_logit(s):
    r = s.rank(pct=True).values
    r = np.clip(r, 1e-6, 1 - 1e-6)
    return np.log(r / (1 - r))


oof_cols, test_cols = {}, {}
for n in names:
    oof, test = load_pair(n)
    if test_ids is None:
        test_ids = test["id"].values
    assert (test["id"].values == test_ids).all(), f"{n}: test rows out of order"
    oof_cols[n] = rank_logit(oof)
    test_cols[n] = rank_logit(test["is_fraud"])

X = pd.DataFrame(oof_cols)
X_test = pd.DataFrame(test_cols)

print("Single models:")
for n in names:
    print(f"  {n:15s} {roc_auc_score(y, X[n]):.5f}")

folds = list(StratifiedKFold(5, shuffle=True, random_state=42).split(X, y))


def stack_cv(cols):
    oof = np.zeros(len(X))
    test_pred = np.zeros(len(X_test))
    for tr, va in folds:
        lr = LogisticRegression(C=1.0, solver="newton-cholesky", max_iter=100)
        lr.fit(X.iloc[tr][cols], y[tr])
        oof[va] = lr.decision_function(X.iloc[va][cols])
        test_pred += lr.decision_function(X_test[cols]) / len(folds)
    return roc_auc_score(y, oof), test_pred


score, test_pred = stack_cv(names)
print(f"\nStack of all {len(names)}: {score:.5f}")

full_lr = LogisticRegression(C=1.0, solver="newton-cholesky", max_iter=100).fit(X, y)
print("\nWeights (bigger = more trusted):")
for n, w in sorted(zip(names, full_lr.coef_[0]), key=lambda t: -t[1]):
    print(f"  {n:15s} {w:+.3f}")

print("\nLeave one out (what the stack loses without each model):")
for n in names:
    s, _ = stack_cv([c for c in names if c != n])
    print(f"  without {n:15s} {s:.5f}  ({s - score:+.5f})")

pd.DataFrame({"id": test_ids, "is_fraud": 1 / (1 + np.exp(-test_pred))}).to_csv("submission_stack.csv", index=False)
print("\nsaved submission_stack.csv")
