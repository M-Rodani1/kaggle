import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from pytabkit import RealMLP_TD_Classifier

train = pd.read_csv("train.csv")
test = pd.read_csv("test.csv")
y = train["is_fraud"].astype(int).values

def prep(df):
    X = df.drop(columns=["id", "is_fraud"], errors="ignore")
    for col in X.columns:
        if X[col].dtype == bool:
            X[col] = X[col].astype(int)
    return X

X = prep(train)
X_test = prep(test)

for col in X.columns:
    if X[col].dtype == object:
        cats = pd.concat([X[col], X_test[col]]).unique()
        X[col] = pd.Categorical(X[col], categories=cats)
        X_test[col] = pd.Categorical(X_test[col], categories=cats)

oof = np.zeros(len(X))
test_pred = np.zeros(len(X_test))
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)

for fold, (tr_idx, va_idx) in enumerate(skf.split(X, y)):
    model = RealMLP_TD_Classifier(device="cpu", random_state=fold, n_threads=12, verbosity=0)
    model.fit(X.iloc[tr_idx], y[tr_idx])
    oof[va_idx] = model.predict_proba(X.iloc[va_idx])[:, 1]
    test_pred += model.predict_proba(X_test)[:, 1] / 5
    print(f"fold {fold}: {roc_auc_score(y[va_idx], oof[va_idx]):.5f}", flush=True)

print(f"OOF AUC: {roc_auc_score(y, oof):.5f}", flush=True)

pd.DataFrame({"id": train["id"], "is_fraud": oof}).to_csv("oof_mlp.csv", index=False)
pd.DataFrame({"id": test["id"], "is_fraud": test_pred}).to_csv("submission_mlp.csv", index=False)
print("done", flush=True)
