import time
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
from pytabkit import RealMLP_TD_Classifier

train = pd.read_csv("train.csv")
X = train.drop(columns=["id", "is_fraud"])
y = train["is_fraud"].astype(int)

for col in X.columns:
    if X[col].dtype == bool:
        X[col] = X[col].astype(int)
    elif X[col].dtype == object:
        X[col] = X[col].astype("category")

X, _, y, _ = train_test_split(X, y, train_size=100_000, stratify=y, random_state=0)
X_tr, X_va, y_tr, y_va = train_test_split(X, y, test_size=0.2, stratify=y, random_state=0)

start = time.time()
model = RealMLP_TD_Classifier(device="cpu", random_state=0, n_threads=8, verbosity=0)
model.fit(X_tr, y_tr)
p = model.predict_proba(X_va)[:, 1]

print("AUC:", round(roc_auc_score(y_va, p), 5))
print("minutes:", round((time.time() - start) / 60, 1))
