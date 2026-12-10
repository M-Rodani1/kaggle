import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

y = pd.read_csv("train.csv", usecols=["id", "is_fraud"])
a = pd.read_csv("oof_ag_full.csv")
b = pd.read_csv("oof_ag_freq.csv")
sa = pd.read_csv("submission_ag_full.csv")
sb = pd.read_csv("submission_ag_freq.csv")

assert (a["id"] == y["id"]).all() and (b["id"] == y["id"]).all()
assert (sa["id"] == sb["id"]).all()

print("correlation:", np.corrcoef(a["is_fraud"], b["is_fraud"])[0, 1])

best_w, best_auc = 0, 0
for w in np.arange(0, 1.01, 0.05):
    blend = w * a["is_fraud"] + (1 - w) * b["is_fraud"]
    auc = roc_auc_score(y["is_fraud"], blend)
    print(f"w={w:.2f}  auc={auc:.5f}")
    if auc > best_auc:
        best_w, best_auc = w, auc

print("best:", round(best_w, 2), round(best_auc, 5))

sub = sa.copy()
sub["is_fraud"] = best_w * sa["is_fraud"] + (1 - best_w) * sb["is_fraud"]
sub.to_csv("submission_blend.csv", index=False)
print(sub.shape)
