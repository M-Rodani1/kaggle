import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

names = ["ag_full", "ag_freq", "E5_te_digits"]
y = pd.read_csv("train.csv", usecols=["id", "is_fraud"])
oof_dfs = [pd.read_csv(f"oof_{n}.csv") for n in names]
sub_dfs = [pd.read_csv(f"submission_{n}.csv") for n in names]

for o in oof_dfs:
    assert (o["id"] == y["id"]).all()
for s in sub_dfs:
    assert (s["id"] == sub_dfs[0]["id"]).all()

oofs = [o["is_fraud"].rank(pct=True).values for o in oof_dfs]
subs = [s["is_fraud"].rank(pct=True).values for s in sub_dfs]

for n, o in zip(names, oofs):
    print(f"{n}: {roc_auc_score(y['is_fraud'], o):.5f}")
print(np.round(np.corrcoef(oofs), 4))

steps = np.round(np.arange(0, 1.01, 0.05), 2)
best_w, best_auc = None, 0
for w1 in steps:
    for w2 in steps:
        w3 = round(1 - w1 - w2, 2)
        if w3 < 0:
            continue
        blend = w1 * oofs[0] + w2 * oofs[1] + w3 * oofs[2]
        auc = roc_auc_score(y["is_fraud"], blend)
        if auc > best_auc:
            best_w, best_auc = (w1, w2, w3), auc

print("best weights:", best_w, "auc:", round(best_auc, 5))

final = sum(w * s for w, s in zip(best_w, subs))
pd.DataFrame({"id": sub_dfs[0]["id"], "is_fraud": final}).to_csv("submission_blend3.csv", index=False)
print("saved")
