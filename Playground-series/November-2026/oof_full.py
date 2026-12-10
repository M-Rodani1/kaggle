import pandas as pd
from autogluon.tabular import TabularPredictor

train = pd.read_csv("train.csv")
predictor = TabularPredictor.load("ag_full")

oof = predictor.predict_proba_oof()[predictor.positive_class]
pd.DataFrame({"id": train["id"], "is_fraud": oof}).to_csv("oof_ag_full.csv", index=False)
print(len(oof))
