import pandas as pd
from autogluon.tabular import TabularPredictor

train = pd.read_csv("train.csv")
test = pd.read_csv("test.csv")
full = pd.concat([train, test])

freq_cols = [c for c in test.columns if c != "id" and test[c].dtype != bool]

def add_freq(df):
    df = df.copy()
    for col in freq_cols:
        counts = full[col].value_counts()
        df[f"{col}_freq"] = df[col].map(counts)
    return df

train = add_freq(train)
test = add_freq(test)

predictor = TabularPredictor(
    label="is_fraud",
    problem_type="binary",
    eval_metric="roc_auc",
    path="ag_freq",
).fit(
    train.drop(columns=["id"]),
    presets="best_quality",
    time_limit=6 * 3600,
    dynamic_stacking=False,
    num_stack_levels=1,
)

lb = predictor.leaderboard()
lb.to_csv("leaderboard_ag_freq.csv", index=False)

proba = predictor.predict_proba(test.drop(columns=["id"]))
pd.DataFrame({
    "id": test["id"],
    "is_fraud": proba[predictor.positive_class],
}).to_csv("submission_ag_freq.csv", index=False)

oof = predictor.predict_proba_oof()[predictor.positive_class]
pd.DataFrame({"id": train["id"], "is_fraud": oof}).to_csv("oof_ag_freq.csv", index=False)

print("done")
