# Kaggle Playground S6E11: Predicting Credit Card Fraud

Binary classification of 700,000 synthetic card transactions, scored by ROC AUC.
Final result: **143rd of 3,769 on the private leaderboard (top 4%)**, private AUC 0.94949,
848 places above my public-board position. The final submission was chosen by nested
cross-validation, not by public score.

## Score journey

| step | CV AUC |
|---|---|
| AutoGluon, quick preset | 0.9417 |
| AutoGluon, full preset | 0.94768 |
| AutoGluon with frequency features | 0.94783 |
| Target-encoding ladder E1-E6 (4-leaf LightGBM, nested out-of-fold TE, digit keys, GLM-boost) | 0.94995 |
| Stack of my own 7 models | 0.95041 |
| Stack with public OOF predictions, first pool (`archive/earlier_stacks/stack_pool2.py`) | 0.95220 (nested) |
| Stack with public OOF predictions, 212 members (`stack_pool4.py`) | **0.95264 (nested)** |

## Method

- One split for everything: `StratifiedKFold(5, shuffle=True, random_state=42)`, the split most
  public OOF banks use, so their predictions can be stacked row by row.
- Target encodings are fitted out-of-fold inside each training fold (nested), so no row ever sees its
  own label. Keys include each value and its digits (integer part, tens, tenths, hundredths, leading digit).
- GLM-boost: a logistic regression on the encodings, then shallow trees that start from its logit.
- Stacker: L2 logistic regression (C=0.01) on rank-logit transformed out-of-fold predictions of
  about 212 members (5 of my own, the rest public), scored by nested CV.
- Every public member was validated before use: same split (checked against fold files, or by
  testing whether its predictions shift with my folds), correct row order, no leakage, not itself a
  stack or blend, not tuned on public-leaderboard scores, not a near-duplicate.
- Decision rule, fixed before each test: a change counts only if its mean per-fold gain is at least
  2 standard errors and at least 4 of 5 folds improve.

## What didn't work

- Non-linear stackers (LightGBM alone, LightGBM residual on the logistic stack, with or without raw
  features): no gain, or a loss.
- More public members after the fourth round, up to 346: no gain.
- My own GPT-2 target-first classifier: valid, but +0.00002 on top of the existing language models.
- "Parent" / "sibling" features from exact value matches with the original dataset: the generator
  copies single values, not several from one row, so there was nothing to find.
- Published "zero-fraud zone" rules: they pass a naive nested test, but their thresholds were chosen
  on all of train, and a selection-aware check shows the fraud-free regions are what chance predicts.
  Rejected.

The full record, with every table, is in [`pool_report.md`](pool_report.md).

## Files

Needed to rebuild the final submission:

- `stack_pool4.py`: the final 212-member stack (`--final` writes `submission_pool4.csv`)
- `pool/validate_pool.py`, `pool/validate_pool4.py`: member validation; they write the
  `pool/accepted*_names.json` lists the stack reads
- `s6e11_ladder.ipynb`, `features.ipynb`, `S6E11AutogluonML.ipynb`: my own models
- `pool_report.md`: full write-up of every round; `pool/*.json`: saved results

`archive/` keeps the rest for the record (none of it is needed for the final result):

- `early_models/`: first AutoGluon / MLP / frequency-feature runs and blends (0.9417 to 0.950)
- `earlier_stacks/`: `stack_pool.py` to `stack_pool3.py`, the stacks before the final one
- `rounds5_6/`: wider pools and non-linear stackers that gave no gain
- `round7_leak_checks/`: row-order / duplicate leak checks and parent/sibling features (no gain)
- `final_round/`: the 346-member stack and the zero-fraud-zone tests (both rejected)

All scripts use paths relative to the project root, so run them from there, e.g.
`python archive/earlier_stacks/stack_pool3.py`.

Competition data and predictions are not included (Kaggle rules forbid redistributing the data).
To rerun, download the competition data with the Kaggle CLI and the public datasets listed in
`pool_report.md` into `pool/<name>/`.

## Credits

The stack stands on public out-of-fold predictions shared by: goodpjw2008, megayak, Masaya Kawamata
(GPT-2 target-first OOF, CC BY 4.0), mathsonchain (17 single models, CC BY 4.0), alexchilton,
sadamtorres, wguesdon, malyshevdanil, sometimessubodh, lazyyeou, nilanjansaha123, sameershaikh27,
queyrusi, and Vladimir Demidov (yekenot). The target-first language-model method is Chris Deotte's
(S6E10 1st place). Thanks also to the authors of the datasets tested in later rounds, listed in
`pool_report.md`.
