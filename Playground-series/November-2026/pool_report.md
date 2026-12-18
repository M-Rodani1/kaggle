# S6E11 stack: report

Playground S6E11 (credit card fraud, ROC AUC). All scores are nested 5-fold CV on `StratifiedKFold(5, shuffle=True, random_state=42)`; nothing here is based on the public leaderboard. Stacker throughout: rank-logit inputs, L2 logistic regression C=0.01, test prediction = mean decision function of the 5 outer-fold stackers, then sigmoid. Rule fixed in advance from round 5 on: a change counts only if its mean per-fold gain is at least 2 standard errors and at least 4 of 5 folds are higher.

## Summary

1. Final pick: `submission_pool4.csv`, 212 members, nested CV **0.95264**; second pick `submission_pool3.csv`, 149 members, 0.95222.
2. The path there: 27 members 0.95199 -> 148 members 0.95220 -> + my own GPT-2 member 0.95222 -> + the sources of the top public stack 0.95264 (+0.00042, 4.2 standard errors, 5/5 folds).
3. Roughly half of the last gain comes from 10-fold members scored on a more lenient scale; the honest expectation was about +0.0002 over pool3.
4. Five later attempts all failed the rule: more members three times (up to 346), a non-linear stacker, parent/sibling features, and published zero-fraud rules.
5. Every public member was validated (split, row order, leakage, stacks, leaderboard tuning, duplicates) before use; the code for rounds after round 4 is in the commit history.

## Rounds 1-3: first wider pool (148 members)

Tested: seven public OOF datasets (alexchilton, sadam, wguesdon, mathson, malyshev, tabpack, subodh), 94 candidates. Accepted 41 with verified folds and 46 with unverified folds; rejected 7 (3 not on the shared 5-fold split, 2 stacks or blends, 2 near-duplicates at Spearman > 0.999). Highest accepted OOF AUC 0.95103, so nothing near the 0.957 leakage threshold.

| config | members | nested CV AUC |
|---|---|---|
| a. previous 27 (`submission_pool.csv`) | 27 | 0.95199 |
| b. + accepted new members, bank core only | 114 | 0.95219 |
| c. + accepted new members, all 70 bank members after dedup (`submission_pool2.csv`) | 148 | **0.95220** |

Per-fold gain c minus a: +0.00038 +0.00011 -0.00017 +0.00001 +0.00046, mean +0.00016, standard error 0.00012 (about 1.3 standard errors). True nested selection of input type and C gave 0.95221, equal to the plain best, so there is no selection optimism. Leave one group out: no single new source carries the gain (largest drop: bank, -0.00015); the two language-model members (`gpt2_masaya` +0.760, `lm_megayak` +0.586) carry the most weight. **Kept**, but not clearly separated from fold noise.

## Round 4a: my own GPT-2 target-first member (149 members)

Tested: `gpt2_own`, a GPT-2 target-first classifier trained with megayak's compact recipe (seed 7, float16). Pooled OOF AUC 0.94943; fold F = 173, so very likely on the shared split; highest Spearman 0.97730 with `lm_megayak`.

| stack | members | nested CV AUC |
|---|---|---|
| a. 148 members | 148 | 0.95220 |
| b. + `gpt2_own` (`submission_pool3.csv`) | 149 | **0.95222** |

Per-fold difference -0.00002 +0.00000 +0.00005 +0.00003 +0.00001: mean +0.000018, standard error 0.000012 (1.5 standard errors), 4 of 5 folds higher. Removing all three language models costs 0.00055, the largest block in the stack. **Kept** as a tie-break; it neither helps nor hurts measurably.

## Round 4b: the sources of the top public stack (212 members)

Tested: the sources behind goodpjw2008's public *S6E11 Part 12 | Wide Stack + 2nd LM* (201 members, reported nested CV 0.95257): 142 candidates. Rule change: members on a different honest out-of-fold split are accepted as *other split*; new gate, OOF AUC more than 0.008 below the best member (cut-off 0.94360). Accepted 19 shared split with matching fold file, 34 shared split unverified, 10 other split; rejected 79 (69 near-duplicates, 6 with no matching test predictions, 4 stacks). A corrected fold test (reference = in-sample LightGBM, which carries no fold structure) put every *unverified folds* member of all rounds on the shared split.

| config | members | nested CV AUC | vs a | SE | folds up |
|---|---|---|---|---|---|
| a. current 149 (`submission_pool3.csv`) | 149 | 0.95222 | | | |
| b. a + new members on the shared split | 202 | 0.95241 | +0.00019 | 0.00006 | 5/5 |
| c. b + other-split members (`submission_pool4.csv`) | 212 | **0.95264** | +0.00042 | 0.00010 | 5/5 |

Fold AUCs of c: 0.95192 0.95263 0.95739 0.95282 0.94845. c - a is 4.2 standard errors; b - a 3.2. Caveat: a 10-fold member trains on 90% of rows instead of 80%, worth +0.00024 to +0.00031 for the same recipe, which matches the c - b gain (+0.00023); so the honest expectation on unseen data is about +0.0002 over pool3, not +0.0004. `submission_pool4.csv`: 299,984 rows, no NaNs, mean prediction 0.01673, Spearman 0.99877 with `submission_pool3.csv`. **Kept: final pick.**

## Round 5: sources published up to 17 Nov (246 members)

Tested: 97 candidates with one extra rule: any file tuned, steered or blended on public leaderboard scores is rejected. Accepted 34 (15 with matching fold file, 19 unverified); rejected 63, of which 37 under the leaderboard rule (all amanatar files).

| config | members | nested CV AUC | mean/SE | folds up |
|---|---|---|---|---|
| a. current 212 | 212 | **0.95264** | | |
| b. a + 34 round 5 members | 246 | 0.95262 | -0.9 | 2/5 |

**Rejected**: every source effect is within +-0.00003.

## Non-linear stackers on the same 212 members

Tested: LightGBM alone on the 212 columns, LightGBM residual on the logistic logit (with and without 24 raw features), and rank-means of logistic and the best of those, all nested with tree counts chosen on inner splits.

| stacker | nested CV AUC | mean/SE | folds up |
|---|---|---|---|
| baseline: logistic regression C=0.01 | **0.95264** | | |
| A. LightGBM alone | 0.95165 | -4.1 | 0/5 |
| B. LightGBM residual on the logistic logit | 0.95263 | -0.3 | 3/5 |
| C. B + 24 raw features | 0.95263 | -1.2 | 2/5 |
| D. rank-mean of logistic and best of A-C, weight 0.5 | 0.95264 | 0.1 | 2/5 |

**Rejected**: LightGBM alone is a measured loss (per-fold mean -0.00075); the residual stackers chose 0 to 92 trees and tie to the fifth decimal.

## Leak checks and parent / sibling features

Tested: row-order leaks (autocorrelation, block means and drift along id, on labels, stack residual and predictions), duplicate rows, and features from exact value matches with the original 20,000 rows (parents) and among competition rows (siblings). No signal in row order (Ljung-Box p 0.46 to 0.93), no duplicate rows of any kind, and joint value matches among competition rows are at chance (ratio 1.00). Residual test of the new features on the stack logit:

| run | mean per-fold difference | mean/SE | folds up |
|---|---|---|---|
| (a) parent features | -0.000001 | -1.0 | 0/5 |
| (b) sibling features | +0.000004 | 0.9 | 2/5 |
| (a) + (b) | -0.000001 | -0.8 | 1/5 |

The same test detects a planted feature as weak as AUC 0.529 (+0.00017, 4.2 standard errors, 5/5). **Rejected**: no leak, and the features' information is already inside the stack.

## Round 6: sources published up to 18 Nov (244 members)

Tested: 60 candidates; 32 accepted (including 6 neural nets), 28 rejected (25 near-duplicates).

| config | members | nested CV AUC | mean/SE | folds up |
|---|---|---|---|---|
| a. current 212 | 212 | **0.95264** | | |
| b. a + all 32 round 6 members | 244 | 0.95267 | 1.5 | 4/5 |
| c. a + the 6 round 6 neural nets | 218 | 0.95264 | 0.6 | 3/5 |
| d. a + 34 round 5 + 32 round 6 members | 278 | 0.95263 | -0.0 | 4/5 |

**Rejected**: b is a near miss (+0.00003) that fails the 2-standard-error condition.

## Final round (27 Nov): last pool round and the zero-fraud rules

**Part A.** 133 candidates; accepted 48 shared (unverified folds), 12 other split and 8 shared (fold file); 65 rejected. One configuration declared in advance:

| config | members | nested CV AUC | mean/SE | folds up |
|---|---|---|---|---|
| a. section 8 stack (`submission_pool4.csv`) | 212 | **0.95264** | | |
| e. a + all accepted members of rounds 5, 6 and 7 | 346 | 0.95260 | -0.1 | 2/5 |

**Rejected**: the new members take 33.6% of the weight but replace existing members rather than adding information.

**Part B.** The published zero-fraud zones Z1-Z4 (wenimohamed, monya1) cover 39,149 train rows with 0 frauds, where the stack expects 4.10. Pushing those rows to the bottom passes the nested test mechanically (union: +0.0000440 per fold, 9.8 standard errors, 5/5), but the thresholds were chosen on all of train, so any rule chosen that way passes. Z1's cut "< 13.1" lies exactly on the lowest fraud value; the stack is calibrated in that range (ratio 1.01); a selection-aware null over the published 112-cell grid gives 30.6 fraud-free cells holding 10.8 expected frauds by chance against 25 cells holding 5.5 observed (p = 0.98). Pushing the union down if it is not special costs a mean -0.000104 per fold. **Rejected**, decided on 27 Nov: the fraud-free regions are what chance predicts. No `submission_final.csv` was written.

## Licences and attribution

**CC BY 4.0 (attribution required)**

- *S6E11 Fraud: OOF + Test, 17 Single Models* by mathsonchain, https://www.kaggle.com/datasets/mathsonchain/s6e11-fraud-oof-test-17-single-models, licensed CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/). Used unchanged as stack inputs (17 members).
- *S6E11 GPT-2 Target-First OOF and Test Predictions* by Masaya Kawamata, https://www.kaggle.com/datasets/masayakawamata/s6e11-gpt2-target-first-oof, licensed CC BY 4.0. Used unchanged as one stack input. Method credits retained as its README asks: the target-first method is Chris Deotte's (S6E10 1st place write-up); the replica step uses GReaT (Borisov et al., "Language Models are Realistic Tabular Data Generators", ICLR 2023) and the be_great library; the replica was trained on "Credit Card Fraud Detection 2026" by uditjain13.

**Unspecified licence**

- wguesdon/s6e11-tree-ensemble-predictions is listed as "other" with no terms. Its 7 members are in the final stack; removing the group changes the CV by -0.00000, so it can be dropped at no cost if you want to avoid the ambiguity.

**CC0-1.0 (no attribution required, credited as a courtesy)**

- goodpjw2008/s6e11-oof-bank (asks for a mention if it helps), megayak/s6e11-target-first-lm, alexchilton/s6e11-oof-predictions, sadamtorres/ps-s6e11-tabpfn-gbdt-oof-test-pairs, malyshevdanil/s6e11-cross-fitted-artifacts, masayakawamata/s6e11-tabpack-cpu-starter-predictions (TabPack software itself is Apache-2.0: Gorishniy, Kotelnikov, Rubachev, Babenko), sometimessubodh/ps6e11-dataset.

**Sources added in round 4**

Round 4 notebook sources: megayak/s6e11-per-value-digit-te-shallow-tree-stack; lazyyeou/s6e11-digit-trie-te-joint-glm-nested-stack; nilanjansaha123/96-key-digit-trie-gpt-2-full-refit-hybrid; yekenot/ps-s6-e11-realmlp-pytorch and yekenot/ps-s6-e11-realmlp-pytabkit (Vladimir Demidov); sameershaikh27: glm-boost-on-ten-folds, glm-boost-seed-bag-and-full-refit, digit-key-te-4-leaf-trees-blend, realmlp-glm-stack-on-digit-te, digit-sequence-cnn-member, seed-and-fold-averaging-measured; sameershaikh27/s6e11-fraud-wide-pooled-stack-every-bank-found; queyrusi/two-stacks-digit-cnn-lb-0-95226. Round 4 datasets: goodpjw2008/s6e11-fraud-series-artifacts, malyshevdanil/s6e11-pooled-stack-v9, goodpjw2008/s6e11-compact-lm-seed7, goodpjw2008/s6e11-target-first-gpt2-seed-2026, masayakawamata/s6e11-public-stack-v10-outputs, queyrusi/fraud-shared-digit-cnn-weights.

- **No new source is CC BY**, so no new attribution is legally required. The CC BY 4.0 attributions above (mathsonchain, Masaya Kawamata) still apply, since those members remain in the stack.
- **Apache-2.0:** queyrusi/fraud-shared-digit-cnn-weights. Its NOTICE reads: shared digit CNN code, weights and predictions by Kaggle user queyrusi, 2026, Apache-2.0; `train_poolgen.py` adapts the pooled digit encoding method published by megayak (Apache-2.0) and goodpjw2008. Only its prediction arrays are used here (2 members); keep this notice if the predictions are redistributed.
- **CC0-1.0 (credited as a courtesy):** goodpjw2008 (series artifacts, compact LM seed 7, GPT-2 seed 2026; these credit megayak, masayakawamata, Matapanino and Chris Deotte for recipes and code), malyshevdanil (pooled stack v9).
- **Notebook outputs with no stated licence:** megayak, lazyyeou (Muhammad Ridwan Nasir Firdaus), nilanjansaha123, yekenot (Vladimir Demidov), sameershaikh27 (Sameer Shaikh). Predictions are used as stack inputs and not redistributed. If you publish a write-up or share the stack, credit these authors and link the notebooks listed above.

**Sources tested in later rounds (none is in a submission)**

- Round 5: no new source is CC BY. dariushafshar's two datasets and alexchilton's dataset are CC0. The notebook outputs used (davutkursun, kiza123123, shivamgravity, yekenot / Vladimir Demidov) state no licence; their predictions are used as stack inputs and not redistributed, and the authors should be credited in any write-up.
- Round 6: no new source is CC BY: busyaprime's, megayak's and alexchilton's datasets are CC0, and mzishran's notebook output states no licence.
- Final round: no new source is CC BY. xiffly's dataset is Apache-2.0; next2060's, bizziberri's, wenimohamed's and mayankraaz's datasets are CC0; the notebook outputs state no licence.
