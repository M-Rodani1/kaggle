# S6E11 stack: wider pool report

Playground S6E11 (credit card fraud, ROC AUC). All scores are nested 5-fold CV on `StratifiedKFold(5, shuffle=True, random_state=42)`; nothing here is based on the public leaderboard.

## Summary

| | members | nested CV AUC |
|---|---|---|
| Previous stack (`stack_pool.py`, `submission_pool.csv`) | 27 | 0.95199 |
| New stack (`stack_pool2.py --final`, `submission_pool2.csv`) | 148 | **0.95220** |
| Gain | | +0.00021 |

Per-fold gain (new minus previous): +0.00038 +0.00011 -0.00017 +0.00001 +0.00046. Mean +0.00016, standard error 0.00012 (about 1.3 standard errors). The gain is small and not clearly separated from fold noise.

## 1. Datasets downloaded

| dataset | folder | layout | members | folds | row order | values | test kind | licence |
|---|---|---|---|---|---|---|---|---|
| alexchilton/s6e11-oof-predictions | pool/alexchilton | `oof_<hash>.npy`, `test_<hash>.npy`, `oof_manifest.json` | 38 | stated SKF(5, rs=42); no fold file | file order, no ids | 35 prob, 3 logit | fold mean; 3 full refit | CC0-1.0 |
| sadamtorres/ps-s6e11-tabpfn-gbdt-oof-test-pairs | pool/sadam | `pair_oof_<m>.csv`, `pair_test_<m>.csv` | 13 | stated SKF(5, shuffle, rs=42); no fold file; 3 `v6_*` are 10-fold | `id` column | prob | fold mean; `v6_*` full refit | CC0-1.0 |
| wguesdon/s6e11-tree-ensemble-predictions | pool/wguesdon | one `.npz` per model + `folds.csv` | 7 + 1 stack | `folds.csv`, matches | ids in npz | prob | 5 per-fold vectors, averaged here | "other" (no terms given) |
| mathsonchain/s6e11-fraud-oof-test-17-single-models | pool/mathson | `oof_<m>.npy`, `test_<m>.npy`, `fold_ids.npy` | 17 | `fold_ids.npy`, matches | file order, no ids | prob | fold mean | CC BY 4.0 |
| malyshevdanil/s6e11-cross-fitted-artifacts | pool/malyshev | `fold_predictions/<m>_fold<k>.npz` | 6 | `valid_index` per fold, matches | row index per fold | prob | 5 per-fold vectors, averaged here | CC0-1.0 |
| masayakawamata/s6e11-tabpack-cpu-starter-predictions | pool/tabpack | `oof_tabpack.csv`, `test_tabpack.csv` | 1 | `fold` column, matches | `id` column | prob | mean of 5 refits | CC0-1.0 |
| sometimessubodh/ps6e11-dataset | pool/subodh | `<m>_oof.npy`, `<m>_preds.npy`, `train_fe.csv` | 10 + 1 stack | `fold` column numbered 1-5, same partition | file order, no ids | prob | fold mean | CC0-1.0 |

All seven downloaded; none skipped.

## 2. Validation

| | count |
|---|---|
| candidates | 94 |
| accepted, folds verified | 41 |
| accepted, unverified folds | 46 |
| rejected | 7 |

| rejection reason | count |
|---|---|
| not on the shared 5-fold split | 3 |
| stack or blend of other members | 2 |
| near-duplicate (Spearman > 0.999) | 2 |
| wrong length / NaN / row order | 0 |
| OOF AUC > 0.957 | 0 |

### Rejected members

| member | OOF AUC | reason |
|---|---|---|
| `alex_772ddea4|XGBoost depth 1` | 0.94831 | duplicate: Spearman 0.99905 with alex_ddfa69a3|XGBoost depth 1 bag3 (AUC 0.94844) |
| `alex_4188470e|LightGBM 3 leaves, Part 5 recipe, 5 encoder seeds` | 0.95066 | duplicate: Spearman 0.99944 with bank_lgb_diglead_l3_bag (AUC 0.95063) (candidate AUC is higher, existing member kept so the 27 stay intact) |
| `sadam_v6_gb_lgb` | 0.95094 | folds: not on the shared 5-fold split |
| `sadam_v6_gb_xgb` | 0.95077 | folds: not on the shared 5-fold split |
| `sadam_v6_glm10` | 0.95037 | folds: not on the shared 5-fold split |
| `wg_oof_stack_reference` | 0.94925 | stack/blend: stack of its own 7 base members; manifest says not fully nested |
| `sub_stack` | 0.95064 | stack/blend: stack of 7 models taken from another author's public notebook (aphoristicartist) |

### How each check was done

- **Folds.** Where a fold file exists (wguesdon, mathson, malyshev, tabpack, subodh) it was compared with the shared split row by row. alexchilton and sadam ship no fold file, so their members are flagged *unverified folds*. Supporting evidence for those: column `fold F` is a one-way ANOVA F statistic of (member rank-logit minus the rank-logit of a 10-fold member) across the shared folds. A member trained on a different split gives F near 1 (the two known 10-fold members give 0.3 and 0.5); verified members give 56 to 3,400; all 46 unverified members give 20 to 66,000. They are very likely on the shared split.
- **Rows.** Files with ids were aligned by id. `.npy` files were never sorted. Every measured OOF AUC is within 0.00002 of the stated value and per-fold AUCs match to 0.000005 where stated, which rules out misaligned train rows. For test rows, each member's Spearman correlation with a reference model (`bank gb_bag10`) is about the same on test as on OOF.
- **Leakage.** Highest accepted OOF AUC is 0.95103; nothing is near 0.957.
- **Stacks.** `wg_oof_stack_reference` (its manifest says "not fully nested") and `sub_stack` (another author's seven-model stack) were excluded.
- **Duplicates.** Candidates entered in descending OOF AUC against the 27 existing members and the candidates already in. One exception to "keep the higher AUC": `alex_4188470e` (0.95066) duplicates the existing `bank_lgb_diglead_l3_bag` (0.95063); the existing member was kept so the 27-member baseline stays intact.

### Full validation table

| member | group | OOF AUC | stated | folds | fold F | max Spearman | values | test kind | status |
|---|---|---|---|---|---|---|---|---|---|
| `alex_5546bd63|LightGBM raw` | alexchilton | 0.94648 | 0.94648 | unverified | 763 | 0.9891 | prob | fold mean | accepted (unverified folds) |
| `alex_10bad431|LightGBM +features` | alexchilton | 0.94701 | 0.94701 | unverified | 3930 | 0.9835 | prob | fold mean | accepted (unverified folds) |
| `alex_278d2f3f|LightGBM 4 leaves` | alexchilton | 0.94838 | 0.94838 | unverified | 1138 | 0.9952 | prob | fold mean | accepted (unverified folds) |
| `alex_750a3a13|LightGBM 4 leaves raw` | alexchilton | 0.94763 | 0.94763 | unverified | 322 | 0.9942 | prob | fold mean | accepted (unverified folds) |
| `alex_b890168a|LightGBM 4 leaves b` | alexchilton | 0.94845 | 0.94845 | unverified | 1229 | 0.9959 | prob | fold mean | accepted (unverified folds) |
| `alex_91652b3e|LightGBM tuned` | alexchilton | 0.94839 | 0.94839 | unverified | 1845 | 0.9982 | prob | fold mean | accepted (unverified folds) |
| `alex_e0749b53|LightGBM from original` | alexchilton | 0.94459 | 0.94459 | unverified | 1999 | 0.9706 | logit | fold mean | accepted (unverified folds) |
| `alex_spline_g|Spline GLM` | alexchilton | 0.94586 | 0.94586 | unverified | 185 | 0.9818 | prob | fold mean | accepted (unverified folds) |
| `alex_74dcf788|XGBoost` | alexchilton | 0.94733 | 0.94733 | unverified | 873 | 0.9886 | prob | fold mean | accepted (unverified folds) |
| `alex_983fbb55|XGBoost deep` | alexchilton | 0.94734 | 0.94734 | unverified | 2701 | 0.9883 | prob | fold mean | accepted (unverified folds) |
| `alex_a9fffc89|XGBoost depth 2` | alexchilton | 0.94837 | 0.94837 | unverified | 675 | 0.9979 | prob | fold mean | accepted (unverified folds) |
| `alex_30a64e99|XGBoost depth 2 raw` | alexchilton | 0.94767 | 0.94767 | unverified | 965 | 0.9943 | prob | fold mean | accepted (unverified folds) |
| `alex_772ddea4|XGBoost depth 1` | alexchilton | 0.94831 | 0.94831 | unverified | 1592 | 0.9991 | prob | fold mean | rejected |
| `alex_9b95a641|CatBoost` | alexchilton | 0.94728 | 0.94728 | unverified | 2347 | 0.9917 | prob | fold mean | accepted (unverified folds) |
| `alex_5160560b|CatBoost depth 3` | alexchilton | 0.94739 | 0.94739 | unverified | 2697 | 0.9938 | prob | fold mean | accepted (unverified folds) |
| `alex_888d3d64|RealMLP` | alexchilton | 0.94666 | 0.94666 | unverified | 44031 | 0.9638 | prob | fold mean | accepted (unverified folds) |
| `alex_15d0d127|TabM` | alexchilton | 0.94708 | 0.94708 | unverified | 61328 | 0.9758 | prob | fold mean | accepted (unverified folds) |
| `alex_41998f38|XGBoost tuned` | alexchilton | 0.94832 | 0.94832 | unverified | 1035 | 0.9990 | prob | fold mean | accepted (unverified folds) |
| `alex_33683911|CatBoost tuned` | alexchilton | 0.94750 | 0.94750 | unverified | 743 | 0.9811 | prob | fold mean | accepted (unverified folds) |
| `alex_d5bd0671|LightGBM 4 leaves plus` | alexchilton | 0.94868 | 0.94868 | unverified | 1120 | 0.9833 | prob | fold mean | accepted (unverified folds) |
| `alex_e13d1e5d|XGBoost depth 2 plus` | alexchilton | 0.94836 | 0.94836 | unverified | 2441 | 0.9942 | prob | fold mean | accepted (unverified folds) |
| `alex_989e37e5|kNN rate` | alexchilton | 0.89930 | 0.89930 | unverified | 15234 | 0.6197 | prob | fold mean | accepted (unverified folds) |
| `alex_0958aef8|XGBoost depth 2 bag3` | alexchilton | 0.94855 | 0.94855 | unverified | 450 | 0.9925 | prob | fold mean | accepted (unverified folds) |
| `alex_ddfa69a3|XGBoost depth 1 bag3` | alexchilton | 0.94844 | 0.94844 | unverified | 486 | 0.9939 | prob | fold mean | accepted (unverified folds) |
| `alex_37984c74|LightGBM 4 leaves digits` | alexchilton | 0.94951 | 0.94951 | unverified | 3468 | 0.9958 | prob | fold mean | accepted (unverified folds) |
| `alex_9d26cfb5|LightGBM 4 leaves digits s100` | alexchilton | 0.94951 | 0.94951 | unverified | 321 | 0.9874 | prob | fold mean | accepted (unverified folds) |
| `alex_59abebee|XGBoost depth 2 digits` | alexchilton | 0.94951 | 0.94951 | unverified | 1408 | 0.9962 | prob | fold mean | accepted (unverified folds) |
| `alex_42eb4cf7|RealMLP digits` | alexchilton | 0.94797 | 0.94797 | unverified | 65842 | 0.9576 | prob | fold mean | accepted (unverified folds) |
| `alex_47ec80c2|LightGBM 4 leaves digits, no pairs` | alexchilton | 0.94936 | 0.94936 | unverified | 3925 | 0.9964 | prob | fold mean | accepted (unverified folds) |
| `alex_581c0413|XGBoost depth 2 digits, no pairs` | alexchilton | 0.94934 | 0.94934 | unverified | 1363 | 0.9973 | prob | fold mean | accepted (unverified folds) |
| `alex_e0f351ee|GLM on the encodings` | alexchilton | 0.94916 | 0.94916 | unverified | 882 | 0.9871 | prob | fold mean | accepted (unverified folds) |
| `alex_ff715163|LightGBM 4 leaves, Part 3 recipe` | alexchilton | 0.95039 | 0.95039 | unverified | 7100 | 0.9974 | prob | fold mean | accepted (unverified folds) |
| `alex_21b4d131|LightGBM 3 leaves, Part 5 recipe` | alexchilton | 0.95052 | 0.95052 | unverified | 3317 | 0.9983 | prob | fold mean | accepted (unverified folds) |
| `alex_4188470e|LightGBM 3 leaves, Part 5 recipe, 5 encoder seeds` | alexchilton | 0.95066 | 0.95066 | unverified | 2459 | 0.9994 | prob | fold mean | rejected |
| `alex_55b2e2d2|XGBoost depth 2, Part 3 recipe` | alexchilton | 0.95036 | 0.95036 | unverified | 1081 | 0.9977 | prob | fold mean | accepted (unverified folds) |
| `alex_82e9a796|XGBoost depth 2, Part 3 recipe, 5 encoder seeds, full refit` | alexchilton | 0.95054 | 0.95054 | unverified | 1714 | 0.9979 | prob | refit | accepted (unverified folds) |
| `alex_29b8383a|Joint GLM, full refit` | alexchilton | 0.95011 | 0.95011 | unverified | 934 | 0.9981 | logit | refit | accepted (unverified folds) |
| `alex_00107284|XGBoost depth 2 boosted from the joint GLM, full refit` | alexchilton | 0.95042 | 0.95042 | unverified | 297 | 0.9952 | logit | refit | accepted (unverified folds) |
| `sadam_raw_cat` | sadam | 0.94670 | 0.94670 | unverified | 29 | 0.9927 | prob | fold mean | accepted (unverified folds) |
| `sadam_raw_lgb` | sadam | 0.94794 | 0.94794 | unverified | 20 | 0.9946 | prob | fold mean | accepted (unverified folds) |
| `sadam_raw_xgb` | sadam | 0.94691 | 0.94691 | unverified | 45 | 0.9943 | prob | fold mean | accepted (unverified folds) |
| `sadam_tabpfn_100k` | sadam | 0.94883 | 0.94883 | unverified | 684 | 0.9821 | prob | fold mean | accepted (unverified folds) |
| `sadam_tabpfn_50k` | sadam | 0.94835 | 0.94835 | unverified | 1477 | 0.9973 | prob | fold mean | accepted (unverified folds) |
| `sadam_v4_cat_tuned` | sadam | 0.95007 | 0.95007 | unverified | 800 | 0.9881 | prob | fold mean | accepted (unverified folds) |
| `sadam_v4_lgb_h10` | sadam | 0.95028 | 0.95028 | unverified | 387 | 0.9971 | prob | fold mean | accepted (unverified folds) |
| `sadam_v4_lgb_tuned` | sadam | 0.95041 | 0.95041 | unverified | 431 | 0.9943 | prob | fold mean | accepted (unverified folds) |
| `sadam_v4_xgb_tuned` | sadam | 0.95032 | 0.95032 | unverified | 320 | 0.9972 | prob | fold mean | accepted (unverified folds) |
| `sadam_v5_glm` | sadam | 0.94993 | 0.94993 | unverified | 1340 | 0.9978 | prob | fold mean | accepted (unverified folds) |
| `sadam_v6_gb_lgb` | sadam | 0.95094 | 0.95094 | mismatch (README: 10 folds) | 0 |  | prob | refit | rejected |
| `sadam_v6_gb_xgb` | sadam | 0.95077 | 0.95077 | mismatch (README: 10 folds) | 0 |  | prob | refit | rejected |
| `sadam_v6_glm10` | sadam | 0.95037 | 0.95037 | mismatch (README: 10 folds) |  |  | prob | refit | rejected |
| `wg_raw_lightgbm` | wguesdon | 0.94675 | 0.94675 | verified | 183 | 0.9931 | prob | fold mean (5 vectors averaged) | accepted |
| `wg_raw_xgboost` | wguesdon | 0.94701 | 0.94701 | verified | 248 | 0.9939 | prob | fold mean (5 vectors averaged) | accepted |
| `wg_raw_catboost` | wguesdon | 0.94646 | 0.94646 | verified | 429 | 0.9959 | prob | fold mean (5 vectors averaged) | accepted |
| `wg_encoded_lightgbm` | wguesdon | 0.94786 | 0.94786 | verified | 427 | 0.9921 | prob | fold mean (5 vectors averaged) | accepted |
| `wg_encoded_xgboost` | wguesdon | 0.94816 | 0.94816 | verified | 163 | 0.9873 | prob | fold mean (5 vectors averaged) | accepted |
| `wg_shallow_lightgbm` | wguesdon | 0.94886 | 0.94886 | verified | 2089 | 0.9880 | prob | fold mean (5 vectors averaged) | accepted |
| `wg_digit_pair_stump` | wguesdon | 0.94889 | 0.94889 | verified | 587 | 0.9966 | prob | fold mean (5 vectors averaged) | accepted |
| `wg_oof_stack_reference` | wguesdon | 0.94925 | 0.94925 | verified | 1420 |  | prob | stack | rejected |
| `mc_boost_j` | mathson | 0.95103 | 0.95103 | verified | 547 | 0.9940 | prob | fold mean | accepted |
| `mc_glm_j` | mathson | 0.95077 | 0.95077 | verified | 526 | 0.9976 | prob | fold mean | accepted |
| `mc_glm_spline` | mathson | 0.94338 | 0.94338 | verified | 56 | 0.9786 | prob | fold mean | accepted |
| `mc_glm_te` | mathson | 0.95028 | 0.95028 | verified | 765 | 0.9966 | prob | fold mean | accepted |
| `mc_glm_te_nc` | mathson | 0.95011 | 0.95011 | verified | 572 | 0.9968 | prob | fold mean | accepted |
| `mc_glm_v2` | mathson | 0.94336 | 0.94336 | verified | 260 | 0.9982 | prob | fold mean | accepted |
| `mc_lgb_c` | mathson | 0.95060 | 0.95060 | verified | 1439 | 0.9956 | prob | fold mean | accepted |
| `mc_lgb_fe_decimals` | mathson | 0.94785 | 0.94785 | verified | 605 | 0.9975 | prob | fold mean | accepted |
| `mc_lgb_glmboost` | mathson | 0.95069 | 0.95069 | verified | 598 | 0.9946 | prob | fold mean | accepted |
| `mc_lgb_raw` | mathson | 0.94689 | 0.94689 | verified | 1206 | 0.9947 | prob | fold mean | accepted |
| `mc_lgb_te` | mathson | 0.95038 | 0.95038 | verified | 2236 | 0.9969 | prob | fold mean | accepted |
| `mc_lgb_teacher` | mathson | 0.94628 | 0.94628 | verified | 3425 | 0.9787 | prob | fold mean | accepted |
| `mc_lgb_v1` | mathson | 0.94756 | 0.94756 | verified | 498 | 0.9960 | prob | fold mean | accepted |
| `mc_lgb_v2` | mathson | 0.94804 | 0.94804 | verified | 132 | 0.9959 | prob | fold mean | accepted |
| `mc_xgb_te` | mathson | 0.95051 | 0.95051 | verified | 893 | 0.9952 | prob | fold mean | accepted |
| `mc_xgb_v1` | mathson | 0.94753 | 0.94753 | verified | 179 | 0.9957 | prob | fold mean | accepted |
| `mc_xgb_v2` | mathson | 0.94790 | 0.94790 | verified | 696 | 0.9958 | prob | fold mean | accepted |
| `mal_ebm_raw` | malyshev | 0.94813 |  | verified | 198 | 0.9819 | prob | fold mean (5 vectors averaged) | accepted |
| `mal_lgb_enriched_s100` | malyshev | 0.94905 |  | verified | 1753 | 0.9855 | prob | fold mean (5 vectors averaged) | accepted |
| `mal_lgb_te_s100` | malyshev | 0.94873 |  | verified | 2749 | 0.9945 | prob | fold mean (5 vectors averaged) | accepted |
| `mal_lgb_te_s20_cnt` | malyshev | 0.94877 |  | verified | 2394 | 0.9944 | prob | fold mean (5 vectors averaged) | accepted |
| `mal_xgb_enriched_d1_s100` | malyshev | 0.94899 |  | verified | 361 | 0.9899 | prob | fold mean (5 vectors averaged) | accepted |
| `mal_xgb_te_s20` | malyshev | 0.94873 |  | verified | 1696 | 0.9945 | prob | fold mean (5 vectors averaged) | accepted |
| `tabpack` | tabpack | 0.94402 | 0.94402 | verified | 2161 | 0.9818 | prob | fold mean (5 refits) | accepted |
| `sub_ada_fe` | subodh | 0.94442 | 0.94442 | verified | 816 | 0.9523 | prob | fold mean | accepted |
| `sub_ada` | subodh | 0.94327 | 0.94327 | verified | 2076 | 0.9596 | prob | fold mean | accepted |
| `sub_cat_fe` | subodh | 0.94652 | 0.94651 | verified | 847 | 0.9857 | prob | fold mean | accepted |
| `sub_cat` | subodh | 0.94539 | 0.94540 | verified | 409 | 0.9934 | prob | fold mean | accepted |
| `sub_lgb_fe` | subodh | 0.94794 | 0.94794 | verified | 865 | 0.9829 | prob | fold mean | accepted |
| `sub_lgb` | subodh | 0.94679 | 0.94679 | verified | 2602 | 0.9928 | prob | fold mean | accepted |
| `sub_mlp_fe` | subodh | 0.94666 | 0.94666 | verified | 7560 | 0.9766 | prob | fold mean | accepted |
| `sub_mlp` | subodh | 0.94542 | 0.94542 | verified | 4793 | 0.9882 | prob | fold mean | accepted |
| `sub_stack` | subodh | 0.95064 | 0.95064 | verified | 568 |  | prob | stack | rejected |
| `sub_xg_fe` | subodh | 0.94787 | 0.94787 | verified | 560 | 0.9945 | prob | fold mean | accepted |
| `sub_xg` | subodh | 0.94669 | 0.94669 | verified | 3004 | 0.9945 | prob | fold mean | accepted |

`fold F` is blank for the 10-fold reference member itself. `max Spearman` is the highest OOF rank correlation with a member already in.

## 3. Configuration comparison

Rank-logit inputs, L2 logistic regression, C=0.01, solver newton-cholesky.

| config | members | AUC | vs a | fold AUCs |
|---|---|---|---|---|
| a. current 27 | 27 | 0.95199 | +0.00000 | 0.95082 0.95232 0.95699 0.95253 0.94762 |
| b. + accepted new members, bank core only | 114 | 0.95219 | +0.00021 | 0.95120 0.95243 0.95683 0.95265 0.94801 |
| c. + accepted new members, all 70 bank members after dedup | 148 | 0.95220 | +0.00022 | 0.95120 0.95243 0.95682 0.95254 0.94808 |

Config a reproduces the previous score (0.95199 vs 0.95199). In c, 16 of the 50 non-core bank members were dropped as near-duplicates. b and c are a tie.

### C and input type on config c

Plain (non-nested) grid: each setting scored directly on the outer folds.

| input | C=0.001 | C=0.003 | C=0.01 | C=0.03 | C=0.1 |
|---|---|---|---|---|---|
| rank-logit | 0.95205 | 0.95219 | 0.95220 | 0.95218 | 0.95214 |
| raw-logit | 0.95214 | 0.95219 | 0.95217 | 0.95212 | 0.95208 |

| | AUC |
|---|---|
| Plain best (rank-logit, C=0.01) | 0.95220 |
| True nested selection (inner 5-fold CV picks input and C in each outer fold) | 0.95221 |
| Nested fold AUCs | 0.95121 0.95249 0.95687 0.95254 0.94791 |

Settings chosen per outer fold: raw/0.003, raw/0.003, rank/0.003, rank/0.01, rank/0.003. The inner-CV scores of these settings differ by about 0.00001, so the choice is a tie and there is no measurable selection optimism. Because the folds mixed input types, predictions were ranked within each fold before pooling for the nested figure.

## 4. Final configuration

Config c, 148 members, rank-logit inputs, C=0.01. Rank-logit was fixed because member test predictions mix full refits and fold means, whose raw scales differ from their OOF scales; ranking removes that. Test prediction = mean decision function of the 5 outer-fold stackers, then sigmoid.

| | AUC |
|---|---|
| Final stack, nested CV | **0.95220** |
| Previous stack | 0.95199 |
| Gain | +0.00021 |
| Fold AUCs | 0.95120 0.95243 0.95682 0.95254 0.94808 |

### Leave one group out

| group removed | members | AUC | change |
|---|---|---|---|
| bank | 54 | 0.95205 | -0.00015 |
| gpt2_masaya | 1 | 0.95208 | -0.00012 |
| lm_megayak | 1 | 0.95213 | -0.00008 |
| alexchilton | 36 | 0.95215 | -0.00005 |
| own | 5 | 0.95216 | -0.00004 |
| subodh | 10 | 0.95217 | -0.00004 |
| tabpack | 1 | 0.95219 | -0.00002 |
| wguesdon | 7 | 0.95220 | -0.00000 |
| sadam | 10 | 0.95220 | -0.00000 |
| mathson | 17 | 0.95221 | +0.00000 |
| malyshev | 6 | 0.95221 | +0.00001 |

No single new source carries the gain; they substitute for each other. The two language-model members remain the most valuable per column.

### Top 15 members by weight

Weight = mean coefficient of the 5 fold stackers x input standard deviation. With 148 correlated inputs, negative weights are contrasts against similar members, not a sign of a bad member.

| # | member | group | weight | single AUC |
|---|---|---|---|---|
| 1 | `gpt2_masaya` | gpt2_masaya | +0.760 | 0.95003 |
| 2 | `lm_megayak` | lm_megayak | +0.586 | 0.95043 |
| 3 | `alex_888d3d64` (RealMLP) | alexchilton | -0.272 | 0.94666 |
| 4 | `bank_lgb_diglead_l2` | bank | -0.261 | 0.95020 |
| 5 | `bank_gb_bag10` | bank | +0.252 | 0.95150 |
| 6 | `bank_gb_ohk` | bank | +0.234 | 0.95119 |
| 7 | `ag_freq` | own | +0.228 | 0.94783 |
| 8 | `sadam_tabpfn_100k` | sadam | +0.211 | 0.94883 |
| 9 | `alex_41998f38` (XGBoost tuned) | alexchilton | -0.200 | 0.94832 |
| 10 | `bank_lgb_rawdig_l4` | bank | +0.188 | 0.94837 |
| 11 | `mc_xgb_te` | mathson | +0.184 | 0.95051 |
| 12 | `mc_lgb_glmboost` | mathson | +0.182 | 0.95069 |
| 13 | `alex_00107284` (XGBoost depth 2 boosted from the joint GLM, full refit) | alexchilton | +0.177 | 0.95042 |
| 14 | `ag_full` | own | +0.177 | 0.94768 |
| 15 | `bank_realmlp_te` | bank | +0.170 | 0.94771 |

## 5. Licences and attribution

**CC BY 4.0 (attribution required)**

- *S6E11 Fraud: OOF + Test, 17 Single Models* by mathsonchain, https://www.kaggle.com/datasets/mathsonchain/s6e11-fraud-oof-test-17-single-models, licensed CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/). Used unchanged as stack inputs (17 members).
- *S6E11 GPT-2 Target-First OOF and Test Predictions* by Masaya Kawamata, https://www.kaggle.com/datasets/masayakawamata/s6e11-gpt2-target-first-oof, licensed CC BY 4.0. Used unchanged as one stack input. Method credits retained as its README asks: the target-first method is Chris Deotte's (S6E10 1st place write-up); the replica step uses GReaT (Borisov et al., "Language Models are Realistic Tabular Data Generators", ICLR 2023) and the be_great library; the replica was trained on "Credit Card Fraud Detection 2026" by uditjain13.

**Unspecified licence**

- wguesdon/s6e11-tree-ensemble-predictions is listed as "other" with no terms. Its 7 members are in the final stack; removing the group changes the CV by -0.00000, so it can be dropped at no cost if you want to avoid the ambiguity.

**CC0-1.0 (no attribution required, credited as a courtesy)**

- goodpjw2008/s6e11-oof-bank (asks for a mention if it helps), megayak/s6e11-target-first-lm, alexchilton/s6e11-oof-predictions, sadamtorres/ps-s6e11-tabpfn-gbdt-oof-test-pairs, malyshevdanil/s6e11-cross-fitted-artifacts, masayakawamata/s6e11-tabpack-cpu-starter-predictions (TabPack software itself is Apache-2.0: Gorishniy, Kotelnikov, Rubachev, Babenko), sometimessubodh/ps6e11-dataset.

## 6. Recommendation

Pick `submission_pool2.csv` as the final submission: it has the highest honest nested-CV score (0.95220 vs 0.95199 for `submission_pool.csv`), and tuning C or the input type cannot explain the difference because the nested-selected score (0.95221) equals the plain one. Keep expectations modest: the gain of +0.00021 is about 1.3 standard errors across folds and roughly a fifteenth of the public board's noise of about +-0.003, and the two files rank test rows almost identically (Spearman 0.998), so the public score may move either way without meaning anything. If a second final selection is allowed, use `submission_pool.csv`, the next best by CV. The main reason to prefer the new file beyond the score is robustness: its weight is spread over 11 sources, and removing any one of the seven new ones costs at most 0.00005.

## Files

- `stack_pool2.py`: the new stack (default run = comparison and nested selection, `--final` = final stack and submission)
- `submission_pool2.csv`: new submission
- `pool/validate_pool.py`, `pool/validation.csv`, `pool/validate.log`: validation
- `pool/stage3.log`, `pool/stage4.log`, `pool/final_weights.csv`: stacking logs and all 148 weights

## 7. Adding my own GPT-2 target-first member (`gpt2_own`)

Added 2026-11-15. Member: GPT-2 target-first classifier trained with megayak's compact `lm_member.py` recipe (seed 7, float16), files `oof_gpt2_own.csv` / `test_gpt2_own.csv`. Stack: `stack_pool3.py`, same setting as section 4 (rank-logit, C=0.01), `gpt2_own` as its own group.

### Validation

| check | result |
|---|---|
| rows (OOF / test) | 699960 / 299984, correct |
| NaN or inf (OOF / test) | 0 / 0 |
| id order | matches `train.csv` and `test.csv` |
| pooled OOF AUC | 0.94943 (lm_megayak 0.95043, gpt2_masaya 0.95003) |
| fold AUCs | 0.94750 0.94966 0.95526 0.94979 0.94501 |
| leakage (AUC > 0.957) | no |
| shared folds | no fold file, so by the section 2 rule this is *unverified folds*; fold F = 173 (10-fold control 0.3, lm_megayak 412, gpt2_masaya 299), so it is very likely on the shared split |
| duplicate (Spearman > 0.999) | no; highest is 0.97730 with `lm_megayak` |
| distinct OOF values | 699,960 of 699,960 (float16 training left no ties in the saved predictions) |

| Spearman (OOF) with | value |
|---|---|
| lm_megayak | 0.97730 |
| gpt2_masaya | 0.96893 |
| best bank member (bank_gb_bag10, AUC 0.95150) | 0.96129 |
| for scale: lm_megayak vs gpt2_masaya | 0.98023 |

### Nested CV

| stack | members | AUC | fold AUCs |
|---|---|---|---|
| a. section 4 stack | 148 | 0.95220 | 0.95120 0.95243 0.95682 0.95254 0.94808 |
| b. + `gpt2_own` | 149 | **0.95222** | 0.95119 0.95244 0.95687 0.95258 0.94810 |

Config a reproduces 0.95220. Per-fold difference b minus a: -0.00002 +0.00000 +0.00005 +0.00003 +0.00001. Mean +0.000018, standard error 0.000012 (1.5 standard errors), pooled difference +0.00002, 4 of 5 folds higher.

### Language-model ablations on (b)

| removed | AUC | change | per-fold change | SE |
|---|---|---|---|---|
| gpt2_own | 0.95220 | -0.00002 | +0.00002 -0.00000 -0.00005 -0.00003 -0.00001 | 0.00001 |
| lm_megayak | 0.95218 | -0.00004 | +0.00010 -0.00006 -0.00009 -0.00003 -0.00011 | 0.00004 |
| gpt2_masaya | 0.95212 | -0.00010 | -0.00022 -0.00006 -0.00011 +0.00005 -0.00016 | 0.00005 |
| all three language models | 0.95167 | -0.00055 | -0.00028 -0.00041 -0.00086 -0.00026 -0.00091 | 0.00014 |

Stack weight of `gpt2_own` (coefficient x input std): +0.220, rank 8 of 149. It takes weight mainly from the other two language models: `lm_megayak` +0.586 -> +0.494 (rank 2), `gpt2_masaya` +0.760 -> +0.719 (rank 1). The three are partly interchangeable: each alone is worth 0.00002 to 0.00010, together 0.00055, the largest block in the stack.

`submission_pool3.csv`: 299,984 rows, no NaNs, mean of the 5 outer-fold stackers then sigmoid. Spearman with `submission_pool2.csv`: 0.99989.

### Recommendation

By nested CV, `submission_pool3.csv` (0.95222) is nominally ahead of `submission_pool2.csv` (0.95220), but the evidence does not separate them: the gain is +0.00002, 1.5 standard errors across folds, one fold goes down, and the two files rank test rows almost identically (Spearman 0.99989). So the honest statement is that `gpt2_own` neither helps nor hurts measurably, because the stack already holds two language models of the same kind that it correlates with at 0.97 to 0.98. Making `submission_pool3.csv` the first final pick is still reasonable as a tie-break: it has the higher CV, no sign of harm, and it makes the stack's most valuable block (the language models, worth 0.00055 together) less dependent on any single public file. Keep `submission_pool2.csv` as the second pick. Do not expect the swap to show up on either leaderboard; a difference of 0.00002 is far below the public board's noise of about +-0.003.

Files: `stack_pool3.py`, `submission_pool3.csv`, `pool/pool3.log`, `pool/pool3_results.json`, `pool/pool3_weights.csv`.

## 8. Round 4: adding the sources of the top public stack

Added 2026-11-15. Reference: goodpjw2008's public notebook *S6E11 Part 12 | Wide Stack + 2nd LM* (201 members, 12 sources, reported nested CV 0.95257). Its member list (`pool/series/wide_lm_stack_members.csv`) was used to find the missing sources. Scripts: `pool/validate_pool4.py`, `stack_pool4.py`.

### Sources downloaded

| source | folder | kind | licence |
|---|---|---|---|
| goodpjw2008/s6e11-fraud-series-artifacts | pool/series | dataset | CC0-1.0 |
| malyshevdanil/s6e11-pooled-stack-v9 | pool/malyshev_v9 | dataset | CC0-1.0 |
| goodpjw2008/s6e11-compact-lm-seed7 | pool/lm7 | dataset | CC0-1.0 |
| goodpjw2008/s6e11-target-first-gpt2-seed-2026 | pool/gpt2_s2026 | dataset | CC0-1.0 |
| masayakawamata/s6e11-public-stack-v10-outputs | pool/masaya_stack_v10 | dataset (a stack) | CC0-1.0 |
| queyrusi/fraud-shared-digit-cnn-weights | pool/digitcnn | dataset | Apache-2.0 (per its NOTICE.txt; Kaggle lists "unknown") |
| megayak/s6e11-per-value-digit-te-shallow-tree-stack | pool/megayak_nb | notebook output | not stated |
| lazyyeou/s6e11-digit-trie-te-joint-glm-nested-stack | pool/lazyyeou | notebook output | not stated |
| nilanjansaha123/96-key-digit-trie-gpt-2-full-refit-hybrid | pool/nilanjan | notebook output | not stated |
| yekenot/ps-s6-e11-realmlp-pytorch, yekenot/ps-s6-e11-realmlp-pytabkit (Vladimir Demidov) | pool/demidov_pytorch, pool/demidov_pytabkit | notebook output | not stated |
| sameershaikh27: glm-boost-on-ten-folds, glm-boost-seed-bag-and-full-refit, digit-key-te-4-leaf-trees-blend, realmlp-glm-stack-on-digit-te, digit-sequence-cnn-member, seed-and-fold-averaging-measured | pool/sameer_* | notebook output | not stated |
| sameershaikh27/s6e11-fraud-wide-pooled-stack-every-bank-found | pool/sameer_wide | notebook output (a stack) | not stated |
| queyrusi/two-stacks-digit-cnn-lb-0-95226 | pool/queyrusi_nb | notebook output, log only | not stated |

Not re-downloaded: sadamtorres/ps-s6e11-tabpfn-gbdt-oof-test-pairs (Kaggle lists the same 29 files dated 4 Nov that are already in `pool/sadam`). The six sameershaikh27 member notebooks and the four extra datasets were added because the reference stack's member list and the "every bank found" notebook's inputs name them.

### Validation

Same checks as section 2, with one rule changed: members on a different honest out-of-fold split are accepted and flagged *other split*. New gate: OOF AUC more than 0.008 below the best member (cut-off 0.94360).

| | count |
|---|---|
| candidates | 142 |
| accepted, shared split, fold file matches | 19 |
| accepted, shared split, unverified folds | 34 |
| accepted, other split | 10 |
| rejected | 79 |

| rejection reason | count |
|---|---|
| near-duplicate (Spearman > 0.999) | 69 |
| no matching test predictions | 6 |
| stack or blend of other members | 4 |
| wrong length / NaN / row order | 0 |
| OOF AUC > 0.957 | 0 |
| more than 0.008 below the best member | 0 |
| split cannot be established | 0 |

| source | shared (fold file) | shared (unverified) | other split | rejected |
|---|---|---|---|---|
| demidov | 0 | 2 | 0 | 0 |
| goodpjw_lm | 0 | 2 | 0 | 1 |
| lazyyeou | 17 | 0 | 0 | 4 |
| malyshev_v9 | 0 | 5 | 0 | 27 |
| masaya_stack | 0 | 0 | 0 | 1 |
| megayak_nb | 0 | 6 | 0 | 2 |
| nilanjan | 0 | 2 | 0 | 3 |
| queyrusi | 2 | 0 | 0 | 0 |
| sadam | 0 | 0 | 3 | 0 |
| sameer | 0 | 14 | 7 | 16 |
| series | 0 | 3 | 0 | 25 |

Rejected as stacks: `ser_wide_stack_nested` (0.95250), `ser_wide_lm_stack_nested` (0.95257), `masaya_public_stack_v10` (0.95153), `sameer_wide_nested_winner` (0.95256). The reference stack itself contains `masaya_public_stack_v10` and wguesdon's stack reference; this one does not.

Five of the existing 149 members are below the 0.008 gate (`mlp`, `alex_989e37e5` kNN, `mc_glm_spline`, `mc_glm_v2`, `sub_ada`). They were left in so that config a reproduces 0.95222.

**Fold test, corrected method.** Sections 2 and 7 used a 10-fold member as the reference for the fold F statistic. This round the reference is a LightGBM fitted on all training rows and predicting in-sample, which cannot carry any fold structure. F is a one-way ANOVA of (member rank-logit minus reference rank-logit).

| group | F across the shared 5 folds | F across the 10 sub-folds within them |
|---|---|---|
| members with a matching fold file (5 checked) | 158.7 to 2,692 | 0.2 to 0.6 |
| earlier *unverified folds* members: alexchilton, sadam, `gpt2_own` | 55.8 to 47,439 | 0.1 to 0.9 |
| sadam `v6_*` (10-fold) | 0.4 to 0.7 | 0.2 to 0.2 |
| sameershaikh27 10-fold members | 41.9 to 2,490 | 14.8 to 529 |
| random partition (null), all members | 0.0 to 2.1 | |

Conclusions: every member flagged *unverified folds* in sections 2, 7 and here sits on the shared split. The sadam `v6_*` members are on an unrelated 10-fold split. sameershaikh27's 10-fold members use `StratifiedKFold(10, shuffle=True, random_state=42)`, which splits each shared fold exactly in half (checked directly). Both kinds are honest out-of-fold predictions. Exception: the two queyrusi members score F of about 10 because their OOF is ranked within each fold, which removes fold offsets; their fold file matches. Per-member values: `pool/foldtest4.csv`. Full table: `pool/validation4.csv`.

### Configuration comparison

| config | members | nested CV AUC | fold AUCs |
|---|---|---|---|
| a. current 149 (`submission_pool3.csv`) | 149 | 0.95222 | 0.95119 0.95244 0.95687 0.95258 0.94810 |
| b. a + new members on the shared split | 202 | 0.95241 | 0.95155 0.95263 0.95712 0.95258 0.94823 |
| c. b + other-split members (`submission_pool4.csv`) | 212 | **0.95264** | 0.95192 0.95263 0.95739 0.95282 0.94845 |

Config a reproduces 0.95222.

| comparison | pooled | per-fold difference | mean | SE | mean/SE | folds up |
|---|---|---|---|---|---|---|
| b - a | +0.00019 | +0.00036 +0.00020 +0.00025 +0.00000 +0.00013 | +0.00019 | 0.00006 | 3.2 | 5/5 |
| c - a | +0.00042 | +0.00073 +0.00020 +0.00051 +0.00024 +0.00035 | +0.00041 | 0.00010 | 4.2 | 5/5 |
| c - b | +0.00023 | +0.00037 +0.00000 +0.00027 +0.00024 +0.00022 | +0.00022 | 0.00006 | 3.6 | 5/5 |

**Reading b and c.** b's gain is like-for-like with every earlier number in this report. c's further gain is not leakage, but part of it is a change of yardstick: a 10-fold member is trained on 90% of the rows instead of 80%, so its out-of-fold predictions are better for that reason alone, and that advantage does not exist on the test set, where every member is a refit or fold average. The same recipes in both forms:

| recipe | 5-fold single AUC | 10-fold single AUC | uplift |
|---|---|---|---|
| sameershaikh27 GLM-boost (`gb_s0` / `gb10_s0`) | 0.95128 | 0.95160 | +0.00031 |
| sameershaikh27 trees (`seed_42` / `fold10`) | 0.95034 | 0.95064 | +0.00031 |
| sameershaikh27 trees, seeds 1-4 (mean) | 0.95040 | 0.95064 | +0.00024 |

The c - b gain (+0.00023) is the same size as this uplift, so it should not be read as a test-set improvement of that amount. The comparison of c with the reference stack's 0.95257 is like-for-like, because that stack also contains these 10-fold members.

### Leave one group out on config c

| group removed | members | AUC | change | SE |
|---|---|---|---|---|
| sameer | 21 | 0.95254 | -0.00009 | 0.00001 |
| sadam | 13 | 0.95255 | -0.00009 | 0.00005 |
| alexchilton | 36 | 0.95257 | -0.00006 | 0.00005 |
| demidov | 2 | 0.95258 | -0.00005 | 0.00004 |
| bank | 54 | 0.95261 | -0.00003 | 0.00001 |
| tabpack | 1 | 0.95261 | -0.00002 | 0.00001 |
| subodh | 10 | 0.95262 | -0.00002 | 0.00001 |
| own | 5 | 0.95262 | -0.00002 | 0.00001 |
| queyrusi | 2 | 0.95262 | -0.00002 | 0.00001 |
| megayak_nb | 6 | 0.95263 | -0.00001 | 0.00001 |
| lm_megayak | 1 | 0.95263 | -0.00001 | 0.00003 |
| gpt2_masaya | 1 | 0.95263 | -0.00001 | 0.00002 |
| goodpjw_lm | 2 | 0.95263 | -0.00001 | 0.00001 |
| lazyyeou | 17 | 0.95263 | -0.00001 | 0.00001 |
| malyshev_v9 | 5 | 0.95263 | -0.00001 | 0.00000 |
| gpt2_own | 1 | 0.95263 | -0.00001 | 0.00001 |
| series | 3 | 0.95264 | +0.00000 | 0.00000 |
| nilanjan | 2 | 0.95264 | +0.00000 | 0.00000 |
| malyshev | 6 | 0.95264 | +0.00000 | 0.00001 |
| mathson | 17 | 0.95264 | +0.00000 | 0.00001 |
| wguesdon | 7 | 0.95264 | +0.00000 | 0.00000 |

Removing the new sameer members and the sadam `v6_*` members together costs 0.00026 (0.95238), against 0.00009 for each group alone: the 10-fold GLM-boost members substitute for one another.

### Top 15 members by weight (config c)

| # | member | group | tier | weight | single AUC |
|---|---|---|---|---|---|
| 1 | `gpt2_masaya` | gpt2_masaya | existing | +0.478 | 0.95003 |
| 2 | `dem_realmlp_pytabkit` | demidov | new, shared split | +0.406 | 0.95008 |
| 3 | `gpt2_s2026_goodpjw` | goodpjw_lm | new, shared split | +0.373 | 0.95014 |
| 4 | `lm_megayak` | lm_megayak | existing | +0.368 | 0.95043 |
| 5 | `sadam_v6_gb_xgb` | sadam | new, other split | +0.365 | 0.95077 |
| 6 | `sadam_v6_gb_lgb` | sadam | new, other split | +0.331 | 0.95094 |
| 7 | `sam_gb10|gb10_s1` | sameer | new, other split | +0.292 | 0.95150 |
| 8 | `sam_gb10|gb10_s0` | sameer | new, other split | +0.278 | 0.95160 |
| 9 | `alex_888d3d64` (RealMLP) | alexchilton | existing | -0.277 | 0.94666 |
| 10 | `bank_lgb_diglead_l2` | bank | existing | -0.247 | 0.95020 |
| 11 | `sadam_v5_glm` | sadam | existing | -0.227 | 0.94993 |
| 12 | `mega_glm_cnt` | megayak_nb | new, shared split | -0.211 | 0.95080 |
| 13 | `lazy_xgb_l4__s3` | lazyyeou | new, shared split | +0.208 | 0.95061 |
| 14 | `sam_seeds|b_seed_4` | sameer | new, other split | +0.193 | 0.95067 |
| 15 | `alex_41998f38` (XGBoost tuned) | alexchilton | existing | -0.192 | 0.94832 |

### Submission

`submission_pool4.csv`: config c, 212 members, nested CV 0.95264; 299,984 rows, no NaNs, mean prediction 0.01673; mean decision function of the 5 outer-fold stackers, then sigmoid.

| Spearman of `submission_pool4.csv` with | value |
|---|---|
| `submission_pool3.csv` | 0.99877 |
| `submission_pool2.csv` | 0.99873 |
| `submission_pool.csv` | 0.99672 |

### Licences and attribution for the new sources

- **No new source is CC BY**, so no new attribution is legally required. The CC BY 4.0 attributions in section 5 (mathsonchain, Masaya Kawamata) still apply, since those members remain in the stack.
- **Apache-2.0:** queyrusi/fraud-shared-digit-cnn-weights. Its NOTICE reads: shared digit CNN code, weights and predictions by Kaggle user queyrusi, 2026, Apache-2.0; `train_poolgen.py` adapts the pooled digit encoding method published by megayak (Apache-2.0) and goodpjw2008. Only its prediction arrays are used here (2 members); keep this notice if the predictions are redistributed.
- **CC0-1.0 (credited as a courtesy):** goodpjw2008 (series artifacts, compact LM seed 7, GPT-2 seed 2026; these credit megayak, masayakawamata, Matapanino and Chris Deotte for recipes and code), malyshevdanil (pooled stack v9).
- **Notebook outputs with no stated licence:** megayak, lazyyeou (Muhammad Ridwan Nasir Firdaus), nilanjansaha123, yekenot (Vladimir Demidov), sameershaikh27 (Sameer Shaikh). Predictions are used as stack inputs and not redistributed. If you publish a write-up or share the stack, credit these authors and link the notebooks listed above.

### Recommendation for the two final picks

First pick: `submission_pool4.csv`. Its nested CV (0.95264) is +0.00042 above `submission_pool3.csv` (0.95222), 4.2 standard errors with all five folds higher, and even the strictly comparable part of that gain (config b, +0.00019, 3.2 standard errors, five of five folds) is clearly separated from fold noise, which no earlier step in this report was. Treat the headline 0.95264 with the caveat above: roughly half of the gain comes from 10-fold members being scored on a more lenient scale, so the honest expectation on unseen data is an improvement of about 0.0002 over pool3, not 0.0004. Second pick: `submission_pool3.csv`, the next best existing file by nested CV; it contains no other-split members, so it is the natural fallback if that part of the new stack were to behave differently on test. The two files rank test rows almost identically (Spearman 0.99877), so the second pick is a weak hedge, and neither choice should be revisited on the basis of public scores: the differences here are a tenth of the public board's noise of about +-0.003, and no blend weight was tuned on it.

Files: `stack_pool4.py`, `submission_pool4.csv`, `pool/validate_pool4.py`, `pool/validation4.csv`, `pool/foldtest4.csv`, `pool/pool4_stage3.log`, `pool/pool4_stage4.log`, `pool/pool4_weights.csv`, `pool/pool4_results.json`.

## 9. Round 5: sources published up to 17 Nov, with a leaderboard-tuning rule

Added 2026-11-17. Same validation rules and stacker as section 8 (rank-logit inputs, L2 logistic regression C=0.01, nested 5-fold). One extra rejection rule, applied strictly: any file tuned, steered or blended using public leaderboard scores is rejected. Scripts: `pool/validate_pool5.py`, `stack_pool5.py`.

**Result in one line:** the 34 honest members found this round do not improve the stack (0.95262 against 0.95264), so `submission_pool4.csv` stays the best file.

### Sources

| source | folder | outcome |
|---|---|---|
| dariushafshar/s6e11-gpu-oof-members (CC0) | pool/dariush_gpu | 3 pairs, all accepted |
| dariushafshar/s6e11-golem-oof-library (CC0) | pool/dariush_golem | 9 pairs with fold file; 7 accepted, 2 below the gate |
| alexchilton/s6e11-oof-predictions, re-downloaded (CC0) | pool/alexchilton2 | 3 new keys, 1 removed, no existing file changed; 2 accepted, 1 duplicate |
| amanatar/s6e11-sovereign-oof-test-and-orthogonal-vault (CC0) | pool/amanatar_vault | 18 files, all rejected under the leaderboard rule |
| amanatar/s6e11-sovereign-095423-simplex-and-oof-vault (CC0) | pool/amanatar_simplex | 19 files, all rejected under the leaderboard rule |
| evgendvorkin/s6e11-deep-eda-6-model-blend-oof-0-951014 (notebook) | pool/evgen | skipped: the output has no prediction files |
| georgymamarin/s6e11-fraud-glm-offset-trees-review-budgets (notebook) | not downloaded | skipped: output is plots and audit tables only |
| davutkursun/s6e11-what-worked-what-didn-t-lb-0-9526 (notebook) | pool/davut | 8 pairs with fold column, all accepted |
| kiza123123 exp031, exp032, exp035, exp036, exp039 (notebooks) | pool/kiza_* | 4 accepted (3 shallow-tree bases, TabM); 7 blends and 1 duplicate rejected |
| shivamgravity pgs-s6e11-* (6 notebooks) | pool/shivam_* | 9 accepted; 7 OOFs without test files and 3 blends rejected |
| yekenot/ps-s6-e11-realmlp-pytabkit, 17 Nov run (notebook) | pool/demidov_pytabkit_nov17 | 1 accepted (Spearman 0.9976 with the earlier run) |
| liamob96/52-model-hill-climb-0-95054-cv (notebook) | pool/liam_hill | only blends shipped; 2 rejected |
| sameershaikh27/s6e11-fraud-lgbm-xgb-baseline-with-honest-cv (notebook) | pool/sameer_baseline | per-model OOF but no per-model test; 3 rejected |

The last six rows came from `kaggle datasets list -s S6E11 --sort-by updated` and `kaggle kernels list --competition playground-series-s6e11 --sort-by dateRun`.

### Validation

| | count |
|---|---|
| candidates | 97 |
| accepted, shared split, fold file matches | 15 |
| accepted, shared split, unverified folds | 19 |
| accepted, other split | 0 |
| rejected | 63 |

| rejection reason | count |
|---|---|
| tuned, steered or blended on public leaderboard scores | 37 |
| stack or blend of other members | 12 |
| no matching test predictions | 10 |
| more than 0.008 below the best member (cut-off 0.94360) | 2 |
| near-duplicate (Spearman > 0.999) | 2 |
| wrong length / NaN / row order | 0 |
| OOF AUC > 0.957 | 0 |
| split cannot be established | 0 |

| source | accepted | rejected |
|---|---|---|
| alexchilton | 2 | 1 |
| amanatar | 0 | 37 |
| dariush | 10 | 2 |
| davut | 8 | 0 |
| demidov | 1 | 0 |
| kiza | 4 | 8 |
| liam | 0 | 2 |
| sameer | 0 | 3 |
| shivam | 9 | 10 |

Accepted members: single OOF AUC 0.94415 to 0.95069; fold F across the shared folds 152 to 17,446, across the 10 sub-folds 0.1 to 0.9, so all 34 are on the shared split. Stated AUCs reproduce to 0.000001 where given.

Three dariushafshar library members (`dar_lib_a`, `dar_lib_h`, `dar_lib_i`) pick their number of trees on the fold they are scored on, which their author discloses as mildly optimistic. No row's label reaches the model weights, so they pass the rule used since section 8 and were accepted with a flag; the stack was also scored without them (below). Logs from other sources suggest the same practice without stating it.

### Rejected under the leaderboard rule

All 37 are amanatar files. Several score 0.9524 to 0.9526 out-of-fold, but they are stacks, fusions or residuals of public members whose documentation reports a public score for each file and describes weights set against public-score baselines.

| files | count | evidence |
|---|---|---|
| `sovereign_dediluted_0952572`, `newton_cholesky_12stream`, `trigen_native_logodds_hybrid`, `s24_chimera_bpe_synergy` | 4 | README table gives an "Official Public LB" per file; hand-set weights; "probe-protected" orthogonalisation against a frozen 0.95330 public baseline |
| 7 veto signals (`order_statistic_7way_vetoes_oof_test.npz`) and 4 control variates (`orthogonal_control_variates_oof_test.npz`) | 11 | derived from those stacks |
| pillars `P1` to `P6` | 6 | consensus blends of public members; audit table lists a public score for each |
| `v_c2_body_trim`, `v_newton94_orth`, `cv_fortress_0952563` | 3 | differentials of a 94-model stack; a stack named with its public score |
| 9 `test_*` frontier files, `sub_sovereign_3vertex_simplex_apex.csv`, 3 `sub_sovereign_0953xx_*.csv` | 13 | public submissions named by score, and a simplex of three of them; no out-of-fold predictions |

Not downloaded for the same reason (they ship test files only, so they also fail the basic OOF requirement): asteriospanoras/s6e11-public-board-files, sriram00777/s6e11-pinned-inputs-095422, malyshevdanil/s6e11-nov17-public-directions, malyshevdanil/s6e11-nov16-afterlab-public-components, malyshevdanil/s6e11-public-frontier-nov16-e1-frontier-mix20, jamaluddin99/s6e11-fraud-rank-blends, and the ladder / forecast / split-then-push / top-public notebooks by goodpjw2008, bhuvannr, areebbb, asteriospanoras and sriram00777. Also not downloaded, as stacks of public members: dariushafshar's 145-pair stack and zohrab's GLM-offset + LM stacking notebook.

Full table: `pool/validation5.csv`.

### Nested CV

| config | members | nested CV AUC | fold AUCs |
|---|---|---|---|
| a. current 212 (`submission_pool4.csv`) | 212 | **0.95264** | 0.95192 0.95263 0.95739 0.95282 0.94845 |
| b. a + 34 round 5 members (`submission_pool5.csv`) | 246 | 0.95262 | 0.95192 0.95265 0.95738 0.95280 0.94835 |
| b without the 3 flagged members | 243 | 0.95263 | 0.95196 0.95267 0.95739 0.95282 0.94836 |

Config a reproduces 0.95264.

| comparison | pooled | per-fold difference | mean | SE | mean/SE | folds up |
|---|---|---|---|---|---|---|
| b - a | -0.00002 | +0.00000 +0.00002 -0.00000 -0.00002 -0.00011 | -0.00002 | 0.00002 | -0.9 | 2/5 |
| b without flagged - a | -0.00000 | +0.00004 +0.00004 -0.00000 -0.00000 -0.00009 | -0.00000 | 0.00002 | -0.2 | 2/5 |

### New sources: removed from b, and added alone to a

| source | members | b without it | change | a plus it alone | change |
|---|---|---|---|---|---|
| davut | 8 | 0.95260 | -0.00002 | 0.95266 | +0.00003 |
| demidov_nov17 | 1 | 0.95262 | +0.00000 | 0.95264 | +0.00000 |
| alexchilton_new | 2 | 0.95262 | +0.00000 | 0.95264 | -0.00000 |
| kiza | 4 | 0.95262 | +0.00000 | 0.95263 | -0.00000 |
| shivam | 9 | 0.95263 | +0.00001 | 0.95263 | -0.00001 |
| dariush | 10 | 0.95264 | +0.00003 | 0.95261 | -0.00003 |

Every effect is within +-0.00003, the size of fold noise. The largest-weight newcomer is `dav_realmlp` (rank 5 of 246, weight +0.338). The only source with a positive sign is davut (+0.00003 alone, four of five folds up); as the best of six sources tried it is not evidence of a gain, and no subset was selected on it.

### Submission

`submission_pool5.csv`: config b, 246 members, nested CV 0.95262; 299,984 rows, no NaNs, mean prediction 0.01672. Saved for the record; it is not better than `submission_pool4.csv`.

| Spearman of `submission_pool5.csv` with | value |
|---|---|
| `submission_pool4.csv` | 0.99989 |
| `submission_pool3.csv` | 0.99854 |
| `submission_pool2.csv` | 0.99852 |

### Licences

No new source is CC BY. dariushafshar's two datasets and alexchilton's dataset are CC0. The notebook outputs used (davutkursun, kiza123123, shivamgravity, yekenot / Vladimir Demidov) state no licence; their predictions are used as stack inputs and not redistributed, and the authors should be credited in any write-up. The attributions in sections 5 and 8 still apply to `submission_pool5.csv`, and to `submission_pool4.csv` as before.

### Recommendation for the two final picks

Keep the picks from section 8: `submission_pool4.csv` first and `submission_pool3.csv` second. By nested CV, round 5 changes nothing: `submission_pool5.csv` scores 0.95262 against 0.95264, a difference of -0.00002 at 0.9 standard errors with two of five folds higher, so there is no reason to prefer the larger stack, and the simpler one is the better default. `submission_pool5.csv` is also a poor second pick because it ranks test rows almost exactly as pool4 does (Spearman 0.99989); `submission_pool3.csv` differs more (0.99877 with pool4) and contains no other-split members, so it remains the more useful fallback. The pool of honest public members now looks saturated: what has been published since 15 Nov is mostly leaderboard-steered blends, which were excluded here, and their higher public scores are not evidence against this choice, because the public board's noise is about +-0.003 and those files were selected on it. No blend weight in any file from this report was tuned on public scores.

Files: `stack_pool5.py`, `submission_pool5.csv`, `pool/validate_pool5.py`, `pool/validation5.csv`, `pool/validate5.log`, `pool/pool5_stage3.log`, `pool/pool5_stage4.log`, `pool/pool5_weights.csv`, `pool/pool5_results.json`.

## 10. Non-linear stackers on the same 212 members

Added 2026-11-17. Question: does a non-linear stacker beat the L2 logistic regression on the 212 members of section 8 (config c, 0.95264)? Script: `stack_pool6.py` (stages 1 to 4).

**Answer: no.** No candidate passes the rule fixed in advance (mean per-fold gain of at least 2 standard errors and at least 4 of 5 folds higher). No `submission_pool6.csv` was written.

### Method

- Baseline: the section 8 stacker, reproduced exactly (0.95264, fold AUCs identical, test output identical to `submission_pool4.csv`).
- All candidates are scored on the same 5 outer folds. For outer fold k, the inner split is leave-one-fold-out over the other four folds.
- Tree count: each setting is run on the inner splits with a fixed tree budget and no early stopping; the count that maximises the mean inner AUC is used for a refit on all 4 training folds. Zero trees is allowed for the residual stackers. No setting hit its budget.
- Setting: chosen per outer fold on the mean inner AUC. Every setting's own outer result is also listed below.
- Residual stackers (B, C): training rows start from inner out-of-fold logistic logits (logistic stack fitted on the other 3 training folds); the scored fold starts from the logistic stack fitted on all 4 training folds. The inner models themselves start from logits one level deeper (fitted on 2 folds), so the inner check mirrors the outer procedure.
- D: best of A to C chosen per outer fold on inner AUC; weight either fixed at 0.5 or chosen on the inner split from 0, 0.25, 0.5, 0.75, 1.
- Fixed for all LightGBM fits: row subsampling 0.5 every tree, 255 bins, seed 0, 12 threads; `min_child_samples` 200 and L2 1 for A, 500 and 10 for B and C; budgets 800 trees (A) and 600 (B, C).

### Result

| stacker | nested CV AUC | fold AUCs |
|---|---|---|
| baseline: logistic regression C=0.01 | **0.95264** | 0.95192 0.95263 0.95739 0.95282 0.94845 |
| A. LightGBM alone on the 212 columns | 0.95165 | 0.95094 0.95241 0.95671 0.95224 0.94715 |
| B. LightGBM residual on the logistic logit | 0.95263 | 0.95187 0.95266 0.95740 0.95283 0.94844 |
| C. B + 24 raw features | 0.95263 | 0.95192 0.95260 0.95739 0.95282 0.94844 |
| D. rank-mean of logistic and best of A-C, weight 0.5 | 0.95264 | 0.95191 0.95265 0.95739 0.95283 0.94845 |
| D. rank-mean, weight chosen on the inner split | 0.95264 | 0.95189 0.95265 0.95739 0.95283 0.94844 |

| candidate vs baseline | pooled | per-fold difference | mean | SE | mean/SE | folds up | passes |
|---|---|---|---|---|---|---|---|
| A | -0.00099 | -0.00097 -0.00022 -0.00068 -0.00058 -0.00131 | -0.000753 | 0.000183 | -4.1 | 0/5 | no |
| B | -0.00001 | -0.00005 +0.00002 +0.00001 +0.00001 -0.00002 | -0.000004 | 0.000013 | -0.3 | 3/5 | no |
| C | -0.00000 | +0.00000 -0.00004 -0.00000 +0.00000 -0.00001 | -0.000009 | 0.000007 | -1.2 | 2/5 | no |
| D (weight 0.5) | +0.00001 | -0.00001 +0.00002 -0.00000 +0.00000 -0.00000 | +0.000000 | 0.000005 | 0.1 | 2/5 | no |
| D (inner weight) | +0.00000 | -0.00003 +0.00002 -0.00000 +0.00001 -0.00001 | -0.000003 | 0.000008 | -0.3 | 2/5 | no |

LightGBM alone is a measured loss (lower in every fold, 4.1 standard errors). Its fair size is the per-fold mean, -0.00075; the pooled figure of -0.00099 is larger because the five fold models use different tree counts and their raw scores are not on one scale. The residual stackers and the rank-means are ties to the fifth decimal, with standard errors of 0.000005 to 0.000013, so a real gain of even 0.00003 would have been visible.

### Every setting tried

| setting | leaves | colsample | learning rate | inner-chosen trees per outer fold | mean inner AUC per outer fold | own outer fold AUCs | own pooled AUC |
|---|---|---|---|---|---|---|---|
| A1 | 4 | 0.2 | 0.02 | 556 612 457 451 339 | 0.95220 0.95182 0.95064 0.95177 0.95301 | 0.95094 0.95223 0.95677 0.95253 0.94690 | 0.95171 |
| A2 | 4 | 0.4 | 0.02 | 496 573 457 490 259 | 0.95208 0.95187 0.95062 0.95173 0.95301 | 0.95091 0.95224 0.95675 0.95250 0.94688 | 0.95171 |
| A3 | 8 | 0.2 | 0.02 | 555 330 445 336 365 | 0.95205 0.95192 0.95071 0.95173 0.95307 | 0.95082 0.95241 0.95689 0.95239 0.94715 | 0.95175 |
| A4 | 8 | 0.4 | 0.02 | 311 368 445 260 329 | 0.95210 0.95192 0.95071 0.95178 0.95304 | 0.95106 0.95219 0.95671 0.95224 0.94710 | 0.95164 |
| B1 | 4 | 0.3 | 0.02 | 144 2 0 0 16 | 0.95277 0.95262 0.95137 0.95255 0.95368 | 0.95186 0.95263 0.95739 0.95282 0.94844 | 0.95262 |
| B2 | 8 | 0.3 | 0.02 | 92 58 11 3 7 | 0.95280 0.95264 0.95137 0.95255 0.95368 | 0.95187 0.95266 0.95740 0.95281 0.94844 | 0.95263 |
| B3 | 4 | 0.3 | 0.01 | 334 2 0 27 233 | 0.95279 0.95262 0.95137 0.95255 0.95368 | 0.95185 0.95263 0.95739 0.95283 0.94844 | 0.95263 |
| B4 | 8 | 0.3 | 0.01 | 177 90 0 0 110 | 0.95279 0.95262 0.95137 0.95255 0.95367 | 0.95188 0.95263 0.95739 0.95282 0.94844 | 0.95264 |
| C1 | 4 | 0.3 | 0.02 | 12 2 1 0 15 | 0.95276 0.95262 0.95137 0.95255 0.95367 | 0.95192 0.95264 0.95739 0.95282 0.94843 | 0.95264 |
| C2 | 8 | 0.3 | 0.02 | 64 15 2 0 25 | 0.95278 0.95262 0.95137 0.95255 0.95369 | 0.95192 0.95260 0.95739 0.95282 0.94844 | 0.95263 |
| C3 | 4 | 0.3 | 0.01 | 12 2 1 0 15 | 0.95276 0.95262 0.95137 0.95255 0.95367 | 0.95192 0.95263 0.95739 0.95282 0.94844 | 0.95264 |
| C4 | 8 | 0.3 | 0.01 | 63 15 2 0 25 | 0.95277 0.95262 0.95137 0.95255 0.95368 | 0.95193 0.95262 0.95739 0.95282 0.94844 | 0.95264 |

Inner AUC of the logistic stack on the same inner folds: 0.95276 0.95262 0.95137 0.95255 0.95366.

| candidate | setting chosen per outer fold (on inner AUC) |
|---|---|
| A | A1 A3 A4 A4 A3 |
| B | B2 B2 B2 B3 B2 |
| C | C2 C2 C2 C1 C2 |
| D | best of A-C per fold: B B C B C; inner-chosen weights: 0.75 0.75 1.0 0.75 1.0 |

Why it comes out this way: small trees approximate a weighted sum of 212 near-collinear columns poorly, so A needs 260 to 610 trees and still trails the logistic stack by about 0.0006 on the inner folds. Started from the logistic logit, the trees find almost nothing to correct: the inner split chose between 0 and 92 trees at learning rate 0.02, and adding the raw features made the chosen counts smaller, so there is no detectable region of feature space where the logistic weights are wrong.

### Test-side sanity check

Run for the record, since no candidate passed. Test values are the mean over the 5 outer-fold models.

| stacker | mean p, out-of-fold | mean p, test | Spearman with `submission_pool4.csv` on test |
|---|---|---|---|
| baseline | 0.01672 | 0.01673 | 1.000000 |
| A | 0.01670 | 0.01669 | 0.991436 |
| B | 0.01671 | 0.01671 | 0.999952 |
| C | 0.01671 | 0.01672 | 0.999985 |
| D (weight 0.5) | ranks | ranks | 0.999988 |
| D (inner weight) | ranks | ranks | 0.999971 |

Train fraud rate: 0.01670.

Quantiles of the stack output on the logit scale, test minus out-of-fold (logit standard deviation 2.5):

| stacker | 0.1% | 1% | 5% | 25% | 50% | 75% | 95% | 99% | 99.9% |
|---|---|---|---|---|---|---|---|---|---|
| baseline | -0.020 | -0.009 | +0.001 | -0.034 | -0.024 | -0.012 | -0.008 | -0.000 | +0.066 |
| B | -0.040 | -0.007 | +0.005 | -0.034 | -0.023 | -0.016 | -0.011 | -0.001 | +0.037 |
| C | -0.031 | -0.009 | -0.000 | -0.033 | -0.022 | -0.014 | -0.010 | -0.002 | +0.040 |
| A | +0.453 | +0.441 | +0.205 | -0.039 | -0.029 | -0.006 | -0.006 | +0.006 | -0.041 |

Tree correction of the residual stackers:

| stacker | side | mean | sd | sd / sd of logistic logit | 99th percentile of abs. value |
|---|---|---|---|---|---|
| B | out-of-fold | +0.038 | 0.072 | 2.9% | 0.295 |
| B | test | +0.038 | 0.036 | 1.4% | 0.102 |
| C | out-of-fold | +0.023 | 0.045 | 1.8% | 0.172 |
| C | test | +0.023 | 0.020 | 0.8% | 0.063 |

| sd of correction, each fold model on its scored fold / on test | fold 0 | fold 1 | fold 2 | fold 3 | fold 4 |
|---|---|---|---|---|---|
| B | 0.120 / 0.121 | 0.049 / 0.049 | 0.016 / 0.015 | 0.013 / 0.013 | 0.011 / 0.011 |
| C | 0.066 / 0.068 | 0.022 / 0.022 | 0.011 / 0.010 | 0.000 / 0.000 | 0.024 / 0.024 |

- Means and quantiles: nothing shifts. The baseline, B and C differ by at most 0.07 logits between out-of-fold and test, and B and C follow the baseline's own small differences.
- Correction size: about 1 to 3 percent of the logistic logit's spread. The pooled out-of-fold spread is twice the test spread only because out-of-fold pools five different models while test averages them (fold 0's model corrects far more than the others). Model by model, the correction has the same spread on the scored fold and on test, so the trees are not exploiting an out-of-fold quirk.
- A's lowest quantiles are 0.2 to 0.45 higher on test: each fold model has its own floor (260 to 556 trees), and averaging smooths what pooling keeps. It affects only the bottom 5 percent of scores, and A fails the rule regardless.

### Recommendation for the two final picks

Unchanged: `submission_pool4.csv` first and `submission_pool3.csv` second. On the same 212 members, a non-linear stacker either loses to the logistic regression (LightGBM alone, -0.00099, lower in all five folds) or reproduces it to within 0.00001 (residual and rank-mean variants), so by nested CV there is nothing to switch to and no new file was written. Together with section 9, where 34 further honest members also changed nothing, this says the logistic stack of section 8 is at the ceiling of what these public predictions support: neither more members nor a more flexible combiner moves the nested score. The remaining routes to a real gain would be new base models of a different kind, not more stacking. As before, the picks are judged by nested CV; no setting or weight here was tuned on public scores.

Files: `stack_pool6.py`, `pool/pool6_baseline.npz`, `pool/pool6_candidates.npz`, `pool/pool6_stage2.json`, `pool/pool6_stage3.json`, `pool/pool6_stage4.json`, `pool/pool6_stage1.log` to `pool/pool6_stage4.log`.

## 11. Leak checks, and "parent" / "sibling" features from exact value matches

Added 2026-11-17. Two long-shot ideas, tested against the 212-member stack of section 8 (nested CV 0.95264). Scripts: `p7_common.py`, `p7_leak_checks.py`, `p7_features.py`, `p7_null_check.py`, `p7_residual_test.py`, `p7_positive_control.py`.

**Answer: no gain, and no leak.** Row order carries no signal, there are no duplicate rows of any kind, and features built from exact value matches add nothing to the stack. No stack member, `stack_pool7.py` or submission was created.

### Leak checks

Train sorted by id; the stack residual is the label minus the sigmoid of the nested out-of-fold stack logit. Null standard error of each autocorrelation: 0.0012.

| series | lag-1 r | max abs r, lags 1-100 | permutation null for the max (mean / 95%) | lags beyond 2 SE (expect 5) | Ljung-Box p |
|---|---|---|---|---|---|
| is_fraud | -0.0009 | 0.0034 | 0.0032 / 0.0039 | 2 | 0.93 |
| stack residual | -0.0022 | 0.0033 | 0.0033 / 0.0039 | 3 | 0.91 |
| stack prediction, train | +0.0006 | 0.0027 | 0.0032 / 0.0039 | 5 | 0.46 |
| stack prediction, test | -0.0025 | 0.0047 | 0.0050 / 0.0062 | 1 | 0.75 |

| variance of block means / permutation null (p) | blocks of 100 | blocks of 1,000 | blocks of 10,000 |
|---|---|---|---|
| is_fraud | 0.98 (0.86) | 0.97 (0.74) | 0.90 (0.70) |
| stack residual | 1.00 (0.54) | 1.00 (0.51) | 1.08 (0.30) |
| stack prediction, train | 1.00 (0.43) | 1.01 (0.39) | 1.30 (0.04) |
| stack prediction, test | 0.97 (0.86) | 1.05 (0.29) | 1.18 (0.24) |

| drift with id | value | null |
|---|---|---|
| fraud rate across id deciles | 0.0159 to 0.0173 | chi-square p 0.41 |
| correlation of id with is_fraud | -0.0006 | p 0.59 |
| correlation of id with the stack residual | -0.0004 | p 0.76 |
| correlation of id with the stack logit, train / test | -0.0013 / +0.0002 | p 0.28 / 0.90 |
| mean stack probability, train out-of-fold / test | 0.01672 / 0.01673 | fraud rate 0.01670 |
| mean stack logit, last 10,000 train ids / first 10,000 test ids | -6.763 / -6.847 | z -2.3 |

The one block test at p 0.04 is one of twelve and has no counterpart in the residual. The train/test logit offset (about 0.02 over all rows) is the out-of-fold versus test difference already described in section 10; it is constant along id, the mean probabilities agree, and it holds no label information.

Duplicates, with values compared as exact integers at each column's printed precision (2 decimals for `amount_usd`, `hours_since_last_txn`, `distance_from_home_km`, `account_balance_usd`; 1 for `velocity_score`, `merchant_risk_score`; three single values in the whole data carry one more):

| identical on | within train | train and test | competition and original | expected pairs if columns were independent |
|---|---|---|---|---|
| all 24 features | 0 | 0 | 0 | 7e-17 |
| the 6 decimal columns | 0 | 0 | 0 | 3e-07 |

No duplicates exist, so there are no labels to compare. Single values are reused heavily (train has 43,317 distinct `account_balance_usd` values in 699,960 rows; the original has 19,629 in 20,000), but whole rows never are.

### Are joint value matches above chance?

Null: every decimal column shuffled independently across the competition rows (value frequencies kept, links between values of a row destroyed), 5 runs.

| | observed | shuffled null (mean, sd) | ratio |
|---|---|---|---|
| rows whose best original row shares at least 2 decimal values | 26.766% | 25.785% (0.091%) | 1.04 |
| rows whose best original row shares at least 3 decimal values | 0.046% | 0.032% (0.005%) | 1.44 |
| ordered row pairs among competition rows sharing exactly 2 decimal values | 30,662,698 | 30,770,178 (36,628) | 1.00 |
| ordered row pairs among competition rows sharing exactly 3 decimal values | 44,454 | 44,545 (224) | 1.00 |
| ordered row pairs among competition rows sharing 4 or more decimal values | 22 | 33 (1) | 0.67 |

Against the original data there is a small real excess (about 1 row in 100 beyond chance at two shared values, about 1 in 7,000 at three). Among competition rows there is none. The generator copies single values, almost never several from the same row, so the hypothesis has little to work with.

### Features

(a) Parents, against the original 20,000 rows (labels external, no nesting): for each row, original rows sharing an exact decimal value are found through an inverted index and scored by the summed rarity (log of 20,000 over the value's count in the original) of the matching values. (b) Siblings, among competition training rows sharing at least 2 exact decimal values, found by indexing the 15 column pairs. (b) follows `nested_te`'s nesting: inside outer fold k, training rows use an inner 5-fold split seeded by k with the other inner folds as reference; the scored fold and test use all outer-training rows; counts are rates per 100,000 reference rows.

| coverage | train | test | fraud rate in train |
|---|---|---|---|
| (a) any candidate | 100.00% | 100.00% | 0.0167 |
| (a) >=2 decimal values with one original row | 26.63% | 26.75% | 0.0112 |
| (a) >=3 | 0.04% | 0.05% | 0.0068 |
| (b) any sibling sharing >= 2 values | 99.56% | 99.54% | 0.0165 |
| (b) any sibling sharing >= 3 values | 3.21% | 3.22% | 0.0074 |

| feature | meaning | own AUC on train | mean train | mean test |
|---|---|---|---|---|
| `a_vote_idf` | rarity-weighted label vote over all candidates | 0.627 | 0.0147 | 0.0147 |
| `a_vote2` | label vote among those | 0.551 | 0.0164 | 0.0164 |
| `a_n_unseen` | decimal values absent from the original | 0.507 | 0.1874 | 0.1870 |
| `a_best_label` | label of the best row | 0.503 | 0.0164 | 0.0163 |
| `a_second_idf` | rarity score of the second-best row | 0.490 | 9.2293 | 9.2306 |
| `a_margin` | margin, best minus second | 0.479 | 1.2268 | 1.2318 |
| `a_best_idf` | rarity score of the best original row | 0.474 | 10.4561 | 10.4624 |
| `a_dec_match_max` | most decimal values shared with one original row | 0.456 | 1.2667 | 1.2680 |
| `a_n_cand2` | candidates sharing at least 2 values | 0.450 | 0.4555 | 0.4542 |
| `a_all_match_best` | 24-column matches with the best row | 0.331 | 9.6747 | 9.6801 |
| `a_n_cand_rate` | candidates, as a share of the original | 0.313 | 0.0092 | 0.0092 |
| `b_rate2` | their smoothed fraud rate | 0.646 (out-of-fold) | 0.0144 (scored rows; 0.0145 inside training) | 0.0144 |
| `b_rate3` | their smoothed fraud rate | 0.510 (out-of-fold) | 0.0167 (scored rows; 0.0167 inside training) | 0.0167 |
| `b_n3_rate` | siblings sharing at least 3, per 100,000 | 0.491 (out-of-fold) | 0.0063 (scored rows; 0.0063 inside training) | 0.0064 |
| `b_max_shared` | largest number of shared values | 0.485 (out-of-fold) | 2.0232 (scored rows; 2.0105 inside training) | 2.0230 |
| `b_n2_rate` | siblings sharing at least 2, per 100,000 reference rows | 0.353 (out-of-fold) | 4.3858 (scored rows; 4.3863 inside training) | 4.3892 |

The label of the single best-matching original row is uninformative (AUC 0.503), which it would not be if labels were copied along with values. The two label votes reach 0.63 to 0.65; they are in effect target encodings of value pairs. A sibling z-score feature was built and dropped because its scale depends on the size of the reference set.

### Residual test

A LightGBM on only the new features, started from the nested stack logit (`pool/pool6_baseline.npz`), on the shared 5 folds. Learning rate 0.02, 4 or 8 leaves, `min_child_samples` 500, up to 400 trees; tree count and setting chosen on a leave-one-fold-out split of the 4 training folds, zero trees allowed; the scored fold is used for nothing. Rule fixed in advance: mean per-fold gain of at least 2 standard errors and at least 4 of 5 folds higher.

| run | fold AUCs (stack + correction) | per-fold difference vs stack | mean | SE | mean/SE | folds up | passes |
|---|---|---|---|---|---|---|---|
| stack alone | 0.95192 0.95263 0.95739 0.95282 0.94845 | | | | | | |
| (a) parent features only | 0.95191 0.95263 0.95739 0.95282 0.94845 | -0.00000 +0.00000 +0.00000 +0.00000 +0.00000 | -0.000001 | 0.000001 | -1.0 | 0/5 | no |
| (b) sibling features only | 0.95192 0.95263 0.95738 0.95284 0.94845 | -0.00000 +0.00000 -0.00000 +0.00002 +0.00000 | +0.000004 | 0.000005 | 0.9 | 2/5 | no |
| (a) + (b) | 0.95192 0.95263 0.95738 0.95282 0.94845 | -0.00000 +0.00000 -0.00000 +0.00000 +0.00000 | -0.000001 | 0.000001 | -0.8 | 1/5 | no |

| run | leaves | inner-chosen trees per fold | own mean difference |
|---|---|---|---|
| (a) | 4 | 1 0 0 0 0 | -0.000000 |
| (a) | 8 | 1 0 0 0 0 | -0.000001 |
| (b) | 4 | 1 4 1 22 0 | +0.000000 |
| (b) | 8 | 0 3 0 22 0 | +0.000005 |
| (a) + (b) | 4 | 1 0 1 0 0 | -0.000001 |
| (a) + (b) | 8 | 1 1 2 0 0 | -0.000001 |

The inner split asks for zero or one tree in most folds and 22 at most; the correction's spread is 0.000 to 0.022 logits against 2.5 for the stack.

Positive control, same code: one planted feature with a little label signal independent of the stack, plus four noise columns.

| planted feature's own AUC | inner-chosen trees | mean difference | mean/SE | folds up |
|---|---|---|---|---|
| 0.529 | 120 to 210 | +0.00017 | 4.2 | 5/5 |
| 0.555 | 145 to 296 | +0.00056 | 5.8 | 5/5 |
| 0.613 | 229 to 360 | +0.00222 | 25.4 | 5/5 |

The test detects a new signal as weak as AUC 0.53, so the null result for features with own AUC up to 0.65 means their information is already inside the stack. Method caveat: the training rows' starting logits come from stackers that saw the scored fold's labels through their 212 coefficients; this could only inflate a gain, not hide one.

Stage 4 (a new stack member built on these features) was not run, because nothing passed.

### Recommendation for the two final picks

Unchanged: `submission_pool4.csv` first and `submission_pool3.csv` second, judged by nested CV. This round closes two more routes: there is no ordering or duplicate leak to exploit, and evidence that several exact values of a row come from one source row does not exist beyond chance, so features built on it add nothing (largest effect +0.000004 in mean fold AUC, 0.9 standard errors). With sections 9 and 10 this makes three independent checks, more members, a non-linear combiner and a new feature family, that all leave the stack of section 8 at 0.95264. No public-board score was used anywhere in this report.

Files: the six `p7_*.py` scripts, `data/original/` (uditjain13/credit-card-fraud-detection-2026, CC0), `pool/p7_stage1.json`, `pool/p7_stage2.json`, `pool/p7_stage2_null.json`, `pool/p7_stage3.json`, `pool/p7_stage3_control.json`, `pool/p7_feat_a.npz`, `pool/p7_feat_b.npz` and the `pool/p7_*.log` files.

## 12. Round 6: sources published up to 18 Nov

Added 2026-11-18. Same validation rules (including the leaderboard-tuning rejection of section 9) and the same stacker as round 5. Baseline: the 212 members of section 8 (0.95264); round 5's 34 members are not in it. Scripts: `pool/validate_pool6.py`, `stack_pool8.py`.

**Result in one line:** no configuration passes the rule fixed in advance (mean per-fold gain of at least 2 standard errors and at least 4 of 5 folds higher). The closest, 212 + all 32 round 6 members, gains 0.00003 at 1.5 standard errors. No `submission_pool8.csv` was written.

### Sources

| source | folder | outcome |
|---|---|---|
| busyaprime/s6e11-33-own-members (CC0) | pool/busya | 52 own members in one matrix plus a TabM pair; 27 accepted, 25 near-duplicates, TabM pair (0.93731) below the gate |
| megayak/s6e11-realmlp-member (CC0) | pool/megayak_mlp | 1 RealMLP pair (rank mean of 8 seeds), accepted |
| alexchilton/s6e11-oof-predictions, re-downloaded (CC0) | pool/alexchilton3 | 1 new key against the round 5 copy (CatBoost tuned v33), accepted |
| mzishran/credit-card-fraud-5-fold-cv-xgb-oof-ensemble (notebook) | pool/mzishran | 3 pairs (XGBoost, LightGBM, CatBoost), accepted; found by the search |
| dhananjayk2609/s6e11-fraud-part-3-final-blend-lb-0-953 (notebook) | pool/dhan_part3 | only a 256-member stack and a mix are shipped; both rejected as stacks. Parts 1 and 2 ship no predictions |
| evgendvorkin/s6e11-deep-eda-7-model-blend-oof-0-951592 (notebook) | pool/evgen7 | skipped: the output has no prediction files |

Not downloaded because they are leaderboard-steered or pinned public submissions shipping test files only: goodpjw2008's "Board Model + RealMLP" (`submission_step_b` to `step_e`), sriram00777's "TabM Ensemble" and pinned-inputs dataset, asteriospanoras's top-public notebook and public-board-files dataset, sameershaikh27's "Public Submission Fusion (No OOF)", amanatar's "Frontier & Dual Shield", muhammadshoaibaltaf's "CV Fortress" notebook, and the stack and banded candidates in busyaprime's "124 Voices" notebook (his single models are in the dataset above). davutkursun's notebook was re-run on 18 Nov with the same eight member files as in round 5.

### Validation

| | count |
|---|---|
| candidates | 60 |
| accepted, shared split (unverified folds, supported by the fold test) | 32 |
| rejected | 28 |

| rejection reason | count |
|---|---|
| near-duplicate (Spearman > 0.999) | 25 |
| stack or blend of other members | 2 |
| more than 0.008 below the best member (cut-off 0.94360) | 1 |
| leaderboard rule, among downloaded files | 0 |
| no matching test predictions | 0 |
| wrong length / NaN / row order | 0 |
| OOF AUC > 0.957 | 0 |

| source | accepted | rejected |
|---|---|---|
| alexchilton | 1 | 0 |
| busya | 27 | 26 |
| dhan_part3 | 0 | 2 |
| megayak_mlp | 1 | 0 |
| mzishran | 3 | 0 |

| family of accepted members | count |
|---|---|
| shallow GBDT | 11 |
| neural net | 6 |
| GLM | 5 |
| GBDT | 4 |
| GLM-start booster | 3 |
| EBM | 3 |

Accepted members: single OOF AUC 0.94595 to 0.95109; fold F across the shared folds 93 to 24,807, across the 10 sub-folds 0.07 to 0.56; stated AUCs reproduce to 0.000002. Of busyaprime's 25 duplicates, 15 match another of his own members and 10 match members already held. No round 6 member duplicates a round 5 member (closest pair 0.9982), so config d needs no pruning. Families were assigned from the sources' own descriptions before any stacking.

The six neural-net members used for config c: `busya_tabm_dl` (0.94970), `busya_rmlp2_dl_hier` (0.94967), `busya_rmlp2_dl` (0.94959), `busya_rmlp_dl` (0.94856), `busya_rmlp_dl_g2` (0.94839), `mega_realmlp_8seed` (0.95017).

Full table: `pool/validation6.csv`.

### Nested CV

| config | members | nested CV AUC | fold AUCs |
|---|---|---|---|
| a. current 212 (`submission_pool4.csv`) | 212 | **0.95264** | 0.95192 0.95263 0.95739 0.95282 0.94845 |
| b. a + all 32 round 6 members | 244 | 0.95267 | 0.95199 0.95267 0.95745 0.95287 0.94840 |
| c. a + the 6 round 6 neural nets | 218 | 0.95264 | 0.95196 0.95263 0.95740 0.95285 0.94842 |
| d. a + 34 round 5 + 32 round 6 members | 278 | 0.95263 | 0.95197 0.95268 0.95743 0.95283 0.94830 |

Config a reproduces 0.95264.

| vs a | pooled | per-fold difference | mean | SE | mean/SE | folds up | passes |
|---|---|---|---|---|---|---|---|
| b | +0.00003 | +0.00007 +0.00003 +0.00007 +0.00005 -0.00005 | +0.000033 | 0.000022 | 1.5 | 4/5 | no |
| c | +0.00000 | +0.00004 -0.00000 +0.00002 +0.00003 -0.00004 | +0.000008 | 0.000013 | 0.6 | 3/5 | no |
| d | -0.00000 | +0.00005 +0.00005 +0.00004 +0.00001 -0.00016 | -0.000001 | 0.000039 | -0.0 | 4/5 | no |

Config b is a near miss: it meets the 4-of-5 condition but not the 2-standard-error one, and its whole gain is 0.00003. In all three configurations folds 0 to 3 rise slightly and fold 4 falls; adding round 5's members (d) deepens the fall and removes the gain.

### Round 6 sources: removed from b, and added alone to a

| source | members | b without it | a plus it alone | alone: per-fold difference | alone: mean/SE | alone: folds up |
|---|---|---|---|---|---|---|
| megayak_mlp | 1 | -0.00002 | +0.00002 | +0.00005 +0.00000 +0.00003 +0.00001 -0.00000 | 1.9 | 4/5 |
| busya | 27 | -0.00001 | +0.00001 | +0.00001 +0.00004 +0.00004 +0.00004 -0.00004 | 1.0 | 4/5 |
| mzishran | 3 | -0.00000 | +0.00000 | +0.00002 -0.00000 +0.00000 +0.00001 -0.00000 | 1.2 | 3/5 |
| alexchilton_r6 | 1 | +0.00000 | -0.00000 | -0.00000 +0.00000 -0.00000 -0.00001 -0.00001 | -1.6 | 1/5 |

The most useful single addition is megayak's 8-seed RealMLP (rank 7 of 244 by weight in b), but alone it also stays under 2 standard errors, and as the best of four sources it was not selected: no subset beyond the four configurations was chosen from outer-fold scores. Round 6 members carry 14.5% of the weight in b; they mostly replace similar members.

### Licences

No new source is CC BY: busyaprime's, megayak's and alexchilton's datasets are CC0, and mzishran's notebook output states no licence. None of them is used in a submission, since none was written.

### Recommendation for the two final picks

Unchanged: `submission_pool4.csv` first and `submission_pool3.csv` second, judged by nested CV. Round 6 found 32 more honest members, including the first sizeable batch of neural nets since round 4, and the best configuration built from them scores 0.95267 against 0.95264: a gain of +0.00003 at 1.5 standard errors, which fails the rule set before the run. Writing a new submission on that evidence would be choosing a file for a difference a hundred times smaller than the public board's noise of about +-0.003. This is the fourth consecutive check (more members in sections 9 and 12, a non-linear combiner in section 10, a new feature family in section 11) that leaves the section 8 stack where it is. The files that now lead the public board are blends steered on public scores, which this report excludes by rule; their public scores are not evidence against these picks.

Files: `stack_pool8.py`, `pool/validate_pool6.py`, `pool/validation6.csv`, `pool/validate6.log`, `pool/pool8_stage3.log`, `pool/pool8_stage4.log`, `pool/pool8_results.json`, `pool/pool8_weights_b.csv`, `pool/pool8_weights_d.csv`.

## 13. Final round (27 Nov): last pool round and the "zero-fraud zone" rules

Two tests, each with its configuration fixed before it was run. Part A: the 212 members of section 8 plus every honest member accepted in rounds 5, 6 and 7, nothing else. Part B: the published zero-fraud rules applied to the section 8 stack. Scripts: `pool/validate_pool7.py`, `stack_pool9.py`, `p8_zero_zones.py`, `p8_zero_zones_diag.py`, `p8_zero_cells_null.py`.

**Result in one line:** neither part counts. Part A fails the rule (0.95260 against 0.95264). Part B passes the nested test only mechanically, because the rule thresholds were chosen on all of train; a selection-aware check shows the fraud-free regions are what chance predicts. No `submission_final.csv` was written.

### Part A

#### Sources

| source | folder | outcome |
|---|---|---|
| xiffly/s6e11-eleven-models-oof-0-951227 (Apache-2.0) | pool/xiffly | 8 accepted (20-fold members, other split); 3 rejected: 5-fold members whose split is neither documented nor detectable |
| next2060/s6e11-next2060-oof (CC0) | pool/next2060 | 2 GLM-boosts accepted (refit test, flagged for early stopping on the scored fold); RealMLP duplicates Demidov's PyTorch RealMLP |
| bizziberri/s6e11-digit-te-shallow-trees-oof (CC0) | pool/bizziberri | 5 accepted, 1 duplicate |
| wenimohamed/s6e11-diverse-bpe-realmlp-tabm-oof-pack (CC0) | pool/weni_pack | 6 accepted, 1 duplicate |
| mayankraaz/s6e11-fraud-lab-reproducible-predictions (CC0) | pool/mayankraaz | 3 per-model members accepted as other split (3 folds on an 80% subset plus a 20% holdout); its frozen blend rejected |
| yekenot RealMLP · PyTabKit (24 Nov run), TabM · PyTabKit (notebooks) | pool/demidov_pytabkit_nov24, pool/demidov_tabm | TabM accepted; the 24 Nov RealMLP duplicates the 17 Nov run already held |
| muhakabartay/s6e11-own-models-only-honest-5-fold-cv (notebook) | pool/muhakabartay | 6 accepted, 4 flagged (iterations or epochs chosen on the scored fold) |
| ieemai2026115034609 "Own Models Only" (notebook) | pool/ieemai_own | 6 rejected: identical to muhakabartay's members (Spearman 0.99996 to 1.00000) |
| mikhailnaumov/credit-card-fraud-xgb, liamob96/strong-xgboost-0-95062-cv (notebooks) | pool/naumov, pool/liam_xgb | 1 accepted each |
| hongbotrn/credit-card-fraud-target-encoding-glm-boost (notebook) | pool/hongbotrn | 35 rejected: per-model OOF only, test predictions only for its blend |
| ieemai2026115034609 GPU ensemble, duyton193 RealMLP, kiza123123 experiments 04-11 (notebooks, found by search) | pool/ieemai_gpu, pool/duyton, pool/kiza_exp* | 11, 2 and 22 accepted; blends, selections and members below the gate rejected |
| megayak/s6e11-target-first-lm, GPT-2 medium member | not downloaded | only fold 0 is published; a single fold is not usable |

Not downloaded as leaderboard-steered or test-only: malyshevdanil's 20-23 Nov public-frontier, step and forecast datasets, goodpjw2008's board-model pinned inputs, sriram00777's and asteriospanoras's pinned files, hosen42's inputs, and submission-only notebooks (monya1, sirrajnish, mzishran risk zone, dennis6886, swarnasekhardhar, lucifer19, rishabhbafnaiiitd). Not downloaded as a stack: malyshevdanil's "CV-only Generalization Reserve" (148 public streams).

#### Validation

Same rules as section 12, with near-duplicates checked against the 212 and the accepted members of rounds 5 and 6 (278 in all), and documented honest other splits accepted as such.

| | count |
|---|---|
| candidates | 133 |
| rejected | 65 |
| accepted: shared (unverified folds) | 48 |
| accepted: other split | 12 |
| accepted: shared (fold file) | 8 |

| rejection reason | count |
|---|---|
| no test | 32 |
| stack/blend | 13 |
| duplicate | 12 |
| gate | 5 |
| folds | 3 |

Accepted members by family: GBDT 29, neural net 12, GLM 9, XGBoost 8, GLM-start booster 5, shallow GBDT 5. Single OOF AUC 0.94368 to 0.95112. Full table: `pool/validation7.csv`.

#### Nested CV, one configuration

| config | members | nested CV AUC | fold AUCs |
|---|---|---|---|
| a. section 8 stack (`submission_pool4.csv`) | 212 | **0.95264** | 0.95192 0.95263 0.95739 0.95282 0.94845 |
| e. a + all accepted members of rounds 5, 6 and 7 | 346 | 0.95260 | 0.95210 0.95263 0.95733 0.95284 0.94828 |

| e vs a | pooled | per-fold difference | mean | SE | mean/SE | folds up | passes |
|---|---|---|---|---|---|---|---|
| | -0.00004 | +0.00018 -0.00001 -0.00006 +0.00002 -0.00017 | -0.000007 | 0.000058 | -0.1 | 2/5 | no |

Config a reproduces 0.95264. The new members take 33.6% of the weight but replace existing members rather than adding information; fold 0 rises and fold 4 falls by about the same amount. `stack_pool9.py --final` confirms that nothing is saved when the configuration fails.

### Part B: the published zero-fraud rules

Rules, verbatim from wenimohamed/s6e11-structural-zero-fraud-rules-eda and the notebooks "[S6E11] 39,149 Zero-Fraud Rows (Z1-Z4) & Risk EDA" (wenimohamed) and "S6E11 Zero Fraud Zones and Rank Extrapolation" (monya1), which use identical definitions. Clean = `cvv_retry_count == 0`, `prior_disputes == 0` and all six boolean risk flags false. Z1: `merchant_risk_score < 13.1`. Z2: `velocity_score <= 4.1` and `merchant_risk_score <= 20.0`. Z3: clean and `velocity_score <= 4.1` and `merchant_risk_score <= 33.8`. Z4: clean and `velocity_score <= 6.0` and `merchant_risk_score <= 25.0`. The submission files of those notebooks were not used.

#### Coverage

| rule | train rows | frauds | frauds the stack expects | P(0 given the stack) | frauds at the base rate | stack's median percentile | test rows | test frauds the stack expects |
|---|---|---|---|---|---|---|---|---|
| Z1 | 12,736 | 0 | 2.07 | 0.126 | 212.7 | 5.0% | 5,467 | 0.99 |
| Z2 | 7,436 | 0 | 0.68 | 0.508 | 124.2 | 2.1% | 3,225 | 0.62 |
| Z3 | 22,573 | 0 | 1.17 | 0.311 | 377.0 | 3.6% | 9,700 | 0.46 |
| Z4 | 12,446 | 0 | 0.52 | 0.595 | 207.8 | 2.7% | 5,368 | 0.20 |
| union | 39,149 | 0 | 4.10 | 0.017 | 653.8 | 4.6% | 16,730 | 2.14 |

#### Nested test

Inside outer fold k a rule is kept only if, on the 4 training folds, it covers at least 1,000 rows and has zero frauds; its rows in fold k are then pushed below every other row of fold k (their own order kept).

| rule | kept | frauds wrongly pushed | per-fold difference | mean | SE | mean/SE | folds up | passes the rule |
|---|---|---|---|---|---|---|---|---|
| Z1 | 5/5 | 0 | +0.000024 +0.000021 +0.000022 +0.000019 +0.000031 | +0.0000235 | 0.0000021 | 11.2 | 5/5 | yes |
| Z2 | 5/5 | 0 | +0.000006 +0.000007 +0.000008 +0.000005 +0.000011 | +0.0000075 | 0.0000009 | 8.2 | 5/5 | yes |
| Z3 | 5/5 | 0 | +0.000011 +0.000011 +0.000011 +0.000006 +0.000014 | +0.0000108 | 0.0000012 | 8.7 | 5/5 | yes |
| Z4 | 5/5 | 0 | +0.000004 +0.000004 +0.000004 +0.000003 +0.000006 | +0.0000044 | 0.0000006 | 8.0 | 5/5 | yes |
| union | 5/5 | 0 | +0.000044 +0.000042 +0.000043 +0.000032 +0.000060 | +0.0000440 | 0.0000045 | 9.8 | 5/5 | yes |

#### Why the pass does not count

The thresholds were chosen by looking at all of train, the scored folds included, so every rule has zero frauds in every fold by construction. The nested test guards against fitting on the scored fold; here the fitting happened before the test began, and the test passes for any rule chosen that way, real or chance. Four checks that do not search for new rules:

| check | result |
|---|---|
| where the thresholds sit | Z1's strict cut "< 13.1" lies exactly on the lowest fraud value: 646 rows have `merchant_risk_score` = 13.1, and 3 are frauds. Each other zone stops at the edge of a grid cell that contains a fraud |
| stack calibration in the same score range, outside the union | 30.5 frauds observed against 30.2 expected (ratio 1.01), so the stack's 4.1 expected frauds inside the union is credible |
| selection-aware null over the published 112-cell grid, labels redrawn from the stack's probabilities | chance gives 30.6 fraud-free cells holding 10.8 expected frauds; observed 25 cells holding 5.5 (p = 0.98). The fraud-free cells are what chance predicts |
| AUC change from pushing the union down if it is not special | mean -0.000104 per fold, 90% range down to about -0.0005; the gain if it is truly fraud-free is +0.000044 |

Conclusion: the zones are low-risk regions the stack already ranks in its bottom 5%; with 112 cells to choose from, some were bound to show zero frauds. Applying the rule gains +0.000044 only if the regions are structurally fraud-free and loses more than twice that if they are not, and the evidence says they are not. Decided with the user on 27 Nov: Part B is treated as not passed.

### Output

No `submission_final.csv` was written: Part A failed the rule, and Part B's pass is an artifact of threshold selection.

### Licences

No new source is CC BY. xiffly's dataset is Apache-2.0; next2060's, bizziberri's, wenimohamed's and mayankraaz's datasets are CC0; the notebook outputs state no licence. None of them is in a submission.

### Recommendation for the two final picks

First pick: `submission_pool4.csv` (section 8, 212 members, nested CV 0.95264). Second pick: `submission_pool3.csv` (section 7, 149 members, nested CV 0.95222). This is unchanged since section 8, and it is now backed by five independent attempts to beat it, each judged by nested CV against a rule fixed in advance: more honest members three times (sections 9, 12 and 13, up to 346 members), a non-linear combiner (section 10), a new feature family (section 11), and published post-processing rules (section 13). None passed. The second pick is a deliberate hedge rather than a near-copy: it contains no other-split members and differs from pool4 more than any later file does (Spearman 0.99877). Neither pick involves any setting tuned on public scores. The public board's leaders are built by steering blends against public scores and by post-processing rules like the ones tested above; their public numbers are not evidence against these picks, because the board's noise is about +-0.003 and those files were selected on it.

Files: `stack_pool9.py`, `pool/validate_pool7.py`, `pool/validation7.csv`, `pool/validate7.log`, `pool/pool9_stage3.log`, `pool/pool9_results.json`, `pool/pool9_weights_e.csv`, `p8_zero_zones.py`, `p8_zero_zones_diag.py`, `p8_zero_cells_null.py` and their `pool/p8_*.json` / `.log` outputs.
