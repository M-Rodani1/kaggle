"""Round 7, stage 1: leak checks on row order and on duplicate rows. Label-only and row-only; nothing is fitted.

Run:  .venv/bin/python p7_leak_checks.py      (writes pool/p7_stage1.json)
"""
import json
import time

import numpy as np
import pandas as pd
from scipy import stats

import p7_common

T0 = time.time()
RNG = np.random.default_rng(0)
N_PERM = 300


def log(*a):
    print(f"[{time.time() - T0:6.1f}s]", *a, flush=True)


D = p7_common.load()
y = D["y"].astype(np.float64)
n = len(y)
ref = np.load("pool/pool6_baseline.npz")
assert (np.diff(D["train_id"]) == 1).all() and (np.diff(D["test_id"]) == 1).all() and D["test_id"][0] == D["train_id"][-1] + 1
logit = ref["oof_logit"].astype(np.float64)                   # nested out-of-fold stack logit, train.csv (= id) order
p = 1 / (1 + np.exp(-logit))
resid = y - p
test_logit = ref["test_logit_folds"].astype(np.float64).mean(axis=0)
p_test = 1 / (1 + np.exp(-test_logit))
out = {"precision": D["decimals"]}
print("Printed precision per numeric column (decimals in train / test / original):")
for c, v in D["decimals"].items():
    print(f"  {c:26s} {v['train']} / {v['test']} / {v['orig']}")
print(f"decimal (float) columns: {D['decimal_cols']}")


# ------------------------------------------------------------------ a. row order
def acf(x, lags=100):
    x = x - x.mean()
    v = (x * x).sum()
    return np.array([(x[:-k] * x[k:]).sum() / v for k in range(1, lags + 1)])


def acf_report(name, x):
    r = acf(x)
    se = 1 / np.sqrt(len(x))
    Q = len(x) * (len(x) + 2) * (r ** 2 / (len(x) - np.arange(1, 101))).sum()            # Ljung-Box, 100 lags
    perm_max = np.array([np.abs(acf(RNG.permutation(x))).max() for _ in range(100)])
    res = dict(lag1=float(r[0]), max_abs=float(np.abs(r).max()), max_lag=int(np.abs(r).argmax() + 1), se=float(se),
               n_beyond_2se=int((np.abs(r) > 2 * se).sum()), expected_beyond_2se=5.0, ljung_box_Q=float(Q),
               ljung_box_p=float(stats.chi2.sf(Q, 100)), perm_max_abs_mean=float(perm_max.mean()), perm_max_abs_p95=float(np.quantile(perm_max, 0.95)),
               perm_p=float((perm_max >= np.abs(r).max()).mean()))
    print(f"  {name:34s} lag-1 r {r[0]:+.5f} | max |r| {res['max_abs']:.5f} at lag {res['max_lag']} (null: mean {res['perm_max_abs_mean']:.5f}, "
          f"95% {res['perm_max_abs_p95']:.5f}; p {res['perm_p']:.2f}) | lags beyond 2 SE {res['n_beyond_2se']} (expect 5) | Ljung-Box p {res['ljung_box_p']:.3f}")
    return res


def block_report(name, x):
    res = {}
    for b in (100, 1000, 10000):
        m = len(x) // b
        obs = x[:m * b].reshape(m, b).mean(axis=1).var()
        null = np.array([RNG.permutation(x)[:m * b].reshape(m, b).mean(axis=1).var() for _ in range(N_PERM)])
        res[b] = dict(blocks=m, ratio=float(obs / null.mean()), null_sd_of_ratio=float(null.std() / null.mean()), p=float((null >= obs).mean()))
        print(f"  {name:34s} blocks of {b:5d}: variance of block means / null {res[b]['ratio']:.3f} (null 1 +- {res[b]['null_sd_of_ratio']:.3f}), p {res[b]['p']:.2f}")
    return res


print("\n=== a. Row order (train sorted by id) ===")
print(f"autocorrelation, lags 1-100 (null SE of each r: {1 / np.sqrt(n):.5f})")
out["acf"] = {"is_fraud": acf_report("is_fraud", y), "residual": acf_report("stack residual (y - p)", resid),
              "pred_train": acf_report("stack prediction, train (logit)", logit), "pred_test": acf_report("stack prediction, test (logit)", test_logit)}
log("autocorrelation done")
print("clustering in blocks of consecutive ids (permutation null)")
out["blocks"] = {"is_fraud": block_report("is_fraud", y), "residual": block_report("stack residual (y - p)", resid),
                 "pred_train": block_report("stack prediction, train (logit)", logit), "pred_test": block_report("stack prediction, test (logit)", test_logit)}
log("block tests done")

print("drift with id")
dec = np.minimum((np.arange(n) * 10) // n, 9)
fr = np.array([y[dec == k].mean() for k in range(10)])
cnt = np.array([[y[dec == k].sum(), (1 - y[dec == k]).sum()] for k in range(10)])
chi2, pchi, _, _ = stats.chi2_contingency(cnt)
r_id, p_id = stats.pearsonr(np.arange(n), y)
r_res, p_res = stats.pearsonr(np.arange(n), resid)
r_lg, p_lg = stats.pearsonr(np.arange(n), logit)
dect = np.minimum((np.arange(len(p_test)) * 10) // len(p_test), 9)
print(f"  fraud rate by id decile (train):        {' '.join(f'{v:.4f}' for v in fr)}   chi-square p {pchi:.3f}")
print(f"  mean stack p by id decile (train):      {' '.join(f'{p[dec == k].mean():.4f}' for k in range(10))}")
print(f"  mean stack p by id decile (test):       {' '.join(f'{p_test[dect == k].mean():.4f}' for k in range(10))}")
print(f"  correlation with id: is_fraud r {r_id:+.5f} (p {p_id:.3f}) | residual r {r_res:+.5f} (p {p_res:.3f}) | stack logit r {r_lg:+.5f} (p {p_lg:.3f})")
rt, pt = stats.pearsonr(np.arange(len(test_logit)), test_logit)
print(f"                       test stack logit r {rt:+.5f} (p {pt:.3f})")
B = 10000
a, b = logit[-B:], test_logit[:B]
z = (b.mean() - a.mean()) / np.sqrt(a.var() / B + b.var() / B)
zall = (test_logit.mean() - logit.mean()) / np.sqrt(logit.var() / n + test_logit.var() / len(test_logit))
print(f"  train/test boundary: mean stack logit, last {B} train ids {a.mean():.4f} vs first {B} test ids {b.mean():.4f} (z {z:+.2f}); "
      f"all train {logit.mean():.4f} vs all test {test_logit.mean():.4f} (z {zall:+.2f})")
print(f"  mean stack p: train out-of-fold {p.mean():.5f}, test {p_test.mean():.5f}, fraud rate {y.mean():.5f}")
ks = stats.ks_2samp(logit, test_logit)
print(f"  distribution of the stack logit, train out-of-fold vs test: KS statistic {ks.statistic:.4f} (p {ks.pvalue:.3f})")
out["drift"] = dict(fraud_by_decile=fr.tolist(), chi2_p=float(pchi), r_id_y=float(r_id), p_id_y=float(p_id), r_id_resid=float(r_res), p_id_resid=float(p_res),
                    r_id_logit=float(r_lg), p_id_logit=float(p_lg), r_id_logit_test=float(rt), p_id_logit_test=float(pt),
                    boundary_train=float(a.mean()), boundary_test=float(b.mean()), boundary_z=float(z), all_z=float(zall),
                    mean_p_train=float(p.mean()), mean_p_test=float(p_test.mean()), ks=float(ks.statistic), ks_p=float(ks.pvalue),
                    pred_by_decile_train=[float(p[dec == k].mean()) for k in range(10)], pred_by_decile_test=[float(p_test[dect == k].mean()) for k in range(10)])


# ------------------------------------------------------------------ b. duplicates
def row_hash(df, cols):
    return pd.util.hash_pandas_object(df[cols], index=False).values


def expected_pairs(frames, cols, n_pairs):
    """Expected number of identical pairs if the columns were independent: pairs x product of per-column collision probabilities."""
    allv = pd.concat([f[cols] for f in frames], ignore_index=True)
    pr = 1.0
    for c in cols:
        f = allv[c].value_counts(normalize=True).values
        pr *= (f ** 2).sum()
    return n_pairs * pr


def dup_report(label, cols):
    res = {}
    htr, hte, hor = row_hash(D["train"], cols), row_hash(D["test"], cols), row_hash(D["orig"], cols)
    s = pd.Series(htr)
    size = s.map(s.value_counts()).values
    in_grp = size > 1
    grp = s[in_grp].groupby(s[in_grp].values)
    n_groups, n_rows = grp.ngroups, int(in_grp.sum())
    idx = pd.Series(np.arange(n)[in_grp]).groupby(htr[in_grp]).apply(list)
    pairs = np.array([(g[i], g[j]) for g in idx for i in range(len(g)) for j in range(i + 1, len(g))], dtype=np.int64).reshape(-1, 2)
    exp_tt = expected_pairs([D["train"]], cols, n * (n - 1) / 2)
    res.update(train_groups=int(n_groups), train_rows=n_rows, train_pairs=int(len(pairs)), expected_pairs_if_independent=float(exp_tt))
    print(f"\n  [{label}] within train: {n_groups} groups, {n_rows} rows, {len(pairs)} pairs (expected pairs if columns were independent: {exp_tt:.2g})")
    if len(pairs):
        i, j = pairs[:, 0], pairs[:, 1]
        agree, exp_agree = float((y[i] == y[j]).mean()), float((p[i] * p[j] + (1 - p[i]) * (1 - p[j])).mean())
        both, exp_both = int((y[i] * y[j]).sum()), float((p[i] * p[j]).sum())
        rr = float(np.corrcoef(resid[i], resid[j])[0, 1]) if len(pairs) > 2 else float("nan")
        res.update(label_agree=agree, label_agree_expected=exp_agree, both_fraud=both, both_fraud_expected=exp_both, resid_corr=rr,
                   resid_corr_se=float(1 / np.sqrt(len(pairs))), fraud_rate_dup_rows=float(y[in_grp].mean()), mean_p_dup_rows=float(p[in_grp].mean()))
        print(f"      labels agree in {agree:.4f} of pairs (expected from the stack's probabilities {exp_agree:.4f}); both fraud {both} (expected {exp_both:.1f})")
        print(f"      residual correlation between the two rows of a pair {rr:+.4f} (null 0 +- {1 / np.sqrt(len(pairs)):.4f}); "
              f"fraud rate of duplicated rows {y[in_grp].mean():.4f} vs their mean stack p {p[in_grp].mean():.4f}")
    # train <-> test
    te_in_tr, tr_in_te = np.isin(hte, htr), np.isin(htr, hte)
    exp_cross = expected_pairs([D["train"], D["test"]], cols, n * len(hte))
    res.update(test_rows_in_train=int(te_in_tr.sum()), train_rows_in_test=int(tr_in_te.sum()), expected_cross_pairs=float(exp_cross))
    print(f"      train/test: {te_in_tr.sum()} test rows equal a train row ({te_in_tr.mean():.4%}); {tr_in_te.sum()} train rows equal a test row "
          f"(expected pairs if independent: {exp_cross:.2g})")
    if tr_in_te.sum() > 30:
        res.update(fraud_rate_train_rows_in_test=float(y[tr_in_te].mean()), mean_p_train_rows_in_test=float(p[tr_in_te].mean()),
                   mean_resid_train_rows_in_test=float(resid[tr_in_te].mean()), se_resid=float(resid[tr_in_te].std() / np.sqrt(tr_in_te.sum())))
        print(f"      train rows that reappear in test: fraud rate {y[tr_in_te].mean():.4f}, mean stack p {p[tr_in_te].mean():.4f}, "
              f"mean residual {resid[tr_in_te].mean():+.4f} +- {res['se_resid']:.4f}")
    # competition <-> original
    tr_in_or, te_in_or = np.isin(htr, hor), np.isin(hte, hor)
    res.update(train_rows_in_orig=int(tr_in_or.sum()), test_rows_in_orig=int(te_in_or.sum()), orig_groups=int(pd.Series(hor).duplicated().sum()))
    print(f"      vs original: {tr_in_or.sum()} train rows ({tr_in_or.mean():.4%}) and {te_in_or.sum()} test rows ({te_in_or.mean():.4%}) equal an original row; "
          f"duplicates inside the original: {res['orig_groups']}")
    if tr_in_or.sum() > 30:
        ol = pd.Series(D["y_orig"].astype(float)).groupby(hor).mean()
        yo = pd.Series(htr[tr_in_or]).map(ol).values
        res.update(orig_label_agree=float(((yo > 0.5) == (y[tr_in_or] > 0.5)).mean()), fraud_rate_matched=float(y[tr_in_or].mean()),
                   mean_p_matched=float(p[tr_in_or].mean()), resid_vs_orig_label_corr=float(np.corrcoef(yo, resid[tr_in_or])[0, 1]),
                   resid_corr_se_orig=float(1 / np.sqrt(tr_in_or.sum())))
        print(f"      matched train rows: label equals the original row's label in {res['orig_label_agree']:.4f}; fraud rate {y[tr_in_or].mean():.4f}, mean stack p "
              f"{p[tr_in_or].mean():.4f}; correlation of the original label with the stack residual {res['resid_vs_orig_label_corr']:+.4f} (null 0 +- {res['resid_corr_se_orig']:.4f})")
    return res


print("\n=== b. Duplicates (values compared as exact integers at the printed precision) ===")
out["dups"] = {"full_row_24": dup_report("all 24 features", D["features"]),
               "decimal_cols": dup_report(f"the {len(D['decimal_cols'])} decimal columns only", D["decimal_cols"])}
json.dump(out, open("pool/p7_stage1.json", "w"), indent=1)
log("saved pool/p7_stage1.json")
