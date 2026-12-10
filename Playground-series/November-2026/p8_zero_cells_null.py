"""Final round, Part B diagnostic 4: selection-aware null for the published 2D grid.

The zones are unions of cells of wenimohamed's 112-cell grid (clean flag x merchant_risk_score bin x velocity_score bin)
that have zero frauds. Under the null that the pool4 stack's out-of-fold probabilities are right (diagnostic 1: ratio 1.01
in this score range), labels are redrawn from those probabilities; each draw records the stack-expected fraud mass that
falls in cells which come out fraud-free. Observed: the same mass for the cells that are fraud-free in train.
Run:  .venv/bin/python p8_zero_cells_null.py
"""
import json

import numpy as np
import pandas as pd

import p8_zero_zones as Z

y, p, tr = Z.y, Z.p, Z.tr
g = pd.read_csv("pool/weni_zero/risk_regime_2d_grid.csv")
parse = lambda s: tuple(float(v) for v in s.strip("(]").split(","))
mrs_edges = sorted({parse(b) for b in g["mrs_bin"]})
vel_edges = sorted({parse(b) for b in g["vel_bin"]})
mrs, vel = tr["merchant_risk_score"].values, tr["velocity_score"].values
mi = np.full(len(y), -1); vi = np.full(len(y), -1)
for j, (a, b) in enumerate(mrs_edges):
    mi[(mrs > a) & (mrs <= b)] = j
for j, (a, b) in enumerate(vel_edges):
    vi[(vel > a) & (vel <= b)] = j
_, clean = Z.zones(tr)
assert (mi >= 0).all() and (vi >= 0).all()
cell = clean.astype(int) * 1000 + mi * 10 + vi
codes, inv = np.unique(cell, return_inverse=True)
n_cells = len(codes)
obs_f = np.bincount(inv, weights=y, minlength=n_cells)
exp_c = np.bincount(inv, weights=p, minlength=n_cells)
# check against the published grid
assert n_cells == len(g) and int(obs_f.sum()) == int(g["n_frauds"].sum()), (n_cells, len(g), obs_f.sum(), g["n_frauds"].sum())
obs_zero_mass = float(exp_c[obs_f == 0].sum())
obs_zero_cells = int((obs_f == 0).sum())
rng = np.random.default_rng(0)
N = 2000
mass, ncz = np.empty(N), np.empty(N)
for i in range(N):
    f = np.bincount(inv, weights=(rng.random(len(p)) < p), minlength=n_cells)
    mass[i], ncz[i] = exp_c[f == 0].sum(), (f == 0).sum()
res = dict(cells=n_cells, observed_zero_cells=obs_zero_cells, null_zero_cells_mean=float(ncz.mean()), null_zero_cells_p95=float(np.quantile(ncz, 0.95)),
           observed_zero_mass=obs_zero_mass, null_zero_mass_mean=float(mass.mean()), null_zero_mass_p95=float(np.quantile(mass, 0.95)),
           p_value_mass=float((mass >= obs_zero_mass).mean()), p_value_cells=float((ncz >= obs_zero_cells).mean()))
print(f"cells: {n_cells} (matches the published grid)")
print(f"fraud-free cells: observed {obs_zero_cells} | if the stack is right: mean {ncz.mean():.1f}, 95th pct {np.quantile(ncz, 0.95):.0f} | p = {res['p_value_cells']:.3f}")
print(f"stack-expected frauds inside fraud-free cells: observed {obs_zero_mass:.2f} | if the stack is right: mean {mass.mean():.2f}, "
      f"95th pct {np.quantile(mass, 0.95):.2f} | p = {res['p_value_mass']:.3f}")
json.dump(res, open("pool/p8_zero_cells_null.json", "w"), indent=1)
