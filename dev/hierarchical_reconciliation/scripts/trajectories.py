"""
Experiment 2. Sampling whole error trajectories versus joint rows per date.

Validation errors from forecasts made at every day of the validation period (141 origins x
28 steps x 112 series, model fitted before the validation). Test: model refitted before
the test, 6 non-overlapping folds of 28 days. Samples = base forecast + (a) independent
draws per series, (b) the same date row for all series, (c) a whole trajectory (all steps
and series of one origin). Coverage of the 80 % interval by level, before and after
reconciling with bottom-up and MinT shrink (W from all the validation errors).

Usage: python trajectories.py <bottom.parquet> [shift]
"""
import sys
import time

import numpy as np
import pandas as pd

from common import H, NF, bottom_up, load, make_forecaster, projection, shrink_cov

d = load(sys.argv[1], shift=int(sys.argv[2]) if len(sys.argv) > 2 else 0)
Y, S, names, lv, order, cal = d["Y"], d["S"], d["names"], d["level_of"], d["levels"], d["cal"]
val_start, test_start = d["val_start"], d["test_start"]
n, m = S.shape


def fitted(end):
    f = make_forecaster()
    f.fit(series={c: Y[c].iloc[:end] for c in names}, exog=cal.iloc[:end])
    return f


def origin_preds(f, origin):
    p = f.predict(
        steps=H, last_window=Y.iloc[origin - 60: origin],
        exog=cal.iloc[origin: origin + H], suppress_warnings=True,
    )
    return p.pivot_table(index=p.index, columns="level", values="pred")[names].values


t0 = time.time()
f_val = fitted(val_start)
origins = range(val_start, test_start - H + 1)
E_traj = np.stack([Y.values[o: o + H] - origin_preds(f_val, o) for o in origins])
f_test = fitted(test_start)
base = np.stack([origin_preds(f_test, test_start + k * H) for k in range(NF)])
Yt = np.stack([Y.values[test_start + k * H: test_start + (k + 1) * H] for k in range(NF)])
print("validation trajectories", E_traj.shape, f"{time.time() - t0:.0f} s")
E_flat = E_traj.reshape(-1, n)
P_mint = projection(S, shrink_cov(E_flat)[0])
P_bu = bottom_up(S)

rng = np.random.default_rng(0)
B = 1000


def coverage(samples):
    lo, hi = np.quantile(samples, [0.1, 0.9], axis=0)
    cov = ((Yt >= lo) & (Yt <= hi)).mean((0, 1))
    return {lvl: round(cov[lv == lvl].mean(), 3) for lvl in order}


draws = {
    "independent": np.stack(
        [E_flat[rng.integers(0, E_flat.shape[0], size=(B, NF, H)), j] for j in range(n)],
        axis=-1,
    ),
    "joint_per_date": E_flat[rng.integers(0, E_flat.shape[0], size=(B, NF, H))],
    "trajectory": E_traj[rng.integers(0, E_traj.shape[0], size=(B, NF))],
}
res = {}
for name, e in draws.items():
    samples = base[None] + e
    res[f"base_{name}"] = coverage(samples)
    res[f"bottom_up_{name}"] = coverage(samples @ P_bu.T)
    res[f"mint_shrink_{name}"] = coverage(samples @ P_mint.T)
print("\nCoverage of the 80 % interval by level, test 6 x 28 days\n", pd.DataFrame(res).T.to_string())
