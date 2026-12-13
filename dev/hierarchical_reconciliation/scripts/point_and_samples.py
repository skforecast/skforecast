"""
Experiment 1. Point reconciliation and dependence of the samples.

Base forecasts: backtesting_forecaster_multiseries (refit=False) of one global LightGBM
trained on the 112 series of the hierarchy. W from the errors of a validation backtest
(6 x 28 days before the test). Compares base, bottom-up, OLS, WLS (structural and
variance), MinT shrink and a global model trained only on the 70 bottom series plus
bottom-up. Then the 80 % interval coverage by level of additive residual samples drawn
independently per series (what predict_bootstrapping does today) or jointly (the same
date row of the error matrix for all series).

Usage: python point_and_samples.py <bottom.parquet> [shift]
"""
import sys
import time

import numpy as np
import pandas as pd

from common import (
    H, NF, bottom_up, load, make_forecaster, mase_scale, projection, shrink_cov,
)
from skforecast.model_selection import (
    TimeSeriesFold, backtesting_forecaster_multiseries,
)

d = load(sys.argv[1], shift=int(sys.argv[2]) if len(sys.argv) > 2 else 0)
Y, S, names, lv, order, cal = d["Y"], d["S"], d["names"], d["level_of"], d["levels"], d["cal"]
n, m = S.shape


def backtest(end, use):
    series = {c: Y[c].iloc[: end + H * NF] for c in use}
    cv = TimeSeriesFold(steps=H, initial_train_size=end, refit=False)
    _, p = backtesting_forecaster_multiseries(
        make_forecaster(), series, cv=cv, exog=cal.iloc[: end + H * NF],
        metric="mean_absolute_error", verbose=False, show_progress=False,
    )
    return p.pivot_table(index=p.index, columns="level", values="pred")[use]


t0 = time.time()
yh_val = backtest(d["val_start"], names)
yh_test = backtest(d["test_start"], names)
yh_bottom_only = backtest(d["test_start"], names[n - m:])
print(f"{n} series ({m} bottom); backtests {time.time() - t0:.0f} s")
E = (Y.loc[yh_val.index] - yh_val).values
yt = Y.loc[yh_test.index].values
W_shrink, lam = shrink_cov(E)
print("shrinkage lambda", round(lam, 3))

P = {
    "base": np.eye(n),
    "bottom_up": bottom_up(S),
    "ols": projection(S, np.eye(n)),
    "wls_struct": projection(S, np.diag(S.sum(1))),
    "wls_var": projection(S, np.diag(E.var(0))),
    "mint_shrink": projection(S, W_shrink),
    "bottom_only_model_bu": None,
}
scale = mase_scale(Y, d["test_start"])
res = {}
for k, Pk in P.items():
    yr = yh_bottom_only.values @ S.T if Pk is None else yh_test.values @ Pk.T
    mase = np.abs(yt - yr).mean(0) / scale
    res[k] = {lvl: mase[lv == lvl].mean() for lvl in order} | {"all": mase.mean()}
    res[k]["neg_preds"] = int((yr < 0).sum())
r = pd.DataFrame(res).T
cols = order + ["all"]
print("\nMASE by level (lower is better), test 6 folds x 28 days\n", r.round(3).to_string())
print("\nChange vs base (%)\n", ((r[cols] / r.loc["base", cols] - 1) * 100).round(1).to_string())

rng = np.random.default_rng(0)
B, T = 1000, yt.shape[0]


def coverage(samples):
    lo, hi = np.quantile(samples, [0.1, 0.9], axis=0)
    cov = ((yt >= lo) & (yt <= hi)).mean(0)
    return {lvl: round(cov[lv == lvl].mean(), 3) for lvl in order}


ind = np.stack(
    [E[rng.integers(0, E.shape[0], size=(B, T)), j] for j in range(n)], axis=-1
)
joint = E[rng.integers(0, E.shape[0], size=(B, T))]
out = {
    "base_independent": coverage(yh_test.values[None] + ind),
    "bottom_up_independent": coverage((yh_test.values[None] + ind) @ P["bottom_up"].T),
    "bottom_up_joint": coverage((yh_test.values[None] + joint) @ P["bottom_up"].T),
    "mint_shrink_independent": coverage((yh_test.values[None] + ind) @ P["mint_shrink"].T),
    "mint_shrink_joint": coverage((yh_test.values[None] + joint) @ P["mint_shrink"].T),
}
print("\nCoverage of the 80 % interval by level\n", pd.DataFrame(out).T.to_string())
Eb = E[:, n - m:]
c = np.corrcoef(Eb.T)[np.triu_indices(m, 1)]
print("\nMean pairwise correlation of the bottom validation errors:", round(c.mean(), 3))
