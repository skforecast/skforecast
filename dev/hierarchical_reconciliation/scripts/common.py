"""
Shared setup of the experiments: grouped hierarchy of M5 (total, state, store, department,
state x department, store x department = 112 series, 70 at the bottom), global LightGBM
forecaster, reconciliation matrices and the Schafer-Strimmer shrinkage covariance.

Periods: data from 2013-01-01; test = last 6 folds of 28 days; validation = the 6 x 28
days before the test (its errors estimate the W matrix). `shift` moves both periods
`shift` days back (second window of the plan: shift=168).
"""
import warnings

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.preprocessing import StandardScaler

from skforecast.preprocessing import RollingFeatures
from skforecast.recursive import ForecasterRecursiveMultiSeries

warnings.simplefilter("ignore")

H, NF = 28, 6


def load(path, shift=0):
    bottom = pd.read_parquet(path).asfreq("D").loc["2013-01-01":]
    cols = list(bottom.columns)
    store = [c.split("__")[0] for c in cols]
    dept = [c.split("__")[1] for c in cols]
    state = [s.split("_")[0] for s in store]
    groups = {
        "total": ["total"] * len(cols),
        "state": state,
        "store": store,
        "dept": dept,
        "state_dept": [f"{a}__{b}" for a, b in zip(state, dept)],
        "store_dept": cols,
    }
    rows, names, level_of = [], [], []
    for level, keys in groups.items():
        for key in sorted(set(keys)):
            rows.append([1.0 if x == key else 0.0 for x in keys])
            names.append(key if level == "store_dept" else f"{level}:{key}")
            level_of.append(level)
    S = np.array(rows)
    Y = pd.DataFrame(bottom.values @ S.T, index=bottom.index, columns=names)
    Y = Y.iloc[: len(Y) - shift]
    Y.index.freq = "D"
    test_start = len(Y) - H * NF
    val_start = test_start - H * NF
    cal = pd.DataFrame(
        {"dow": Y.index.dayofweek, "dom": Y.index.day, "month": Y.index.month},
        index=Y.index,
    )
    return {
        "Y": Y, "S": S, "names": names, "level_of": np.array(level_of),
        "levels": list(groups), "cal": cal, "test_start": test_start,
        "val_start": val_start,
    }


def make_forecaster():
    return ForecasterRecursiveMultiSeries(
        estimator=LGBMRegressor(
            n_estimators=400, learning_rate=0.05, num_leaves=63, verbose=-1,
            random_state=1, n_jobs=4,
        ),
        lags=[1, 2, 3, 4, 5, 6, 7, 14, 21, 28],
        window_features=RollingFeatures(["mean", "mean"], [7, 28]),
        transformer_series=StandardScaler(),
        encoding="ordinal_category",
    )


def shrink_cov(E):
    """Schafer-Strimmer shrinkage of the covariance towards its diagonal (as in MinT)."""
    X = E - E.mean(0)
    T = X.shape[0]
    cov = X.T @ X / (T - 1)
    sd = np.sqrt(np.diag(cov))
    Xs = X / sd
    corr = cov / np.outer(sd, sd)
    w = np.einsum("ti,tj->tij", Xs, Xs)
    var_r = T / (T - 1) ** 3 * ((w - w.mean(0)) ** 2).sum(0)
    np.fill_diagonal(var_r, 0)
    c2 = corr.copy()
    np.fill_diagonal(c2, 0)
    lam = float(np.clip(var_r.sum() / (c2**2).sum(), 0, 1))
    return lam * np.diag(np.diag(cov)) + (1 - lam) * cov, lam


def projection(S, W):
    """P = S (S' W^-1 S)^-1 S' W^-1: reconciled = base @ P.T."""
    Wi = np.linalg.inv(W)
    return S @ np.linalg.solve(S.T @ Wi @ S, S.T @ Wi)


def bottom_up(S):
    n, m = S.shape
    return S @ np.hstack([np.zeros((m, n - m)), np.eye(m)])


def mase_scale(Y, test_start):
    tr = Y.values[:test_start]
    return np.abs(tr[7:] - tr[:-7]).mean(0)
