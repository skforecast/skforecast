"""Tourism, LightGBM with differentiation: split conformal intervals of the
reconciled predictions, built with the errors of a reconciled backtesting.

Usage: python exp_conformal.py <folder of hrec.py> <folder with
tourism_lgbm_diff.pkl>.

For each of the five origins: backtesting over the CAL quarters before the
origin (as in exp_oos_resid.py), reconciliation of its output, absolute errors
per series, and interval = reconciled prediction +- their conformal quantile
(nominal coverage 80 %). Coverage and width in the 4 quarters after the origin.

mint_same: weights and quantiles from the same CAL dates.
mint_split: weights from the first half, quantiles from the second half.
calibrator: wls_struct with the public ConformalIntervalCalibrator, fitted with
the reconciled prediction as lower and upper bound (recipe of section 6.6).
"""
import os, pickle, sys, warnings
import numpy as np, pandas as pd
sys.path.insert(0, sys.argv[1])
import hrec
from lightgbm import LGBMRegressor
from sklearn.preprocessing import StandardScaler
from skforecast.model_selection import TimeSeriesFold, backtesting_forecaster_multiseries
from skforecast.preprocessing import ConformalIntervalCalibrator
from skforecast.recursive import ForecasterRecursiveMultiSeries
warnings.filterwarnings("ignore")

CAL, COV = 24, 0.8
d = pickle.load(open(f"{sys.argv[2]}/tourism_lgbm_diff.pkl", "rb"))
S, Y, names, tags, store = d["S"], d["Y"], list(d["names"]), d["tags_idx"], d["store"]


def radius(err):
    """
    Split conformal margin per series, err is (series, dates): the k-th smallest
    absolute error, k = ceil((n + 1) * coverage).
    """
    n = err.shape[1]
    k = min(n, int(np.ceil((n + 1) * COV - 1e-9)))
    return np.sort(np.abs(err), axis=1)[:, k - 1]


def zero_width(pred, dates):
    """Long format (level, lower_bound, upper_bound) with both bounds = pred."""
    long = pd.DataFrame(pred.T, index=dates, columns=names)
    long = long.rename_axis(columns="level").stack().rename("pred").reset_index("level")
    return long.assign(lower_bound=long["pred"], upper_bound=long["pred"])[
        ["level", "lower_bound", "upper_bound"]]


rows = []
for fold, st in store.items():
    ts = st["train_end"]
    cache = f"{sys.argv[2]}/conformal_bt_{fold}.pkl"   # the slow part
    if os.path.exists(cache):
        bt = pd.read_pickle(cache)
    else:
        f = ForecasterRecursiveMultiSeries(
            estimator=LGBMRegressor(n_estimators=200, learning_rate=0.05, verbose=-1,
                                    random_state=1, n_jobs=4),
            lags=8, encoding="ordinal", transformer_series=StandardScaler(),
            differentiation=1)
        cv = TimeSeriesFold(steps=4, initial_train_size=ts - CAL, refit=True,
                            fixed_train_size=False)
        _, bt = backtesting_forecaster_multiseries(
            forecaster=f, series=Y.iloc[:ts], cv=cv, metric="mean_absolute_error",
            n_jobs=1, show_progress=False, suppress_warnings=True)
        bt.to_pickle(cache)
    bt = bt.rename_axis("date").reset_index()
    P = bt.pivot(index="date", columns="level", values="pred")[names].to_numpy().T
    A = bt.pivot(index="date", columns="level", values="y_true")[names].to_numpy().T
    assert P.shape[1] == CAL
    R, half = (A - P).T, CAL // 2
    yhat, test = np.asarray(st["yhat"]), np.asarray(st["test"])

    res = {"base": (yhat, radius(A - P))}
    for m in ("bottom_up", "ols", "wls_struct"):
        res[m] = (hrec.reconcile(yhat, S, m), radius(A - hrec.reconcile(P, S, m)))
    res["mint_same"] = (
        hrec.reconcile(yhat, S, "mint_shrink", residuals=R),
        radius(A - hrec.reconcile(P, S, "mint_shrink", residuals=R)))
    res["mint_split"] = (
        hrec.reconcile(yhat, S, "mint_shrink", residuals=R[:half]),
        radius((A - hrec.reconcile(P, S, "mint_shrink", residuals=R[:half]))[:, half:]))
    dates = pd.DatetimeIndex(np.sort(bt["date"].unique()), freq=Y.index.freq)
    calibrator = ConformalIntervalCalibrator(nominal_coverage=COV)
    calibrator.fit(
        y_true=pd.DataFrame(A.T, index=dates, columns=names),
        y_pred_interval=zero_width(hrec.reconcile(P, S, "wls_struct"), dates))
    p_new = res["wls_struct"][0]
    iv = calibrator.transform(zero_width(p_new, Y.index[ts:ts + p_new.shape[1]]))
    iv = iv.rename_axis("date").reset_index()
    lo, hi = (iv.pivot(index="date", columns="level", values=c)[names].to_numpy().T
              for c in ("lower_bound", "upper_bound"))
    assert np.allclose((lo + hi) / 2, p_new)
    res["calibrator"] = (p_new, (hi - lo)[:, 0] / 2)
    for k, (p, r) in res.items():
        hit = np.abs(test - p) <= r[:, None]
        for lev, idx in tags.items():
            rows.append((k, lev, hit[idx].mean(), 2 * r[idx].mean()))

out = pd.DataFrame(rows, columns=["method", "level", "coverage", "width"])
cols = ["base", "bottom_up", "ols", "wls_struct", "mint_same", "mint_split",
        "calibrator"]
c = out.groupby(["level", "method"])["coverage"].mean().unstack()[cols].loc[list(tags)]
w = out.groupby(["level", "method"])["width"].mean().unstack()[cols].loc[list(tags)]
print("Coverage (nominal %.2f)" % COV); print(c.round(3).to_string())
print("\nWidth relative to base"); print(w.div(w["base"], axis=0).round(3).to_string())
