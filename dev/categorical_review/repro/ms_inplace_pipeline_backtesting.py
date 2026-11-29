"""
BUG-ms-backtesting-inplace-pipeline: `backtesting_forecaster_multiseries`
without intervals, with a Pipeline whose transformer writes into its input
(`StandardScaler(copy=False)`), gives wrong predictions without any warning.

The recursive prediction loop of `ForecasterRecursiveMultiSeries` allocates the
matrix once and writes the columns of the series encoding only before the first
step, so a transformer that scales the matrix in place scales those columns
again at every step. With `fit` and `predict` called directly, `fit` raises
(the estimator modified the training matrix); a backtesting without intervals
skips that check.

Prints, for each final estimator and encoding, the largest difference between
the predictions with `copy=False` and with `copy=True` (the correct ones), or
the error. With CatBoost as the final estimator, the versions before the fix of
BUG-predict-readonly-wrapped-catboost (#1551) raise `assignment destination is
read-only` instead.

Usage: python ms_inplace_pipeline_backtesting.py  (with `PYTHONPATH` set to the
repository root if the installed skforecast is not this code; the first line
printed is the version and the path of the package used)
"""
import warnings
import numpy as np
import pandas as pd
import skforecast
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from skforecast.recursive import ForecasterRecursiveMultiSeries
from skforecast.model_selection import TimeSeriesFold, backtesting_forecaster_multiseries

warnings.simplefilter("ignore")
print(skforecast.__version__, skforecast.__file__, "pandas", pd.__version__)
rng = np.random.default_rng(0)
idx = pd.date_range("2020", periods=80, freq="D")
series = {k: pd.Series(rng.normal(size=80) + i * 5, index=idx) for i, k in enumerate("abc")}
FINAL = {
    "LinearRegression": LinearRegression,
    "LGBM": lambda: LGBMRegressor(n_estimators=20, verbose=-1, random_state=1),
    "CatBoost": lambda: CatBoostRegressor(
        iterations=20, verbose=0, thread_count=1, allow_writing_files=False, random_seed=1
    ),
}


def backtest(final, copy, encoding):
    forecaster = ForecasterRecursiveMultiSeries(
        estimator=make_pipeline(StandardScaler(copy=copy), FINAL[final]()),
        lags=3, encoding=encoding
    )
    cv = TimeSeriesFold(steps=4, initial_train_size=60, refit=False)
    _, preds = backtesting_forecaster_multiseries(
        forecaster=forecaster, series=series, cv=cv, metric="mean_absolute_error",
        show_progress=False, verbose=False
    )
    return preds["pred"].to_numpy()


for final in FINAL:
    for encoding in ("ordinal", "onehot", None):
        ref = backtest(final, True, encoding)
        try:
            out = backtest(final, False, encoding)
            res = f"no error, max abs diff vs copy=True {np.abs(out - ref).max():.4f}"
        except Exception as e:
            res = f"{type(e).__name__}: {str(e)[:60]}"
        print(f"backtesting  {final:<17} encoding={str(encoding):<8} copy=False: {res}")

# Direct use: the check of `fit` is active and raises.
for final in FINAL:
    forecaster = ForecasterRecursiveMultiSeries(
        estimator=make_pipeline(StandardScaler(copy=False), FINAL[final]()), lags=3
    )
    try:
        forecaster.fit(series=series)
        forecaster.predict(steps=4)
        res = "no error"
    except Exception as e:
        res = f"{type(e).__name__}: {str(e)[:110]}"
    print(f"fit + predict {final:<17} copy=False: {res}")
