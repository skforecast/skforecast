"""
BUG-ms-xgb-gblinear-predict: `ForecasterRecursiveMultiSeries` with
`XGBRegressor(booster='gblinear')` raises `ValueError: data did not contain
feature names, but the following fields are expected: ...` in `predict` (and in
the rest of prediction methods), with `encoding` 'ordinal', 'onehot' and None.
With `encoding='ordinal_category'` it fails before, in `fit`, with an
`XGBoostError` (gblinear does not accept categorical features).

`ForecasterRecursive` and `ForecasterDirect` work with gblinear, and
`ForecasterRecursiveMultiSeries` works with the default booster.

Usage: python ms_xgb_gblinear.py  (with `PYTHONPATH` set to the repository root
if the installed skforecast is not this code; the first line printed is the
version and the path of the package used)
"""
import warnings
import numpy as np
import pandas as pd
import skforecast
import xgboost
from xgboost import XGBRegressor
from skforecast.recursive import ForecasterRecursive, ForecasterRecursiveMultiSeries
from skforecast.direct import ForecasterDirect

warnings.simplefilter("ignore")
print(
    skforecast.__version__, skforecast.__file__,
    "| xgboost", xgboost.__version__, "| pandas", pd.__version__
)
rng = np.random.default_rng(123)
idx = pd.date_range("2020-01-01", periods=120, freq="D")
y = pd.Series(rng.normal(size=120), index=idx, name="y")
series = pd.DataFrame({"l1": rng.normal(size=120), "l2": rng.normal(size=120)}, index=idx)


def run(label, fn):
    try:
        fn()
        print(f"  {label:<40} ok")
    except Exception as e:
        print(f"  {label:<40} {type(e).__name__}: {str(e)[:150]}")


for booster in ("gbtree", "gblinear"):
    print(booster)

    def make():
        return XGBRegressor(booster=booster, n_estimators=10, random_state=1)

    f = ForecasterRecursive(estimator=make(), lags=5)
    f.fit(y=y)
    run("Recursive predict", lambda: f.predict(steps=3))
    d = ForecasterDirect(estimator=make(), lags=5, steps=3, n_jobs=1)
    d.fit(y=y)
    run("Direct predict", lambda: d.predict())
    for enc in ("ordinal", "ordinal_category", "onehot", None):
        m = ForecasterRecursiveMultiSeries(estimator=make(), lags=5, encoding=enc)
        try:
            m.fit(series=series)
        except Exception as e:
            print(f"  MultiSeries fit {enc}: {type(e).__name__}: {str(e)[:100]}")
            continue
        run(f"MultiSeries predict {enc}", lambda: m.predict(steps=3))
