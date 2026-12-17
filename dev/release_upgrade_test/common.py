"""Data and forecasters shared by save_previous.py and load_new.py."""
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from skforecast.direct import ForecasterDirect
from skforecast.preprocessing import RollingFeatures
from skforecast.recursive import (
    ForecasterEquivalentDate,
    ForecasterRecursive,
    ForecasterRecursiveMultiSeries,
    ForecasterStats,
)
from skforecast.stats import Arima, Ets

N, STEPS = 300, 14


def make_data():
    rng = np.random.default_rng(0)
    idx = pd.date_range("2023-01-01", periods=N + STEPS, freq="D")
    t = np.arange(N + STEPS)
    base = 10 + 3 * np.sin(2 * np.pi * t / 7) + 0.02 * t
    y = pd.Series(base[:N] + rng.normal(0, 1, N), index=idx[:N], name="y")
    series = pd.DataFrame(
        {f"s{i}": base[:N] * (1 + i / 5) + rng.normal(0, 1, N) for i in range(3)},
        index=idx[:N],
    )
    exog_all = pd.DataFrame(
        {
            "temp": rng.normal(20, 5, N + STEPS),
            "promo": rng.integers(0, 2, N + STEPS).astype(bool),
            "day": pd.Categorical(idx.day_name()),
        },
        index=idx,
    )
    exog, exog_pred = exog_all.iloc[:N], exog_all.iloc[N:]
    num = ["temp", "promo"]
    return y, series, exog, exog_pred, num


def lgbm():
    return LGBMRegressor(n_estimators=50, random_state=0, verbose=-1)


def build_and_fit():
    """Create and fit each forecaster; return {name: (forecaster, predict_fn, backends)}."""
    y, series, exog, exog_pred, num = make_data()
    out = {}

    f = ForecasterRecursive(
        lgbm(), lags=14,
        window_features=RollingFeatures(["mean", "std"], [7, 7]),
        transformer_y=StandardScaler(),
    )
    f.fit(y, exog=exog, store_in_sample_residuals=True)
    out["recursive_lgbm_exog_cat"] = (
        f,
        lambda f: {
            "pred": f.predict(STEPS, exog=exog_pred),
            "interval": f.predict_interval(
                STEPS, exog=exog_pred, method="bootstrapping",
                interval=[0.1, 0.9], n_boot=50, random_state=1,
            ),
        },
        ["joblib", "skops"],
    )

    f = ForecasterDirect(
        Ridge(), steps=STEPS, lags=14,
        transformer_y=StandardScaler(), transformer_exog=StandardScaler(), n_jobs=1,
    )
    f.fit(y, exog=exog[num], store_in_sample_residuals=True)
    out["direct_ridge_exog"] = (
        f,
        lambda f: {
            "pred": f.predict(exog=exog_pred[num]),
            "interval": f.predict_interval(
                exog=exog_pred[num], method="conformal", interval=[0.1, 0.9],
            ),
        },
        ["joblib", "skops"],
    )

    f = ForecasterRecursiveMultiSeries(
        lgbm(), lags=14, encoding="ordinal",
        window_features=RollingFeatures(["mean"], [7]),
        transformer_series=StandardScaler(),
    )
    f.fit(series, exog=exog, store_in_sample_residuals=True)
    out["multiseries_lgbm_exog_cat"] = (
        f,
        lambda f: {"pred": f.predict(STEPS, exog=exog_pred)},
        ["joblib", "skops"],
    )

    f = ForecasterStats([Arima(order=(1, 0, 1), seasonal_order=(0, 1, 1), m=7), Ets(m=7, model="AAA")])
    f.fit(y, exog=None)
    out["stats_arima_ets"] = (f, lambda f: {"pred": f.predict(STEPS)}, ["joblib"])

    f = ForecasterEquivalentDate(offset=7, n_offsets=2)
    f.fit(y)
    out["equivalent_date"] = (f, lambda f: {"pred": f.predict(STEPS)}, ["joblib", "skops"])

    return out


def to_arrays(preds):
    """Predictions as plain arrays (no pandas pickles across pandas versions)."""
    arrays = {}
    for kind, df in preds.items():
        df = df.to_frame() if isinstance(df, pd.Series) else df
        num = df.select_dtypes("number")
        arrays[kind] = num.to_numpy(dtype=float)
        arrays[kind + "__cols"] = np.array([str(c) for c in num.columns])
    return arrays
