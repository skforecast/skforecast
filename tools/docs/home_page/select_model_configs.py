"""
Select the LightGBM settings used in the hero animation of the home page.

The animation compares LightGBM, Chronos-3 and ARIMA on the last 56 days of
the daily electricity demand dataset, with the same exogenous variables. To
keep that comparison honest, the lags, window and calendar features of LightGBM
are chosen among a few candidates on a validation period (the 56 days before the
test period), never on the test period itself. The other two have nothing to
choose: Chronos-3 is zero-shot and ARIMA selects its order automatically.

This script backtests the candidates on the validation period and prints their
error. Copy the winner into `lightgbm_forecaster()` in
tools/docs/home_page/generate_home_data.py, then regenerate the data. With
`--windows`, it also repeats the comparison of the three models on other test
windows, to check that the ranking is not specific to the period shown.

Usage
-----
Run from the repository root, so that the local skforecast is imported:

    PYTHONPATH=. python tools/docs/home_page/select_model_configs.py
    PYTHONPATH=. python tools/docs/home_page/select_model_configs.py --windows
"""

from __future__ import annotations

import argparse
import warnings

import pandas as pd
from generate_home_data import (
    CHRONOS_MODEL_ID,
    EXOG_COLUMNS,
    HERO_FOLD,
    HERO_STEPS,
    RANDOM_STATE,
    arima_forecaster,
    check_local_skforecast,
    load_daily_electricity,
)
from lightgbm import LGBMRegressor

from skforecast.foundation import FoundationModel, ForecasterFoundation
from skforecast.model_selection import (
    TimeSeriesFold,
    backtesting_forecaster,
    backtesting_foundation,
    backtesting_stats,
)
from skforecast.preprocessing import CalendarFeatures, RollingFeatures
from skforecast.recursive import ForecasterRecursive

# Test windows checked with --windows (first day of each 56-day window)
EXTRA_WINDOWS = ["2014-01-06", "2014-06-02"]


def lightgbm_candidates() -> dict[str, dict]:
    """Candidate configurations, as keyword arguments of ForecasterRecursive."""
    return {
        "lags 7, day of week, month": dict(
            lags=7,
            calendar_features=CalendarFeatures(features=["day_of_week", "month"]),
        ),
        "lags 14, rolling mean 7, day of week, month": dict(
            lags=14,
            window_features=RollingFeatures(stats=["mean"], window_sizes=7),
            calendar_features=CalendarFeatures(features=["day_of_week", "month"]),
        ),
        "lags 7, rolling mean 7, day of week, day of year": dict(
            lags=7,
            window_features=RollingFeatures(stats=["mean"], window_sizes=7),
            calendar_features=CalendarFeatures(features=["day_of_week", "day_of_year"]),
        ),
    }


def lightgbm_estimator() -> LGBMRegressor:
    return LGBMRegressor(
        n_estimators=400,
        learning_rate=0.03,
        num_leaves=15,
        random_state=RANDOM_STATE,
        verbose=-1,
    )


def _cv(initial_train_size: int) -> TimeSeriesFold:
    return TimeSeriesFold(
        steps=HERO_FOLD,
        initial_train_size=initial_train_size,
        refit=False,
        verbose=False,
    )


def select(daily: pd.DataFrame, n_train: int) -> str:
    """
    Backtest the candidates on the HERO_STEPS days before `n_train` and return
    the best LightGBM configuration.
    """
    y, exog = daily["demand"].iloc[:n_train], daily[EXOG_COLUMNS].iloc[:n_train]
    cv = _cv(n_train - HERO_STEPS)

    lightgbm = {}
    for name, kwargs in lightgbm_candidates().items():
        metric, _ = backtesting_forecaster(
            forecaster=ForecasterRecursive(estimator=lightgbm_estimator(), **kwargs),
            y=y,
            exog=exog,
            cv=cv,
            metric="mean_absolute_error",
            show_progress=False,
        )
        lightgbm[name] = metric["mean_absolute_error"].iloc[0]
        print(f"    LightGBM {name:48s} validation MAE {lightgbm[name]:6.2f}")

    best_lightgbm = min(lightgbm, key=lambda name: lightgbm[name])
    print(f"  Selected LightGBM: {best_lightgbm}")

    return best_lightgbm


def compare(daily: pd.DataFrame, n_train: int, lightgbm: str) -> None:
    """Backtest the selected LightGBM, Chronos-3 and ARIMA on the test window."""
    end = n_train + HERO_STEPS
    y, exog = daily["demand"].iloc[:end], daily[EXOG_COLUMNS].iloc[:end]
    cv = _cv(n_train)
    lgbm, _ = backtesting_forecaster(
        forecaster=ForecasterRecursive(
            estimator=lightgbm_estimator(), **lightgbm_candidates()[lightgbm]
        ),
        y=y,
        exog=exog,
        cv=cv,
        metric="mean_absolute_error",
        show_progress=False,
    )
    chronos, _ = backtesting_foundation(
        forecaster=ForecasterFoundation(estimator=FoundationModel(CHRONOS_MODEL_ID)),
        series=y,
        exog=exog,
        cv=cv,
        metric="mean_absolute_error",
        show_progress=False,
    )
    arima, _ = backtesting_stats(
        forecaster=arima_forecaster(),
        y=y,
        exog=exog,
        cv=cv,
        metric="mean_absolute_error",
        show_progress=False,
    )
    print(
        f"  Test MAE: LightGBM {lgbm['mean_absolute_error'].iloc[0]:.2f} | "
        f"Chronos-3 {chronos['mean_absolute_error'].iloc[0]:.2f} | "
        f"ARIMA {arima['mean_absolute_error'].iloc[0]:.2f}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument(
        "--windows",
        action="store_true",
        help="Also compare the three models on other test windows.",
    )
    args = parser.parse_args()
    check_local_skforecast()
    warnings.filterwarnings("ignore")

    daily = load_daily_electricity()
    n_train = len(daily) - HERO_STEPS
    print(f"Test window shown on the home page, from {daily.index[n_train].date()}:")
    compare(daily, n_train, select(daily, n_train))

    if args.windows:
        for start in EXTRA_WINDOWS:
            n_start = daily.index.get_loc(pd.Timestamp(start))
            print(f"Test window from {start}:")
            compare(daily, n_start, select(daily, n_start))


if __name__ == "__main__":
    main()
