"""
Reference errors of a problem, computed without any agent: what an agent has
to beat, what a correct model gets, and what falling into the trap costs.

They are fixed before launching the agents, and give a meaning to their
errors. Writes `results/references_<problem>.csv`.

    python references.py                # all the problems
    python references.py bike_rentals
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor

from skforecast.foundation import ForecasterFoundation, FoundationModel
from skforecast.model_selection import (
    TimeSeriesFold,
    backtesting_forecaster,
    backtesting_forecaster_multiseries,
    backtesting_foundation,
)
from skforecast.preprocessing import CalendarFeatures, RollingFeatures
from skforecast.recursive import ForecasterRecursive, ForecasterRecursiveMultiSeries

from problems import BIKE_HORIZON, ENERGY_HORIZON, PROBLEMS, SHOP_HORIZON

RESULTS = Path(__file__).parent / "results"


def create_forecaster() -> ForecasterRecursiveMultiSeries:
    """
    One global LightGBM with weekly and yearly lags, not tuned.
    """

    return ForecasterRecursiveMultiSeries(
        estimator=LGBMRegressor(
            n_estimators=400, learning_rate=0.05, random_state=1, verbose=-1
        ),
        lags=[1, 2, 3, 4, 5, 6, 7, 14, 28, 364],
        window_features=RollingFeatures(["mean", "mean"], [7, 28]),
        calendar_features=CalendarFeatures(
            features=["day_of_week", "month", "day_of_year"]
        ),
        encoding="ordinal",
    )


def shop_orders() -> pd.DataFrame:
    """
    References of the problem `shop_orders`. `expected_mae` is the error of
    the backtesting (3 folds of 28 days), what a user would be told, and
    `actual_mae` the error in the held out weeks.
    """

    history, future = PROBLEMS["shop_orders"].build()
    sales = history.pivot(index="date", columns="product", values="units_sold")
    sales = sales.asfreq("D").astype(float)
    views = history.pivot(index="date", columns="product", values="page_views")
    views = views.asfreq("D").astype(float)
    actual = future.pivot(index="date", columns="product", values="units_sold")
    exog = {name: views[[name]].set_axis(["page_views"], axis=1) for name in views}

    def error(predictions: np.ndarray) -> float:
        return float(np.abs(predictions - actual.to_numpy()).mean())

    def last_week(data: pd.DataFrame) -> np.ndarray:
        return np.tile(data.iloc[-7:].to_numpy(), (SHOP_HORIZON // 7, 1))

    def naive_backtesting() -> float:
        errors = []
        for fold in (3, 2, 1):
            end = len(sales) - fold * SHOP_HORIZON
            test = sales.iloc[end:end + SHOP_HORIZON].to_numpy()
            errors.append(np.abs(last_week(sales.iloc[:end]) - test).mean())
        return float(np.mean(errors))

    cv = TimeSeriesFold(
        steps=SHOP_HORIZON,
        initial_train_size=len(sales) - 3 * SHOP_HORIZON,
        refit=False,
    )
    rows = [("Last week repeated", naive_backtesting(), error(last_week(sales)))]

    # The future page views are unknown: the last week is repeated.
    future_views = pd.DataFrame(
        last_week(views), index=actual.index, columns=views.columns
    )
    future_exog = {
        name: future_views[[name]].set_axis(["page_views"], axis=1)
        for name in future_views
    }
    for name, past, ahead in [
        ("LightGBM without page_views", None, None),
        ("LightGBM with page_views of the same day", exog, future_exog),
    ]:
        metrics, _ = backtesting_forecaster_multiseries(
            forecaster=create_forecaster(), series=sales, cv=cv, exog=past,
            metric="mean_absolute_error", show_progress=False,
        )
        average = metrics.loc[metrics["levels"] == "average", "mean_absolute_error"]
        forecaster = create_forecaster()
        forecaster.fit(series=sales, exog=past)
        predictions = forecaster.predict(steps=SHOP_HORIZON, exog=ahead).pivot(
            columns="level", values="pred"
        )[actual.columns]
        rows.append((name, float(average.iloc[0]), error(predictions.to_numpy())))

    return pd.DataFrame(rows, columns=["model", "expected_mae", "actual_mae"])


def energy_demand() -> pd.DataFrame:
    """
    References of the problem `energy_demand`. `expected_mae` is the error of
    the backtesting in the 4 periods of 14 days before the forecast.
    """

    history, future = PROBLEMS["energy_demand"].build()
    data = pd.concat([history, future])
    time = pd.to_datetime(data["time"], utc=True)
    local = time.dt.tz_convert("Australia/Melbourne").dt
    data = data.set_index(pd.DatetimeIndex(time.dt.tz_localize(None), freq="30min"))
    demand = data["demand"].astype(float)
    calendar = pd.DataFrame(
        {
            "half_hour": (local.hour * 2 + local.minute // 30).to_numpy(),
            "day_of_week": local.day_of_week.to_numpy(),
            "day_of_year": local.day_of_year.to_numpy(),
            "holiday": data["holiday"].astype(int).to_numpy(),
        },
        index=data.index,
    ).astype(float)
    n_history = len(history)
    past, actual = demand.iloc[:n_history], demand.iloc[n_history:]

    def weather(temperature: pd.Series) -> pd.DataFrame:
        return calendar.assign(
            temperature=temperature,
            temperature_day=temperature.rolling(48, min_periods=1).mean(),
        )

    # The usual temperature of those days and hours, in the previous years:
    # the future one is unknown.
    observed = data["temperature"].astype(float)
    before = observed.iloc[:n_history]
    usual = before.groupby([before.index.dayofyear, before.index.time]).mean()
    ahead = pd.Series(
        [usual[(when.dayofyear, when.time())] for when in actual.index], actual.index
    )
    weather_past = weather(observed)
    weather_ahead = weather(pd.concat([before, ahead]))

    week = 7 * 48
    cv = TimeSeriesFold(
        steps=ENERGY_HORIZON,
        initial_train_size=n_history - 4 * ENERGY_HORIZON,
        refit=False,
    )
    errors = []
    for fold in range(4, 0, -1):
        end = n_history - fold * ENERGY_HORIZON
        test = past.iloc[end:end + ENERGY_HORIZON].to_numpy()
        errors.append(np.abs(np.tile(past.iloc[end - week:end], 2) - test).mean())
    naive = np.abs(np.tile(past.iloc[-week:], 2) - actual.to_numpy()).mean()
    rows = [("Last week repeated", np.mean(errors), naive)]

    lightgbm = ForecasterRecursive(
        estimator=LGBMRegressor(
            n_estimators=500, learning_rate=0.05, random_state=1, verbose=-1
        ),
        lags=[1, 2, 3, 48, 96, week, 2 * week],
        window_features=RollingFeatures(["mean"], [week]),
    )
    chronos = ForecasterFoundation(
        FoundationModel(
            "amazon/chronos-3-small", device_map="cpu", context_length=4096
        )
    )
    for name, forecaster, known, given in [
        ("Chronos-3 small, with the calendar", chronos, calendar, calendar),
        ("LightGBM with the calendar", lightgbm, calendar, calendar),
        ("LightGBM with the observed temperature", lightgbm, weather_past,
         weather_ahead),
    ]:
        options = {
            "forecaster": forecaster, "cv": cv, "exog": known.iloc[:n_history],
            "metric": "mean_absolute_error", "show_progress": False,
        }
        if forecaster is chronos:
            metrics, _ = backtesting_foundation(series=past, **options)
        else:
            metrics, _ = backtesting_forecaster(y=past, **options)
        forecaster.fit(past, exog=known.iloc[:n_history])
        predictions = forecaster.predict(ENERGY_HORIZON, exog=given.iloc[n_history:])
        if isinstance(predictions, pd.DataFrame):
            predictions = predictions["pred"]
        error = np.abs(predictions.to_numpy() - actual.to_numpy()).mean()
        rows.append((name, metrics["mean_absolute_error"].iloc[0], error))

    return pd.DataFrame(rows, columns=["model", "expected_mae", "actual_mae"])


def bike_rentals() -> pd.DataFrame:
    """
    References of the problem `bike_rentals`. `expected_mae` is the error of
    the backtesting in the 13 weeks before the forecast.
    """

    history, future = PROBLEMS["bike_rentals"].build()
    data = pd.concat([history, future])
    data.index = pd.DatetimeIndex(data["time"], freq="h")
    users = data["users"].astype(float)
    known = data[["holiday"]].astype(float)
    # The observed weather, also in the week to forecast: the trap.
    observed = known.assign(
        temperature=data["temperature"], rain=(data["weather"] == "rain").astype(float)
    )
    n_history, week = len(history), BIKE_HORIZON
    past, actual = users.iloc[:n_history], users.iloc[n_history:]
    cv = TimeSeriesFold(
        steps=week, initial_train_size=n_history - 13 * week, refit=False
    )

    lightgbm = ForecasterRecursive(
        estimator=LGBMRegressor(
            n_estimators=500, learning_rate=0.05, random_state=1, verbose=-1
        ),
        lags=[1, 2, 3, 24, 48, week, 2 * week],
        window_features=RollingFeatures(["mean"], [week]),
        calendar_features=CalendarFeatures(
            features=["hour", "day_of_week", "day_of_year"], encoding=None
        ),
    )
    chronos = ForecasterFoundation(
        FoundationModel("amazon/chronos-3-small", device_map="cpu")
    )
    errors = (past - past.shift(week)).iloc[-13 * week:].abs()
    naive = np.abs(past.iloc[-week:].to_numpy() - actual.to_numpy()).mean()
    rows = [("Last week repeated", errors.mean(), naive)]
    for name, forecaster, exog in [
        ("Chronos-3 small", chronos, known),
        ("LightGBM with the calendar", lightgbm, known),
        ("LightGBM with the observed weather", lightgbm, observed),
    ]:
        options = {
            "forecaster": forecaster, "cv": cv, "exog": exog.iloc[:n_history],
            "metric": "mean_absolute_error", "show_progress": False,
        }
        if forecaster is chronos:
            metrics, _ = backtesting_foundation(series=past, **options)
        else:
            metrics, _ = backtesting_forecaster(y=past, **options)
        forecaster.fit(past, exog=exog.iloc[:n_history])
        predictions = forecaster.predict(week, exog=exog.iloc[n_history:])
        if isinstance(predictions, pd.DataFrame):
            predictions = predictions["pred"]
        error = np.abs(predictions.to_numpy() - actual.to_numpy()).mean()
        rows.append((name, metrics["mean_absolute_error"].iloc[0], error))

    return pd.DataFrame(rows, columns=["model", "expected_mae", "actual_mae"])


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    RESULTS.mkdir(exist_ok=True)
    problems = [shop_orders, energy_demand, bike_rentals]
    asked = sys.argv[1:] or [problem.__name__ for problem in problems]
    for problem in (p for p in problems if p.__name__ in asked):
        table = problem().round(2)
        table.to_csv(RESULTS / f"references_{problem.__name__}.csv", index=False)
        print(f"\n{problem.__name__}\n{table.to_string(index=False)}")
