"""
Our candidates in the 18 problems of `rounds.py`, without any agent: the
comparison the skills ask for (seasonal naive, LightGBM, Chronos-3 and, for one
monthly or quarterly series, ARIMA), with the settings of their table and
nothing tuned.

    python candidates.py                 # what is missing, 3 problems at a time
    python candidates.py flights tourism

The reference of a problem is the error, in the period to forecast, of the
candidate with the lowest backtesting error: the one a user would deliver, not
the one that happened to be best. It is computed before the sessions, and
written in `results/candidates.csv`. An agent is compared with it.
"""

from __future__ import annotations

import subprocess
import sys
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from rounds import PROBLEMS, ROUNDS

RESULTS = Path(__file__).parent / "results"
FILE = RESULTS / "candidates.csv"
METRIC = "mean_absolute_error"

# Per frequency: length of the season, lags and calendar features. The season of
# hourly data is the week: every horizon is of days.
SETTINGS = {
    "h": (168, [1, 2, 3, 24, 48, 168], ["hour", "day_of_week"]),
    "D": (7, 14, ["day_of_week", "month"]),
    "W-MON": (52, [1, 2, 3, 4, 52], ["month"]),
    "MS": (12, 12, ["month"]),
    "QS": (4, 4, ["quarter"]),
}
# Periods of the backtesting, as long as the one to forecast.
FOLDS = {"h": 10, "D": 8, "W-MON": 8, "MS": 5, "QS": 5}
FEWER_FOLDS = {"drug_spend": 2}  # Five years of history.
KNOWN = {
    "bike_days": ["holiday"], "europe_power": ["holiday"],
    "food_products": ["price", "event", "food_stamps_day"],
}


def load(name: str) -> tuple[dict, dict | None, dict | None, pd.DataFrame, str]:
    """
    Series, known variables (past and future) per series, held out values, one
    column per series, and frequency.
    """

    problem = PROBLEMS[name]
    history, future = problem.build()
    date, *ids = problem.keys
    key = ids[0] if ids else "series"
    history, future = (
        data if ids else data.assign(series="y") for data in (history, future)
    )
    past = history.pivot(index=date, columns=key, values=problem.target)
    freq = pd.infer_freq(past.index)
    freq = {"QS-JAN": "QS", "QS-OCT": "QS"}.get(freq, freq)
    past = past.asfreq(freq).astype(float).interpolate()
    actual = future.pivot(index=date, columns=key, values=problem.target)
    actual = actual.asfreq(freq).astype(float)

    known = ahead = None
    if name in KNOWN:
        columns = KNOWN[name]
        data = pd.concat([history, future])
        if problem.build_known:
            data = problem.build_known()
            data["event"] = (data["event"] != "").astype(int)
        tables = {
            series: rows.set_index(date)[columns].asfreq(freq).astype(float)
            for series, rows in data.groupby(key)
        }
        known = {series: table.loc[past.index] for series, table in tables.items()}
        ahead = {series: table.loc[actual.index] for series, table in tables.items()}
    return {name: past[name] for name in past}, known, ahead, actual, freq


def candidates(freq: str, single: bool) -> dict:
    from lightgbm import LGBMRegressor

    from skforecast.foundation import ForecasterFoundation, FoundationModel
    from skforecast.preprocessing import CalendarFeatures
    from skforecast.recursive import (
        ForecasterEquivalentDate,
        ForecasterRecursive,
        ForecasterRecursiveMultiSeries,
        ForecasterStats,
    )
    from skforecast.stats import Arima

    season, lags, calendar = SETTINGS[freq]
    options = {
        "estimator": LGBMRegressor(random_state=123, verbose=-1, n_jobs=3),
        "lags": lags,
        "calendar_features": CalendarFeatures(features=calendar, encoding=None),
    }
    found = {
        "Seasonal naive": ForecasterEquivalentDate(offset=season),
        "LightGBM": ForecasterRecursive(**options) if single else
        ForecasterRecursiveMultiSeries(encoding="ordinal", **options),
        "Chronos-3": ForecasterFoundation(
            FoundationModel("amazon/chronos-3-small", device_map="cpu")
        ),
    }
    if single and freq in ("MS", "QS"):
        found["ARIMA"] = ForecasterStats(
            Arima(order=None, seasonal_order=None, m=season)
        )
    return found


def errors(name: str) -> pd.DataFrame:
    """
    Backtesting error and error in the held out period of every candidate.
    """

    from skforecast.model_selection import (
        TimeSeriesFold,
        backtesting_forecaster,
        backtesting_forecaster_multiseries,
        backtesting_foundation,
        backtesting_stats,
    )

    series, known, ahead, actual, freq = load(name)
    names, steps = list(actual.columns), len(actual)
    single = len(names) == 1
    first = names[0]
    n_folds = FEWER_FOLDS.get(name, FOLDS[freq])
    cv = TimeSeriesFold(
        steps=steps, initial_train_size=len(series[first]) - n_folds * steps,
        refit=True, fixed_train_size=False,
    )
    options = {"cv": cv, "metric": METRIC, "show_progress": False,
               "suppress_warnings": True}
    y, exog, future = series, known, ahead
    if single:
        y = series[first]
        exog, future = (data and data[first] for data in (known, ahead))

    rows = []
    for label, forecaster in candidates(freq, single).items():
        start = time.time()
        if label == "Seasonal naive":
            scores, predictions = [], {}
            for one in names:
                metric, _ = backtesting_forecaster(
                    forecaster, y=series[one], **options
                )
                scores.append(metric[METRIC].iloc[0])
                forecaster.fit(series[one])
                predictions[one] = forecaster.predict(steps).to_numpy()
            score, predicted = np.mean(scores), pd.DataFrame(predictions)
        else:
            if label == "Chronos-3":
                metric, _ = backtesting_foundation(
                    forecaster, series=y, exog=exog, **options
                )
            elif label == "ARIMA":
                metric, _ = backtesting_stats(forecaster, y=y, exog=exog, **options)
            elif single:
                metric, _ = backtesting_forecaster(
                    forecaster, y=y, exog=exog, **options
                )
            else:
                metric, _ = backtesting_forecaster_multiseries(
                    forecaster, series=y, exog=exog, **options
                )
            if not single:
                metric = metric.loc[metric["levels"] == "average"]
            score = metric[METRIC].iloc[0]
            forecaster.fit(y, exog=exog)
            predicted = forecaster.predict(steps, exog=future)
            if isinstance(predicted, pd.DataFrame) and not single:
                predicted = predicted.pivot(columns="level", values="pred")
            elif isinstance(predicted, pd.DataFrame):
                predicted = predicted[["pred"]].set_axis([first], axis=1)
            else:
                predicted = predicted.to_frame(first)
        gap = predicted[names].to_numpy() - actual[names].to_numpy()
        rows.append({
            "problem": name, "model": label, "backtesting_mae": score,
            "actual_mae": np.nanmean(np.abs(gap)), "seconds": time.time() - start,
        })
    table = pd.DataFrame(rows)
    table.insert(2, "chosen", table["backtesting_mae"].eq(
        table["backtesting_mae"].min()
    ).astype(int))
    return table


def main() -> None:
    if sys.argv[1:2] == ["--one"]:
        warnings.filterwarnings("ignore")
        errors(sys.argv[2]).to_csv(sys.argv[3], index=False)
        return
    done = pd.read_csv(FILE) if FILE.exists() else pd.DataFrame({"problem": []})
    every = [name for names in ROUNDS.values() for name in names]
    asked = sys.argv[1:] or [n for n in every if n not in set(done["problem"])]
    RESULTS.mkdir(exist_ok=True)

    def one(name: str) -> pd.DataFrame | None:
        part = RESULTS / f".{name}.csv"
        command = [sys.executable, __file__, "--one", name, str(part)]
        result = subprocess.run(command, capture_output=True, text=True)
        if result.returncode:
            print(f"{name} failed:\n{result.stderr[-1500:]}", flush=True)
            return None
        table = pd.read_csv(part)
        part.unlink()
        print(f"{name}: {table['seconds'].sum():.0f} s", flush=True)
        return table

    # A process each: LightGBM and PyTorch leave memory behind.
    with ThreadPoolExecutor(3) as pool:
        tables = [table for table in pool.map(one, asked) if table is not None]
    done = done.loc[~done["problem"].isin(asked)]
    table = pd.concat([done, *tables], ignore_index=True)
    table["order"] = table["problem"].map(every.index)
    table = table.sort_values("order", kind="stable").drop(columns="order")
    table["chosen"] = table["chosen"].astype(int)
    table.round(4).to_csv(FILE, index=False)
    print(table.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
