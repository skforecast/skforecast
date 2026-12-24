---
name: forecasting-single-series
description: >
  Forecasts a single time series, from the data file to the delivered forecast
  and the error to expect. Covers data preparation, comparing models with
  backtesting, variables whose future is unknown (weather), and training with
  ForecasterRecursive or ForecasterDirect. Use when the user asks to forecast
  one series (demand, sales, traffic), with or without naming a library.
---

# Forecasting a Single Time Series

## When to Use

Use this workflow when you have **one time series** and want to predict its future values.

- **ForecasterRecursive**: Default choice of the two. Uses its own predictions as inputs for multi-step forecasting. Works with any sklearn-compatible regressor.
- **ForecasterDirect**: Trains one model per forecast step. Better when the relationship between lags and target changes across the horizon.

These are the models you train on your data. On a new problem, do not evaluate one alone: compare it with a foundation model (`ForecasterFoundation` with Chronos-3, no training) and a seasonal baseline (`ForecasterEquivalentDate`) on the same folds. See the `choosing-a-forecaster` skill.

### Related skills

- **Prerequisite**: `choosing-a-forecaster` (the first comparison for a new problem, and Recursive or Direct)
- **Prerequisite**: `autocorrelation-and-lag-selection` (pick the `lags` argument from ACF/PACF analysis)
- **Prerequisite**: `feature-engineering` (assemble the rolling, calendar, and exogenous features)
- **Alongside**: `baseline-forecasting` (establish a naive reference to benchmark the model against)
- **Alongside**: `foundation-forecasting` (the pre-trained candidate to compare the trained model with)
- **Next**: `hyperparameter-optimization` (tune the forecaster once a baseline is trained)
- **Next**: `prediction-intervals` (add bootstrap or conformal intervals on top of the point forecasts)

## From the data file to the forecast

Start from this script instead of writing your own evaluation loop: the lags never use
future values, every model is measured on the same dates, and the object you evaluate is
the one you deliver. Then try to beat it: add candidates to the dictionary, statistical
models and functions of your own included (next section).

```python
# pip install skforecast lightgbm chronos-forecasting statsmodels
from inspect import isfunction

import pandas as pd
from lightgbm import LGBMRegressor
from skforecast.foundation import ForecasterFoundation, FoundationModel
from skforecast.model_selection import (
    TimeSeriesFold, backtesting_forecaster, backtesting_foundation, backtesting_stats
)
from skforecast.preprocessing import CalendarFeatures
from skforecast.recursive import (
    ForecasterEquivalentDate, ForecasterRecursive, ForecasterStats
)

day = 24           # values per day: 24 with hourly data, 48 with half-hourly
week = 7 * day
steps = 14 * day   # horizon to forecast
n_folds = 13       # periods to test on: better if they cover a whole year

# 1. Series with a frequency, in the local time of the people behind it
data = pd.read_csv("data.csv", index_col="time", parse_dates=True)  # In UTC
data = data.asfreq("h").tz_convert("America/New_York")
y = data["demand"]
# Only what is known for the future dates. If there is nothing, set `exog = None` here
# and `exog_future = None` in step 4
exog = data[["holiday"]].astype(int)

# 2. Candidates: the model and the variables it uses
candidates = {
    "last week": (ForecasterEquivalentDate(offset=week), None),
    "LightGBM": (
        ForecasterRecursive(
            LGBMRegressor(n_estimators=600, learning_rate=0.03, verbose=-1),
            lags=[1, 2, 3, day, week, 2 * week],
            calendar_features=CalendarFeatures(
                features=["hour", "minute", "day_of_week", "day_of_year"], encoding=None
            ),
        ),
        exog,
    ),
    # Pre-trained. Keep its default context: long hourly series need the history
    "Chronos-3": (ForecasterFoundation(FoundationModel("amazon/chronos-3-small")), exog),
}

# 3. The same dates for all of them, using everything before each one
start = len(y) - n_folds * steps
cv = TimeSeriesFold(
    steps=steps, initial_train_size=start, refit=True, fixed_train_size=False
)


def evaluate(model, exog):
    """Predictions of the test dates, each period with only the data before it."""
    if isfunction(model):
        return pd.concat([
            pd.Series(model(y.iloc[:i], steps), index=y.index[i:i + steps])
            for i in range(start, len(y), steps)
        ])
    options = {"cv": cv, "exog": exog, "metric": "mean_absolute_error"}
    if isinstance(model, ForecasterFoundation):
        results = backtesting_foundation(
            model, series=y, suppress_warnings=True, **options
        )
    elif isinstance(model, ForecasterStats):
        results = backtesting_stats(model, y=y, **options)
    else:
        results = backtesting_forecaster(model, y=y, **options)
    return results[1]["pred"]


predictions = pd.DataFrame(
    {name: evaluate(*candidate) for name, candidate in candidates.items()}
)
errors = predictions.sub(y.loc[predictions.index], axis=0).abs().mean()
print(errors.sort_values())

# 4. Train the best one with all the data, and save its forecast
dates = pd.date_range(y.index[-1], periods=steps + 1, freq=y.index.freq)[1:]
holidays = ["2013-01-01"]  # Those of the period to forecast
exog_future = pd.DataFrame(
    {"holiday": dates.strftime("%Y-%m-%d").isin(holidays).astype(int)}, index=dates
)


def forecast_future(model, exog):
    if isfunction(model):
        return pd.Series(model(y, steps), index=dates)
    model.fit(y, exog=exog)
    forecast = model.predict(steps, exog=None if exog is None else exog_future)
    return forecast["pred"] if isinstance(forecast, pd.DataFrame) else forecast


delivered = [errors.idxmin()]  # With several names, their average
forecast = pd.concat(
    [forecast_future(*candidates[name]) for name in delivered], axis=1
).mean(axis=1)
forecast.tz_convert("UTC").rename_axis("time").rename("forecast").to_csv("forecast.csv")
```

If the dates of the file have no time zone, remove the two `tz_convert`.

Tell the user the backtesting error of the delivered model, and that of the periods most
like the one to forecast (same season, holidays).

## Add your own candidates to the same comparison

You do not need another loop for any of these. Add them to `candidates` before step 3 of
the script, and all of them are measured on the same dates:

```python
from skforecast.stats import Arima, Ets

# ARIMA and ETS, for monthly, quarterly or daily data (m: values per season)
candidates["ARIMA"] = (
    ForecasterStats(Arima(order=None, seasonal_order=None, m=12)), None
)
candidates["ETS"] = (ForecasterStats(Ets(m=12)), None)

# A variable known only until today: each period uses its values before that date
candidates["Chronos-3, past wind"] = (
    ForecasterFoundation(
        FoundationModel("amazon/chronos-3-small", past_only_exog=["wind"])
    ),
    exog.assign(wind=data["wind"]),  # data[["wind"]] if `exog` is None
)


# Any function of yours, or a model of another library: it receives the values before
# the period and returns the next `steps`
def same_month_with_growth(history, steps):
    growth = history.iloc[-12:].mean() / history.iloc[-24:-12].mean()
    return history.iloc[-12:].to_numpy()[:steps] * growth


candidates["last year with growth"] = (same_month_with_growth, None)
```

The average of several models needs no new backtesting. Calculate it after step 3, and
deliver it only if it beats the best of them alone:

```python
average = predictions[["ARIMA", "Chronos-3"]].mean(axis=1)
print((average - y.loc[average.index]).abs().mean())
# If it wins, in step 4: delivered = ["ARIMA", "Chronos-3"]
```

## A variable whose future you do not know (weather, visits)

Never give its observed values to the backtesting: the error looks far better than the
real one. Leave it out first: that is the reference to beat. If it matters, train with the
observed values and predict with the usual ones of those dates, those of past years. You
do not need your own loop to evaluate it. This continues the script above:

```python
# 1. Usual values: the same weeks of last year. Every shift is longer than the
# horizon, so they are known when the forecast is made (add 103, 104 and 105
# weeks if the history has them)
observed = data["temperature"]
all_dates = y.index.append(dates)
usual = pd.concat(
    [observed.reindex(all_dates).shift(k * week) for k in (51, 52, 53)], axis=1
).mean(axis=1)

# 2. One backtesting: observed values to train, usual ones in the test periods.
# With `refit=True` it would also train with the usual ones
values = pd.concat([observed.iloc[:start], usual.loc[y.index[start:]]])
cv_once = TimeSeriesFold(steps=steps, initial_train_size=start, refit=False)
lightgbm = candidates["LightGBM"][0]
for name, exog_test in {
    "without": exog, "with usual values": exog.assign(temperature=values)
}.items():
    metric, _ = backtesting_forecaster(
        lightgbm, y=y, exog=exog_test, cv=cv_once, metric="mean_absolute_error"
    )
    print(name, metric["mean_absolute_error"].iloc[0])

# 3. Only if it wins: the same recipe for the forecast to deliver
lightgbm.fit(y, exog=exog.assign(temperature=observed))
forecast = lightgbm.predict(
    steps, exog=exog_future.assign(temperature=usual.loc[dates])
)
```

Compare it with the errors of the other candidates before you deliver it. In our tests it
lowered the error of LightGBM by 2% and 5%, and it did not help Chronos-3.

## Stop Conditions

Scan before writing code. Each row lists a rule, the symptom when it is broken, and the recovery. Full pitfall catalog: the `troubleshooting-common-errors` skill.

| Rule | Symptom | Recovery |
|------|---------|----------|
| Set the index frequency before fitting | `ValueError: ... must be a DatetimeIndex with frequency` | Call `data = data.asfreq('h')` (or the correct alias) on `y` and `exog`. With pandas 3, daily dates converted from UTC with `tz_convert` lose `'D'`: create them with `freq='24h'` |
| `exog` passed to `predict()` must cover every future step | `exog` length / index error, or the forecast stops short | Slice exog to the full horizon: one row per step, dates matching the forecast |
| Fit with `store_in_sample_residuals=True` before `predict_interval(method='bootstrapping')` | `No in-sample residuals stored` / empty residuals | Refit: `forecaster.fit(y=y_train, store_in_sample_residuals=True)` |
| Split chronologically, never shuffle | Over-optimistic metrics, leakage | Use a time-ordered split (`TimeSeriesFold`); do not random-split |

## Options of ForecasterRecursive

```python
from lightgbm import LGBMRegressor
from skforecast.preprocessing import RollingFeatures
from skforecast.recursive import ForecasterRecursive

forecaster = ForecasterRecursive(
    estimator=LGBMRegressor(random_state=123, verbose=-1),
    lags=24,
    window_features=RollingFeatures(stats=['mean', 'std'], window_sizes=24),
    transformer_y=None,          # e.g., StandardScaler() for scaling
    categorical_features='auto', # Auto-detect and encode non-numeric exog columns
    differentiation=None,        # e.g., 1 for first-order differencing
    dropna_from_series=False,    # True to drop NaN rows; False to keep (NaN-tolerant estimators)
)

# The exog of `predict` must cover the whole horizon
forecaster.fit(y=y_train, exog=exog_train, store_in_sample_residuals=True)
predictions = forecaster.predict(steps=10, exog=exog_test)

# Prediction intervals: 80% here. The default, [0.05, 0.95], is 90%
predictions_interval = forecaster.predict_interval(
    steps=10,
    exog=exog_test,
    interval=[0.1, 0.9],
    method='bootstrapping',      # Needs the residuals stored in `fit`
    n_boot=500,
)
```

## Using ForecasterDirect

```python
from skforecast.direct import ForecasterDirect

# Must specify `steps` at creation: it trains one model per step
forecaster = ForecasterDirect(
    estimator=LGBMRegressor(random_state=123, verbose=-1),
    lags=24,
    steps=10,
    categorical_features='auto',  # Auto-detect and encode non-numeric exog columns
)
forecaster.fit(y=y_train, exog=exog_train)
predictions = forecaster.predict(exog=exog_test)
```

## Common Mistakes

1. **Missing frequency on index**: Always call `data.asfreq('h')` (or `'D'`, `'MS'`, etc.).
2. **NaN in data**: ML forecasters train with NaN in `y`: rows with a NaN target are always dropped, and rows with NaN predictors are kept by default (`dropna_from_series=False`), which needs a NaN-tolerant estimator (LightGBM, XGBoost, CatBoost, HistGradientBoosting, RandomForest). With other estimators use `dropna_from_series=True`, or impute missing values first. `ForecasterStats` raises a `ValueError`: impute first.
3. **Exog not covering forecast horizon**: The exogenous DataFrame for `predict()` must have rows for every future step.
4. **Random train/test split**: Time series must be split chronologically, never shuffled.
5. **Forgetting `store_in_sample_residuals=True`**: Required before calling `predict_interval()` with `method='bootstrapping'` on a standalone forecaster. During backtesting, residuals are computed automatically.
