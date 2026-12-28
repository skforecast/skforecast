---
name: forecasting-multiple-series
description: >
  Forecasts multiple time series simultaneously using a global model with
  ForecasterRecursiveMultiSeries or ForecasterDirectMultiVariate. Covers data
  formats, encoding, per-series transformers, and multi-series backtesting.
  Use when the user has two or more related time series.
---

# Forecasting Multiple Time Series

## When to Use

- **ForecasterRecursiveMultiSeries**: A single global model learns patterns across many series. Each series is predicted independently but the model shares parameters. Best default of the two.
- **ForecasterDirectMultiVariate**: Uses values from multiple series as input features to predict one target series. Use when series are strongly correlated and influence each other.

These are the models you train on your data. On a new problem, do not evaluate one alone: compare it with a foundation model (`ForecasterFoundation` with Chronos-3, no training) and a seasonal baseline per series (`ForecasterEquivalentDate`) on the same folds. See the `choosing-a-forecaster` skill.

### Related skills

- **Prerequisite**: `choosing-a-forecaster` (the first comparison for a new problem, and MultiSeries or MultiVariate)
- **Alongside**: `foundation-forecasting` (the pre-trained candidate to compare the trained model with)
- **Alongside**: `baseline-forecasting` (one naive baseline per series, with the metric averaged)
- **Prerequisite**: `autocorrelation-and-lag-selection` (analyse representative series to inform the shared `lags` argument)
- **Prerequisite**: `feature-engineering` (build per-series exogenous and rolling features)
- **Next**: `hyperparameter-optimization` (tune the global model across series)
- **Next**: `prediction-intervals` (add intervals to the multi-series forecasts)

## From the data file to the forecast

Start from this script instead of writing your own evaluation loop: every model is
measured on the same dates, and the object you evaluate is the one you deliver. Then try
to beat it: add candidates to the dictionary, functions of your own included.

```python
# pip install skforecast lightgbm chronos-forecasting
from inspect import isfunction

import pandas as pd
from lightgbm import LGBMRegressor
from skforecast.foundation import ForecasterFoundation, FoundationModel
from skforecast.model_selection import (
    TimeSeriesFold, backtesting_forecaster, backtesting_forecaster_multiseries,
    backtesting_foundation
)
from skforecast.preprocessing import CalendarFeatures
from skforecast.recursive import (
    ForecasterEquivalentDate, ForecasterRecursiveMultiSeries
)

season = 7     # values per season: 7 with daily data, 24 or 168 with hourly
steps = 28     # horizon to forecast
n_folds = 6    # periods to test on: better if they cover a whole year

# 1. One column per series, with a frequency
data = pd.read_csv("data.csv", parse_dates=["date"])  # One row per date and product
series = data.pivot(index="date", columns="product", values="units").asfreq("D")
series.columns = series.columns.astype(str)

# 2. Candidates. Variables known for the future dates (holidays): pass them as `exog`
# to the backtesting, `fit` and `predict` of the two forecasters
candidates = {
    "last week": ForecasterEquivalentDate(offset=season),
    "LightGBM": ForecasterRecursiveMultiSeries(
        LGBMRegressor(n_estimators=600, learning_rate=0.03, verbose=-1),
        lags=[1, 2, 3, season, 2 * season],
        calendar_features=CalendarFeatures(
            features=["day_of_week", "day_of_year"], encoding=None
        ),
    ),
    "Chronos-3": ForecasterFoundation(FoundationModel("amazon/chronos-3-small")),
}


# A function of yours, or a model of another library: it receives the values before the
# period and returns the next `steps`, with one column per series
def mean_of_4_seasons(history, steps):
    last = history.iloc[-4 * season:].to_numpy()
    profile = last.reshape(4, season, -1).mean(axis=0)
    return profile[[step % season for step in range(steps)]]


candidates["mean of 4 weeks"] = mean_of_4_seasons

# 3. The same dates for all of them, using everything before each one
start = len(series) - n_folds * steps
cv = TimeSeriesFold(
    steps=steps, initial_train_size=start, refit=True, fixed_train_size=False
)


def evaluate(model):
    """Predictions of the test dates, one column per series."""
    options = {"cv": cv, "metric": "mean_absolute_error", "show_progress": False}
    if isfunction(model):
        return pd.concat([
            pd.DataFrame(
                model(series.iloc[:i], steps),
                index=series.index[i:i + steps], columns=series.columns,
            )
            for i in range(start, len(series), steps)
        ])
    if isinstance(model, ForecasterEquivalentDate):
        return pd.DataFrame({
            name: backtesting_forecaster(model, y=series[name], **options)[1]["pred"]
            for name in series
        })
    if isinstance(model, ForecasterFoundation):
        results = backtesting_foundation(
            model, series=series, suppress_warnings=True, **options
        )
    else:
        results = backtesting_forecaster_multiseries(model, series=series, **options)
    return results[1].pivot(columns="level", values="pred")[series.columns]


predictions = {name: evaluate(model) for name, model in candidates.items()}
errors = pd.Series({
    name: (values - series.loc[values.index]).abs().mean().mean()
    for name, values in predictions.items()
})
print(errors.sort_values())
# The average of two models needs no new backtesting: average their `predictions`

# 4. Train the best one with all the data, and save its forecast
best = candidates[errors.idxmin()]
dates = pd.date_range(series.index[-1], periods=steps + 1, freq=series.index.freq)[1:]
if isfunction(best):
    forecast = pd.DataFrame(best(series, steps), index=dates, columns=series.columns)
elif isinstance(best, ForecasterEquivalentDate):
    forecast = pd.DataFrame(index=dates)
    for name in series:
        best.fit(series[name])
        forecast[name] = best.predict(steps)
else:
    best.fit(series)
    forecast = best.predict(steps).pivot(columns="level", values="pred")
forecast = forecast.rename_axis("date").reset_index().melt(
    id_vars="date", var_name="product", value_name="forecast"
)
forecast.to_csv("forecast.csv", index=False)
```

Tell the user the backtesting error of the delivered model, and that of the periods most
like the one to forecast (same season, holidays).

## Stop Conditions

Scan before writing code. Each row lists a rule, the symptom when it is broken, and the recovery. Full pitfall catalog: the `troubleshooting-common-errors` skill.

| Rule | Symptom | Recovery |
|------|---------|----------|
| Use `backtesting_forecaster_multiseries` and the `*_multiseries` search functions | `backtesting_forecaster` / `grid_search_forecaster` raises on a multi-series forecaster | Call the `_multiseries` variant with `series=` instead of `y=` |
| `ForecasterDirectMultiVariate` defaults to `transformer_series=StandardScaler()` | Series are scaled unexpectedly (other forecasters default to `None`) | Pass `transformer_series=None` explicitly if you do not want scaling |
| `exog` and `series` formats can be combined (wide, long or dict); a dict or long `exog` is matched to the series by name | `MissingExogWarning` about series without exog, whose exog values are NaN | Use the series names as the keys of the exog dict (or the series IDs of a long exog). A wide exog is shared by all series and aligned with each one by date |
| Regressors with native categorical support need `encoding='ordinal_category'` | Categoricals silently encoded as plain ordinals, degrading the model | Set `encoding='ordinal_category'` for LightGBM / CatBoost / XGBoost / HistGBR, passed directly to the forecaster (inside a scikit-learn `Pipeline` native categorical features are not configured) |

## Data Formats

ForecasterRecursiveMultiSeries accepts three input formats:

1. **Wide DataFrame**: columns are series, index is datetime:
   ```python
   #            series_1  series_2  series_3
   # 2020-01-01     1.0       2.5       3.1
   # 2020-01-02     1.2       2.3       3.4
   ```

2. **Dictionary**: `{series_id: pd.Series}`:
   ```python
   {'series_1': pd.Series([1.0, 1.2, ...]), 'series_2': pd.Series([2.5, 2.3, ...])}
   ```

3. **Long DataFrame**: MultiIndex with the series ID (first level) and the date (second level, a `DatetimeIndex` with frequency):
   ```python
   #                       value
   # series_id datetime
   # series_1  2020-01-01    1.0
   #           2020-01-02    1.2
   ```

Each series of a long DataFrame takes its frequency from the dates level. `reshape_series_wide_to_long()` sets it, but a MultiIndex created with `set_index` has none, and `fit`, backtesting and the searches raise a `ValueError` that starts with "If `series` is a dictionary" and ends with "Found series with no frequency or step", although `series` is a DataFrame. Two ways out:

```python
series = df.set_index(['series_id', 'date'])

# Keep the long format: set the frequency in the dates level. Only if the
# rows of each series are sorted by date and no series has missing dates
series.index = series.index.set_levels(
    pd.DatetimeIndex(series.index.levels[1], freq='D'), level=1
)

# Otherwise, convert to a dictionary (the dates are sorted and the missing
# ones are added as NaN)
series = reshape_series_long_to_dict(series, freq='D')
```

## Complete Workflow

```python
import pandas as pd
from lightgbm import LGBMRegressor
from skforecast.recursive import ForecasterRecursiveMultiSeries
from skforecast.model_selection import backtesting_forecaster_multiseries, TimeSeriesFold

# 1. Load data as wide DataFrame (columns = series)
series = pd.read_csv('data.csv', index_col='date', parse_dates=True)
series = series.asfreq('D')

# 2. Create forecaster
forecaster = ForecasterRecursiveMultiSeries(
    estimator=LGBMRegressor(n_estimators=200, random_state=123),
    lags=24,
    encoding='ordinal',       # 'ordinal', 'ordinal_category', 'onehot', or None
    transformer_series=None,  # Apply same transformer to all series
    # Per-series options (dict):
    # transformer_series={'series_1': StandardScaler(), 'series_2': MinMaxScaler()},
    # weight_func={'series_1': custom_weights_fn, '_default': None},
    # differentiation={'series_1': 1, 'series_2': None},
    categorical_features='auto',  # Auto-detect and encode non-numeric exog columns
    differentiation=None,
    dropna_from_series=False,     # True to drop NaN rows; False to keep (NaN-tolerant estimators)
)

# 3. Train
forecaster.fit(series=series)

# 4. Predict all series
predictions = forecaster.predict(steps=10)

# 5. Predict specific series only
predictions = forecaster.predict(steps=10, levels=['series_1', 'series_2'])

# 6. Backtesting (multi-series)
cv = TimeSeriesFold(
    steps=10,
    initial_train_size=len(series) - 100,
    refit=False,
)

metric, predictions_bt = backtesting_forecaster_multiseries(
    forecaster=forecaster,
    series=series,
    cv=cv,
    metric='mean_absolute_error',
    levels=None,  # Evaluate all series
)
print(metric)  # Shows per-series and aggregated metrics
```

## With Exogenous Variables

```python
# Exog can also be wide DataFrame, long DataFrame, or dict
forecaster.fit(series=series, exog=exog_df)
predictions = forecaster.predict(steps=10, exog=exog_test)
```

## ForecasterDirectMultiVariate

```python
from skforecast.direct import ForecasterDirectMultiVariate

# Predicts ONE target series using lags from ALL series as features
# Note: transformer_series defaults to StandardScaler() (unlike other forecasters)
forecaster = ForecasterDirectMultiVariate(
    level='target_series',    # Name of the series to predict
    steps=10,
    estimator=LGBMRegressor(n_estimators=100, random_state=123),
    lags=24,                  # Or dict: {'series_a': 12, 'series_b': 24}
    transformer_series=StandardScaler(),  # Default — set None to disable scaling
    categorical_features='auto',  # Auto-detect and encode non-numeric exog columns
    dropna_from_series=False,     # True to drop NaN rows; False to keep (NaN-tolerant estimators)
)
forecaster.fit(series=series_df)
predictions = forecaster.predict()
```

## Data Reshaping Utilities

```python
from skforecast.preprocessing import (
    reshape_series_wide_to_long,
    reshape_series_long_to_dict,
    reshape_exog_long_to_dict,
    reshape_series_exog_dict_to_long,
)

# Wide → Long
series_long = reshape_series_wide_to_long(series_wide)

# Long → Dict (freq is required)
series_dict = reshape_series_long_to_dict(series_long, freq='D')
exog_dict = reshape_exog_long_to_dict(exog_long, freq='D')
```

## Common Mistakes

1. **Mismatched series lengths**: No setting is needed. ForecasterRecursiveMultiSeries leaves out the NaN at the start and at the end of each series. `dropna_from_series` only matters for NaN inside a series: `True` drops the rows with NaN predictors, `False` (default) keeps them for NaN-tolerant estimators.
2. **Wrong encoding for categorical regressor**: Use `encoding='ordinal_category'` with regressors that natively handle categoricals (LightGBM, CatBoost), passed directly to the forecaster, not inside a scikit-learn `Pipeline`.
3. **Exog keys not matching the series names**: Any exog format (wide, long or dict) can be combined with any series format. A wide exog is shared by all series and aligned with each one by date; a dict or long exog must use the series names as keys, otherwise those series get NaN exog values (`MissingExogWarning`). With a `RangeIndex`, the `exog` of `predict` must not start before the first step predicted (`ValueError`): its index has to continue the one of the series, not start again at 0.
4. **Forgetting `levels` parameter**: By default `predict()` forecasts all series. Use `levels` to limit predictions.
5. **Unexpected scaling in ForecasterDirectMultiVariate**: `transformer_series` defaults to `StandardScaler()`, unlike other forecasters that default to `None`. Set `transformer_series=None` explicitly if you don't want automatic scaling.
6. **Comparing search candidates on different points**: with series of different length, a candidate with more lags does not predict the short series in the first folds. The column `n_evaluated` of the backtesting metrics and of the `*_multiseries` search results counts the points in each metric; when it differs between candidates, the search warns (`MissingValuesWarning`). Pass in `levels` the series that every candidate predicts in every fold to compare them on the same points (see the `hyperparameter-optimization` skill).
