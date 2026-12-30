---
name: troubleshooting-common-errors
description: >
  Diagnoses and fixes common errors when using skforecast, especially mistakes
  frequently made by LLMs generating skforecast code. Covers deprecated imports,
  wrong function names, missing parameters, and data format issues.
  Use when generated code produces errors or unexpected results.
---

# Troubleshooting Common Errors

## When to Use

Use this skill when generated skforecast code raises an error, produces unexpected
results, or uses an import path, class name or function that no longer exists. It is
the full pitfall catalog; the highest-risk skills also carry a focused
`## Stop Conditions` table that points back here.

### Related skills

- **Alongside**: every skill — this is the canonical pitfall catalog their `## Stop Conditions` tables point back to
- **Related**: `complete-api-reference` (confirm the exact signature before assuming a bug)
- **Related**: `choosing-a-forecaster` (many errors come from using the wrong forecaster for the data shape)

## Deprecated Import Paths

The most frequent LLM error. Old import paths no longer exist.

| Wrong (Deprecated) | Correct (v0.14.0+) |
|-------|---------|
| `from skforecast.ForecasterAutoreg import ForecasterAutoreg` | `from skforecast.recursive import ForecasterRecursive` |
| `from skforecast.ForecasterAutoregMultiSeries import ForecasterAutoregMultiSeries` | `from skforecast.recursive import ForecasterRecursiveMultiSeries` |
| `from skforecast.ForecasterAutoregDirect import ForecasterAutoregDirect` | `from skforecast.direct import ForecasterDirect` |
| `from skforecast.ForecasterAutoregMultiVariate import ForecasterAutoregMultiVariate` | `from skforecast.direct import ForecasterDirectMultiVariate` |
| `from skforecast.model_selection_multiseries import backtesting_forecaster_multiseries` | `from skforecast.model_selection import backtesting_forecaster_multiseries` |

## Wrong Class/Function Names

| Wrong | Correct |
|-------|---------|
| `ForecasterAutoreg` | `ForecasterRecursive` |
| `ForecasterAutoregMultiSeries` | `ForecasterRecursiveMultiSeries` |
| `ForecasterAutoregDirect` | `ForecasterDirect` |
| `ForecasterAutoregMultiVariate` | `ForecasterDirectMultiVariate` |
| `ForecasterSarimax` | `ForecasterStats(estimator=Sarimax(...))` |

## Removed Arguments

| Removed (v0.22.0+) | Replacement |
|---------------------|-------------|
| `regressor=...` | `estimator=...` (in all Forecasters) |

## Categorical Exogenous Variables

```python
# ❌ WRONG: setting categorical features directly on the estimator
forecaster = ForecasterRecursive(
    estimator=LGBMRegressor(categorical_feature=[0, 1]),
    lags=24,
)

# ✅ CORRECT: use categorical_features parameter on the forecaster
forecaster = ForecasterRecursive(
    estimator=LGBMRegressor(),
    lags=24,
    categorical_features='auto',  # or ['col_name_1', 'col_name_2']
)
```

## Data Issues

### "ValueError: The index of the series must be a DatetimeIndex with frequency"

```python
# Fix: set the frequency
data = data.asfreq('h')       # Hourly
data = data.asfreq('D')       # Daily
data = data.asfreq('MS')      # Monthly start
data = data.asfreq('QS')      # Quarterly start
```

With pandas 3, `tz_convert` drops calendar frequencies (`'D'`, `'W'`, `'MS'`), so an index created in UTC and converted to a local time zone arrives without frequency, and `pd.DatetimeIndex(idx, freq='D')` fails if it crosses a daylight saving time change:

```python
# ❌ pandas 3: idx.freq is None
idx = pd.date_range('2021-02-15', periods=90, freq='D', tz='UTC').tz_convert('Europe/Madrid')

# ✅ Same dates, frequency kept and same results with pandas 2 and 3
idx = pd.date_range('2021-02-15', periods=90, freq='24h', tz='UTC').tz_convert('Europe/Madrid')
# Weekly: freq='168h'. Dates at local midnight: build the index in local time or use .asfreq('D')

# ✅ Existing data with such an index: data.asfreq('D') would turn the values after a
# daylight saving time change into NaN, and with pandas 2 data.asfreq('24h') keeps 'D'
data.index.freq = '24h'
```

### "ValueError: ... the index of `exog` must be aligned with the index of `y`" with identical dates

With pandas 2, indexes with different resolutions (`datetime64[ns]` and `datetime64[us]`, the pandas 3 default for parsed dates) are not considered equal. Give both the same resolution:

```python
exog.index = exog.index.as_unit('ns')
```

With pandas 3 they are accepted, and outputs keep the resolution of the input: `pd.testing.assert_index_equal` fails between `[us]` and `[ns]` indexes even if the dates are the same.

### "ValueError: Input X contains NaN" in `fit`, or "ValueError: `y` has missing values."

The series has missing values.

- ML forecasters drop the rows with a NaN target and, by default, keep the
  rows with NaN predictors: an estimator that does not accept NaN (linear
  models, SVR, KNN...) fails in `fit` with scikit-learn's
  `Input X contains NaN`. Any of the three fixes works.
- `ForecasterStats` raises `` `y` has missing values. `` and `ForecasterRnn`
  `series '<name>' has missing values.`: only Fix 3 applies.

```python
# Fix 1: an estimator that accepts NaN (rows with NaN predictors are kept)
forecaster = ForecasterRecursive(
    estimator=LGBMRegressor(verbose=-1),  # LightGBM handles NaN natively
    lags=14,
    dropna_from_series=False,  # Default
)
forecaster.fit(y=data['target'], suppress_warnings=True)

# Fix 2: any estimator, dropping the rows with NaN predictors
forecaster = ForecasterRecursive(
    estimator=Ridge(),
    lags=14,
    dropna_from_series=True,
)

# Fix 3: impute missing values before fitting
data = data.ffill()                      # Forward fill
data = data.interpolate(method='linear') # Linear interpolation
```

### "ValueError: Input X contains NaN" when predicting or backtesting

A predictor has a missing value when predicting and the estimator does not
accept them. Usually a gap in `exog` in the forecast horizon, or in the last
window.

- Linear models of scikit-learn (`LinearRegression`, `Ridge`, `Lasso`...):
  `Input X contains NaN in the predictors ['x'] ... at step 6 (2020-04-05)`,
  with the predictor, the step, the date and, in
  `ForecasterRecursiveMultiSeries`, the series.
- Other estimators that reject NaN (SVR, KNN...): scikit-learn's own
  `Input X contains NaN.`, without those details.

If the predictor is `_level_skforecast`, the NaN is not in the data: a series
not seen during training gets NaN with an ordinal encoding. Predict it with
`encoding='onehot'` or `encoding=None`, or with an estimator that accepts NaN.

```python
# Fix 1: fill the gaps of exog before predicting or backtesting
exog = exog.interpolate(method='linear')

# Fix 2: use an estimator that accepts missing values
forecaster = ForecasterRecursive(
    estimator=HistGradientBoostingRegressor(),  # or LGBMRegressor(verbose=-1)
    lags=14,
)
```

With `differentiation`, any estimator (also HistGradientBoostingRegressor)
raises `The series (or last_window) has missing values (NaN) at [...]` when
one of the last `differentiation` values of the series or of `last_window` is
missing: the predictions are reverted to the original scale from them, so all
of them would be NaN. Fill that value (an estimator that accepts NaN does not
help).

Backtesting does not raise these errors: the dates that cannot be predicted
get NaN predictions, so a missing value that only affects the discarded steps
of the `gap` does not matter. If NaN predictions reach the scored dates:

- `backtesting_forecaster` (one series) raises
  `N backtesting predictions are NaN at dates with observed values ...`,
  with the first date, the likely causes and the remedy (same fixes as above).
- `backtesting_forecaster_multiseries` leaves them out of the metrics with a
  `MissingValuesWarning` that gives their number per series. Read it: the
  metrics use fewer values than predicted.

### "ValueError: exog must have the same index as y" / "exog does not cover forecast horizon"

```python
# Fix: exog for prediction must cover ALL future steps
# If predicting 10 steps ahead, exog_test must have at least 10 rows
# with dates matching the expected forecast dates
exog_test = exog.loc[forecast_start:forecast_end]
predictions = forecaster.predict(steps=10, exog=exog_test)
```

### "ValueError: `exog` has values before the first step predicted"

`ForecasterRecursiveMultiSeries` with series of `RangeIndex`. It aligns the
`exog` of the prediction methods with the predictions by the labels of its
index, not by position, so an `exog` whose index was reset (it starts at 0)
would use the values of other steps. With a `DatetimeIndex` the dates are
unambiguous and an `exog` that includes the training period is accepted.

```python
# Series trained with index 0..99: the first step predicted is 100
# Fix 1: exog includes previous values, select from the first step
predictions = forecaster.predict(steps=10, exog=exog.loc[100:])

# Fix 2: the index of exog was reset (0, 1, 2...), make it follow the series
exog_test.index = pd.RangeIndex(start=100, stop=100 + len(exog_test))
predictions = forecaster.predict(steps=10, exog=exog_test)
```

## Wrong Backtesting Function

Every function of `model_selection` raises a `TypeError` that names the one to use, for example: `` `backtesting_forecaster` does not accept a `ForecasterStats`. Use `backtesting_stats` instead. ``

```python
# ❌ WRONG: using backtesting_forecaster with ForecasterStats
from skforecast.model_selection import backtesting_forecaster
backtesting_forecaster(forecaster=forecaster_stats, y=y, cv=cv, metric=metric)  # Error!

# ✅ CORRECT: use backtesting_stats for statistical models
from skforecast.model_selection import backtesting_stats
backtesting_stats(forecaster=forecaster_stats, y=y, cv=cv, metric=metric)

# ❌ WRONG: using backtesting_forecaster with ForecasterRecursiveMultiSeries
backtesting_forecaster(forecaster=forecaster_multi, y=y, cv=cv, metric=metric)  # Error!

# ✅ CORRECT: use backtesting_forecaster_multiseries
from skforecast.model_selection import backtesting_forecaster_multiseries
backtesting_forecaster_multiseries(
    forecaster=forecaster_multi, series=series, cv=cv, metric=metric
)
```

## Wrong Search Function

The searches raise the same `TypeError` before evaluating any candidate. When the forecaster has no search of that kind, it names the ones it has: `` `bayesian_search_forecaster` does not accept a `ForecasterStats`, and `ForecasterStats` has no bayesian search. Use `grid_search_stats` or `random_search_stats` instead. ``

```python
# ❌ WRONG: grid_search_forecaster with ForecasterStats
grid_search_forecaster(forecaster=forecaster_stats, y=y, cv=cv, param_grid=param_grid)

# ✅ CORRECT: grid_search_stats for statistical models
from skforecast.model_selection import grid_search_stats
grid_search_stats(forecaster=forecaster_stats, y=y, cv=cv, param_grid=param_grid)

# ❌ WRONG: grid_search_forecaster with ForecasterEquivalentDate
grid_search_forecaster(forecaster=forecaster_baseline, y=y, cv=cv, param_grid=param_grid)

# ✅ CORRECT: grid_search_equivalent_date for baselines (offset/n_offsets are coupled;
#            agg_func is also searchable; pass a list of dicts to test explicit
#            configs, optional 'alias' label)
from skforecast.model_selection import grid_search_equivalent_date
grid_search_equivalent_date(
    forecaster=forecaster_baseline, y=y, cv=cv,
    param_grid=[{'offset': 1, 'n_offsets': 7}, {'offset': 7, 'n_offsets': 2}],
    metric='mean_absolute_error',
)

# ❌ WRONG: grid_search_forecaster with ForecasterRecursiveMultiSeries
grid_search_forecaster(forecaster=forecaster_multi, y=y, cv=cv, param_grid=param_grid)

# ✅ CORRECT: grid_search_forecaster_multiseries
from skforecast.model_selection import grid_search_forecaster_multiseries
grid_search_forecaster_multiseries(
    forecaster=forecaster_multi, series=series, cv=cv, param_grid=param_grid
)

# ❌ WRONG: bayesian_search_forecaster with ForecasterFoundation
bayesian_search_forecaster(forecaster=forecaster_foundation, y=y, cv=cv, search_space=search_space)

# ✅ CORRECT: bayesian_search_foundation (TimeSeriesFold only, no 'lags' in search_space)
from skforecast.model_selection import bayesian_search_foundation
bayesian_search_foundation(
    forecaster=forecaster_foundation, series=series, cv=cv,
    search_space=lambda trial: {
        'context_length': trial.suggest_categorical('context_length', [512, 2048])
    },
    metric='mean_absolute_error',
)
```

## Search Without Valid Candidates

### "ValueError: None of the ... could be evaluated" / "ValueError: The metric ... is NaN in the ... evaluated"

A hyperparameter search raises a `ValueError` when no candidate gives a valid result:

- "None of the N candidates (or trials) could be evaluated": the message includes the first error. Fix that one, usually an invalid value in the grid or an `initial_train_size` too small for the lags.
- "The metric 'x' is NaN": the first metric cannot rank the candidates. With `mean_absolute_scaled_error` or `root_mean_squared_scaled_error`, the series is constant before the forecast origin.

```python
# Fix for a NaN metric: rank the candidates with a metric that is not scaled
results = grid_search_forecaster(
    ..., metric=['mean_absolute_error', 'mean_absolute_scaled_error']
)
```

## Prediction Interval Errors

### "No in-sample residuals stored"

```python
# ❌ WRONG: fit without residuals, then call predict_interval
forecaster.fit(y=y_train)
forecaster.predict_interval(steps=10, method='bootstrapping')

# ✅ CORRECT: store residuals during fit
forecaster.fit(y=y_train, store_in_sample_residuals=True)
forecaster.predict_interval(steps=10, method='bootstrapping')
```

### Wrong interval method for a forecaster

| Forecaster | Supported Methods |
|------------|-------------------|
| `ForecasterRecursive` | `'bootstrapping'`, `'conformal'` |
| `ForecasterDirect` | `'bootstrapping'`, `'conformal'` |
| `ForecasterRecursiveMultiSeries` | `'bootstrapping'`, `'conformal'` (default: `'conformal'`) |
| `ForecasterDirectMultiVariate` | `'bootstrapping'`, `'conformal'` (default: `'conformal'`) |
| `ForecasterEquivalentDate` | `'conformal'` only |
| `ForecasterRnn` | `'conformal'` only |
| `ForecasterStats` | Built-in (uses `alpha` or `interval` parameter, no `method`) |
| `ForecasterRecursiveClassifier` | Not available — use `predict_proba()` |

## ETS Model API Confusion

```python
# ❌ WRONG (deprecated Ets API)
ets_model = Ets(error='add', trend='add', seasonal='add', seasonal_periods=12)

# ✅ CORRECT (current API)
ets_model = Ets(model='AAA', m=12)
# Model string: 1st char=Error, 2nd=Trend, 3rd=Seasonal
# A=Additive, M=Multiplicative, N=None. Automatic selection only as model='ZZZ'
# (partial specs like 'ZZN' raise an error: use 'ZZZ' with seasonal=False, trend=...)
```

## Function Mapping Reference

| Task | Single Series | Multi-Series | Statistical |
|------|--------------|-------------|-------------|
| **Backtesting** | `backtesting_forecaster` | `backtesting_forecaster_multiseries` | `backtesting_stats` |
| **Grid Search** | `grid_search_forecaster` | `grid_search_forecaster_multiseries` | `grid_search_stats` |
| **Random Search** | `random_search_forecaster` | `random_search_forecaster_multiseries` | `random_search_stats` |
| **Bayesian Search** | `bayesian_search_forecaster` | `bayesian_search_forecaster_multiseries` | N/A |
| **Feature Selection** | `select_features` | `select_features_multiseries` | N/A |

## Loading Serialized Forecasters from Older Versions

Forecasters saved (pickled/joblib) with older skforecast versions may fail to load or behave unexpectedly after upgrading. Internal attributes, class structures, and default values change between releases.

```python
# ❌ Common error when loading a forecaster saved with an older version
from skforecast.utils import save_forecaster, load_forecaster
forecaster = load_forecaster('forecaster_v0.13.pkl')
# AttributeError: 'ForecasterRecursive' object has no attribute 'new_attribute'
# or: ModuleNotFoundError: No module named 'skforecast.ForecasterAutoreg'

# ✅ CORRECT: retrain the forecaster with the current version
forecaster = ForecasterRecursive(
    estimator=LGBMRegressor(),
    lags=24,
)
forecaster.fit(y=y_train)
save_forecaster(forecaster, file_name='forecaster_v0.28.joblib')
```

Loading a file saved with `joblib`, `pickle` or `cloudpickle` runs code stored in it: only load files whose source you trust. `backend='skops'` is safer, since it does not run code stored in the file, but the estimator libraries do not check their internal data, so only load files from sources you trust, also with skops.

Forecasters trained with a `DatetimeIndex` and saved with pandas 3 using `joblib`, `pickle` or `cloudpickle` cannot be loaded with pandas 2 (an empty `AssertionError`, with a note from `load_forecaster`); files saved with pandas 2 load with pandas 3, but with those backends pandas 2 stores some time zones as `pytz` objects (named zones such as `'Europe/Madrid'`, and dates with a time zone read from Arrow or Parquet), and the pandas 3 environment needs `pip install pytz` (otherwise `ModuleNotFoundError: No module named 'pytz'`, with a note from `load_forecaster`). To share a forecaster between pandas 2.3 and pandas 3, save it with `backend='skops'` and load it with `load_forecaster(file_name, trusted=True)`, which trusts the types of a skforecast forecaster with both versions (a list of type names may not, because the names of the pandas types depend on the version that saved the file). `ForecasterStats`, `ForecasterFoundation` and `ForecasterRnn` do not support `'skops'`: create and fit them again.

**Best practices:**
- Always retrain and re-save forecasters after upgrading skforecast.
- Store training code (not just the serialized object) so models can be reproduced.
- Pin skforecast version in `requirements.txt` for production deployments.
