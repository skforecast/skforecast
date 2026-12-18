---
name: forecasting-single-series
description: >
  Forecasts a single time series using ForecasterRecursive or ForecasterDirect.
  Covers data preparation, model creation, training, prediction, backtesting,
  and prediction intervals. Use when the user needs to predict future values
  of one time series.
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

## Stop Conditions

Scan before writing code. Each row lists a rule, the symptom when it is broken, and the recovery. Full pitfall catalog: the `troubleshooting-common-errors` skill.

| Rule | Symptom | Recovery |
|------|---------|----------|
| Set the index frequency before fitting | `ValueError: ... must be a DatetimeIndex with frequency` | Call `data = data.asfreq('h')` (or the correct alias) on `y` and `exog`. With pandas 3, daily dates converted from UTC with `tz_convert` lose `'D'`: create them with `freq='24h'` |
| `exog` passed to `predict()` must cover every future step | `exog` length / index error, or the forecast stops short | Slice exog to the full horizon: one row per step, dates matching the forecast |
| Fit with `store_in_sample_residuals=True` before `predict_interval(method='bootstrapping')` | `No in-sample residuals stored` / empty residuals | Refit: `forecaster.fit(y=y_train, store_in_sample_residuals=True)` |
| Split chronologically, never shuffle | Over-optimistic metrics, leakage | Use a time-ordered split (`TimeSeriesFold`); do not random-split |

## Complete Workflow

```python
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from skforecast.recursive import ForecasterRecursive
from skforecast.preprocessing import RollingFeatures
from skforecast.model_selection import backtesting_forecaster, TimeSeriesFold

# 1. Load and prepare data (MUST have DatetimeIndex with frequency)
data = pd.read_csv('data.csv', index_col='date', parse_dates=True)
data = data.asfreq('h')  # Set frequency — required

# 2. Train/test split (time-based, never random)
end_train = '2023-01-01'
y_train = data.loc[:end_train, 'target']
y_test = data.loc[end_train:, 'target']

# 3. Create forecaster with optional rolling features
rolling_features = RollingFeatures(
    stats=['mean', 'std'],
    window_sizes=24
)

forecaster = ForecasterRecursive(
    estimator=RandomForestRegressor(n_estimators=100, random_state=123),
    lags=24,
    window_features=rolling_features,
    transformer_y=None,          # e.g., StandardScaler() for scaling
    categorical_features='auto', # Auto-detect and encode non-numeric exog columns
    differentiation=None,        # e.g., 1 for first-order differencing
    dropna_from_series=False,    # True to drop NaN rows; False to keep (NaN-tolerant estimators)
)

# 4. Train
forecaster.fit(y=y_train)

# 5. Predict
predictions = forecaster.predict(steps=10)

# 6. Backtesting (proper evaluation)
cv = TimeSeriesFold(
    steps=10,
    initial_train_size=len(y_train),
    refit=False,
    fixed_train_size=False,
)

metric, predictions_bt = backtesting_forecaster(
    forecaster=forecaster,
    y=data['target'],
    cv=cv,
    metric='mean_absolute_error',
)
print(f"MAE: {metric}")

# 7. Prediction intervals
# Default interval is [0.05, 0.95] (90%). Here [0.1, 0.9] creates an 80% interval.
forecaster.fit(y=y_train, store_in_sample_residuals=True)
predictions_interval = forecaster.predict_interval(
    steps=10,
    interval=[0.1, 0.9],        # 80% prediction interval (quantiles, 0-1 scale)
    method='bootstrapping',
    n_boot=500,
)
```

## With Exogenous Variables

```python
# Exogenous variables must cover the forecast horizon during prediction
forecaster = ForecasterRecursive(
    estimator=RandomForestRegressor(n_estimators=100, random_state=123),
    lags=24,
)
forecaster.fit(y=y_train, exog=exog_train)
predictions = forecaster.predict(steps=10, exog=exog_test)
```

## Using ForecasterDirect

```python
from skforecast.direct import ForecasterDirect

# Must specify `steps` at creation — trains one model per step
forecaster = ForecasterDirect(
    estimator=RandomForestRegressor(n_estimators=100, random_state=123),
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
