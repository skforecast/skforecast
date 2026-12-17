# Rolling Features — Statistics Reference

## Contents

- RollingFeatures constructor
- Available statistics
- Feature name generation
- Window behavior
- Configuration patterns
- `min_periods` parameter
- `fillna` parameter
- Forecaster compatibility
- How the forecaster uses `window_features`
- Custom window feature classes (protocol)
- Feature selection interaction

## RollingFeatures Constructor

```python
from skforecast.preprocessing import RollingFeatures

rolling = RollingFeatures(
    stats,                           # str | list[str] (required)
    window_sizes,                    # int | list[int] (required)
    min_periods=None,                # int | list[int] | None — defaults to window_sizes
    features_names=None,             # list[str] | None — auto-generated if None
    fillna=None,                     # str | float | None — fill NaN in transform_batch
    kwargs_stats=                    # dict | None — extra args per statistic
        {'ewm': {'alpha': 0.3}},     # default
)
```

## Available Statistics

| Statistic | String | Description | Requires `kwargs_stats` |
|-----------|--------|-------------|:-:|
| Mean | `'mean'` | Arithmetic mean of the window | — |
| Std deviation | `'std'` | Standard deviation of the window | — |
| Minimum | `'min'` | Minimum value in the window | — |
| Maximum | `'max'` | Maximum value in the window | — |
| Sum | `'sum'` | Sum of values in the window | — |
| Median | `'median'` | Median value in the window | — |
| Min/Max ratio | `'ratio_min_max'` | `min / max` of the window | — |
| Coef. variation | `'coef_variation'` | `std / mean` of the window | — |
| Exp. weighted mean | `'ewm'` | Exponentially weighted mean | ✓ `{'ewm': {'alpha': ...}}` |

## Feature Name Generation

Default names follow the pattern: `roll_{stat}_{window_size}`

| Stats | Window | Generated name |
|-------|--------|---------------|
| `'mean'` | `7` | `roll_mean_7` |
| `'std'` | `14` | `roll_std_14` |
| `'ewm'` | `7` (alpha=0.3) | `roll_ewm_7_alpha_0.3` |

Override with custom names:

```python
rolling = RollingFeatures(
    stats=['mean', 'std'],
    window_sizes=[7, 14],
    features_names=['weekly_avg', 'biweekly_std'],
)
```

## Window Behavior

Rolling windows use `closed='left'` and `center=False` to avoid data leakage.
The last point in the window is **excluded** from calculations:

```
Window size = 3, calculating for time t:
Uses values: [t-3, t-2, t-1]  (NOT t itself)
```

## Configuration Patterns

### Same window for all stats

```python
rolling = RollingFeatures(
    stats=['mean', 'std', 'min', 'max'],
    window_sizes=7,                   # int → applied to all 4 stats
)
# Features: roll_mean_7, roll_std_7, roll_min_7, roll_max_7
```

### Different windows per stat

```python
rolling = RollingFeatures(
    stats=['mean', 'std', 'min', 'max'],
    window_sizes=[7, 7, 14, 14],      # list → must match length of stats
)
# Features: roll_mean_7, roll_std_7, roll_min_14, roll_max_14
```

### Repeated stats with different windows

```python
rolling = RollingFeatures(
    stats=['mean', 'mean', 'std', 'std'],
    window_sizes=[7, 30, 7, 30],
)
# Features: roll_mean_7, roll_mean_30, roll_std_7, roll_std_30
```

### Multiple RollingFeatures objects

```python
rolling_short = RollingFeatures(stats=['mean', 'std'], window_sizes=7)
rolling_long = RollingFeatures(stats=['mean', 'std'], window_sizes=30)

forecaster = ForecasterRecursive(
    estimator=LGBMRegressor(),
    lags=24,
    window_features=[rolling_short, rolling_long],  # list of RollingFeatures
)
```

### Exponentially weighted mean

```python
rolling = RollingFeatures(
    stats=['ewm'],
    window_sizes=7,
    kwargs_stats={'ewm': {'alpha': 0.3}},
)
# Feature: roll_ewm_7_alpha_0.3

# Multiple ewm with different alphas (use separate objects)
ewm_fast = RollingFeatures(stats=['ewm'], window_sizes=7, kwargs_stats={'ewm': {'alpha': 0.5}})
ewm_slow = RollingFeatures(stats=['ewm'], window_sizes=7, kwargs_stats={'ewm': {'alpha': 0.1}})

forecaster = ForecasterRecursive(
    estimator=LGBMRegressor(),
    lags=24,
    window_features=[ewm_fast, ewm_slow],
)
```

## min_periods Parameter

Controls the minimum number of observations required to compute a statistic.

```python
# Default: min_periods = window_sizes (requires full window)
rolling = RollingFeatures(stats=['mean'], window_sizes=7)
# Equivalent to: min_periods=7 → first 6 values are NaN

# Allow partial windows
rolling = RollingFeatures(stats=['mean'], window_sizes=7, min_periods=1)
# min_periods=1 → computes mean even with 1 observation
```

## fillna Parameter

Used only in `transform_batch()` method (not in recursive prediction):

| Value | Behavior |
|-------|----------|
| `None` | No filling (NaN remains) |
| `'mean'` | Fill with mean of the feature |
| `'median'` | Fill with median of the feature |
| `'ffill'` | Forward fill |
| `'bfill'` | Backward fill |
| `float` | Fill with specific value (e.g., `0.0`) |

## Forecaster Compatibility

| Forecaster | `window_features` supported | Notes |
|------------|:--:|-------|
| ForecasterRecursive | ✓ | |
| ForecasterDirect | ✓ | |
| ForecasterRecursiveMultiSeries | ✓ | Same instance applied independently per series |
| ForecasterDirectMultiVariate | ✓ | Same instance applied independently per input series |
| ForecasterRecursiveClassifier | ✓ | Use `RollingFeaturesClassification` (not `RollingFeatures`) |
| ForecasterRnn | — | |
| ForecasterStats | — | |
| ForecasterEquivalentDate | — | |
| ForecasterFoundation | — | |

## How the forecaster uses `window_features`

When the forecaster builds the training matrix, it calls `wf.transform_batch(y)` on each instance once. The returned DataFrame is appended to the lag matrix as additional predictors. At prediction time, the forecaster calls `wf.transform(...)` (numpy fast path) for each step with the last `window_size` values of the running history (see below), which can be more than the window the instance needs.

**Effective `window_size`:**

```
window_size = max(max_lag, max_size_window_features) [+ differentiation]
```

Consequences:
- The first `window_size` rows of `y_train` cannot be used as targets (no full history available to compute predictors).
- `last_window` passed to `predict(..., last_window=...)` must contain at least `window_size` observations.
- A large rolling window combined with short series may leave too few training samples — check `len(y) - window_size` before fitting.

**Differentiation interaction:** the forecaster differentiates the series first, then computes window features on the differenced values. `roll_mean_7` with `differentiation=1` therefore averages seven *changes*, not seven raw observations. Inverse-differentiation only applies to the predictions, not to the predictors themselves.

**Multiple instances:** `window_features=[wf1, wf2]` calls `transform_batch` on each instance and concatenates the columns. Feature names must be unique across the combined set; duplicates silently collide. Use `RollingFeatures(features_names=[...])` to disambiguate.

**Lags-free mode:** `lags=None, window_features=...` is supported. `window_size` falls back to `max_size_window_features`. At least one of the two must be non-`None` — passing both as `None` raises `ValueError` from `set_lags` / `set_window_features`.

**Runtime mutation:** `forecaster.set_window_features(new_wf)` (analogous to `set_lags`) replaces the configuration after init and recomputes `window_size`, `window_features_names`, `window_features_class_names`, and the differentiator's window size. The forecaster is left as not fitted (`is_fitted=False`, as with `set_params`), so call `fit` again before predicting. Useful in manual hyperparameter loops where the forecaster instance is reused across configurations.

## Custom window feature classes (protocol)

`window_features` accepts any object implementing the following contract — `RollingFeatures` is one such implementation, but user-defined classes are accepted as long as they conform.

**Required methods:**

| Method | Signature | Purpose |
|--------|-----------|---------|
| `transform_batch` | `(y: pd.Series) -> pd.DataFrame` | Computes features for the full training series. Used during `fit`. |
| `transform` | `(X: np.ndarray) -> np.ndarray` | Computes features for a single (or batched) prediction window. Used during `predict`. |

**Required attributes:**

| Attribute | Type | Purpose |
|-----------|------|---------|
| `window_sizes` | `int \| list[int]` | Window(s) the class needs (each ≥ 1); the largest one drives the forecaster's `window_size`. |
| `features_names` | `list[str]` | Output column / feature names (must match `transform_batch` columns and the order produced by `transform`). |

**Validation enforced by the forecaster** (at init and in `_create_window_features`):
- `window_sizes` must be an int ≥ 1 or a non-empty list of them, and `features_names` a list of str (`TypeError`/`ValueError` otherwise).
- `transform_batch` must return a `pd.DataFrame` (`TypeError` otherwise).
- The forecaster keeps its last `len(y) - window_size` rows (`window_size` of the forecaster, see above); fewer rows raise `ValueError`. Rows aligned with `y.index[window_sizes:]` are enough.
- The index of those rows must equal the forecaster's `train_index` (`ValueError` otherwise).

**Input of `transform`:** the forecaster passes `window_size` rows (the maximum of the lags and all window features, plus the differentiation in recursive forecasters), so `transform` must first keep the last `window_sizes` rows. `transform` must accept two input shapes: 1D `(window_size,)`, one window, with output `(n_features,)`; and 2D `(window_size, n_samples)`, one window per column, with output `(n_samples, n_features)`. `ForecasterRecursiveMultiSeries` passes 2D input also in `predict` (one column per series), and `ForecasterRecursive` in its bootstrapping (one column per sample).

**Minimal custom example:**

```python
import numpy as np
import pandas as pd

class LastDeltaFeature:
    """Feature: difference between the last and the first value of the window."""

    def __init__(self, window_size: int):
        self.window_sizes = window_size
        self.features_names = [f'last_minus_first_{window_size}']

    def transform_batch(self, y: pd.Series) -> pd.DataFrame:
        # closed='left' to avoid leakage — last point excluded
        last = y.shift(1).rolling(self.window_sizes).apply(lambda w: w[-1], raw=True)
        first = y.shift(1).rolling(self.window_sizes).apply(lambda w: w[0], raw=True)
        out = (last - first).iloc[self.window_sizes:]
        return out.to_frame(name=self.features_names[0])

    def transform(self, X: np.ndarray) -> np.ndarray:
        # The forecaster passes `window_size` rows: keep the last `window_sizes`
        X = X[-self.window_sizes:]
        # X shape: (window_sizes,) or (window_sizes, n_samples)
        if X.ndim == 1:
            return np.array([X[-1] - X[0]])
        return (X[-1, :] - X[0, :]).reshape(-1, 1)

# Use it like a RollingFeatures instance
forecaster = ForecasterRecursive(
    estimator=LGBMRegressor(),
    lags=7,
    window_features=LastDeltaFeature(window_size=14),
)
```

Combine custom and built-in instances freely:

```python
forecaster = ForecasterRecursive(
    estimator=LGBMRegressor(),
    lags=7,
    window_features=[
        RollingFeatures(stats=['mean', 'std'], window_sizes=14),
        LastDeltaFeature(window_size=14),
    ],
)
```

## Feature Selection Interaction

When using `select_features()`, the returned `selected_window_features` is a
**list of feature name strings** (e.g., `['roll_mean_7', 'roll_std_14']`),
NOT the `RollingFeatures` object. The original `RollingFeatures` instance
should still be passed to the forecaster.

```python
selected_lags, selected_wf, selected_exog, selected_cal = select_features(
    forecaster=forecaster,
    selector=RFECV(...),
    y=y_train,
)
# selected_wf = ['roll_mean_7', 'roll_std_14']  ← names, not objects
# The forecaster still uses the original RollingFeatures object
```
