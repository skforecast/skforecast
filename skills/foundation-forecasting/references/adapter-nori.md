# NoriAdapter: Synthefy Nori

Read this file with `adapters-common.md`, which applies to every adapter: tunable parameters and model reload cost, handling of exog, NaN and batches of series.

- **`model_id`**: starts with `Synthefy/Nori`: `Synthefy/Nori` (6M parameters), `Synthefy/Nori-1-5` (63M), `Synthefy/Nori-30M` and `Synthefy/Nori-100M` (`Synthefy/Nori-Causal`, a causal discovery model, raises a `ValueError`)
- **Covariates**: known-future (`allow_exog=True`; columns present in both the historical context and the forecast horizon are used as features, covariates without future values are ignored)
- **Backend version**: `synthefy-nori>=0.26`, the first one that loads the current weights of `Synthefy/Nori-1-5`. An older version raises an `ImportError` with the upgrade command
- **Missing values**: the adapter drops from the context only the dates with NaN in the series, because the backend rejects them. NaN in the covariates, historical or future, are passed to the backend, which accepts them. Up to skforecast 0.28, the dates with NaN in a covariate were dropped too; to leave them out, set the series to NaN on those dates (only those of the covariates with future values, the ones Nori uses). In backtesting, the dates set to NaN do not enter the metric
- **Series in a batch**: each series is fitted in context and predicted on its own, with its own covariates, so its forecast does not depend on the others
- **Quantiles**: any value in `(0, 1)`

| Parameter               | Type   | Default  | Description                                                                                       |
|-------------------------|--------|----------|-----------------------------------------------------------------------------------------------------|
| `model_id`              | str    | required | Model ID (e.g. `Synthefy/Nori`). It tells skforecast which model to use and is passed to `NoriRegressor` as the weights to load (its `model` argument), unless `model` is the location of the weights or `nori_config` sets `model` or `model_path`. |
| `model`                 | object, str | `None`   | Pre-instantiated `NoriRegressor`. Or the location of the weights: a `.pt` checkpoint file or a Hugging Face repository `'owner/name'` with a `nori.pt` file (not with `model` or `model_path` in `nori_config`). If `None`, created on the first prediction.                    |
| `context_length`        | int    | `4096`   | Max historical observations kept as context.                                                        |
| `point_estimate`        | str    | `'mean'` | Point forecast method: `'mean'`, `'median'` or `'mode'`. Also `pred` of `predict_interval` and `backtesting_foundation`, which call the backend twice (point forecast and quantiles). With the quantile head checkpoints, `'mode'` gives the same as `'median'`, and both may differ slightly from the 0.5 quantile. |
| `add_calendar_features` | bool   | `True`   | Add calendar features (month, day, day-of-week, day-of-year, quarter, hour) for `DatetimeIndex` series. Ignored for `RangeIndex`. |
| `n_fourier_terms`       | int    | `2`      | Number of Fourier (sin/cos) seasonal harmonics on the yearly/weekly cycles (or the running index for `RangeIndex` series). `0` disables them. |
| `nori_config`           | dict   | `None`   | Extra arguments passed to `NoriRegressor` at instantiation (e.g. `model_path`, `device`, `token`, `augmentations`). |

Nori frames forecasting as tabular in-context regression rather than a native sequence model: each series is featurized (running index, calendar features, Fourier terms, and known-future covariates) before being handed to `NoriRegressor`. Covariates must be numeric; encode categoricals as numbers before passing them.
