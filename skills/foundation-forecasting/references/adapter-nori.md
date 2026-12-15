# NoriAdapter: Synthefy Nori

Read this file with `adapters-common.md`, which applies to every adapter: tunable parameters and model reload cost, handling of exog, NaN and batches of series.

- **`model_id` prefix**: `Synthefy/Nori` (`Synthefy/Nori-Causal`, a causal discovery model, raises a `ValueError`)
- **`allow_exog`**: `True` (known-future covariates; columns present in both the historical context and the forecast horizon are used as features, covariates without future values are ignored)
- **Quantiles**: any value in `(0, 1)`

| Parameter                | Type | Default  | Description                                                                                       |
|--------------------------|------|----------|-----------------------------------------------------------------------------------------------------|
| `model_id`               | str  | —        | Model ID (e.g. `Synthefy/Nori`). Selects the adapter and is forwarded to `NoriRegressor` as the checkpoint to load (its `model` argument), unless `model` is the location of the weights or `nori_config` sets `model` or `model_path`. |
| `model`                  | obj, str  | `None`   | Pre-instantiated `NoriRegressor`. Or the location of the weights: a `.pt` checkpoint file or a Hugging Face repository `'owner/name'` with a `nori.pt` file (not with `model` or `model_path` in `nori_config`). If `None`, created lazily on first `predict`.                    |
| `context_length`         | int  | `4096`   | Max historical observations kept as context.                                                        |
| `point_estimate`         | str  | `'mean'` | Point forecast method: `'mean'`, `'median'` or `'mode'`. Also `pred` of `predict_interval` and `backtesting_foundation`, which call the backend twice (point forecast and quantiles). With the quantile head checkpoints, `'mode'` gives the same as `'median'`, and neither is exactly the 0.5 quantile. |
| `add_calendar_features`  | bool | `True`   | Add calendar features (month, day, day-of-week, day-of-year, quarter, hour) for `DatetimeIndex` series. Ignored for `RangeIndex`. |
| `n_fourier_terms`        | int  | `2`      | Number of Fourier (sin/cos) seasonal harmonics on the yearly/weekly cycles (or the running index for `RangeIndex` series). `0` disables them. |
| `nori_config`            | dict | `None`   | Extra kwargs forwarded to `NoriRegressor` at instantiation (e.g. `model_path`, `device`, `token`, `augmentations`). |

Nori frames forecasting as tabular in-context regression rather than a native sequence model: each series is featurized (running index, calendar features, Fourier terms, and known-future covariates) before being handed to `NoriRegressor`. Covariates must be numeric; encode categoricals as numbers before passing them.
