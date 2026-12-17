# TabICLAdapter: Soda-INRIA TabICL

Read this file with `adapters-common.md`, which applies to every adapter: tunable parameters and model reload cost, handling of exog, NaN and batches of series.

- **`model_id`**: starts with `soda-inria/tabicl`
- **Covariates**: known-future (`allow_exog=True`; covariates without future values are ignored, see `adapters-common.md`)
- **Missing values**: the backend drops the dates with NaN in the series, and accepts NaN in the covariates with a warning
- **Series with different covariates**: forecast in separate calls (`supports_heterogeneous_covariates=False`; the backend needs the same covariates in every series of a call, so `FoundationModel` calls it once per group of series with the same exog columns)
- **Series in a batch**: the forecast of a series is identical to forecasting it alone
- **Quantiles**: any value in `(0, 1)`

| Parameter           | Type   | Default  | Description                                                                      |
|---------------------|--------|----------|----------------------------------------------------------------------------------|
| `model_id`          | str    | required | Model ID (e.g. `soda-inria/tabicl`). It only tells skforecast which model to use; the weights are downloaded from the `jingang/TabICL` Hugging Face repository. |
| `model`             | object, str | `None`   | Pre-instantiated `TabICLForecaster`. Or a local `.ckpt` checkpoint file, passed as `model_path` with `allow_auto_download=False` (not with `model_path` in `tabicl_config`). If `None`, created on the first prediction. |
| `context_length`    | int    | `4096`   | Max historical observations kept as context.                                     |
| `point_estimate`    | str    | `'mean'` | Point forecast method: `'mean'` or `'median'`. Also `pred` of `predict_interval` and `backtesting_foundation`. |
| `tabicl_config`     | dict   | `None`   | Extra arguments passed to `TabICLRegressor` at inference time.                   |
| `temporal_features` | list   | `None`   | `TimeTransform` instances applied before inference. `None` = TabICL defaults; `[]` = disable all. |
| `show_progress`     | bool   | `False`  | Show the backend progress bar during inference.                                  |
