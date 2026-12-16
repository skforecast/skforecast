# TabICLAdapter: Soda-INRIA TabICL

Read this file with `adapters-common.md`, which applies to every adapter: tunable parameters and model reload cost, handling of exog, NaN and batches of series.

- **`model_id` prefix**: `soda-inria/tabicl`
- **`allow_exog`**: `True` (known-future covariates; covariates without future values are ignored, see `adapters-common.md`)
- **Quantiles**: any value in `(0, 1)`

| Parameter            | Type  | Default  | Description                                                                      |
|----------------------|-------|----------|----------------------------------------------------------------------------------|
| `model_id`           | str   | —        | Model ID (e.g. `soda-inria/tabicl`). Used only for adapter resolution; the weights are downloaded from the `jingang/TabICL` Hugging Face repository. |
| `model`              | obj, str   | `None`   | Pre-instantiated `TabICLForecaster`. Or a local `.ckpt` checkpoint file, passed as `model_path` with `allow_auto_download=False` (not with `model_path` in `tabicl_config`). If `None`, created lazily on first predict. |
| `context_length`     | int   | `4096`   | Max historical observations kept as context.                                     |
| `point_estimate`     | str   | `'mean'` | Point forecast method: `'mean'` or `'median'`. Also `pred` of `predict_interval` and `backtesting_foundation`. |
| `tabicl_config`      | dict  | `None`   | Extra kwargs forwarded to `TabICLRegressor` at inference time.                   |
| `temporal_features`  | list  | `None`   | `TimeTransform` instances applied before inference. `None` = TabICL defaults; `[]` = disable all. |
| `show_progress`      | bool  | `False`  | Show the backend progress bar during inference.                                  |
