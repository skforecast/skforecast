# TimesFM25Adapter: Google TimesFM 2.5

Read this file with `adapters-common.md`, which applies to every adapter: tunable parameters and model reload cost, handling of exog, NaN and batches of series.

- **`model_id` prefix**: `google/timesfm-2.5` (only `google/timesfm-2.5-200m-pytorch` loads; the `-flax` and `-transformers` repositories raise a `ValueError`)
- **`allow_exog`**: `False` (exog is ignored)
- **`supports_past_only_covariates`**: `False`
- **`supports_heterogeneous_covariates`**: `True` (exog ignored, so every batch is homogeneous)
- **Supported quantiles**: `[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]`
- **Point forecast**: median (quantile `0.5`)

| Parameter                | Type | Default | Description                                                         |
|--------------------------|------|---------|---------------------------------------------------------------------|
| `model_id`               | str  | —       | HuggingFace model ID (e.g. `google/timesfm-2.5-200m-pytorch`). Must start with `google/timesfm-2.5`; any other id raises `ValueError`. |
| `model`                  | obj  | `None`  | Pre-loaded, already-compiled model. If `None`, loaded lazily. |
| `context_length`         | int  | `512`   | Max historical observations kept as context. |
| `max_horizon`            | int  | `512`   | Max forecast horizon. `predict(steps=...)` must be ≤ this. |
| `forecast_config_kwargs` | dict | `None`  | Extra kwargs forwarded to `timesfm.ForecastConfig` at compile time. |

The model is compiled lazily for the exact requested `steps` (up to `max_horizon`) to avoid unnecessary decode iterations. Changing `context_length`, `max_horizon` or `forecast_config_kwargs` with `set_params` recompiles the loaded model on the next `predict` without loading the weights again. TimesFM 2.5 weights have no non-commercial restriction, so no `LicenseWarning` is raised.
