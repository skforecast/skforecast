# TimesFM25Adapter: Google TimesFM 2.5

Read this file with `adapters-common.md`, which applies to every adapter: tunable parameters and model reload cost, handling of exog, NaN and batches of series.

- **`model_id`**: starts with `google/timesfm-2.5` (only `google/timesfm-2.5-200m-pytorch` loads; the `-flax` and `-transformers` repositories raise a `ValueError`)
- **Covariates**: none, `exog` is ignored (`allow_exog=False`, `supports_past_only_covariates=False`; `supports_heterogeneous_covariates=True` because, without covariates, all the series go in the same call)
- **Missing values**: NaN in the series are linearly interpolated by the backend, and NaN at the start are trimmed
- **Quantiles**: `[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]`
- **Point forecast**: median (quantile `0.5`)

| Parameter                | Type   | Default  | Description                                                         |
|--------------------------|--------|----------|---------------------------------------------------------------------|
| `model_id`               | str    | required | HuggingFace model ID (e.g. `google/timesfm-2.5-200m-pytorch`). Must start with `google/timesfm-2.5`; any other id raises `ValueError`. |
| `model`                  | object, str | `None`   | Pre-loaded model, compiled or not; it is not modified. Or the location of the weights: a local folder or a Hugging Face repository `'owner/name'`. If `None`, loaded on the first prediction. |
| `context_length`         | int    | `512`    | Max historical observations kept as context. |
| `max_horizon`            | int    | `512`    | Max forecast horizon. `predict(steps=...)` must be ≤ this. |
| `forecast_config_kwargs` | dict   | `None`   | Extra arguments passed to `timesfm.ForecastConfig` at compile time. |

The model is compiled when it predicts, for the requested `steps` (up to `max_horizon`), so that it does not compute more steps than needed. Changing `context_length`, `max_horizon` or `forecast_config_kwargs` with `set_params` recompiles the loaded model on the next `predict` without loading the weights again. A model passed in `model` and already compiled for enough steps is used as is; otherwise the adapter compiles its own copy, which shares the weights, so estimators sharing the model do not change each other's compilation. A clone of the estimator starts again from the model as passed, and so does `set_model` (for example after loading a saved forecaster), so a model compiled by the user keeps its own compilation in the clones (and in the trials of a search) and after `set_model`, unless a compilation parameter changes on them afterwards: to search or set `context_length`, `max_horizon` or `forecast_config_kwargs`, pass the model uncompiled. TimesFM 2.5 weights have no non-commercial restriction, so no `LicenseWarning` is raised.
