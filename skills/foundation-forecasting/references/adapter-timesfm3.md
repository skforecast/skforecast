# TimesFM3Adapter: Google TimesFM 3.0

Read this file with `adapters-common.md`, which applies to every adapter: tunable parameters and model reload cost, handling of exog, NaN and batches of series.

- **`model_id` prefix**: `google/timesfm-3.0`
- **`allow_exog`**: `True` (past-only and known-future covariates; must be numeric, encode categoricals as numbers)
- **`supports_past_only_covariates`**: `True`
- **`supports_heterogeneous_covariates`**: `False` (`predict_batch` stacks the covariate arrays of the batch, so `FoundationModel` calls it once per group of series with the same exog columns)
- **Supported quantiles**: `[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]`
- **Point forecast**: median (quantile `0.5`)

| Parameter                | Type | Default | Description                                                         |
|--------------------------|------|---------|---------------------------------------------------------------------|
| `model_id`               | str  | —       | HuggingFace model ID (e.g. `google/timesfm-3.0-pytorch`). Must start with `google/timesfm-3.0`; any other id raises `ValueError`. |
| `model`                  | obj, str  | `None`  | Pre-loaded `TimesFM3Forecaster`. Or the location of the weights: a local folder, a checkpoint file (`.safetensors`, `.pth`, `.pt`) or a Hugging Face repository `'owner/name'`. If `None`, loaded lazily. |
| `context_length`         | int  | `2048`  | Max historical observations kept as context (TimesFM 3.0 supports up to roughly 15,360). |
| `device`                 | str  | `'auto'` | Device placement: `'auto'` (CUDA > MPS > CPU), `'cuda'`, `'mps'`, `'cpu'`. |
| `predict_kwargs`         | dict | `None`  | Extra kwargs forwarded to `predict_batch` (e.g. `use_znorm`, `make_positive`). |

There is no compile step and no horizon ceiling. For each series, columns present in its future `exog` become known-future covariates spanning `context + horizon`; columns present only in its `context_exog` become past-only covariates. Each series is forwarded with its own columns: series with the same set of past-only and known-future columns share one `predict_batch` call, series with different columns are forecast in separate calls, so a series' forecast never depends on the exog of the other series in the batch (`predict(levels=[x])` equals `predict()` filtered to `x`). Covariates must be numeric; encode categoricals as numbers before passing them.

**Non-commercial license**: TimesFM 3.0 weights are released under a non-commercial license; loading them raises a `LicenseWarning` naming the license and a link to the model card.
