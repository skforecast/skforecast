# TiRex2Adapter: NX-AI TiRex-2

Read this file with `adapters-common.md`, which applies to every adapter: tunable parameters and model reload cost, handling of exog, NaN and batches of series.

- **`model_id`**: starts with `NX-AI/TiRex-2` (it also covers `NX-AI/TiRex-2-gifteval-zs`, `NX-AI/TiRex-2-gifteval-pretrain` and `NX-AI/TiRex-2-fevbench`, checkpoints released to evaluate on benchmarks without overlap with their pretraining data; the two gifteval checkpoints accept `context_length` up to 8192 and forecast up to 928 steps)
- **Covariates**: past-only and known-future, numeric (`allow_exog=True`, `supports_past_only_covariates=True`)
- **Series with different covariates**: forecast together (`supports_heterogeneous_covariates=True`; each series is passed as its own `TimeseriesType` with its own covariates, so `FoundationModel` sends every series in the same call, in calls of at most `max_series_per_call=64` series: the backend mixes the variates of all the series of a call in one attention, so its memory grows faster than linearly with the size of the call)
- **Missing values**: NaN in the series and in the numeric covariates are missing values, which the backend masks
- **Series in a batch**: the forecast of a series does not depend on the others (relative differences of about 1e-5, from numerical precision)
- **Quantiles**: `[0.1, 0.2, ..., 0.9]`; other levels raise a `ValueError`
- **Point forecast**: median (quantile `0.5`)
- **Horizon**: at most `future_len` steps, read from the loaded checkpoint (320 for `NX-AI/TiRex-2` and `NX-AI/TiRex-2-fevbench`, 928 for the gifteval checkpoints). A longer `steps` raises a `ValueError`, because the backend would return a shorter forecast with only a log warning.
- **Backend**: `pip install tirex-2` (requires Python >= 3.11)

| Parameter        | Type   | Default  | Description                                                         |
|------------------|--------|----------|---------------------------------------------------------------------|
| `model_id`       | str    | required | HuggingFace model ID (e.g. `NX-AI/TiRex-2`). Must start with `NX-AI/TiRex-2`; any other id raises `ValueError`. |
| `model`          | object, str | `None`   | Pre-loaded model returned by `tirex2.load_model`. Or the location of the weights: a local folder or a Hugging Face repository `'owner/name'`. If `None`, loaded on the first prediction. |
| `context_length` | int    | `2048`   | Max historical observations kept as context (the maximum of `NX-AI/TiRex-2`; the gifteval checkpoints accept up to 8192). |
| `device`         | str    | `'auto'` | Device placement: `'auto'` (CUDA > MPS > CPU), or exactly `'cuda'`, `'mps'` or `'cpu'` (the backend does not accept a device index such as `'cuda:1'`). |
| `predict_kwargs` | dict   | `None`   | Extra arguments passed to `forecast` (e.g. `tta_sign_flip=True` for sign-flip test-time augmentation, which roughly doubles the inference cost). `timeseries`, `prediction_length`, `output_type`, `yield_per_batch` and `return_inference_time` are set by the adapter and rejected. |

For each series, columns present in its future `exog` become future covariates spanning `context + horizon`, and columns present only in its `context_exog` become past covariates. Covariates must be numeric; encode categoricals as numbers before passing them.

**License**: Apache-2.0, so loading the weights raises no `LicenseWarning`.
