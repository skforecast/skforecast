# TimeH2OAdapter: H2O.ai TimeH2O

Read this file with `adapters-common.md`, which applies to every adapter: tunable parameters and model reload cost, handling of exog, NaN and batches of series.

- **`model_id`**: starts with `h2oai/timeh2o` (`h2oai/timeh2o-v1`, 109M parameters, and `h2oai/timeh2o-v1-tiny`, 6M parameters, which does not use covariates: the backend ignores them with a warning)
- **Covariates**: known-future, numeric and categorical (`allow_exog=True`, `supports_past_only_covariates=False`)
- **Series with different covariates**: forecast together (`supports_heterogeneous_covariates=True`; `forecast_many` takes the covariates of each series separately, so `FoundationModel` sends every series in the same call, each with its own length and exog columns; the backend splits them into batches of about `batch_size` rows)
- **Missing values**: NaN in the series and in the numeric covariates are missing values; infinite values raise a `ValueError`. A numeric covariate that is NaN over the whole context of a series is dropped by the backend
- **Series in a batch**: the forecast of a series does not depend on the others (differences of float32 rounding)
- **Quantiles**: any level in `(0, 1)`. The model predicts nine quantiles (`0.1` to `0.9`): levels between them are interpolated, and levels outside `[0.1, 0.9]` are extrapolated with a Gaussian tail
- **Point forecast**: median (quantile `0.5`)
- **Backend**: `pip install "h2ofm>=0.43"` (requires Python >= 3.12; versions of `h2ofm` older than 0.43 raise an `ImportError`)
- **Access**: the weights are gated on the Hugging Face Hub (`requires_hf_auth=True`). Accept the conditions on the model card of each checkpoint with a Hugging Face account and authenticate (`hf auth login` or the `HF_TOKEN` environment variable); otherwise the first prediction raises a `GatedRepoError`

| Parameter        | Type   | Default  | Description                                                         |
|------------------|--------|----------|---------------------------------------------------------------------|
| `model_id`       | str    | required | HuggingFace model ID (e.g. `h2oai/timeh2o-v1`). Must start with `h2oai/timeh2o`; any other id raises `ValueError`. |
| `model`          | object, str | `None`   | Pre-loaded `h2ofm.TimeH2O`. Or the location of the weights: a local folder or a Hugging Face repository `'owner/name'`. If `None`, loaded on the first prediction. |
| `context_length` | int    | `16384`  | Max historical observations kept as context (16384 is the maximum of the model). |
| `device`         | str    | `'auto'` | Device placement: `'auto'` (CUDA > CPU), `'cuda'`, `'cuda:1'`, `'cpu'`. MPS is not supported by h2ofm: `'mps'` (or `'auto'` on Apple Silicon without CUDA) falls back to CPU with a warning. |
| `batch_size`     | int    | `64`     | Approximate number of rows (targets and covariates) the backend runs at once. It changes speed and memory use, not the forecasts. Lower it if the GPU runs out of memory; the default of h2ofm (256) does not fit in 8 GB with series of thousands of observations. |
| `predict_kwargs` | dict   | `None`   | Extra arguments passed to `forecast_many` (e.g. `patch_ensemble`, default `True`, `clip_nonnegative` and `snap_integer`, default `False`). `contexts`, `horizon`, `past_covariates`, `future_covariates`, `quantile_levels` and `context_length` are set by the adapter and rejected. |

For each series, columns present in its future `exog` become future covariates spanning `context + horizon`; columns present only in its `context_exog` are ignored (see `adapters-common.md`). Numeric and boolean columns are passed as numbers (booleans as 0 and 1). String and categorical columns are passed as labels, which h2ofm encodes against the history of each series; to get that encoding for a boolean column, convert it to text (`.astype(str)`). Series of different lengths are forecast in the same call without padding. With future covariates, the first steps of the forecast also depend on `steps`, so do not compare backtests with a different `steps` step by step.

A known covariate that is constant over the context and changes over the horizon (a price, or a 0/1 indicator that is 0 over the whole context) can make the prediction intervals very wide. The adapter issues a `FeatureOutOfRangeWarning` naming the series and columns (not with the tiny checkpoint); use a `context_length` that includes earlier changes of the column, or remove the column. Future values outside what the context contains, without the context being constant, raise no warning: check them with a `RangeDriftDetector` fitted on the context window.

By default the backend averages the forecasts of every patch size (2, 4, 8 and 16 steps) whose window holds the context of the series, one pass per size: four passes up to 2048 observations, one above 8192. A longer context therefore needs fewer passes, which is why the default `context_length` is the maximum, and many short series are slow on CPU: `predict_kwargs={'patch_ensemble': False}` uses a single patch size, several times faster and somewhat less accurate.

**License**: the weights are released under the H2O Model Non-Commercial Licence v1.0, which allows only non-commercial use (research, testing, evaluation) and excludes production use, even when it is not commercial; loading them raises a `LicenseWarning` with a link to the license. The backend code (`h2ofm`) is Apache-2.0.
