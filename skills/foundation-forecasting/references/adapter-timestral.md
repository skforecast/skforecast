# TimestralAdapter: Mistral AI Timestral

Read this file with `adapters-common.md`, which applies to every adapter: tunable parameters and model reload cost, handling of exog, NaN and batches of series.

- **`model_id`**: starts with `mistralai/Timestral` (`Timestral-5M`, `Timestral-28M`, `Timestral-123M` and `Timestral-209M`, named by their number of parameters)
- **Covariates**: past-only, known-future and categorical (`allow_exog=True`, `supports_past_only_covariates=True`)
- **Series with different covariates**: forecast in separate calls (`supports_heterogeneous_covariates=False`; `forecast` takes the covariates of the batch as one array, so `FoundationModel` calls it once per group of series with the same exog columns, in calls of at most `max_series_per_call=50` series)
- **Missing values**: NaN in the series and in the numeric covariates are missing values
- **Series in a batch**: the forecast of a series does not depend on the others (relative differences below 1e-4 in tests with `Timestral-28M`)
- **Quantiles**: `[0.01, 0.05, 0.1, 0.15, ..., 0.9, 0.95, 0.99]` (21 levels); other levels raise a `ValueError`
- **Point forecast**: median (quantile `0.5`)
- **Backend**: `pip install "timestral @ git+https://github.com/mistralai/timestral.git"` (not on PyPI yet)

| Parameter        | Type   | Default  | Description                                                         |
|------------------|--------|----------|---------------------------------------------------------------------|
| `model_id`       | str    | required | HuggingFace model ID (e.g. `mistralai/Timestral-28M`). Must start with `mistralai/Timestral`; any other id raises `ValueError`. |
| `model`          | object, str | `None`   | Pre-loaded `TimestralForecaster`. Or the location of the weights: a local folder or a Hugging Face repository `'owner/name'`. If `None`, loaded on the first prediction. |
| `context_length` | int    | `4096`   | Max historical observations kept as context (the model accepts up to 32,768). |
| `device`         | str    | `'auto'` | Device placement: `'auto'` (CUDA > MPS > CPU), `'cuda'`, `'cpu'`. MPS is not supported by timestral: `'mps'` (or `'auto'` on Apple Silicon without CUDA) falls back to CPU with a warning. |
| `predict_kwargs` | dict   | `None`   | Extra arguments passed to `forecast` (`symmetric_averaging`, default `True`, and `clip_nonnegative`, default `True`). |

For each series, columns present in its future `exog` become known covariates spanning `context + horizon`, and columns present only in its `context_exog` become past covariates. Numeric and boolean columns are passed as numeric covariates; any other column is passed as a categorical covariate (the adapter maps its labels to integer codes per series).

Known issue ([mistralai/timestral#7](https://github.com/mistralai/timestral/issues/7)): a known covariate that is constant over the context and changes over the horizon (a price, or a 0/1 indicator that is 0 over the whole context) can make the upper quantiles, and sometimes the median, very large. The adapter issues a `FeatureOutOfRangeWarning` naming the series and columns; setting the historical values of those columns to NaN avoids it. `predict_kwargs={'symmetric_averaging': False}` is not a general fix. With known covariates, the first steps of the forecast also depend on `steps`, so do not compare backtests with a different `steps` step by step. Future values outside what the context contains, without the context being constant, raise no warning: check them with a `RangeDriftDetector` fitted on the context window.

**License**: the weights are released under a modified MIT license that grants no rights to companies above USD 20 million of monthly revenue; loading them raises a `LicenseWarning` with a link to the license.
