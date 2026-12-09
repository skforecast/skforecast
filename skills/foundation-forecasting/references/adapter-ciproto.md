# CIprotoAdapter: Continuous Intelligence ci-proto

Read this file with `adapters-common.md`, which applies to every adapter: tunable parameters and model reload cost, handling of exog, NaN and batches of series.

- **`model_id` prefix**: `ContinuousIntelligence/ci-proto` (run locally with `continuousintelligence`)
- **`allow_exog`**: `True` (past-only, known-future and categorical covariates)
- **`supports_past_only_covariates`**: `True`
- **`supports_heterogeneous_covariates`**: `True`
- **`max_series_per_call`**: `1` (a backend call with several series makes ci-proto forecast them jointly, so `FoundationModel` calls the backend once per series, each with its own length, dates and covariates; the time grows in proportion to the number of series)
- **Supported quantiles**: `[0.1, 0.2, ..., 0.9]`; any other level raises a `ValueError`
- **Point forecast**: median (quantile `0.5`)
- **Horizon**: no limit
- **Backend**: `pip install "continuousintelligence>=0.3.0"` (the first prediction downloads the two checkpoints, 1.3 GB, from the Hugging Face Hub, without an account or a token)

| Parameter        | Type | Default  | Description                                                         |
|------------------|------|----------|---------------------------------------------------------------------|
| `model_id`       | str  | -        | HuggingFace model ID (`ContinuousIntelligence/ci-proto`). Must start with `ContinuousIntelligence/ci-proto`; any other id raises `ValueError`. |
| `model`          | obj  | `None`   | Pre-loaded `continuousintelligence.Forecaster`. If `None`, loaded lazily on first `predict`. |
| `context_length` | int  | `16384`  | Max historical observations kept as context. The default is the longest history read by the standard checkpoint; with a larger value, series with more than 16384 observations are forecast with the long-context checkpoint. Lower values (e.g. 2048) make long series much faster on CPU. |
| `device`         | str  | `'auto'` | Device placement: `'auto'` (CUDA when available, otherwise CPU), `'cuda'` or `'cpu'`. The backend takes no device index (`'cuda:1'` raises a `ValueError` when the model is loaded) and does not support MPS: `'mps'` falls back to CPU with a warning. |
| `revision`       | str  | `None`   | Revision of the Hugging Face repository (a branch, a tag or a commit hash) the weights and the inference settings are downloaded from. `None` uses the latest one; a full commit hash always gives the same weights. |

For each series, columns present in its future `exog` become known covariates spanning `context + horizon`, and columns present only in its `context_exog` become past covariates. Numeric and boolean columns are passed as numbers; any other column is passed as a categorical covariate (its labels as integer codes), which the backend encodes per series. NaN in the series and in the numeric covariates are missing values; a missing label of a categorical covariate is a category of its own; infinite values raise a `ValueError` in the backend. With a `DatetimeIndex`, the backend adds calendar features derived from the dates (such as the hour of the day, the day of the week and a fixed set of holidays); for an index with a time zone they are those of UTC, not of the local time. With the settings published with the weights, the forecasts are not negative when the history has no negative values, and they are rounded to integers, quantiles included, when every observed value is an integer.

**Context length and cost**: the repository holds two checkpoints, and the backend chooses between them by the length of the history it receives: the standard one up to 16384 observations and the long-context one above. With the default `context_length` only the standard checkpoint is used. With a larger value, a series with more than 16384 observations is forecast with the long-context checkpoint, which has other weights and is kept in memory together with the standard one. The time and the memory of a forecast grow with the length of the context: on a laptop with an 8 GB GPU, a forecast of 24 steps of one series takes about 0.4 s with 512 observations, 7 s with 16384 and 15 s with 32768 (about 5 GB of GPU memory; 65536 observations do not fit). ci-proto is meant for a GPU: on the CPU of the same laptop it takes about 3 s with 512 observations and about 85 s with 16384, so lower `context_length` or use a GPU.

**CPU**: the settings published with the weights run the model in half precision (`bfloat16`), which on CPU is about ten times slower than single precision. When the model is loaded on CPU (`device='cpu'`, or `'auto'` without CUDA), the adapter turns that setting off (`tta_overrides={"bfloat16": False}` in `load_model`), also in the clones made by `ForecasterFoundation` and `backtesting_foundation`. The forecasts on CPU therefore differ slightly from those on CUDA, where the published settings are used. A model passed as `model` keeps the settings it was loaded with.

**License**: the weights and the library are released under the [ci-proto Code and Model Licence 1.0](https://huggingface.co/ContinuousIntelligence/ci-proto/blob/main/LICENCE), based on Apache 2.0, which allows research and commercial use, so loading the model raises no `LicenseWarning`. Its section 10 adds conditions (to include the licence, to display an attribution notice and to notify Continuous Intelligence once) for whoever distributes the code or the weights, or makes available outside their organisation a product or service that uses them; internal use is exempt. The same conditions apply to an AI model that is distributed or made available after being trained, fine-tuned or distilled with the code, the weights or the forecasts of ci-proto.
