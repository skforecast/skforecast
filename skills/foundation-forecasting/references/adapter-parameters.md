# Foundation Adapter Parameters

`FoundationModel` resolves the adapter automatically from `model_id`. All keyword arguments passed to `FoundationModel(...)` beyond `model_id` are forwarded to the chosen adapter's `__init__`.

```python
from skforecast.foundation import FoundationModel

model = FoundationModel(
    model_id='autogluon/chronos-2-small',
    context_length=2048,
    device_map='auto',
)
```

## Contents

- ChronosAdapter: Amazon Chronos-2
- TimesFM25Adapter: Google TimesFM 2.5
- TimesFM3Adapter: Google TimesFM 3.0
- MoiraiAdapter: Salesforce Moirai-2
- TabICLAdapter: Soda-INRIA TabICL
- TabPFNAdapter: Prior Labs TabPFN-TS
- T0Adapter: The Forecasting Company T0
- TSICLAdapter: EDF Lab TS-ICL
- NoriAdapter: Synthefy Nori
- TimestralAdapter: Mistral AI Timestral
- TiRex2Adapter: NX-AI TiRex-2
- TimeH2OAdapter: H2O.ai TimeH2O
- ChakraTSAdapter: YHat Labs ChakraTS
- CIprotoAdapter: Continuous Intelligence ci-proto
- Tunable parameters and model reload cost
- Common behavior

Each adapter section is self-contained: `model_id` prefix, capabilities,
quantiles, backend and constructor parameters of that adapter. The last two
sections apply to every adapter (which parameters are worth searching and which
force a model reload, how exog, NaN and batches of series are handled, and how
exog columns are validated at predict time), so read them together with the
section of the adapter in use.

## ChronosAdapter: Amazon Chronos-2

- **`model_id` prefix**: `autogluon/chronos-2` or `amazon/chronos-2` (Chronos and Chronos-Bolt checkpoints are not supported)
- **`allow_exog`**: `True` (past and future covariates)
- **Quantiles**: any value in `(0, 1)`

| Parameter        | Type    | Default  | Description                                                                    |
|------------------|---------|----------|--------------------------------------------------------------------------------|
| `model_id`       | str     | —        | HuggingFace model ID (e.g. `autogluon/chronos-2-small`).                       |
| `pipeline`       | object  | `None`   | Pre-loaded `BaseChronosPipeline`. If `None`, loaded lazily on first `predict`. |
| `context_length` | int     | `8192`   | Max historical observations kept as context.                                   |
| `predict_kwargs` | dict    | `None`   | Extra kwargs forwarded to the pipeline's `predict_quantiles`.                  |
| `device_map`     | str     | `'auto'` | Device placement: `'auto'` (CUDA > MPS > CPU), `'cuda'`, `'mps'`, `'cpu'`.     |
| `torch_dtype`    | object  | `None`   | Torch dtype for `from_pretrained` (e.g. `torch.bfloat16`).                     |
| `cross_learning` | bool    | `False`  | If `True`, shares information across series in multi-series batches.           |

## TimesFM25Adapter: Google TimesFM 2.5

- **`model_id` prefix**: `google/timesfm-2.5`
- **`allow_exog`**: `False` (exog is ignored)
- **`supports_past_only_covariates`**: `False`
- **`supports_heterogeneous_covariates`**: `True` (exog ignored, so every batch is homogeneous)
- **Supported quantiles**: `[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]`
- **Point forecast**: mean (in practice equal to quantile `0.5`)

| Parameter                | Type | Default | Description                                                         |
|--------------------------|------|---------|---------------------------------------------------------------------|
| `model_id`               | str  | —       | HuggingFace model ID (e.g. `google/timesfm-2.5-200m-pytorch`). Must start with `google/timesfm-2.5`; any other id raises `ValueError`. |
| `model`                  | obj  | `None`  | Pre-loaded, already-compiled model. If `None`, loaded lazily. |
| `context_length`         | int  | `512`   | Max historical observations kept as context. |
| `max_horizon`            | int  | `512`   | Max forecast horizon. `predict(steps=...)` must be ≤ this. |
| `forecast_config_kwargs` | dict | `None`  | Extra kwargs forwarded to `timesfm.ForecastConfig` at compile time. |

The model is compiled lazily for the exact requested `steps` (up to `max_horizon`) to avoid unnecessary decode iterations. TimesFM 2.5 weights have no non-commercial restriction, so no `LicenseWarning` is raised.

## TimesFM3Adapter: Google TimesFM 3.0

- **`model_id` prefix**: `google/timesfm-3.0`
- **`allow_exog`**: `True` (past-only and known-future covariates; must be numeric, encode categoricals as numbers)
- **`supports_past_only_covariates`**: `True`
- **`supports_heterogeneous_covariates`**: `False` (`predict_batch` stacks the covariate arrays of the batch, so `FoundationModel` calls it once per group of series with the same exog columns)
- **Supported quantiles**: `[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]`
- **Point forecast**: median (quantile `0.5`)

| Parameter                | Type | Default | Description                                                         |
|--------------------------|------|---------|---------------------------------------------------------------------|
| `model_id`               | str  | —       | HuggingFace model ID (e.g. `google/timesfm-3.0-pytorch`). Must start with `google/timesfm-3.0`; any other id raises `ValueError`. |
| `model`                  | obj  | `None`  | Pre-loaded `TimesFM3Forecaster`. If `None`, loaded lazily. |
| `context_length`         | int  | `2048`  | Max historical observations kept as context (TimesFM 3.0 supports up to roughly 15,360). |
| `device`                 | str  | `'auto'` | Device placement: `'auto'` (CUDA > MPS > CPU), `'cuda'`, `'mps'`, `'cpu'`. |
| `predict_kwargs`         | dict | `None`  | Extra kwargs forwarded to `predict_batch` (e.g. `use_znorm`, `make_positive`). |

There is no compile step and no horizon ceiling. For each series, columns present in its future `exog` become known-future covariates spanning `context + horizon`; columns present only in its `context_exog` become past-only covariates. Each series is forwarded with its own columns: series with the same set of past-only and known-future columns share one `predict_batch` call, series with different columns are forecast in separate calls, so a series' forecast never depends on the exog of the other series in the batch (`predict(levels=[x])` equals `predict()` filtered to `x`). Covariates must be numeric; encode categoricals as numbers before passing them.

**Non-commercial license**: TimesFM 3.0 weights are released under a non-commercial license; loading them raises a `LicenseWarning` naming the license and a link to the model card.

## MoiraiAdapter: Salesforce Moirai-2

- **`model_id` prefix**: `Salesforce/moirai-2` (Moirai 1.x and Moirai-MoE checkpoints are not supported)
- **`allow_exog`**: `False`
- **Supported quantiles**: `[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]`
- **Backend**: `pip install uni2ts "pandas>=2.3"`, then `pip install "numpy>=2" "scipy>=1.13"`: `uni2ts` declares `numpy~=1.26.0` and `scipy~=1.11.3` but works with numpy 2 (ignore the pip conflict message)

| Parameter        | Type | Default  | Description                                                              |
|------------------|------|----------|--------------------------------------------------------------------------|
| `model_id`       | str  | —        | HuggingFace model ID (e.g. `Salesforce/moirai-2.0-R-small`).             |
| `module`         | obj  | `None`   | Pre-loaded `Moirai2Module`. If `None`, loaded lazily.                    |
| `context_length` | int  | `2048`   | Max historical observations kept as context.                             |
| `device`         | str  | `'auto'` | Device placement: `'auto'` (CUDA, otherwise CPU), `'cuda'`, `'cpu'`. MPS is not supported by uni2ts: `'mps'` (or `'auto'` on Apple Silicon without CUDA) falls back to CPU with a warning. |

## TabICLAdapter: Soda-INRIA TabICL

- **`model_id` prefix**: `soda-inria/tabicl`
- **`allow_exog`**: `True` (known-future covariates; covariates without future values are ignored with an `IgnoredArgumentWarning`)
- **Quantiles**: any value in `(0, 1)`

| Parameter            | Type  | Default  | Description                                                                      |
|----------------------|-------|----------|----------------------------------------------------------------------------------|
| `model_id`           | str   | —        | Model ID (e.g. `soda-inria/tabicl`). Used only for adapter resolution; the weights are downloaded from the `jingang/TabICL` Hugging Face repository. |
| `model`              | obj   | `None`   | Pre-instantiated `TabICLForecaster`. If `None`, created lazily on first predict. |
| `context_length`     | int   | `4096`   | Max historical observations kept as context.                                     |
| `point_estimate`     | str   | `'mean'` | Point forecast method: `'mean'` or `'median'`.                                   |
| `tabicl_config`      | dict  | `None`   | Extra kwargs forwarded to `TabICLRegressor` at inference time.                   |
| `temporal_features`  | list  | `None`   | `TimeTransform` instances applied before inference. `None` = TabICL defaults; `[]` = disable all. |
| `show_progress`      | bool  | `False`  | Show the backend progress bar during inference.                                  |

## TabPFNAdapter: Prior Labs TabPFN-TS

- **`model_id` prefix**: `priorlabs/tabpfn`
- **`allow_exog`**: `True` (known-future covariates; covariates without future values are ignored with an `IgnoredArgumentWarning`)
- **Quantiles**: any value in `(0, 1)`

| Parameter             | Type  | Default    | Description                                                                      |
|-----------------------|-------|------------|----------------------------------------------------------------------------------|
| `model_id`            | str   | —          | Model ID (e.g. `priorlabs/tabpfn-ts`). Used only for adapter resolution; the weights are those of the TabPFN version pinned by `tabpfn-time-series` (`Prior-Labs/tabpfn_3_5` with 1.3, the minimum supported version), stored in the TabPFN cache directory. Prior Labs requires an account token and accepting the license in a browser before the first download. |
| `model`               | obj   | `None`     | Pre-instantiated `TabPFNTSPipeline`. If `None`, created lazily on first predict. |
| `context_length`      | int   | `32768`    | Max historical observations kept as context. Lower (e.g. 4096) for faster inference. |
| `mode`                | str   | `'local'`  | `'local'` (on-device inference, CUDA > MPS > CPU) or `'client'` (Prior Labs cloud API, no GPU needed). |
| `point_estimate`      | str   | `'median'` | Ensemble aggregation for the point forecast: `'mean'`, `'median'` or `'mode'`.   |
| `tabpfn_model_config` | dict  | `None`     | Extra config forwarded to the underlying TabPFN regressor (e.g. `model_path`, `device`). |
| `temporal_features`   | list  | `None`     | `FeatureGenerator` instances applied before inference. `None` = TabPFN-TS defaults; `[]` = disable all. |
| `show_progress`       | bool  | `False`    | Show the backend progress bar during inference.                                  |

## T0Adapter: The Forecasting Company T0

- **`model_id` prefix**: `theforecastingcompany/t0`
- **`allow_exog`**: `True` (future-known covariates; historical and known-future values are concatenated into the `[context + horizon]` covariate stream)
- **`supports_heterogeneous_covariates`**: `False` (`predict` takes the covariates of the batch as one array, so `FoundationModel` calls it once per group of series with the same exog columns)
- **Quantiles**: any value in `(0, 1)` (levels between the trained ones are interpolated, levels beyond them are extrapolated; `t0-alpha` is trained on `0.1, 0.25, 0.5, 0.75, 0.9`)
- **Backend**: `pip install "tfc-t0[torch]>=0.6"` (the PyTorch runtime is the `torch` extra; older versions raise an `ImportError`)

| Parameter        | Type   | Default  | Description                                                                |
|------------------|--------|----------|------------------------------------------------------------------------------|
| `model_id`       | str    | —        | HuggingFace model ID (e.g. `theforecastingcompany/t0-alpha`).             |
| `model`          | obj    | `None`   | Pre-loaded `T0Forecaster`. If `None`, loaded lazily on first `predict`.    |
| `context_length` | int    | `8192`   | Max historical observations kept as context.                               |
| `device_map`     | str    | `'auto'` | Device placement: `'auto'` (CUDA > MPS > CPU), `'cuda'`, `'mps'`, `'cpu'`. |
| `torch_dtype`    | object | `None`   | Mixed-precision inference: `torch.bfloat16` or `torch.float16` (weights stay in `float32`). |

Point forecasts use the median (quantile `0.5`). Covariates must be numeric; encode categoricals as numbers before passing them. A series with no future exog is forecast without covariates. Series of different lengths are batched together: the NaN before the first observation of a series is read as padding, so its forecast does not depend on the length of the others. Since `tfc-t0` 0.6.1 a covariate whose values are all equal over the context of a series (e.g. a holiday flag with a short `context_length`) is ignored for that series.

## TSICLAdapter: EDF Lab TS-ICL

- **`model_id` prefix**: `taharnbl/TS-ICL`. Used only for adapter resolution; the checkpoint is always downloaded from the `taharnbl/TS-ICL` Hugging Face repository, controlled by `checkpoint_version`.
- **`allow_exog`**: `True` (past and future covariates, mirroring `ChronosAdapter`'s `past_covariates`/`future_covariates` format)
- **Quantiles**: subset of a 0.01 grid in `[0.01, 0.99]` (e.g. `0.05`, `0.5`, `0.37`); other levels raise a `ValueError`

| Parameter              | Type | Default            | Description                                                                |
|------------------------|------|--------------------|------------------------------------------------------------------------------|
| `model_id`             | str  | —                  | Model ID (e.g. `taharnbl/TS-ICL`). Used only for adapter resolution.        |
| `model`                | obj  | `None`             | Pre-instantiated `TSICL` model. If `None`, created lazily on first `predict`.|
| `checkpoint_version`   | str  | `'tsicl-v1.ckpt'`  | Checkpoint filename downloaded from the `taharnbl/TS-ICL` Hugging Face repo. |
| `context_length`       | int  | `4096`             | Max historical observations kept as context.                                |
| `device`               | str  | `'auto'`           | Device placement: `'auto'` (CUDA > MPS > CPU), `'cuda'`, `'mps'`, `'cpu'`. Verified empirically: the installed `tsicl` version currently falls back to CPU internally whenever CUDA is unavailable, regardless of the requested device, so `'mps'` has no effect on Apple Silicon. |
| `allow_auto_download`  | bool | `True`             | Whether to allow automatic download of the checkpoint from Hugging Face Hub. |

Covariates must be numeric; encode categoricals as numbers before passing them.

## NoriAdapter: Synthefy Nori

- **`model_id` prefix**: `Synthefy/Nori`
- **`allow_exog`**: `True` (known-future covariates; columns present in both the historical context and the forecast horizon are used as features, covariates without future values are ignored)
- **Quantiles**: any value in `(0, 1)`

| Parameter                | Type | Default  | Description                                                                                       |
|--------------------------|------|----------|-----------------------------------------------------------------------------------------------------|
| `model_id`               | str  | —        | Model ID (e.g. `Synthefy/Nori`). Selects the adapter and is forwarded to `NoriRegressor` as the checkpoint to load (its `model` argument), unless `nori_config` sets `model` or `model_path`. |
| `model`                  | obj  | `None`   | Pre-instantiated `NoriRegressor`. If `None`, created lazily on first `predict`.                    |
| `context_length`         | int  | `4096`   | Max historical observations kept as context.                                                        |
| `point_estimate`         | str  | `'mean'` | Point forecast method: `'mean'`, `'median'` or `'mode'`.                                            |
| `add_calendar_features`  | bool | `True`   | Add calendar features (month, day, day-of-week, day-of-year, quarter, hour) for `DatetimeIndex` series. Ignored for `RangeIndex`. |
| `n_fourier_terms`        | int  | `2`      | Number of Fourier (sin/cos) seasonal harmonics on the yearly/weekly cycles (or the running index for `RangeIndex` series). `0` disables them. |
| `nori_config`            | dict | `None`   | Extra kwargs forwarded to `NoriRegressor` at instantiation (e.g. `model_path`, `device`, `token`, `augmentations`). |

Nori frames forecasting as tabular in-context regression rather than a native sequence model: each series is featurized (running index, calendar features, Fourier terms, and known-future covariates) before being handed to `NoriRegressor`. Covariates must be numeric; encode categoricals as numbers before passing them.

## TimestralAdapter: Mistral AI Timestral

- **`model_id` prefix**: `mistralai/Timestral` (`Timestral-5M`, `Timestral-28M`, `Timestral-123M`, `Timestral-209M`)
- **`allow_exog`**: `True` (past-only, known-future and categorical covariates)
- **`supports_past_only_covariates`**: `True`
- **`supports_heterogeneous_covariates`**: `False` (`forecast` takes the covariates of the batch as one array, so `FoundationModel` calls it once per group of series with the same exog columns, in calls of at most `max_series_per_call=50` series)
- **Supported quantiles**: `[0.01, 0.05, 0.1, 0.15, ..., 0.9, 0.95, 0.99]` (21 levels); other levels raise a `ValueError`
- **Point forecast**: median (quantile `0.5`)
- **Backend**: `pip install "timestral @ git+https://github.com/mistralai/timestral.git"` (not on PyPI yet)

| Parameter        | Type | Default  | Description                                                         |
|------------------|------|----------|---------------------------------------------------------------------|
| `model_id`       | str  | —        | HuggingFace model ID (e.g. `mistralai/Timestral-28M`). Must start with `mistralai/Timestral`; any other id raises `ValueError`. |
| `model`          | obj  | `None`   | Pre-loaded `TimestralForecaster`. If `None`, loaded lazily on first `predict`. |
| `context_length` | int  | `4096`   | Max historical observations kept as context (the model accepts up to 32,768). |
| `device`         | str  | `'auto'` | Device placement: `'auto'` (CUDA > MPS > CPU), `'cuda'`, `'cpu'`. MPS is not supported by timestral: `'mps'` (or `'auto'` on Apple Silicon without CUDA) falls back to CPU with a warning. |
| `predict_kwargs` | dict | `None`   | Extra kwargs forwarded to `forecast` (`symmetric_averaging`, default `True`, and `clip_nonnegative`, default `True`). |

For each series, columns present in its future `exog` become known covariates spanning `context + horizon`, and columns present only in its `context_exog` become past covariates. Numeric and boolean columns are passed as numeric covariates; any other column is passed as a categorical covariate (the adapter maps its labels to integer codes per series). Series of different lengths are left-padded with NaN by `FoundationModel`, which Timestral treats as missing values.

Known issue ([mistralai/timestral#7](https://github.com/mistralai/timestral/issues/7)): a known covariate that is constant over the context and changes over the horizon (a price, or a 0/1 indicator that is 0 over the whole context) can make the upper quantiles, and sometimes the median, very large. The adapter issues a `FeatureOutOfRangeWarning` naming the series and columns; setting the historical values of those columns to NaN avoids it. `predict_kwargs={'symmetric_averaging': False}` is not a general fix. With known covariates, the first steps of the forecast also depend on `steps`.

**License**: the weights are released under a modified MIT license that grants no rights to companies above USD 20 million of monthly revenue; loading them raises a `LicenseWarning` with a link to the license.

## TiRex2Adapter: NX-AI TiRex-2

- **`model_id` prefix**: `NX-AI/TiRex-2` (it also covers `NX-AI/TiRex-2-gifteval-zs`, `NX-AI/TiRex-2-gifteval-pretrain` and `NX-AI/TiRex-2-fevbench`, checkpoints released to evaluate on benchmarks without overlap with their pretraining data; the two gifteval checkpoints accept `context_length` up to 8192 and forecast up to 928 steps)
- **`allow_exog`**: `True` (past-only and known-future numeric covariates)
- **`supports_past_only_covariates`**: `True`
- **`supports_heterogeneous_covariates`**: `True` (each series is passed as its own `TimeseriesType` with its own covariates, so `FoundationModel` sends every series in the same call, in calls of at most `max_series_per_call=64` series: the backend mixes the variates of all the series of a call in one attention, so its memory grows faster than linearly with the size of the call)
- **Supported quantiles**: `[0.1, 0.2, ..., 0.9]`; other levels raise a `ValueError`
- **Point forecast**: median (quantile `0.5`)
- **Horizon**: at most `future_len` steps, read from the loaded checkpoint (320 for `NX-AI/TiRex-2` and `NX-AI/TiRex-2-fevbench`, 928 for the gifteval checkpoints). A longer `steps` raises a `ValueError`, because the backend would return a shorter forecast with only a log warning.
- **Backend**: `pip install tirex-2` (requires Python >= 3.11)

| Parameter        | Type | Default  | Description                                                         |
|------------------|------|----------|---------------------------------------------------------------------|
| `model_id`       | str  | —        | HuggingFace model ID (e.g. `NX-AI/TiRex-2`). Must start with `NX-AI/TiRex-2`; any other id raises `ValueError`. |
| `model`          | obj  | `None`   | Pre-loaded model returned by `tirex2.load_model`. If `None`, loaded lazily on first `predict`. |
| `context_length` | int  | `2048`   | Max historical observations kept as context (the maximum of `NX-AI/TiRex-2`; the gifteval checkpoints accept up to 8192). |
| `device`         | str  | `'auto'` | Device placement: `'auto'` (CUDA > MPS > CPU), or exactly `'cuda'`, `'mps'` or `'cpu'` (the backend does not accept a device index such as `'cuda:1'`). |
| `predict_kwargs` | dict | `None`   | Extra kwargs forwarded to `forecast` (e.g. `tta_sign_flip=True` for sign-flip test-time augmentation, which roughly doubles the inference cost). `timeseries`, `prediction_length`, `output_type`, `yield_per_batch` and `return_inference_time` are set by the adapter and rejected. |

For each series, columns present in its future `exog` become future covariates spanning `context + horizon`, and columns present only in its `context_exog` become past covariates. Covariates must be numeric; encode categoricals as numbers before passing them. The backend left-pads series of different lengths and masks NaN in the context itself.

**License**: Apache-2.0, so loading the weights raises no `LicenseWarning`.

## TimeH2OAdapter: H2O.ai TimeH2O

- **`model_id` prefix**: `h2oai/timeh2o` (`h2oai/timeh2o-v1`, 109M parameters, and `h2oai/timeh2o-v1-tiny`, 6M parameters, which does not use covariates: the backend ignores them with a warning)
- **`allow_exog`**: `True` (known-future numeric and categorical covariates)
- **`supports_past_only_covariates`**: `False`
- **`supports_heterogeneous_covariates`**: `True` (`forecast_many` takes the covariates of each series separately, so `FoundationModel` sends every series in the same call, each with its own length and exog columns; the backend splits them into batches of about `batch_size` rows)
- **Supported quantiles**: any level in `(0, 1)`. The model predicts nine quantiles (`0.1` to `0.9`): levels between them are interpolated, and levels outside `[0.1, 0.9]` are extrapolated with a Gaussian tail
- **Point forecast**: median (quantile `0.5`)
- **Backend**: `pip install "h2ofm>=0.43"` (requires Python >= 3.12)
- **Access**: the weights are gated on the Hugging Face Hub (`requires_hf_auth=True`). Accept the conditions on the model card of each checkpoint with a Hugging Face account and authenticate (`hf auth login` or the `HF_TOKEN` environment variable); otherwise the first prediction raises a `GatedRepoError`

| Parameter        | Type | Default  | Description                                                         |
|------------------|------|----------|---------------------------------------------------------------------|
| `model_id`       | str  | required | HuggingFace model ID (e.g. `h2oai/timeh2o-v1`). Must start with `h2oai/timeh2o`; any other id raises `ValueError`. |
| `model`          | obj  | `None`   | Pre-loaded `h2ofm.TimeH2O`. If `None`, loaded lazily on first `predict`. |
| `context_length` | int  | `16384`  | Max historical observations kept as context (16384 is the maximum of the model). |
| `device`         | str  | `'auto'` | Device placement: `'auto'` (CUDA > CPU), `'cuda'`, `'cuda:1'`, `'cpu'`. MPS is not supported by h2ofm: `'mps'` (or `'auto'` on Apple Silicon without CUDA) falls back to CPU with a warning. |
| `batch_size`     | int  | `64`     | Approximate number of rows (targets and covariates) the backend runs at once. It changes speed and memory use, not the forecasts. Lower it if the GPU runs out of memory; the default of h2ofm (256) does not fit in 8 GB with series of thousands of observations. |
| `predict_kwargs` | dict | `None`   | Extra kwargs forwarded to `forecast_many` (e.g. `patch_ensemble`, default `True`, `clip_nonnegative` and `snap_integer`, default `False`). `contexts`, `horizon`, `past_covariates`, `future_covariates`, `quantile_levels` and `context_length` are set by the adapter and rejected. |

For each series, columns present in its future `exog` become future covariates spanning `context + horizon`; columns present only in its `context_exog` are ignored (`IgnoredArgumentWarning`). Numeric and boolean columns are passed as numbers (booleans as 0 and 1). String and categorical columns are passed as labels, which h2ofm encodes against the history of each series; to get that encoding for a boolean column, convert it to text (`.astype(str)`). NaN in the series and in numeric covariates is a missing value; infinite values raise a `ValueError`. Series of different lengths are forecast in the same call without padding. With future covariates, the first steps of the forecast also depend on `steps`.

A known covariate that is constant over the context and changes over the horizon (a price, or a 0/1 indicator that is 0 over the whole context) can make the prediction intervals very wide. The adapter issues a `FeatureOutOfRangeWarning` naming the series and columns (not with the tiny checkpoint); use a `context_length` that includes earlier changes of the column, or remove the column.

By default the backend averages the forecasts of every patch size (2, 4, 8 and 16 steps) whose window holds the context of the series, one pass per size: four passes up to 2048 observations, one above 8192. A longer context therefore needs fewer passes, which is why the default `context_length` is the maximum, and many short series are slow on CPU: `predict_kwargs={'patch_ensemble': False}` uses a single patch size, several times faster and somewhat less accurate.

**License**: the weights are released under the H2O Model Non-Commercial Licence v1.0, which allows only non-commercial use (research, testing, evaluation) and excludes production use, even when it is not commercial; loading them raises a `LicenseWarning` with a link to the license. The backend code (`h2ofm`) is Apache-2.0.

## ChakraTSAdapter: YHat Labs ChakraTS

- **`model_id` prefix**: `yhatlabs/ChakraTS-OS` (`yhatlabs/ChakraTS-OS-10M`, run locally with `yhatmodels`)
- **`allow_exog`**: `True` (past-only, known-future and categorical covariates)
- **`supports_past_only_covariates`**: `True`
- **`supports_heterogeneous_covariates`**: `True` (each series is passed with its own length and its own covariates, so `FoundationModel` sends every series in the same call; `yhatmodels` splits large calls into smaller passes)
- **Supported quantiles**: the 21 levels the model forecasts (`0.01`, `0.05`, every multiple of `0.05` up to `0.95`, `0.99`); any other level raises a `ValueError`
- **Point forecast**: median (quantile `0.5`)
- **Horizon**: no limit (horizons longer than 768 steps are forecast in blocks, each continuing from the median of the previous one)
- **Backend**: `pip install "yhatmodels>=0.1.3"`

| Parameter        | Type | Default  | Description                                                         |
|------------------|------|----------|---------------------------------------------------------------------|
| `model_id`       | str  | -        | HuggingFace model ID (e.g. `yhatlabs/ChakraTS-OS-10M`). Must start with `yhatlabs/ChakraTS-OS`; any other id raises `ValueError`. |
| `model`          | obj  | `None`   | Pre-loaded `yhatmodels.ChakraTS`. If `None`, loaded lazily on first `predict`. |
| `context_length` | int  | `32768`  | Max historical observations kept as context (the longest history the model reads); lower values (e.g. 8192) make long series faster on CPU. |
| `device`         | str  | `'auto'` | Device placement: `'auto'` lets `yhatmodels` choose (CUDA, then MPS when the installed torch can run the model on it, then CPU), or an explicit `'cuda'`, `'cuda:1'`, `'mps'`, `'cpu'`. |
| `predict_kwargs` | dict | `None`   | Extra kwargs forwarded to `ChakraTS.forecast`: `preset` (`'pro'`, the default of the model, or `'fast'`), `max_context`, `cross_series`. `data`, `h`, `quantiles`, `level`, `past`, `known`, `future`, `id_col`, `time_col`, `target_col` and `freq` are set by the adapter and rejected. |

For each series, columns present in its future `exog` become known covariates spanning `context + horizon`, and columns present only in its `context_exog` become past covariates. Numeric and boolean columns are passed as numbers; any other column is passed as a categorical covariate (its labels as text), which `yhatmodels` encodes per series. NaN in the series and in the numeric covariates are missing values; a missing label of a categorical covariate is a category of its own. `predict_kwargs={'cross_series': True}` forecasts the series without covariates in groups of 16, so their forecasts depend on the other series of the call.

**License**: the weights are licensed under the [Chakra Non-Commercial Model License v1.0](https://huggingface.co/yhatlabs/ChakraTS-OS-10M/blob/main/LICENSE.md) for non-commercial purposes only (such as research, evaluation and benchmarking); loading them raises a `LicenseWarning` with a link to the license. Built with ChakraTS-OS by YHat Labs. Before the first download, `yhatmodels` asks once to accept the license with a yhatlabs.com account (browser, a token in `YHAT_MODELS_TOKEN`, or `yhatmodels accept-license`); the adapter never accepts it on the user's behalf, and weights already in the Hugging Face cache are not checked. In unattended runs (CI, executed notebooks), set `YHATMODELS_NONINTERACTIVE=1` so that a missing acceptance raises a `LicenseNotAcceptedError` at once instead of waiting for the browser.

## CIprotoAdapter: Continuous Intelligence ci-proto

- **`model_id` prefix**: `ContinuousIntelligence/ci-proto` (run locally with `continuousintelligence`)
- **`allow_exog`**: `True` (past-only, known-future and categorical covariates)
- **`supports_past_only_covariates`**: `True`
- **`supports_heterogeneous_covariates`**: `True`
- **`max_series_per_call`**: `1` (a backend call with several series makes ci-proto forecast them jointly, so `FoundationModel` calls the backend once per series, each with its own length, dates and covariates; the time grows in proportion to the number of series)
- **Supported quantiles**: `[0.1, 0.2, ..., 0.9]`; any other level raises a `ValueError`
- **Point forecast**: median (quantile `0.5`)
- **Horizon**: no limit
- **Backend**: `pip install "continuousintelligence>=0.2.0"` (the first prediction downloads the two checkpoints, 1.3 GB, from the Hugging Face Hub, without an account or a token)

| Parameter        | Type | Default  | Description                                                         |
|------------------|------|----------|---------------------------------------------------------------------|
| `model_id`       | str  | -        | HuggingFace model ID (`ContinuousIntelligence/ci-proto`). Must start with `ContinuousIntelligence/ci-proto`; any other id raises `ValueError`. |
| `model`          | obj  | `None`   | Pre-loaded `continuousintelligence.Forecaster`. If `None`, loaded lazily on first `predict`. |
| `context_length` | int  | `16384`  | Max historical observations kept as context. The default is the longest history read by the standard checkpoint; with a larger value, series with more than 16384 observations are forecast with the long-context checkpoint. Lower values (e.g. 2048) make long series much faster on CPU. |
| `device`         | str  | `'auto'` | Device placement: `'auto'` (CUDA when available, otherwise CPU), `'cuda'` or `'cpu'`. The backend takes no device index (`'cuda:1'` raises a `ValueError` when the model is loaded) and does not support MPS: `'mps'` falls back to CPU with a warning. |
| `revision`       | str  | `None`   | Revision of the Hugging Face repository (a branch, a tag or a commit hash) the weights and the inference settings are downloaded from. `None` uses the latest one; a full commit hash always gives the same weights. |

For each series, columns present in its future `exog` become known covariates spanning `context + horizon`, and columns present only in its `context_exog` become past covariates. Numeric and boolean columns are passed as numbers; any other column is passed as a categorical covariate (its labels as integer codes), which the backend encodes per series. NaN in the series and in the numeric covariates are missing values; a missing label of a categorical covariate is a category of its own; infinite values raise a `ValueError` in the backend. With a `DatetimeIndex`, the backend adds calendar features derived from the dates (such as the hour of the day, the day of the week and a fixed set of holidays); for an index with a time zone they are those of UTC, not of the local time. With the settings published with the weights, the forecasts are not negative when the history has no negative values, and they are rounded to integers, quantiles included, when every observed value is an integer.

**Context length and cost**: the repository holds two checkpoints, and the backend chooses between them by the length of the history it receives: the standard one up to 16384 observations and the long-context one above. With the default `context_length` only the standard checkpoint is used. With a larger value, a series with more than 16384 observations is forecast with the long-context checkpoint, which has other weights and is kept in memory together with the standard one. The time and the memory of a forecast grow with the length of the context: on a laptop with an 8 GB GPU, a forecast of 24 steps of one series takes about 0.4 s with 512 observations, 7 s with 16384 and 15 s with 32768 (about 5 GB of GPU memory; 65536 observations do not fit). ci-proto is meant for a GPU: on CPU, the half-precision (`bfloat16`) setting published with the weights makes it much slower (about 40 s with 512 observations), so lower `context_length` or use a GPU.

**CPU**: with `continuousintelligence>=0.3.0`, the model can be loaded in single precision and passed already loaded as `model`. On the same laptop the forecast of 512 observations goes from about 40 s to about 3 s, with slightly different forecasts:

```python
from continuousintelligence import load_model
from skforecast.foundation import FoundationModel

model_id = "ContinuousIntelligence/ci-proto"
backend = load_model(model_id, device="cpu", tta_overrides={"bfloat16": False})
estimator = FoundationModel(model_id, model=backend)
```

This only works when `FoundationModel` is used directly. `ForecasterFoundation` clones its estimator, and the clone loads the model again with the published settings (as `set_params` does when `model_id`, `device` or `revision` change), so it has no effect through `ForecasterFoundation` or `backtesting_foundation`.

**License**: the weights and the library are released under the [ci-proto Code and Model Licence 1.0](https://huggingface.co/ContinuousIntelligence/ci-proto/blob/main/LICENCE), based on Apache 2.0, which allows research and commercial use, so loading the model raises no `LicenseWarning`. Its section 10 adds conditions (to include the licence, to display an attribution notice and to notify Continuous Intelligence once) for whoever distributes the code or the weights, or makes available outside their organisation a product or service that uses them; internal use is exempt.

## Tunable Parameters and Model Reload Cost

The parameters that can be changed after construction (via `set_params`, and therefore searched with `bayesian_search_foundation`) are exactly the keys returned by each adapter's `get_params()`. Any other key raises `ValueError`. Note that `model` / `pipeline` / `module` are constructor-only and are **not** settable.

Being accepted is not the same as being worth searching. Most adapters expose runtime settings that cannot improve accuracy: `device`, `device_map`, `torch_dtype`, `batch_size`, `mode` (local vs cloud inference), `show_progress`, `allow_auto_download`, and `max_horizon` (a ceiling only, the TimesFM model is recompiled for the requested `steps` regardless). Keep these fixed. `model_id` (and `checkpoint_version` on TS-ICL) does change accuracy, but it selects a different pre-trained model, so compare those with separate searches instead of mixing them into one search space.

| Adapter | Accepted by `set_params` (`get_params()` keys) | Worth searching | Changing these forces a model reload |
|---------|-----------------------------------------------|-----------------|--------------------------------------|
| ChronosAdapter | `model_id`, `cross_learning`, `context_length`, `device_map`, `torch_dtype`, `predict_kwargs` | `context_length`, `cross_learning`, (`predict_kwargs`) | `model_id`, `device_map`, `torch_dtype` |
| TimesFM25Adapter | `model_id`, `context_length`, `max_horizon`, `forecast_config_kwargs` | `context_length`, (`forecast_config_kwargs`) | **all of them** |
| TimesFM3Adapter | `model_id`, `context_length`, `device`, `predict_kwargs` | `context_length`, (`predict_kwargs`) | `model_id`, `device` |
| MoiraiAdapter | `model_id`, `context_length`, `device` | `context_length` | **all of them** |
| TabICLAdapter | `model_id`, `context_length`, `point_estimate`, `tabicl_config`, `temporal_features`, `show_progress` | `context_length`, `point_estimate`, `temporal_features`, (`tabicl_config`) | all except `show_progress` |
| TabPFNAdapter | `model_id`, `context_length`, `mode`, `point_estimate`, `tabpfn_model_config`, `temporal_features`, `show_progress` | `context_length`, `point_estimate`, `temporal_features`, (`tabpfn_model_config`) | all except `show_progress` |
| T0Adapter | `model_id`, `context_length`, `device_map`, `torch_dtype` | `context_length` | `model_id`, `device_map`, `torch_dtype` |
| TSICLAdapter | `model_id`, `checkpoint_version`, `context_length`, `device`, `allow_auto_download` | `context_length` | `checkpoint_version`, `allow_auto_download` (`device` only clears the cached resolved device) |
| NoriAdapter | `model_id`, `context_length`, `point_estimate`, `add_calendar_features`, `n_fourier_terms`, `nori_config` | `context_length`, `point_estimate`, `add_calendar_features`, `n_fourier_terms`, (`nori_config`) | `model_id`, `nori_config` |
| TimestralAdapter | `model_id`, `context_length`, `device`, `predict_kwargs` | `context_length`, (`predict_kwargs`) | `model_id`, `device` |
| TiRex2Adapter | `model_id`, `context_length`, `device`, `predict_kwargs` | `context_length`, (`predict_kwargs`) | `model_id`, `device` |
| TimeH2OAdapter | `model_id`, `context_length`, `device`, `batch_size`, `predict_kwargs` | `context_length`, (`predict_kwargs`) | `model_id`, `device`, `batch_size` |
| ChakraTSAdapter | `model_id`, `context_length`, `device`, `predict_kwargs` | `context_length`, (`predict_kwargs`) | `model_id`, `device` |
| CIprotoAdapter | `model_id`, `context_length`, `device`, `revision` | `context_length` | `model_id`, `device`, `revision` |

Parameters in parentheses are backend passthrough dicts: they can hold quality-relevant settings but are awkward to search, so treat them as advanced.

Two consequences that matter when tuning:

- **`context_length` is not uniformly cheap.** It reloads the model on TimesFM 2.5 (but **not** TimesFM 3.0), Moirai-2, TabICL and TabPFN-TS; it is free on Chronos-2, TimesFM 3.0, T0, TS-ICL, Nori, Timestral, TiRex-2, TimeH2O, ChakraTS and ci-proto.
- **Reset only on change.** All foundation adapters compare the old and new values first (via the shared `set_params` helper), so re-sampling an identical value never triggers a reload. A reload happens only when a reload-triggering key is set to a genuinely new value, for example sampling a different `context_length` on TimesFM 2.5, Moirai-2, TabICL or TabPFN-TS.

`model_id` forces a reload on every adapter except `TSICLAdapter`, where the checkpoint is selected by `checkpoint_version` instead.

## Common Behavior

All adapters implement the same minimal interface:

- `fit(series, exog=None)`: stores context and metadata; no training.
- `predict(steps, context, context_exog, exog, quantiles)`: returns a `dict[str, np.ndarray]` of shape `(steps, n_quantiles)` keyed by series name.
- `get_params()` / `set_params(**kwargs)`: sklearn-style parameter access.
- `allow_exog` / `supports_past_only_covariates` / `supports_heterogeneous_covariates` / `supports_nan_in_series`: class attributes read by `FoundationModel` to decide how exog and NaN are handled. When `supports_heterogeneous_covariates` is `False` (Chronos-2, TS-ICL, TabICL, TimesFM 3.0, T0, Timestral), `FoundationModel.predict` groups the series by their (past-only, future) exog columns and calls `adapter.predict` once per group; adapters never receive a batch with mixed covariate columns. When `supports_nan_in_series` is `False`, a context with NaN raises `ValueError` before the adapter is called (all current adapters accept NaN; Nori drops the NaN rows itself). When `max_series_per_call` is an integer (Timestral: 50, TiRex-2: 64, ci-proto: 1), `FoundationModel.predict` splits each group into consecutive chunks of at most that many series and calls `adapter.predict` once per chunk, because the cost per series, and the memory, of the backend grow with the size of the batch (for ci-proto, because a call with several series is forecast jointly, so the forecast of a series would depend on the others); `None` (every other adapter) sends each group in one call. When `requires_equal_length_context` is `True` (T0, Timestral), `FoundationModel` left-pads the context and the historical exog of each call with NaN to the length of its longest series.
- `supports_categorical_covariates` / `requires_hf_auth` / `requires_provider_auth` / `weights_repo_id` / `weights_in_hf_cache` / `backend_package` / `default_model_id` / `supported_quantiles`: descriptive class attributes. They are exposed, together with the ones above and the default `context_length`, through `get_model_info` and `list_adapters`. `supports_categorical_covariates` is `True` only for Chronos-2, Timestral, TimeH2O, ChakraTS and ci-proto (non-numeric covariates are passed natively); `requires_hf_auth` is `True` when the weights are gated on the Hugging Face Hub (only TimeH2O: accept the conditions on the model card and authenticate with `hf auth login` or `HF_TOKEN`); `requires_provider_auth` is `True` only for TabPFN-TS (Prior Labs token and license acceptance, outside the Hugging Face Hub) and ChakraTS (license acceptance with a yhatlabs.com account); `weights_repo_id` is the fixed Hugging Face repository of the backends that ignore `model_id` (`jingang/TabICL`, `Prior-Labs/tabpfn_3_5`, `taharnbl/TS-ICL`) and `None` when the weights are downloaded from `model_id`; `weights_in_hf_cache` is `False` only for TabPFN-TS, which keeps the weights in its own cache directory; `supported_quantiles` is `None` when any level in `(0, 1)` is accepted.

### Exog column validation at predict time

`FoundationModel.predict` (and therefore `ForecasterFoundation.predict`, `predict_interval`, `predict_quantiles`) validates, per series, the columns of the future `exog` against the historical exog used as context (the one stored by `fit`, or `context_exog` when `context` is given). The check is skipped on the internal backtesting path, where both come from the same DataFrame. On every path, before the adapter is called, the historical exog of each series is reindexed to the index of its context and the future `exog` to the forecast horizon; missing timestamps are filled with NaN and reported with a `MissingValuesWarning`. No columns are ever added: a series only carries its own exog columns. For adapters with `supports_past_only_covariates=False`, the historical columns without future values are removed before the adapter is called, also on the backtesting path, so the forecast is the same as without those columns (the backends of TabICL and TabPFN-TS do not discard them on their own).

| Situation (per series)                                  | Adapters with `supports_past_only_covariates=True` (Chronos-2, TS-ICL, TimesFM 3.0, Timestral, TiRex-2, ChakraTS, ci-proto) | Adapters with `supports_past_only_covariates=False` (TabICL, TabPFN-TS, T0, Nori, TimeH2O) |
|---------------------------------------------------------|---------------------------------------------------------------|---------------------------------------------------------------|
| Future `exog` column with no historical values          | `ValueError`                                                  | `ValueError`                                                  |
| Historical column with no future values (`exog=None` or a subset of columns) | Used as a past-only covariate, no warning        | Removed before calling the adapter, `IgnoredArgumentWarning` listing the columns and series |
| Same columns on both sides (any order)                  | OK                                                            | OK                                                            |

Backend libraries (`chronos-forecasting`, `timesfm`, `uni2ts`, `tabicl`, `tabpfn-time-series`, `tfc-t0`, `synthefy-nori`, `tsicl`, `timestral`, `tirex-2`, `h2ofm`, `yhatmodels`, `continuousintelligence`) are imported **lazily** inside the adapter method that needs them, so only the backend for the adapter you actually use needs to be installed.
