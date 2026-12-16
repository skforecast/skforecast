---
name: foundation-forecasting
description: >
  Forecasts time series zero-shot with pre-trained foundation models
  (Amazon Chronos-2 and Chronos-3, Google TimesFM 2.5/3.0, Salesforce Moirai 2.0, Soda-INRIA TabICL,
  Prior Labs TabPFN-TS, The Forecasting Company T0, EDF Lab TS-ICL, Synthefy Nori,
  Mistral AI Timestral, NX-AI TiRex-2, H2O.ai TimeH2O, YHat Labs ChakraTS,
  Continuous Intelligence ci-proto) via ForecasterFoundation and
  FoundationModel. Covers single and multi-series
  workflows, exogenous variables, prediction intervals / quantiles,
  backtesting, and inference-time parameter search (context_length tuning).
  Use when the user wants accurate forecasts without task-specific
  training, forecasts for short or new (cold-start) series, or pre-trained
  generalist models.
---

# Foundation Model Forecasting (Zero-Shot)

## When to Use

Use `ForecasterFoundation` when:
- You want **accurate forecasts without training** a model. The best pre-trained models are among the top performers in public benchmarks (GIFT-Eval, fev-bench).
- You have **very short histories** where ML models struggle.
- You need to forecast **cold-start** series (new product, new sensor).
- You have **many heterogeneous series** (different lengths, exogenous variables or missing values).

Trade-offs: prediction needs more computing resources (usually a GPU), and a forecaster trained on the user's data with well-designed features and exogenous variables can still be more accurate for a specific problem. Compare them with backtesting on the same folds.

Foundation models are **pre-trained on massive corpora** — `fit()` does not train them; it only stores the recent context and metadata.

### Related skills

- **Prerequisite**: `choosing-a-forecaster` (the first comparison for a new problem: a model you train, a foundation model and a baseline)
- **Alongside**: `baseline-forecasting` (compare the zero-shot model against a naive rule with MASE)
- **Alongside**: `forecasting-single-series` / `forecasting-multiple-series` (the trained candidate to compare it with)
- **Next**: `hyperparameter-optimization` (tune `context_length` with `bayesian_search_foundation`)
- **Next**: `metric-selection` (probabilistic metrics for the native quantile output)

## Stop Conditions

Scan before writing code. Each row lists a rule, the symptom when it is broken, and the recovery. Full pitfall catalog: the `troubleshooting-common-errors` skill.

| Rule | Symptom | Recovery |
|------|---------|----------|
| `fit()` stores context only; it never trains the model | Expecting training to happen or weights to update | Treat the model as pre-trained; evaluate with `backtesting_foundation` |
| `cv.refit` and `cv.fixed_train_size` are overridden by `backtesting_foundation` | `IgnoredArgumentWarning` when `refit=True` or `fixed_train_size=False` | Evaluating it alone: leave them at their defaults. Comparing it with trained models: share their `cv` (`refit=True, fixed_train_size=False`) and pass `suppress_warnings=True`. The context window expands per fold either way |
| Not every adapter uses `exog`, and fewer use past-only or categorical covariates (column "Exog" in [Choosing a Model](#choosing-a-model)) | `IgnoredArgumentWarning`, forecast made without `exog` | Pick an exog-capable adapter when covariates matter |
| Exog columns that are not known in advance must be declared in `past_only_exog` of `FoundationModel` | `MissingExogWarning` at predict time; backtest metric better than in production, because every fold receives the future values of all the `exog` columns | `FoundationModel(model_id, past_only_exog=[...])` |
| Several adapters accept only a fixed set of quantile levels (column "Quantiles") | Requested quantile rejected or unsupported | Request only supported quantiles, or use an adapter allowing any quantile in (0, 1) |
| Each backend library must be installed separately | `ModuleNotFoundError` / `ImportError` on first use | `pip install` the matching backend (see Installation) |
| Tuning uses `bayesian_search_foundation`, never `bayesian_search_forecaster*` | `TypeError` on the forecaster type or on `OneStepAheadFold` | Call `bayesian_search_foundation` with a `TimeSeriesFold` |
| Weights marked "Restricted" in the column "Commercial use" are released under licenses that restrict commercial use (terms vary by provider); no warning does not mean a model is unrestricted | `LicenseWarning` on first model load | Review the linked license (`get_model_info(model_id).license_url`) and the reference of the adapter before commercial use; suppress the warning with `suppress_warnings=True` if already reviewed |
| Some weights need an account before the first download: TimeH2O (gated on the Hugging Face Hub), TabPFN-TS (Prior Labs token) and ChakraTS (license accepted with a yhatlabs.com account) | `GatedRepoError`, or a first model load that fails or waits for a browser | Follow the reference of the adapter before the first use, above all in unattended runs (CI, executed notebooks) |

## Installation

Foundation model backends are **not** bundled with skforecast. Install only the backend(s) you need:

```bash
pip install chronos-forecasting    # For Chronos-2
pip install "chronos-forecasting>=3.0"  # For Chronos-3 (also valid for Chronos-2)
pip install "timesfm[torch]"       # For TimesFM 2.5 and 3.0
pip install uni2ts "pandas>=2.3"  # For Moirai 2.0
pip install "numpy>=2" "scipy>=1.13"  # After uni2ts, which downgrades them (ignore the pip conflict message)
pip install "tabicl[forecast]"     # For TabICL
pip install "tabpfn-time-series>=1.3"  # For TabPFN-TS
pip install "tfc-t0[torch]>=0.6"   # For T0
pip install "tsicl>=0.3.0"         # For TS-ICL (Python >= 3.12)
pip install synthefy-nori          # For Nori
pip install "timestral @ git+https://github.com/mistralai/timestral.git"  # For Timestral (not on PyPI)
pip install tirex-2                # For TiRex-2 (Python >= 3.11)
pip install "h2ofm>=0.43"          # For TimeH2O (Python >= 3.12)
pip install "yhatmodels>=0.1.3"    # For ChakraTS
pip install "continuousintelligence>=0.3.0"  # For ci-proto
```

Models are downloaded from HuggingFace on first use.

The backends of Moirai 2.0 and TabPFN-TS depend on `gluonts`, which requires pandas 2: installing them in an environment with pandas 3 downgrades it to pandas 2.3.

## Quick Start (single series)

```python
import pandas as pd
from skforecast.foundation import FoundationModel, ForecasterFoundation

# Data must have a DatetimeIndex with a frequency
data = pd.read_csv('data.csv', index_col='date', parse_dates=True).asfreq('h')

# 1. Configure a foundation model (adapter is resolved from model_id)
model = FoundationModel(
    model_id='autogluon/chronos-2-small',
    context_length=2048,      # Adapter-specific default: see Choosing a Model
    device_map='auto',        # 'auto' picks CUDA > MPS > CPU
)

# 2. Wrap it in ForecasterFoundation for the skforecast API
forecaster = ForecasterFoundation(estimator=model)

# 3. "Fit" only stores the last context_length observations (no training)
forecaster.fit(series=data['target'])

# 4. Point forecast — returns long-format DataFrame: columns ['level', 'pred']
predictions = forecaster.predict(steps=24)
```

## Multi-Series (Global Zero-Shot Model)

Pass a wide `DataFrame`, a long-format `DataFrame` (MultiIndex), or a
`dict[str, pd.Series]` to `fit`.

The series do not need to be aligned: they can have different lengths and
time spans, a different subset of exog columns each, and NaN values. Each series
is forecast from its own context and horizon, so no padding or imputation is
required before `fit`. See the user guide
[Foundation models with series of different lengths, exogenous variables and missing values](https://skforecast.org/latest/user_guides/foundation-forecasting-with-heterogeneous-series.html)
for a worked example, and "Missing values" and "Series in a batch" in the reference
of each adapter for what depends on the model.

```python
# series: wide DataFrame — each column is one series
forecaster.fit(series=series)

# Forecast all series
predictions = forecaster.predict(steps=24)

# Forecast a subset
predictions = forecaster.predict(steps=24, levels=['series_1', 'series_2'])
```

## With Exogenous Variables

The column "Exog" of the table in [Choosing a Model](#choosing-a-model) says what each adapter uses: `future` (covariates whose values are known over the horizon), `past` (past-only covariates) and `categorical` (non-numeric columns, passed natively). An adapter with "No" ignores `exog` with an `IgnoredArgumentWarning`. At predict time the future `exog` columns are validated per series against the historical exog: a future column with no history raises `ValueError`, and so does a column that is numeric in one and text in the other; a historical column with no future values is a past-only covariate, used by the adapters with `past` (`supports_past_only_covariates=True`) and ignored by the others. Series in a multi-series input may differ in length and in their exog columns: each series is forecast with its own columns, and adapters whose backend needs identical columns per batch (`supports_heterogeneous_covariates=False`) are called once per group of series sharing the same columns, so a series is never forecast with the exog columns of another (its forecast can still change slightly with the series that share the call, by floating point rounding or, as in Chronos-2 and Chronos-3 with `cross_learning=True`, by design).

```python
# Historical + future exog (must cover the forecast horizon)
forecaster.fit(series=data['target'], exog=exog_train)

predictions = forecaster.predict(steps=24, exog=exog_test)
```

Declare the columns whose future values are not known in advance in `past_only_exog` of `FoundationModel` (str or list of str):

```python
# 'promo' is known in advance, 'competitor_sales' only up to today
model = FoundationModel(
    model_id='autogluon/chronos-2-small',
    past_only_exog=['competitor_sales'],
)
forecaster = ForecasterFoundation(estimator=model)
forecaster.fit(series=data['target'], exog=data[['promo', 'competitor_sales']])
predictions = forecaster.predict(steps=24, exog=exog_future[['promo']])
```

The declared columns are removed from the future `exog` when present, so `backtesting_foundation` and `bayesian_search_foundation` take one `exog` with every column and, in each fold, the model sees the declared ones only up to the forecast origin. A historical column that is neither declared nor in the future `exog` issues a `MissingExogWarning`. Details (validation, adapters without support, how to silence the warning): [references/adapters-common.md](references/adapters-common.md).

## Prediction Intervals and Quantiles

Foundation models output native quantile forecasts — no bootstrapping or conformal calibration is required.

```python
# Interval (lower/upper bounds from the model's quantiles)
predictions = forecaster.predict_interval(
    steps=24,
    interval=[0.1, 0.9],   # 80% prediction interval (quantiles, 0-1 scale)
)
# Columns: ['level', 'pred', 'lower_bound', 'upper_bound']; 'pred' is predict()

# Explicit quantiles
predictions = forecaster.predict_quantiles(
    steps=24,
    quantiles=[0.1, 0.5, 0.9],
)
# Columns: ['level', 'q_0.1', 'q_0.5', 'q_0.9']
```

The levels that can be requested depend on the adapter (column "Quantiles" in [Choosing a Model](#choosing-a-model)): `any` level in `(0, 1)`; `deciles`, a subset of `[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]`; `0.01 grid`, any level on a 0.01 grid in `[0.01, 0.99]` (e.g. `0.05`, `0.37`); or `21 levels`: `0.01`, `0.05`, every multiple of `0.05` up to `0.95`, and `0.99`. Any other level raises a `ValueError`.

`pred` of `predict_interval` (and of `backtesting_foundation` with `quantiles`) is the
point forecast of `predict`: the median, except for the adapters with `point_estimate`
(TabICL and Nori, mean by default; TabPFN-TS, median by default). The mean can fall
outside the interval of a skewed distribution.

## Choosing a Model

| Model (`model_id` prefix) | Exog | Quantiles | Commercial use | Default context | Best for | Reference |
|---|---|---|---|---:|---|---|
| `autogluon/chronos-2-*` (Amazon) | past, future, categorical | any | - | 8192 | General-purpose, cross-series info | [chronos](references/adapter-chronos.md) |
| `amazon/chronos-3-*` (Amazon) | past, future, categorical | any | - | 32768 | Long context, five sizes from 25M to 1.5B parameters, integer and non-negative forecasts for count series | [chronos3](references/adapter-chronos3.md) |
| `google/timesfm-2.5-*` (Google) | No | deciles | - | 512 | Long-horizon point/quantile forecasts | [timesfm25](references/adapter-timesfm25.md) |
| `google/timesfm-3.0-*` (Google) | past, future | deciles | Restricted | 2048 | Long-horizon point/quantile forecasts | [timesfm3](references/adapter-timesfm3.md) |
| `Salesforce/moirai-2.0-*` (Salesforce) | No | deciles | Restricted | 2048 | Multivariate pretraining, probabilistic forecasts | [moirai](references/adapter-moirai.md) |
| `soda-inria/tabicl` (Soda-INRIA) | future | any | - | 4096 | Tabular in-context learning | [tabicl](references/adapter-tabicl.md) |
| `priorlabs/tabpfn-ts` (Prior Labs) | future | any | Restricted | 32768 | Tabular foundation model, long context | [tabpfn](references/adapter-tabpfn.md) |
| `theforecastingcompany/t0` (TFC) | future | any | - | 8192 | Probabilistic forecasts | [t0](references/adapter-t0.md) |
| `Synthefy/Nori` (Synthefy) | future | any | - | 4096 | Tabular foundation model | [nori](references/adapter-nori.md) |
| `taharnbl/TS-ICL` (EDF Lab) | past, future | 0.01 grid | Restricted | 4096 | Fine-grained quantile grid | [tsicl](references/adapter-tsicl.md) |
| `mistralai/Timestral-*` (Mistral AI) | past, future, categorical | 21 levels | Restricted | 4096 | Long context (the 209M checkpoint is the most accurate) | [timestral](references/adapter-timestral.md) |
| `NX-AI/TiRex-2` (NX-AI) | past, future | deciles | - | 2048 | Series with different covariates in one call, horizons up to 320 steps | [tirex2](references/adapter-tirex2.md) |
| `h2oai/timeh2o-*` (H2O.ai) | future, categorical | any | Restricted | 16384 | Long context, series with different covariates in one call | [timeh2o](references/adapter-timeh2o.md) |
| `yhatlabs/ChakraTS-OS-10M` (YHat Labs) | past, future, categorical | 21 levels | Restricted | 32768 | Small (10.6M parameters, fast on CPU) | [chakrats](references/adapter-chakrats.md) |
| `ContinuousIntelligence/ci-proto` (Continuous Intelligence) | past, future, categorical | deciles | - | 16384 | Long context (a second checkpoint for more than 16384 observations), non-negative and integer forecasts for count series; one backend call per series | [ciproto](references/adapter-ciproto.md) |

The adapter is resolved automatically from the `model_id` prefix, so there is no need to import adapter classes directly. A repository that shares a prefix but cannot be loaded by the adapter raises a `ValueError` with the reason (see the reference file of the adapter).

Each model has its own reference file (last column). Read the one of the model in use together with [references/adapters-common.md](references/adapters-common.md), which applies to every adapter.

For a first comparison, use `autogluon/chronos-2-small`: Apache-2.0, small enough for a CPU and the model measured against LightGBM in the `choosing-a-forecaster` skill. The other models are not part of that measurement: the [benchmark of foundation models](https://skforecast.org/latest/user_guides/foundation-models-benchmark.html) compares the error and the time of all of them.

To check what a model supports before installing its backend or loading its weights, use `get_model_info` (one `model_id`) or `list_adapters` (one entry per adapter, or a DataFrame with `as_frame=True`). Both return a frozen `FoundationModelInfo` read from the adapter classes, so it always matches the installed skforecast version; prefer it over hard-coding the table above.

```python
from skforecast.foundation import get_model_info, list_adapters

info = get_model_info('google/timesfm-3.0-pytorch')
info.allow_exog, info.supported_quantiles  # supported_quantiles None = any level in (0, 1)
info.backend_package                       # 'timesfm[torch]', as passed to pip install
info.license, info.license_url             # SPDX id (or model card license name) and link, always informed
info.commercial_use_restricted             # True if the license restricts commercial use
info.requires_hf_auth                      # gated on the Hugging Face Hub (TimeH2O)
info.requires_provider_auth                # provider account/license acceptance (TabPFN, Prior Labs)
info.weights_repo_id                       # HF repo the weights come from, e.g. 'jingang/TabICL' for TabICL
info.weights_in_hf_cache                   # False when the weights are not in the HF Hub cache (TabPFN)

list_adapters(as_frame=True)  # DataFrame, one row per adapter; default: list of FoundationModelInfo
```

"Restricted" in the column "Commercial use" means that loading the weights raises a `LicenseWarning` naming the license and a link to it; a `-` is not a confirmation that the model is unrestricted.

## Backtesting

Use the dedicated `backtesting_foundation` function — it is the only backtester that accepts a `ForecasterFoundation`. Internally `cv` is deep-copied and forced to `refit=True`, `fixed_train_size=False`, so the context window expands with each fold up to `context_length`; no weights are ever trained. Probabilistic output is requested via `quantiles`, not `interval`.

```python
from skforecast.model_selection import backtesting_foundation, TimeSeriesFold

cv = TimeSeriesFold(
    steps=24,
    initial_train_size=len(series) - 200,
    refit=False,      # Overridden internally; passing True emits IgnoredArgumentWarning
)

metric, predictions = backtesting_foundation(
    forecaster=forecaster,
    series=series,
    cv=cv,
    metric='mean_absolute_error',
    quantiles=[0.1, 0.5, 0.9],   # Native model quantiles; no bootstrapping
)
# metric columns: levels, mean_absolute_error, coverage, interval_width, n_evaluated
# predictions columns: level, fold, step, y_true, pred, q_0.1, q_0.5, q_0.9
```

To compare with a model you train (`backtesting_forecaster`) or a statistical model
(`backtesting_stats`), pass the same `cv` to the three functions, with
`refit=True, fixed_train_size=False`: the foundation model always forecasts from the
history up to each fold, so the trained model must be refitted in each fold to use the
same data. `backtesting_foundation` then warns that those arguments do not apply to it;
pass `suppress_warnings=True`.

The metrics (and `n_evaluated`) use `pred`, the point forecast of `predict`, so they
are the same with or without `quantiles`; the 0.5 quantile is not added when it is not
requested. With two quantiles, optionally
with the median (`[0.1, 0.9]` or `[0.1, 0.5, 0.9]`), `metric` also reports the
empirical `coverage` of the interval they define and its mean width
(`interval_width`). With other quantiles they are not added.

## Tuning Inference-Time Parameters

No weights are trained, so tuning means choosing how the pre-trained model is
queried. `context_length` is the highest-impact parameter. Use
`bayesian_search_foundation` (`TimeSeriesFold` only, no `lags`, no `n_jobs`):

```python
from skforecast.model_selection import bayesian_search_foundation, TimeSeriesFold

def search_space(trial):
    return {
        'context_length': trial.suggest_categorical('context_length', [512, 1024, 2048, 4096]),
    }

results, study = bayesian_search_foundation(
    forecaster=forecaster,
    series=series,
    cv=cv,
    search_space=search_space,
    metric='mean_absolute_error',
    n_trials=30,
    return_best=True,
)
```

Keys are validated against the adapter's `get_params()`. Search
`context_length` and the adapter's quality-relevant parameters; runtime
settings (`device`, `torch_dtype`, `mode`, `show_progress`, `max_horizon`) are
accepted but cannot improve accuracy, and several parameters force an expensive
model reload per trial. Per-adapter matrix:
[references/adapters-common.md](references/adapters-common.md).

## Override the Stored Context

Pass `context` at predict time to forecast from a different window without
refitting — useful for one-off predictions or custom backtesting loops:

```python
predictions = forecaster.predict(
    steps=24,
    context=new_window,        # pandas Series / DataFrame / dict
    context_exog=new_exog,     # Only with exog-aware adapters
    exog=future_exog,
)
```

If `context` is longer than the adapter's `context_length`, it is trimmed
automatically to the last `context_length` observations.

## Common Mistakes

1. **Expecting `fit()` to train the model**: it only stores context. The weights come from HuggingFace.
2. **Index without frequency**: call `series.asfreq('h')` (or similar) before `fit` — skforecast requires a frequency.
3. **Passing `exog` to an adapter that ignores it** (TimesFM 2.5, Moirai 2.0): ignored with an `IgnoredArgumentWarning`. Check the column "Exog" in [Choosing a Model](#choosing-a-model).
4. **Requesting unsupported quantiles**: only the adapters with `any` in the column "Quantiles" accept arbitrary levels; the others raise a `ValueError` outside their fixed levels.
5. **Large model downloads**: first call can be slow; consider using smaller variants (`*-small`) for experimentation.
6. **Forgetting to install the backend**: each foundation model requires its own library (see [Installation](#installation)). Install only the one(s) you need.
7. **Tuning a parameter that forces a model reload**: `model_id` and device/dtype arguments reload the model on every trial, and `context_length` does the same on TabICL and TabPFN-TS (TimesFM 2.5 and Moirai 2.0 keep the loaded weights; TimesFM 3.0 is unaffected). Full matrix: [references/adapters-common.md](references/adapters-common.md).
8. **Passing categorical covariates to an adapter that does not accept them**: only the adapters with `categorical` in the column "Exog" take non-numeric columns natively; the others need numeric covariates (most raise a `ValueError` otherwise). `ForecasterFoundation` has no `transformer_exog`, so encode categoricals as numbers in `exog` before passing it to `fit` and `predict`.
9. **Passing a future `exog` column that was not in the historical exog** (`fit` without that column, or `context` without `context_exog`): `ValueError` on every adapter. Pass the same columns to `fit` (or `context_exog`) and to `predict`.
10. **Not declaring the exog columns that are not known in advance**: predicting without their future values issues a `MissingExogWarning`, and a backtest gives their future values to the model, so its metric is too optimistic. Declare them in `past_only_exog` of `FoundationModel`. Only the adapters with `past` in the column "Exog" use them; the others ignore them (`IgnoredArgumentWarning` when they are declared) and the forecast is the same as without those columns.
11. **Skipping the reference of the adapter in use**: it holds the behavior of that backend that changes the forecast, or its cost, without raising an error. Two cases give misleading results:
    - Timestral and TimeH2O with a known covariate that is constant over the context and changes over the horizon (a price that has not moved, or a 0/1 indicator that is 0 over the whole context): the upper quantiles, and sometimes the median, can become very large (`FeatureOutOfRangeWarning`), and the first steps of the forecast depend on `steps`. See [adapter-timestral.md](references/adapter-timestral.md) and [adapter-timeh2o.md](references/adapter-timeh2o.md).
    - ci-proto with a `context_length` above 16384: series longer than that are forecast with a second checkpoint, which has other weights, with no warning. See [adapter-ciproto.md](references/adapter-ciproto.md).
12. **Predicting a series whose last `context_length` observations are all NaN**: the model has nothing to forecast from, so the series is not sent to it and its predictions are NaN, with a `MissingValuesWarning` that names it (a `ValueError` if no series to predict has observed values in its context). Use a larger `context_length`, impute the series or exclude it with `levels`.

## References

- One file per adapter, linked in the column "Reference" of the table in [Choosing a Model](#choosing-a-model): `references/adapter-<name>.md`, where `<name>` is the adapter class name without the `Adapter` suffix, in lowercase (`ChronosAdapter`: `adapter-chronos.md`). It holds the `model_id` prefix, capabilities, quantiles, backend, constructor parameters, known issues, cost and license terms of that adapter. Read only the file of the adapter in use.
- [references/adapters-common.md](references/adapters-common.md): what applies to every adapter (tunable parameters and model reload cost, how exog, NaN and batches of series are handled, and how exog columns are validated at predict time). Read it together with the adapter file.

See the user guide [Foundation models with series of different lengths, exogenous variables and missing values](https://skforecast.org/latest/user_guides/foundation-forecasting-with-heterogeneous-series.html) for a worked example in `predict` and backtesting, and for the errors and warnings related to this kind of data.
