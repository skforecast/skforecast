# Foundation Adapters: Common Behavior

## Contents

- Tunable parameters and model reload cost
- Common behavior (interface and class attributes)
- Exog column validation at predict time
- Past-only covariates (`past_only_exog`)

`FoundationModel` resolves the adapter automatically from `model_id`. All keyword arguments passed to `FoundationModel(...)` beyond `model_id` and `past_only_exog` are forwarded to the chosen adapter's `__init__`. `past_only_exog` (str, list of str or `None`, keyword-only) belongs to `FoundationModel` and works the same for every adapter: it names the exog columns whose future values are not known in advance (see [Past-only covariates](#past-only-covariates-past_only_exog)).

```python
from skforecast.foundation import FoundationModel

model = FoundationModel(
    model_id='amazon/chronos-3-small',
    device_map='auto',
)
```

Each adapter has its own reference file, `adapter-<name>.md`, where `<name>` is
the class name without the `Adapter` suffix, in lowercase (`adapter-chronos.md`,
`adapter-timesfm25.md`). It is self-contained: `model_id` prefix, capabilities,
quantiles, backend and constructor parameters of that adapter. This file applies
to every adapter (which parameters are worth searching and which force a model
reload, how exog, NaN and batches of series are handled, and how exog columns
are validated at predict time), so read it together with the file of the adapter
in use.

## Tunable Parameters and Model Reload Cost

The parameters that can be changed after construction (via `set_params`, and therefore searched with `bayesian_search_foundation`) are exactly the keys returned by each adapter's `get_params()`. Any other key raises `ValueError`. `FoundationModel.set_params` (and `ForecasterFoundation.set_params`) also accepts `past_only_exog`, which is not searchable: `bayesian_search_foundation` takes it from the forecaster and applies it to every trial. Note that `model` is **not** a parameter of `set_params`: replace it with `set_model(model)` (on `FoundationModel` and `ForecasterFoundation`), which keeps the parameters and the fit.

**A model loaded by the user** (for example a fine-tuned model) is passed in `model` on every adapter: `FoundationModel(model_id, model=finetuned_model)`. Chronos-2 and Moirai 2.0 took it in `pipeline` and `module`, deprecated since 0.28.0 (`FutureWarning`, removed in 0.30.0). The object is shared, not copied, with the clone made by `ForecasterFoundation` and with the copies of `bayesian_search_foundation`, so every trial predicts with it without loading weights. A `set_params` call (or a searched parameter) that forces a model reload (last column of the table) discards it with an `IgnoredArgumentWarning`, and the adapter loads its own weights. `FoundationModel` sets its PyTorch module (the object itself or its `model` attribute, as in Chronos-2 and TimesFM) to evaluation mode before predicting (it stays so in your own code). `copy.deepcopy` shares the object too, and `save_forecaster` does not save it (see **Saving**).

**Weights from a path or a repository.** `model` also accepts the location of the weights, loaded lazily on the first `predict`: a local folder or checkpoint file (for example one written with `save_pretrained` after fine-tuning) or a Hugging Face repository `'owner/name'` (a private one needs credentials): `FoundationModel("autogluon/chronos-2-small", model="./chronos2-ft")`. The reference of each adapter says which locations it accepts; `s3://` and `hf://` URLs are not. `model_id` still names the base model (adapter, license warning, `get_model_info`), and the weights must have its architecture: a checkpoint of another family loads but fails when predicting. A local path is stored as an absolute path, resolved from the working directory, and a path that does not exist raises `FileNotFoundError` when the estimator is created; a string of the form `'owner/name'` that is not a local path is read as a repository, which raises `ValueError` if it belongs to another adapter or is not supported. Clones, the copies of `bayesian_search_foundation`, and a `set_params` that forces a reload load again from the same location; a change of `model_id` discards it with an `IgnoredArgumentWarning`, so the trials of a search over `model_id` use the base weights from the first change on. Load only checkpoints you trust: some backends read them with `torch.load(weights_only=False)` (TS-ICL).

**Saving.** The weights that the adapter loads itself are not saved: `save_forecaster` (and `copy.deepcopy`) leave them out, and they are loaded again on the first `predict` after loading. The machine where the forecaster is loaded needs the backend installed and the weights in its cache, or a connection to download them (with the credentials, for the models that require them). When `model` is the location of the weights, the location is saved instead: the target machine needs the weights at the same absolute path, or access to the repository. A model object passed in `model` is not saved either (`save_forecaster` and pickle issue a `SaveLoadSkforecastWarning`, also when loading): the loaded forecaster raises a `ValueError` in `predict` until the object is passed again with `forecaster.set_model(model)`, without fitting again (`set_model(None)` uses the weights of `model_id` instead). To keep a fine-tuned model across saves, write it to disk and pass that location in `model`: the location is saved and the weights are loaded from it.

Being accepted is not the same as being worth searching. Most adapters expose runtime settings that cannot improve accuracy: `device`, `device_map`, `torch_dtype`, `batch_size`, `mode` (local vs cloud inference), `show_progress`, `allow_auto_download`, and `max_horizon` (a ceiling only, the TimesFM model is recompiled for the requested `steps` regardless). Keep these fixed. `model_id` (and `checkpoint_version` on TS-ICL) does change accuracy, but it selects a different pre-trained model, so compare those with separate searches instead of mixing them into one search space.

| Adapter | Accepted by `set_params` (`get_params()` keys) | Worth searching | Changing these forces a model reload |
|---------|-----------------------------------------------|-----------------|--------------------------------------|
| ChronosAdapter | `model_id`, `cross_learning`, `context_length`, `device_map`, `torch_dtype`, `predict_kwargs` | `context_length`, `cross_learning`, (`predict_kwargs`) | `model_id`, `device_map`, `torch_dtype` |
| Chronos3Adapter | `model_id`, `cross_learning`, `context_length`, `device_map`, `torch_dtype`, `predict_kwargs` | `context_length`, `cross_learning`, (`predict_kwargs`) | `model_id`, `device_map`, `torch_dtype` |
| TimesFM25Adapter | `model_id`, `context_length`, `max_horizon`, `forecast_config_kwargs` | `context_length`, (`forecast_config_kwargs`) | `model_id` (the others only recompile the loaded model) |
| TimesFM3Adapter | `model_id`, `context_length`, `device`, `predict_kwargs` | `context_length`, (`predict_kwargs`) | `model_id`, `device` |
| MoiraiAdapter | `model_id`, `context_length`, `device` | `context_length` | `model_id`, `device` (`context_length` only rebuilds the inference wrapper) |
| TabICLAdapter | `model_id`, `context_length`, `point_estimate`, `tabicl_config`, `temporal_features`, `show_progress` | `context_length`, `point_estimate`, `temporal_features`, (`tabicl_config`) | all except `show_progress` |
| TabPFNAdapter | `model_id`, `context_length`, `mode`, `point_estimate`, `tabpfn_model_config`, `temporal_features`, `show_progress` | `context_length`, `point_estimate`, `temporal_features`, (`tabpfn_model_config`) | all except `show_progress` |
| T0Adapter | `model_id`, `context_length`, `device_map`, `torch_dtype` | `context_length` | `model_id`, `device_map`, `torch_dtype` |
| TSICLAdapter | `model_id`, `checkpoint_version`, `context_length`, `device`, `allow_auto_download` | `context_length` | `checkpoint_version`, `device`, `allow_auto_download` |
| NoriAdapter | `model_id`, `context_length`, `point_estimate`, `add_calendar_features`, `n_fourier_terms`, `nori_config` | `context_length`, `point_estimate`, `add_calendar_features`, `n_fourier_terms`, (`nori_config`) | `model_id`, `nori_config` |
| TimestralAdapter | `model_id`, `context_length`, `device`, `predict_kwargs` | `context_length`, (`predict_kwargs`) | `model_id`, `device` |
| TiRex2Adapter | `model_id`, `context_length`, `device`, `predict_kwargs` | `context_length`, (`predict_kwargs`) | `model_id`, `device` |
| TimeH2OAdapter | `model_id`, `context_length`, `device`, `batch_size`, `predict_kwargs` | `context_length`, (`predict_kwargs`) | `model_id`, `device`, `batch_size` |
| ChakraTSAdapter | `model_id`, `context_length`, `device`, `predict_kwargs` | `context_length`, (`predict_kwargs`) | `model_id`, `device` |
| CIprotoAdapter | `model_id`, `context_length`, `device`, `revision` | `context_length` | `model_id`, `device`, `revision` |

Parameters in parentheses are backend passthrough dicts: they can hold quality-relevant settings but are awkward to search, so treat them as advanced.

Two consequences that matter when tuning:

- **`context_length` is not uniformly cheap.** It reloads the model on TabICL and TabPFN-TS; on TimesFM 2.5 it only recompiles the loaded model and on Moirai 2.0 it only rebuilds the inference wrapper (no reload); it is free on Chronos-2, Chronos-3, TimesFM 3.0, T0, TS-ICL, Nori, Timestral, TiRex-2, TimeH2O, ChakraTS and ci-proto.
- **Reset only on change.** All foundation adapters compare the old and new values first (via the shared `set_params` helper), so re-sampling an identical value never triggers a reload. A reload happens only when a reload-triggering key is set to a genuinely new value, for example sampling a different `context_length` on TabICL or TabPFN-TS.

`model_id` forces a reload on every adapter except `TSICLAdapter`, where the checkpoint is selected by `checkpoint_version` instead.

## Common Behavior

All adapters implement the same minimal interface:

- `fit(series, exog=None)`: stores context and metadata; no training.
- `predict(steps, context, context_exog, exog, quantiles)`: receives the quantile levels as a list of Python `float` (`FoundationModel` converts `int` and numpy levels, a numpy scalar through its decimal value, so `numpy.float32(0.1)` arrives as `0.1`; the output columns keep the levels as given) and returns a `dict[str, np.ndarray]` keyed by series name, of shape `(steps, 1)` without quantiles and `(steps, n_quantiles)` with them, or `(steps, 1 + n_quantiles)`, the point forecast first, when `point_forecast_source` is `"same_call"`.
- `get_params()` / `set_params(**kwargs)`: sklearn-style parameter access.
- `allow_exog` / `supports_past_only_covariates` / `supports_heterogeneous_covariates` / `supports_nan_in_series`: class attributes read by `FoundationModel` to decide how exog and NaN are handled. When `supports_heterogeneous_covariates` is `False` (Chronos-2, Chronos-3, TS-ICL, TabICL, TimesFM 3.0, T0, Timestral), `FoundationModel.predict` groups the series by their (past-only, future) exog columns and calls `adapter.predict` once per group; adapters never receive a batch with mixed covariate columns. When `supports_nan_in_series` is `False`, a context with NaN raises `ValueError` before the adapter is called (all current adapters accept NaN; Nori drops the dates with NaN in the series itself). On every path, a series whose context has no observed value (its last `context_length` observations are all NaN) is never sent to an adapter: `FoundationModel.predict` returns its rows with NaN predictions and names it in a `MissingValuesWarning` (the first 5 series and the number of the remaining ones), its future exog is neither aligned nor validated, and a `ValueError` is raised if no series to predict has observed values. When `max_series_per_call` is an integer (Timestral: 50, TiRex-2: 64, ci-proto: 1), `FoundationModel.predict` splits each group into consecutive chunks of at most that many series and calls `adapter.predict` once per chunk, because the cost per series, and the memory, of the backend grow with the size of the batch (for ci-proto, because a call with several series is forecast jointly, so the forecast of a series would depend on the others); `None` (every other adapter) sends each group in one call. When `requires_equal_length_context` is `True` (T0, Timestral), `FoundationModel` left-pads the context and the historical exog of each call with NaN to the length of its longest series.
- `point_forecast_source`: class attribute read by `FoundationModel` to return, in `predict_interval` and `backtesting_foundation`, the same point forecast as `predict`. `"median_quantile"` (the point forecast is the 0.5 quantile, which is added to the requested levels when missing): every adapter except the next ones; `"same_call"` (the backend returns its point forecast with the quantiles): TabICL, TabPFN-TS, TimesFM 2.5 and 3.0; `"extra_call"` (the backend is called again for the point forecast): Nori.
- `supports_categorical_covariates` / `requires_hf_auth` / `requires_provider_auth` / `weights_repo_id` / `weights_in_hf_cache` / `backend_package` / `supported_quantiles`: descriptive class attributes. They are exposed, together with the ones above and the default `context_length`, through `get_model_info` and `list_adapters`. `supports_categorical_covariates` is `True` only for Chronos-2, Chronos-3, Timestral, TimeH2O, ChakraTS and ci-proto (non-numeric covariates are passed natively); `requires_hf_auth` is `True` when the weights are gated on the Hugging Face Hub (only TimeH2O: accept the conditions on the model card and authenticate with `hf auth login` or `HF_TOKEN`); `requires_provider_auth` is `True` only for TabPFN-TS (Prior Labs token and license acceptance, outside the Hugging Face Hub); `weights_repo_id` is the fixed Hugging Face repository of the backends that ignore `model_id` (`jingang/TabICL`, `Prior-Labs/tabpfn_3_5`, `taharnbl/TS-ICL`) and `None` when the weights are downloaded from `model_id`; `weights_in_hf_cache` is `False` only for TabPFN-TS, which keeps the weights in its own cache directory; `supported_quantiles` is `None` when any level in `(0, 1)` is accepted. In `list_adapters`, the `model_id` of each entry is the checkpoint that represents the adapter (its class attribute `representative_model_id`), not a default (`FoundationModel` always requires `model_id`) nor the only one it serves (see `model_id_prefixes`).

### Exog column validation at predict time

`FoundationModel.predict` (and therefore `ForecasterFoundation.predict`, `predict_interval`, `predict_quantiles`) validates, per series, the columns of the future `exog` against the historical exog used as context (the one stored by `fit`, or `context_exog` when `context` is given). The check is skipped on the internal backtesting path, where both come from the same DataFrame. On every path, before the adapter is called, the historical exog of each series is reindexed to the index of its context and the future `exog` to the forecast horizon; missing timestamps are filled with NaN and reported with a `MissingValuesWarning`. A boolean column that this turns into `object` (and any `object` column with only booleans and missing values) is passed to the adapter as float, with NaN in the missing rows, in the historical and in the future exog of that series, so that it is still a numeric covariate. No columns are ever added: a series only carries its own exog columns. For adapters with `supports_past_only_covariates=False`, the historical columns without future values are removed before the adapter is called, also on the backtesting path, so the forecast is the same as without those columns (the backends of TabICL and TabPFN-TS do not discard them on their own).

| Situation (per series)                                  | Adapters with `supports_past_only_covariates=True` (Chronos-2, Chronos-3, TS-ICL, TimesFM 3.0, Timestral, TiRex-2, ChakraTS, ci-proto) | Adapters with `supports_past_only_covariates=False` (TabICL, TabPFN-TS, T0, Nori, TimeH2O) |
|---------------------------------------------------------|---------------------------------------------------------------|---------------------------------------------------------------|
| Future `exog` column with no historical values          | `ValueError`                                                  | `ValueError`                                                  |
| Historical column declared in `past_only_exog` (in the future `exog` or not) | Used as a past-only covariate, no warning        | Removed before calling the adapter, no warning at predict time (the `IgnoredArgumentWarning` is issued when the columns are declared) |
| Historical column with no future values and not declared (`exog=None` or a subset of columns) | Used as a past-only covariate, `MissingExogWarning` listing the columns and series | Removed before calling the adapter, `MissingExogWarning` listing the columns and series |
| Same columns on both sides (any order)                  | OK                                                            | OK                                                            |
| Column that is numeric (or boolean) on one side and text on the other (a `category` column counts as the type of its categories) | `ValueError` listing the columns, their two dtypes and the series | `ValueError` listing the columns, their two dtypes and the series |

### Past-only covariates (`past_only_exog`)

A past-only covariate is an exog column whose values are known up to the forecast origin but not over the horizon (the sales of a competitor, a sensor reading, the weather actually observed). Declare those columns in the model:

```python
from skforecast.foundation import FoundationModel, ForecasterFoundation

model = FoundationModel(
    model_id='amazon/chronos-3-small',
    past_only_exog=['competitor_sales'],   # str, list of str or None
)
forecaster = ForecasterFoundation(estimator=model)
forecaster.past_only_exog                  # ['competitor_sales'], read-only
forecaster.set_params({'past_only_exog': None})   # resets the fit state
```

- **Predict**: the declared columns are removed from the future `exog` (the object passed is not modified), so they can be left out or passed with any values. A historical column that is neither declared nor in the future `exog` issues a `MissingExogWarning`, since its future values may have been forgotten: pass them, or declare the column. `predict`, `predict_interval` and `predict_quantiles` of `ForecasterFoundation` have no `suppress_warnings` argument; to silence it without declaring the column, use `warnings.simplefilter('ignore', category=MissingExogWarning)` (`from skforecast.exceptions import MissingExogWarning`).
- **Backtesting and search**: `backtesting_foundation` and `bayesian_search_foundation` take one `exog` with every column and have no argument for this; they read the declaration from the forecaster. In each fold the model sees the declared columns only up to the forecast origin. Without the declaration, every fold gives the model the future values of all the columns, and the metric is better than what the model achieves in production with a column that is not known in advance.
- **Validation**: a declared name that is not a column of the historical exog of any series (also when no exog is passed) raises a `ValueError` in `fit`, in `predict` with `context`, and at the start of backtesting and search. It is not checked for the adapters that use no exog at all (`allow_exog=False`). A value that is not a str, a list of str or `None` raises a `TypeError`.
- **Adapters without support**: with `supports_past_only_covariates=False` (and with the adapters that use no exog), declaring columns issues an `IgnoredArgumentWarning` when the model is created or the declaration changes: the columns are not used and the forecast is the same as without them.

Backend libraries (`chronos-forecasting`, `timesfm`, `uni2ts`, `tabicl`, `tabpfn-time-series`, `tfc-t0`, `synthefy-nori`, `tsicl`, `timestral`, `tirex-2`, `h2ofm`, `yhatmodels`, `continuousintelligence`) are imported **lazily** inside the adapter method that needs them, so only the backend for the adapter you actually use needs to be installed.
