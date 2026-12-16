# Chronos3Adapter: Amazon Chronos-3

Read this file with `adapters-common.md`, which applies to every adapter: tunable parameters and model reload cost, handling of exog, NaN and batches of series.

- **`model_id`**: starts with `amazon/chronos-3`. Five sizes: `amazon/chronos-3-tiny` (25M parameters, 50 MB), `-mini` (46M, 93 MB), `-small` (156M, 311 MB), `-base` (473M, 947 MB) and `-large` (1.5B, 3.0 GB). `amazon/chronos-3` is an alias of `amazon/chronos-3-base`. All Apache-2.0, not gated
- **Covariates**: past and future, numeric and categorical (`allow_exog=True`, `supports_past_only_covariates=True`)
- **Missing values**: NaN in the series and in the covariates are treated as missing values
- **Series with different covariates**: forecast in separate calls (`supports_heterogeneous_covariates=False`; the backend needs the same covariates in every series of a call, so `FoundationModel` calls it once per group of series with the same exog columns). Adding the missing columns filled with NaN is not equivalent: in tests with three series, two all-NaN columns moved the forecast of a series by 8 to 19 percent of its scale
- **Series in a batch**: the forecast of a series does not depend on the others (differences of float32 rounding), except with `cross_learning=True`, which shares information between the series of a call
- **Quantiles**: any value in `(0, 1)`. The model is trained on levels from `0.001` to `0.999`: a level outside that range returns the nearest of the two
- **Point forecast**: median (quantile `0.5`)
- **Backend**: `pip install "chronos-forecasting>=3.0"` (it requires `torch>=2.7` and `transformers>=5.0`). With an older `chronos-forecasting`, the model is created and fitted, and the first `predict` raises an `ImportError` that asks to upgrade. Chronos-2 (`ChronosAdapter`) works with 2.x and with 3.x

| Parameter        | Type        | Default  | Description                                                                    |
|------------------|-------------|----------|--------------------------------------------------------------------------------|
| `model_id`       | str         | required | HuggingFace model ID (e.g. `amazon/chronos-3-small`).                          |
| `model`          | object, str | `None`   | Pre-loaded `Chronos3Pipeline` (the object returned by `BaseChronosPipeline.from_pretrained`). Or the location of the weights: a local folder or a Hugging Face repository `'owner/name'`. If `None`, loaded lazily on first `predict`. |
| `context_length` | int         | `32768`  | Max historical observations kept as context. 32768 is the maximum of the model; with a larger value the backend keeps the last 32768 without a warning. |
| `predict_kwargs` | dict        | `None`   | Extra kwargs forwarded to the pipeline's `predict_quantiles`, which passes them to its `predict` (e.g. `batch_size`, `snap_integers`). |
| `device_map`     | str         | `'auto'` | Device placement, forwarded to `from_pretrained`: `'auto'`, `'cuda'`, `'mps'`, `'cpu'`. |
| `torch_dtype`    | object      | `None`   | Torch dtype for `from_pretrained` (e.g. `torch.float32`). If `None`, the backend chooses it (see below). |
| `cross_learning` | bool        | `False`  | If `True`, shares information across the series of a batch.                    |

The parameters are those of `ChronosAdapter`, without the deprecated `pipeline`. What changes from Chronos-2:

**`cross_learning`**: the Chronos-3 pipeline uses `True` by default, but the adapter always sends its own value, `False` unless changed. With `True`, the forecast of a series depends on the other series of the call and on `batch_size`. It is ignored in single-series mode. Set it with the parameter: `cross_learning` and `quantile_levels` inside `predict_kwargs` raise a `TypeError`.

**Post-processing applied by default.** The pipeline applies steps that Chronos-2 does not have. The adapter does not change them; disable each one in `predict_kwargs`:

| `predict_kwargs` key | Default | Effect |
|---|---|---|
| `snap_integers` | `True` | Forecasts are rounded to integers when every value of the context is an integer, also in a continuous series stored without decimals (rounded temperatures). One non-integer value in the context disables it. Quantile levels that the backend interpolates are not rounded. |
| `clip_nonnegative` | `True` | Forecasts are clipped at zero when the context has no negative values. |
| `symmetric_averaging` | `True` | The forecast is the average of the forecasts of the series and of the negated series. Skipped when the minimum of the context is exactly 0. |
| `context_upsampling` | `True` | More forward passes, only when the context has up to 1024 observations (with `cross_learning=True`, the longest series of the batch decides) and `steps` is up to 256. |

- These steps are decided for each context window: in a backtesting they may apply to some folds and not to others (for example `snap_integers`, when a fold has one non-integer value).
- The forecast of a given step can change with `steps`, because the model forecasts in patches of 16 steps, or of 4 with `context_upsampling`: with it, the first steps of `predict(steps=5)` differ from `predict(steps=4)`; without it (`predict_kwargs={"context_upsampling": False}`), those of `predict(steps=17)` differ from `predict(steps=16)`. A shorter last fold of a backtesting may not be forecast like the first steps of a complete fold.
- `symmetric_averaging` and `context_upsampling` take time: with `amazon/chronos-3-tiny` on CPU and a context of 400 observations, disabling both made `predict` about three times faster, and changed the forecasts.

```python
estimator = FoundationModel(
    "amazon/chronos-3-small",
    predict_kwargs={"snap_integers": False, "clip_nonnegative": False},
)
```

**dtype and device**: the checkpoints are stored in float16. With `torch_dtype=None` the backend loads them in float32, except on a CUDA device (also with `device_map='auto'` when CUDA is available), where it keeps float16: forecasts on GPU and CPU are not identical. Pass `torch_dtype=torch.float32` to use float32 on every device.

**Horizon**: up to 1024 steps in one pass. Longer horizons are forecast autoregressively by the backend, with a `UserWarning`.

**Scale**: the forecasts are not exactly equivariant to the scale of the series. Forecasting `y * 1000` and dividing by 1000 differs from forecasting `y` by a few tenths of a percent.

**Not supported**: fine-tuning (`Chronos3Pipeline.fit` raises `NotImplementedError` in `chronos-forecasting` 3.0), conditioning the forecast on text (the `text` argument of `predict_df` in the backend; string exog columns are supported, as categorical covariates), several targets per series and the `aggregation` argument of the pipeline (in `predict_kwargs` it changes the shape of the output and `FoundationModel` raises a `ValueError`, except with `steps=1`, where the output of the aggregation head is returned).

**Chronos-2 and Chronos-3 are different adapters.** The adapter is chosen from `model_id` when `FoundationModel` is created: `set_params(model_id=...)` cannot change from one family to the other (it raises a `ValueError`; create a new `FoundationModel`), and a Hugging Face repository of the other family in `model` is rejected. A loaded object or a local folder passed in `model` is not checked: pass a `Chronos3Pipeline`, or the folder of a Chronos-3 checkpoint, with a Chronos-3 `model_id`.

```python
from skforecast.foundation import FoundationModel, ForecasterFoundation

estimator = FoundationModel("amazon/chronos-3-small", cross_learning=True)
forecaster = ForecasterFoundation(estimator=estimator)
forecaster.fit(series=series, exog=exog)          # past and future covariates
predictions = forecaster.predict_interval(
    steps=24, exog=exog_future, interval=[0.1, 0.9]
)
```
