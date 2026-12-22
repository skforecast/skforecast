# ChronosAdapter: Amazon Chronos-2

Read this file with `adapters-common.md`, which applies to every adapter: tunable parameters and model reload cost, handling of exog, NaN and batches of series.

- **`model_id`**: starts with `autogluon/chronos-2` or `amazon/chronos-2`: `autogluon/chronos-2-small` (28M parameters), `autogluon/chronos-2-synth` (119M, trained only on synthetic data) and `amazon/chronos-2` (119M; `autogluon/chronos-2` has the same weights). Chronos and Chronos-Bolt checkpoints are not supported, and Chronos-3 has its own adapter (`Chronos3Adapter`)
- **Covariates**: past and future, numeric and categorical (`allow_exog=True`, `supports_past_only_covariates=True`)
- **Missing values**: NaN in the series and in the covariates are treated as missing values
- **Series with different covariates**: forecast in separate calls (`supports_heterogeneous_covariates=False`; the backend needs the same covariates in every series of a call, so `FoundationModel` calls it once per group of series with the same exog columns). Adding the missing columns filled with NaN is not equivalent: in tests with `chronos-2-small`, two all-NaN columns moved the forecast of a series by 3 to 30 percent of its scale
- **Series in a batch**: the forecast of a series does not depend on the others (differences of float32 rounding), except with `cross_learning=True`, which shares information between the series of a call
- **Quantiles**: any value in `(0, 1)`

| Parameter        | Type   | Default  | Description                                                                    |
|------------------|--------|----------|--------------------------------------------------------------------------------|
| `model_id`       | str    | required | HuggingFace model ID (e.g. `autogluon/chronos-2-small`).                       |
| `model`          | object, str | `None`   | Pre-loaded `BaseChronosPipeline` (e.g. fine-tuned). Or the location of the weights: a local folder or a Hugging Face repository `'owner/name'`. If `None`, loaded on the first prediction. Before 0.28.0 `pipeline`, deprecated. |
| `context_length` | int    | `8192`   | Max historical observations kept as context.                                   |
| `predict_kwargs` | dict   | `None`   | Extra arguments passed to the pipeline's `predict_quantiles`.                  |
| `device_map`     | str    | `'auto'` | Device placement: `'auto'` (CUDA > MPS > CPU), `'cuda'`, `'mps'`, `'cpu'`.     |
| `torch_dtype`    | object | `None`   | Torch dtype for `from_pretrained` (e.g. `torch.bfloat16`).                     |
| `cross_learning` | bool   | `False`  | If `True`, shares information across series in multi-series batches.           |

`cross_learning` is ignored in single-series mode.

**Fine-tuned model**: `Chronos2Pipeline.fit` fine-tunes a copy of the model and returns a new pipeline, which is passed in `model` (see "A model loaded by the user" in `adapters-common.md`). `model_id` names the checkpoint it comes from; the forecaster predicts with `finetuned`, not with those weights.

```python
from chronos import BaseChronosPipeline
from skforecast.foundation import FoundationModel, ForecasterFoundation

pipeline = BaseChronosPipeline.from_pretrained(
    "autogluon/chronos-2-small", device_map="cpu"
)
finetuned = pipeline.fit(
    inputs=[y_train.to_numpy()], prediction_length=12, num_steps=100,
    output_dir="chronos2_finetuned",  # checkpoints written by the backend
)

estimator = FoundationModel("autogluon/chronos-2-small", model=finetuned)

# Or save it and pass its folder: loaded lazily, and saved as a path
finetuned.save_pretrained("./chronos2-ft")
estimator = FoundationModel("autogluon/chronos-2-small", model="./chronos2-ft")
forecaster = ForecasterFoundation(estimator=estimator)
forecaster.fit(series=y_train)
predictions = forecaster.predict(steps=12)
```
