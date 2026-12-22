# T0Adapter: The Forecasting Company T0

Read this file with `adapters-common.md`, which applies to every adapter: tunable parameters and model reload cost, handling of exog, NaN and batches of series.

- **`model_id`**: starts with `theforecastingcompany/t0`: `t0-alpha` (102M parameters), and the later versions `t0-beta` and `t0-gamma` (256M each) (the ONNX exports, `t0-*-onnx-*`, raise a `ValueError`; use the PyTorch checkpoint of the same model)
- **Covariates**: known-future (`allow_exog=True`; historical and known-future values are concatenated into the `[context + horizon]` covariate stream)
- **Series with different covariates**: forecast in separate calls (`supports_heterogeneous_covariates=False`; `predict` takes the covariates of the batch as one array, so `FoundationModel` calls it once per group of series with the same exog columns)
- **Missing values**: NaN in the series and in the covariates are treated as missing values, and NaN before the first observation of a series as padding
- **Series in a batch**: the forecast of a series does not depend on the others, whatever their length (differences of float32 rounding)
- **Quantiles**: any value in `(0, 1)` (levels between the trained ones are interpolated, levels beyond them are extrapolated; `t0-alpha` is trained on `0.1, 0.25, 0.5, 0.75, 0.9`, and `t0-beta` and `t0-gamma` on 21 levels from `0.01` to `0.99`)
- **Backend**: `pip install "tfc-t0[torch]>=0.6"` (the PyTorch runtime is the `torch` extra; older versions raise an `ImportError`)

| Parameter        | Type   | Default  | Description                                                                |
|------------------|--------|----------|------------------------------------------------------------------------------|
| `model_id`       | str    | required | HuggingFace model ID (e.g. `theforecastingcompany/t0-alpha`).             |
| `model`          | object, str | `None`   | Pre-loaded `T0Forecaster`. Or the location of the weights: a local folder or a Hugging Face repository `'owner/name'`. If `None`, loaded on the first prediction.    |
| `context_length` | int    | `8192`   | Max historical observations kept as context.                               |
| `device_map`     | str    | `'auto'` | Device placement: `'auto'` (CUDA > MPS > CPU), `'cuda'`, `'mps'`, `'cpu'`. |
| `torch_dtype`    | object | `None`   | Mixed-precision inference: `torch.bfloat16` or `torch.float16` (weights stay in `float32`). |

Point forecasts use the median (quantile `0.5`). Covariates must be numeric; encode categoricals as numbers before passing them. A series with no future exog is forecast without covariates. Since `tfc-t0` 0.6.1 a covariate whose values are all equal over the context of a series (e.g. a holiday flag with a short `context_length`) is ignored for that series.
