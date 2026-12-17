# ChakraTSAdapter: YHat Labs ChakraTS

Read this file with `adapters-common.md`, which applies to every adapter: tunable parameters and model reload cost, handling of exog, NaN and batches of series.

- **`model_id`**: starts with `yhatlabs/ChakraTS-OS` (`yhatlabs/ChakraTS-OS-10M`, run locally with `yhatmodels`)
- **Covariates**: past-only, known-future and categorical (`allow_exog=True`, `supports_past_only_covariates=True`)
- **Series with different covariates**: forecast together (`supports_heterogeneous_covariates=True`; each series is passed with its own length and its own covariates, so `FoundationModel` sends every series in the same call; `yhatmodels` splits large calls into smaller passes)
- **Missing values**: NaN in the series and in the numeric covariates are missing values; a missing label of a categorical covariate is a category of its own
- **Series in a batch**: the forecast of a series does not depend on the others, except for numerical precision (relative differences of about 1e-7 on a CPU and up to about 1e-3 on a GPU) or with `cross_series` (see below)
- **Quantiles**: the 21 levels the model forecasts (`0.01`, `0.05`, every multiple of `0.05` up to `0.95`, `0.99`); any other level raises a `ValueError`
- **Point forecast**: median (quantile `0.5`)
- **Horizon**: no limit (horizons longer than 768 steps are forecast in blocks, each continuing from the median of the previous one)
- **Backend**: `pip install "yhatmodels>=0.1.3"`

| Parameter        | Type   | Default  | Description                                                         |
|------------------|--------|----------|---------------------------------------------------------------------|
| `model_id`       | str    | required | HuggingFace model ID (e.g. `yhatlabs/ChakraTS-OS-10M`). Must start with `yhatlabs/ChakraTS-OS`; any other id raises `ValueError`. |
| `model`          | object, str | `None`   | Pre-loaded `yhatmodels.ChakraTS`. Or the location of the weights: a local folder or a Hugging Face repository `'owner/name'`. If `None`, loaded on the first prediction. |
| `context_length` | int    | `32768`  | Max historical observations kept as context (the longest history the model reads); lower values (e.g. 8192) make long series faster on CPU. |
| `device`         | str    | `'auto'` | Device placement: `'auto'` lets `yhatmodels` choose (CUDA, then MPS when the installed torch can run the model on it, then CPU), or an explicit `'cuda'`, `'cuda:1'`, `'mps'`, `'cpu'`. |
| `predict_kwargs` | dict   | `None`   | Extra arguments passed to `ChakraTS.forecast`: `preset` (`'pro'`, the default of the model, or `'fast'`), `max_context`, `cross_series`. `data`, `h`, `quantiles`, `level`, `past`, `known`, `future`, `id_col`, `time_col`, `target_col` and `freq` are set by the adapter and rejected. |

For each series, columns present in its future `exog` become known covariates spanning `context + horizon`, and columns present only in its `context_exog` become past covariates. Numeric and boolean columns are passed as numbers; any other column is passed as a categorical covariate (its labels as text), which `yhatmodels` encodes per series. `predict_kwargs={'cross_series': True}` forecasts the series without covariates in groups of 16, so their forecasts depend on the other series of the call.

**License**: the weights are licensed under the [Chakra Non-Commercial Model License v1.0](https://huggingface.co/yhatlabs/ChakraTS-OS-10M/blob/main/LICENSE.md) for non-commercial purposes only (such as research, evaluation and benchmarking); loading them raises a `LicenseWarning` with a link to the license. Built with ChakraTS-OS by YHat Labs. Before the first download, `yhatmodels` asks once to accept the license with a yhatlabs.com account (browser, a token in `YHAT_MODELS_TOKEN`, or `yhatmodels accept-license`); the adapter never accepts it on the user's behalf, and weights already in the Hugging Face cache are not checked. In unattended runs (CI, executed notebooks), set `YHATMODELS_NONINTERACTIVE=1` so that a missing acceptance raises a `LicenseNotAcceptedError` at once instead of waiting for the browser.
