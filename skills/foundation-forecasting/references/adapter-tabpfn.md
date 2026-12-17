# TabPFNAdapter: Prior Labs TabPFN-TS

Read this file with `adapters-common.md`, which applies to every adapter: tunable parameters and model reload cost, handling of exog, NaN and batches of series.

- **`model_id`**: starts with `priorlabs/tabpfn`
- **Covariates**: known-future (`allow_exog=True`; covariates without future values are ignored, see `adapters-common.md`)
- **Missing values**: the backend drops the dates with NaN in the series and imputes the NaN of the covariates
- **Series with different covariates**: forecast together (`supports_heterogeneous_covariates=True`); the backend imputes the columns that a series does not have
- **Quantiles**: any value in `(0, 1)`
- **Backend**: `pip install "tabpfn-time-series>=1.3"`. It depends on `gluonts`, which requires pandas 2: installing it in an environment with pandas 3 downgrades pandas to 2.3

| Parameter             | Type   | Default    | Description                                                                      |
|-----------------------|--------|------------|----------------------------------------------------------------------------------|
| `model_id`            | str    | required   | Model ID (e.g. `priorlabs/tabpfn-ts`). It only tells skforecast which model to use; the weights are those of the TabPFN version pinned by `tabpfn-time-series` (`Prior-Labs/tabpfn_3_5` with 1.3, the minimum supported version), stored in the TabPFN cache directory. Prior Labs requires an account token and accepting the license in a browser before the first download. |
| `model`               | object, str | `None`     | Pre-instantiated `TabPFNTSPipeline`. Or a local checkpoint file, passed as `model_path`, only with `mode='local'` (not with `model_path` in `tabpfn_model_config`). If `None`, created on the first prediction. |
| `context_length`      | int    | `32768`    | Max historical observations kept as context. Lower (e.g. 4096) for faster inference. |
| `mode`                | str    | `'local'`  | `'local'` (on-device inference, CUDA > MPS > CPU) or `'client'` (Prior Labs cloud API, no GPU needed). |
| `point_estimate`      | str    | `'median'` | Ensemble aggregation for the point forecast: `'mean'`, `'median'` or `'mode'`. Also `pred` of `predict_interval` and `backtesting_foundation`. |
| `tabpfn_model_config` | dict   | `None`     | Extra configuration passed to the underlying TabPFN regressor (e.g. `model_path`, `device`). |
| `temporal_features`   | list   | `None`     | `FeatureGenerator` instances applied before inference. `None` = TabPFN-TS defaults; `[]` = disable all. |
| `show_progress`       | bool   | `False`    | Show the backend progress bar during inference.                                  |

**License**: the weights are released under a license that restricts commercial use (it is permitted under an enterprise license); loading them raises a `LicenseWarning` naming the license and a link to it.
