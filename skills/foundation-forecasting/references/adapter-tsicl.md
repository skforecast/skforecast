# TSICLAdapter: EDF Lab TS-ICL

Read this file with `adapters-common.md`, which applies to every adapter: tunable parameters and model reload cost, handling of exog, NaN and batches of series.

- **`model_id`**: starts with `taharnbl/TS-ICL`. It only tells skforecast which model to use; the weights file is chosen with `checkpoint_version` and downloaded from the `taharnbl/TS-ICL` Hugging Face repository, unless `model` passes another location.
- **Backend**: `tsicl>=0.3.0` (Python >= 3.12, torch < 2.10). An older `tsicl` raises an `ImportError` with the upgrade command when the model is loaded. Installing it can downgrade numpy, pandas and numba, so a separate environment is recommended.
- **Covariates**: past and future, mirroring `ChronosAdapter`'s `past_covariates`/`future_covariates` format (`allow_exog=True`)
- **Past-only covariates**: supported by the default checkpoint (`supports_past_only_covariates=True`). `'tsicl-v1.ckpt'` ignores the historical columns without future values, also when they are declared in `past_only_exog`, without a warning: the forecast is the same as without them.
- **Missing values**: NaN in the series and in the covariates are accepted by the backend
- **Series with different covariates**: forecast in separate calls (`supports_heterogeneous_covariates=False`; the backend needs the same covariates in every series of a call, so `FoundationModel` calls it once per group of series with the same exog columns)
- **Series in a batch**: the forecast of a series does not depend on the others (differences of float32 rounding)
- **Quantiles**: subset of a 0.01 grid in `[0.01, 0.99]` (e.g. `0.05`, `0.5`, `0.37`); other levels raise a `ValueError`
- **Horizon**: no limit. Above 720 steps (672 with `'tsicl-v1.ckpt'`) the backend chains several passes.

| Parameter             | Type   | Default           | Description                                                                |
|-----------------------|--------|-------------------|------------------------------------------------------------------------------|
| `model_id`            | str    | required          | Model ID (e.g. `taharnbl/TS-ICL`). It only tells skforecast which model to use.        |
| `model`               | object, str | `None`            | Pre-instantiated `TSICL` model (the adapter does not set its precision). Or the location of the weights: a `.ckpt` checkpoint file (`checkpoint_version` is ignored, no download) or a Hugging Face repository `'owner/name'` (`checkpoint_version` names its file). If `None`, created on the first prediction.|
| `checkpoint_version`  | str    | `'tsicl-v2.ckpt'` | Checkpoint filename downloaded from the `taharnbl/TS-ICL` Hugging Face repo, or from the repository passed in `model`. `'tsicl-v2.ckpt'` (about 354 MB) reads up to 8192 observations of context; `'tsicl-v1.ckpt'` reads up to 4096 and ignores past-only covariates. |
| `context_length`      | int    | `4096`            | Max historical observations kept as context. The backend reads at most the maximum context of the checkpoint: a larger value is trimmed to it without a warning. |
| `device`              | str    | `'auto'`          | Device placement: `'auto'` (CUDA if available, otherwise CPU), `'cuda'`, `'mps'`, `'cpu'`. MPS is experimental in `tsicl`, so it is used only when requested explicitly. |
| `allow_auto_download` | bool   | `True`            | Whether to allow automatic download of the checkpoint from Hugging Face Hub. If `False` and the checkpoint is not cached, loading the model raises a `ValueError`. If `True`, `tsicl` also requests a small file of the repository on every load (a failed request is ignored). |

Covariates must be numeric; encode categoricals as numbers before passing them.

**Precision**: the model is loaded in bfloat16 when the device is CUDA and in float32 on any other device, so forecasts on CUDA and on CPU differ slightly with `'tsicl-v2.ckpt'`. With `'tsicl-v1.ckpt'` the difference is larger: use `device='cpu'` to run that checkpoint in float32. Changing `device` with `set_params` reloads the model.

**Post-processing**: `tsicl` applies its default test-time adjustments (`tta='lite'`), which the adapter does not change: quantiles are sorted, the forecasts of a series whose context has no negative values are clipped at 0, and those of a series whose context has only integer values are rounded. Both conditions are evaluated on the context the model reads, so they can change with `context_length`.

**License**: the weights are released under a license that restricts commercial use; loading them raises a `LicenseWarning` naming the license and a link to it.
