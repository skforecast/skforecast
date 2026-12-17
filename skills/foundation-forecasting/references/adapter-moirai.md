# MoiraiAdapter: Salesforce Moirai 2.0

Read this file with `adapters-common.md`, which applies to every adapter: tunable parameters and model reload cost, handling of exog, NaN and batches of series.

- **`model_id`**: starts with `Salesforce/moirai-2` (Moirai 1.x and Moirai-MoE checkpoints are not supported)
- **Covariates**: none (`allow_exog=False`)
- **Missing values**: NaN in the series are accepted by the backend
- **Quantiles**: `[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]`
- **Backend**: `pip install uni2ts "pandas>=2.3"`, then `pip install "numpy>=2" "scipy>=1.13"`: `uni2ts` declares `numpy~=1.26.0` and `scipy~=1.11.3` but works with numpy 2 (ignore the pip conflict message). With uv, one command is enough: `uv pip install skforecast uni2ts --override overrides.txt`, with `numpy>=2` and `scipy>=1.13` in `overrides.txt`. `uni2ts` depends on `gluonts`, which requires pandas 2: installing it in an environment with pandas 3 downgrades pandas to 2.3

| Parameter        | Type   | Default  | Description                                                              |
|------------------|--------|----------|--------------------------------------------------------------------------|
| `model_id`       | str    | required | HuggingFace model ID (e.g. `Salesforce/moirai-2.0-R-small`).             |
| `model`          | object, str | `None`   | Pre-loaded `Moirai2Module`. Or the location of the weights: a local folder or a Hugging Face repository `'owner/name'`. If `None`, loaded on the first prediction. Before 0.28.0 `module`, deprecated. |
| `context_length` | int    | `2048`   | Max historical observations kept as context.                             |
| `device`         | str    | `'auto'` | Device placement: `'auto'` (CUDA, otherwise CPU), `'cuda'`, `'cpu'`. MPS is not supported by uni2ts: `'mps'` (or `'auto'` on Apple Silicon without CUDA) falls back to CPU with a warning. |

**License**: the weights are released under a license that restricts commercial use (CC-BY-NC-4.0); loading them raises a `LicenseWarning` naming the license and a link to the model card.
