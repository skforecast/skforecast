# What changes for a skforecast user when `tsicl` is upgraded from 0.2.1 to
# 0.3.0 and nothing else is touched? The script saves the forecasts of a fixed
# set of inputs, through FoundationModel, to a .npz file; run it once per
# environment and then compare the files with `--compare`.
#
# With tsicl >= 0.3.0 it also checks, calling the backend directly, the options
# that the new version turns on by default and that the adapter does not set:
# the inference preset (`inference="fast"`) and the test-time adaptation of
# `forecast` (`tta="lite"`: clip to non-negative, round to integers, sort the
# quantiles).
#
# Usage (from the repository root):
#     python dev/foundation_adapters_review/evidence/tsicl/check_backend_upgrade.py <out.npz> [checkpoint]
#     python dev/foundation_adapters_review/evidence/tsicl/check_backend_upgrade.py --compare <a.npz> <b.npz>
import platform
import sys
import warnings
from importlib.metadata import version

import numpy as np
import pandas as pd

if sys.argv[1] == "--compare":
    a, b = np.load(sys.argv[2]), np.load(sys.argv[3])
    print(f"a={sys.argv[2].replace(chr(92), '/').split('/')[-1]} ({a['meta']})")
    print(f"b={sys.argv[3].replace(chr(92), '/').split('/')[-1]} ({b['meta']})")
    for key in a.files:
        if key == "meta" or key not in b.files:
            continue
        diff = np.max(np.abs(a[key] - b[key]))
        scale = np.max(np.abs(a[key]))
        print(f"  {key}: max_abs_diff={diff:.3e} (max |value| {scale:.4g})")
    sys.exit(0)

import torch

from skforecast.foundation import FoundationModel

warnings.simplefilter("ignore")
out_path = sys.argv[1]
checkpoint = sys.argv[2] if len(sys.argv) > 2 else "tsicl-v1.ckpt"
meta = (
    f"tsicl={version('tsicl')} checkpoint={checkpoint} torch={torch.__version__} "
    f"numpy={np.__version__} python={platform.python_version()}"
)
print(meta)

STEPS = 24
CTX = 512
rng = np.random.default_rng(7)
n = 600
idx = pd.date_range("2024-01-01", periods=n + STEPS, freq="h")
t = np.arange(len(idx))
drv = pd.DataFrame({"drv": np.sin(2 * np.pi * t / 37.0) + rng.normal(0, 0.05, len(idx))}, index=idx)
smooth = pd.Series(30 + 6 * drv["drv"].to_numpy() + rng.normal(0, 0.3, len(idx)), index=idx)
with_nan = smooth.copy()
with_nan.iloc[n - 200:n - 180] = np.nan
counts = pd.Series(rng.poisson(3 + 2 * np.sin(2 * np.pi * t / 24) + 2).astype(float), index=idx)
signed = pd.Series(np.sin(2 * np.pi * t / 24) + rng.normal(0, 0.2, len(idx)), index=idx)
QS = [0.1, 0.5, 0.9]

model = FoundationModel(
    "taharnbl/TS-ICL", context_length=CTX, device="cpu", checkpoint_version=checkpoint
)


def q(context, context_exog=None, exog=None):
    out = model.predict(
        steps=STEPS, context=context, context_exog=context_exog, exog=exog, quantiles=QS
    )
    return {
        level: out.loc[out["level"] == level, [f"q_{x}" for x in QS]].to_numpy(float)
        for level in out["level"].unique()
    }


results = {"meta": np.array(meta)}
results["smooth_no_exog"] = q({"y": smooth.iloc[:n]})["y"]
results["smooth_exog"] = q(
    {"y": smooth.iloc[:n]}, {"y": drv.iloc[:n]}, {"y": drv.iloc[n:]}
)["y"]
results["nan_in_context"] = q({"y": with_nan.iloc[:n]})["y"]
results["counts"] = q({"y": counts.iloc[:n]})["y"]
results["signed"] = q({"y": signed.iloc[:n]})["y"]
ragged = q({"a": smooth.iloc[:n], "b": signed.iloc[n - 300:n]})
results["ragged_a"], results["ragged_b"] = ragged["a"], ragged["b"]
np.savez(out_path, **results)
for key, value in results.items():
    if key != "meta":
        print(f"  {key}: first row {np.round(value[0], 4).tolist()}")
print(
    "  counts forecast is integer-valued:",
    bool(np.all(results["counts"] == np.round(results["counts"]))),
    "| min:", float(results["counts"].min()),
)

backend = model.adapter._model
if not hasattr(backend, "inference"):
    sys.exit(0)

print("\n== options of tsicl >= 0.3.0 that the adapter leaves at their default")
print(f"  TSICL.inference={backend.inference} options={backend.inference_options}")
print(
    f"  max_context_length={backend.max_context_length} "
    f"max_target_length={backend.max_target_length} "
    f"past-only covariates kept (_cov_rows)={getattr(backend, '_cov_rows', 'n/a')}"
)


def direct(target, tta, model_=backend):
    _, out = model_.forecast(
        inputs=[{"target": target.to_numpy(np.float32)[-CTX:]}], prediction_length=STEPS,
        quantile_levels=QS, context_length=CTX, device=torch.device("cpu"),
        denormalize=True, squeeze_output=False, tta=tta,
    )
    return np.asarray(out[0][0], dtype=float)


for name, series in [("smooth", smooth), ("counts", counts), ("signed", signed)]:
    lite, none = direct(series.iloc[:n], "lite"), direct(series.iloc[:n], "none")
    print(
        f"  {name}: tta='lite' (default) vs tta='none' max_abs_diff="
        f"{np.max(np.abs(lite - none)):.3e} | integer-valued lite={bool(np.all(lite == np.round(lite)))} "
        f"none={bool(np.all(none == np.round(none)))} | min lite={lite.min():.4f} none={none.min():.4f}"
    )

from tsicl import TSICL

legacy = TSICL(checkpoint_version=checkpoint, inference="legacy")
for name, series in [("smooth", smooth), ("nan_in_context", with_nan)]:
    fast_, legacy_ = direct(series.iloc[:n], "none"), direct(series.iloc[:n], "none", legacy)
    print(
        f"  {name}: inference='fast' (default) vs 'legacy', tta='none', one series, CPU: "
        f"max_abs_diff={np.max(np.abs(fast_ - legacy_)):.3e}"
    )
