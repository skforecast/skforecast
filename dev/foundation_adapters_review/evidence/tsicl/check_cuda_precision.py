# Does the forecast of TS-ICL change between CPU and CUDA? tsicl >= 0.3.0 runs
# the forward pass in bf16 on CUDA by default (`inference="fast"`,
# `precision="auto"`) and in fp32 on CPU; tsicl 0.2.1 always used fp32.
#
# Usage (from the repository root, in an environment with a CUDA build of torch):
#     python dev/foundation_adapters_review/evidence/tsicl/check_cuda_precision.py [checkpoint]
import platform
import sys
import warnings
from importlib.metadata import version

import numpy as np
import pandas as pd
import torch

from skforecast.foundation import FoundationModel

warnings.simplefilter("ignore")
checkpoint = sys.argv[1] if len(sys.argv) > 1 else "tsicl-v1.ckpt"
print(
    f"python={platform.python_version()} tsicl={version('tsicl')} checkpoint={checkpoint} "
    f"torch={torch.__version__} numpy={np.__version__} cuda={torch.cuda.is_available()}"
)
if not torch.cuda.is_available():
    sys.exit("CUDA is not available")
torch.cuda.set_per_process_memory_fraction(0.9)

rng = np.random.default_rng(7)
n, steps = 600, 24
idx = pd.date_range("2024-01-01", periods=n + steps, freq="h")
t = np.arange(len(idx))
drv = pd.DataFrame({"drv": np.sin(2 * np.pi * t / 37.0) + rng.normal(0, 0.05, len(idx))}, index=idx)
y = pd.Series(30 + 6 * drv["drv"].to_numpy() + rng.normal(0, 0.3, len(idx)), index=idx)
QS = [0.1, 0.5, 0.9]

def forecast(device, backend=None):
    model = FoundationModel(
        "taharnbl/TS-ICL", context_length=512, device=device,
        checkpoint_version=checkpoint, model=backend,
    )
    pred = model.predict(
        steps=steps, context={"y": y.iloc[:n]}, context_exog={"y": drv.iloc[:n]},
        exog={"y": drv.iloc[n:]}, quantiles=QS,
    )
    return pred[[f"q_{q}" for q in QS]].to_numpy(float)


out = {}
for device in ["cpu", "cuda"]:
    model = FoundationModel(
        "taharnbl/TS-ICL", context_length=512, device=device, checkpoint_version=checkpoint
    )
    pred = model.predict(
        steps=steps, context={"y": y.iloc[:n]}, context_exog={"y": drv.iloc[:n]},
        exog={"y": drv.iloc[n:]}, quantiles=QS,
    )
    out[device] = pred[[f"q_{q}" for q in QS]].to_numpy(float)
    backend = model.adapter._model
    print(
        f"  device={device}: inference options="
        f"{getattr(backend, 'inference_options', 'n/a (tsicl < 0.3.0)')} "
        f"first row={np.round(out[device][0], 4).tolist()}"
    )
diff = np.abs(out["cpu"] - out["cuda"])
print(
    f"  cuda vs cpu: max_abs_diff={diff.max():.3e} "
    f"(max |value| {np.abs(out['cpu']).max():.4g}); "
    f"width q0.9-q0.1 mean cpu={np.mean(out['cpu'][:, 2] - out['cpu'][:, 0]):.4f} "
    f"cuda={np.mean(out['cuda'][:, 2] - out['cuda'][:, 0]):.4f}"
)

if version("tsicl") >= "0.3":
    # The precision is chosen when the model is loaded, from the availability
    # of CUDA, not from the device of the call: compare with fp32 forced.
    from tsicl import TSICL

    fp32 = TSICL(checkpoint_version=checkpoint, precision="fp32")
    print(f"  TSICL(precision='fp32'): inference options={fp32.inference_options}")
    for device in ["cpu", "cuda"]:
        forced = forecast(device, backend=fp32)
        print(
            f"  device={device}: default precision vs fp32 max_abs_diff="
            f"{np.abs(out[device] - forced).max():.3e}"
        )
        out[f"{device}_fp32"] = forced
    print(
        f"  fp32, cuda vs cpu: max_abs_diff="
        f"{np.abs(out['cpu_fp32'] - out['cuda_fp32']).max():.3e}"
    )
