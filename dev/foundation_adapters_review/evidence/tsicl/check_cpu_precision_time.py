# Rough timing of TS-ICL on CPU with the default precision and with fp32.
# With tsicl >= 0.3.0 the precision is chosen when the model is loaded: bf16 if
# CUDA is available on the machine, even when the forecast runs on CPU.
# It is a sanity check of the order of magnitude, not a benchmark.
#
# Usage (from the repository root, in an environment with a CUDA build of torch):
#     python dev/foundation_adapters_review/evidence/tsicl/check_cpu_precision_time.py [checkpoint]
import platform
import sys
import time
import warnings
from importlib.metadata import version

import numpy as np
import pandas as pd
import torch
from tsicl import TSICL

from skforecast.foundation import FoundationModel

warnings.simplefilter("ignore")
checkpoint = sys.argv[1] if len(sys.argv) > 1 else "tsicl-v2.ckpt"
print(
    f"python={platform.python_version()} tsicl={version('tsicl')} checkpoint={checkpoint} "
    f"torch={torch.__version__} numpy={np.__version__} cuda={torch.cuda.is_available()} "
    f"threads={torch.get_num_threads()}"
)

rng = np.random.default_rng(7)
n, steps = 600, 24
idx = pd.date_range("2024-01-01", periods=n, freq="h")
series = {
    f"s{i}": pd.Series(30 + 6 * np.sin(2 * np.pi * np.arange(n) / 37.0 + i) + rng.normal(0, 0.3, n), index=idx)
    for i in range(8)
}

for label, kwargs in [("default", {}), ("fp32", {"precision": "fp32"})]:
    backend = TSICL(checkpoint_version=checkpoint, **kwargs)
    model = FoundationModel(
        "taharnbl/TS-ICL", context_length=512, device="cpu",
        checkpoint_version=checkpoint, model=backend,
    )
    model.predict(steps=steps, context=series, quantiles=[0.1, 0.5, 0.9])  # warm-up
    times = []
    for _ in range(5):
        start = time.perf_counter()
        model.predict(steps=steps, context=series, quantiles=[0.1, 0.5, 0.9])
        times.append(time.perf_counter() - start)
    print(
        f"  device=cpu precision={backend.inference_options['precision']} ({label}): "
        f"8 series, context 512, 24 steps: min {min(times):.3f} s, median {np.median(times):.3f} s"
    )
