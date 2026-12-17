# Beyond `max_target_length` (672 steps with tsicl-v1.ckpt, 720 with v2) TS-ICL
# forecasts by rollout: each block is appended to the context as the mean of
# the quantiles of the previous block. Does the median of the later blocks
# depend on which quantile levels were requested?
#
# Usage (from the repository root, tsicl >= 0.3.0):
#     python dev/foundation_adapters_review/evidence/tsicl/check_rollout_levels.py [checkpoint]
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
    f"torch={torch.__version__} numpy={np.__version__}"
)
rng = np.random.default_rng(3)
n = 600
idx = pd.date_range("2024-01-01", periods=n, freq="h")
y = pd.Series(30 + 6 * np.sin(2 * np.pi * np.arange(n) / 24) + rng.gamma(2.0, 1.0, n), index=idx)
model = FoundationModel(
    "taharnbl/TS-ICL", context_length=512, device="cpu", checkpoint_version=checkpoint
)
model.adapter._load_model()
limit = model.adapter._model.max_target_length
steps = limit + 100
print(f"max_target_length={limit} steps={steps}")


def median(levels):
    out = model.predict(steps=steps, context={"y": y}, quantiles=levels)
    return out["q_0.5"].to_numpy(float)


only_median = median([0.5])
for levels in ([0.1, 0.5, 0.9], [0.5, 0.9], [0.05, 0.5]):
    other = median(levels)
    diff = np.abs(only_median - other)
    print(
        f"  q_0.5 with quantiles={levels} vs quantiles=[0.5]: "
        f"first block max_abs_diff={diff[:limit].max():.3e} | "
        f"after step {limit} max_abs_diff={diff[limit:].max():.3e}"
    )
point = model.predict(steps=steps, context={"y": y})["pred"].to_numpy(float)
print(f"  point forecast (quantiles=None) vs q_0.5 of [0.5]: max_abs_diff={np.abs(point - only_median).max():.3e}")
