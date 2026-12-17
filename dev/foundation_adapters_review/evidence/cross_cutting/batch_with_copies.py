"""
Is the difference between a series predicted alone and in a batch numerical
precision or information from the other series? Relative difference of series
`a` (max of |batched - alone| / max |alone|) when it is batched with copies of
itself, with other series, and with another series scaled by 10. If the
difference is the same with copies, it is precision (plan 02, 3.6).

Run from the repository root:

    python dev/foundation_adapters_review/evidence/cross_cutting/batch_with_copies.py <model_id> [--device DEVICE]
"""

import argparse
import warnings

import numpy as np
import pandas as pd

from skforecast.foundation import FoundationModel

warnings.simplefilter("ignore")
parser = argparse.ArgumentParser()
parser.add_argument("model_id")
parser.add_argument("--device", default=None)
args = parser.parse_args()

kwargs = {"context_length": 128}
if args.device is not None:
    kwargs["device"] = args.device
model = FoundationModel(args.model_id, **kwargs)
print(f"model_id={args.model_id} kwargs={kwargs}")

n = 200
idx = pd.date_range("2024-01-01", periods=n, freq="h")
rng = np.random.default_rng(123)
t = np.arange(n)
a = pd.Series(50 + 5 * np.sin(t * 2 * np.pi / 24) + rng.normal(0, 1, n), index=idx)
b = pd.Series(80 + 10 * np.cos(t * 2 * np.pi / 24) + rng.normal(0, 2, n), index=idx)
c = pd.Series(20 + 3 * np.sin(t * 2 * np.pi / 12) + rng.normal(0, 0.5, n), index=idx)


def forecast_a(context):
    pred = model.predict(steps=12, context=context)
    return pred.loc[pred["level"] == "a", "pred"].to_numpy()


alone = forecast_a({"a": a})
cases = {
    "a alone, second call": {"a": a},
    "a + 2 copies of a": {"a": a, "a2": a.copy(), "a3": a.copy()},
    "a + b + c": {"a": a, "b": b, "c": c},
    "a + b": {"a": a, "b": b},
    "a + 10 * b": {"a": a, "b": 10 * b},
}
for label, context in cases.items():
    rel = np.max(np.abs(forecast_a(context) - alone)) / np.max(np.abs(alone))
    print(f"  {label}: relative_diff={rel:.2g}")
