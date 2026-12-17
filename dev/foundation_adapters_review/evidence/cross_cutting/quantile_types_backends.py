"""
Which backends reject quantile levels that are not Python floats? One model per
process, with the real weights, through FoundationModel.

Run from the repository root, once per model id:

    python dev/foundation_adapters_review/evidence/cross_cutting/quantile_types_backends.py <model_id>
"""

import sys
import warnings
from importlib.metadata import PackageNotFoundError, version

import numpy as np
import pandas as pd

from skforecast.foundation import FoundationModel

warnings.simplefilter("ignore")
model_id = sys.argv[1]
model = FoundationModel(model_id, context_length=64)
adapter_cls = type(model.adapter)
distribution = adapter_cls.backend_package.split("[")[0].split(">")[0].split(" ")[0]
try:
    backend_version = version(distribution)
except PackageNotFoundError:
    backend_version = "unknown"
print(f"model_id={model_id} adapter={adapter_cls.__name__} backend={distribution} {backend_version}")

idx = pd.date_range("2024-01-01", periods=200, freq="h")
y = pd.Series(50 + 5 * np.sin(np.arange(200) * 2 * np.pi / 24), index=idx, name="y")

cases = {
    "float [0.1, 0.5, 0.9]": [0.1, 0.5, 0.9],
    "numpy.float64": [np.float64(0.1), np.float64(0.5), np.float64(0.9)],
    "numpy.float32": [np.float32(0.1), np.float32(0.5), np.float32(0.9)],
    "int and float [0, 0.5, 1]": [0, 0.5, 1],
    "float [0.0, 0.5, 1.0]": [0.0, 0.5, 1.0],
}
for label, quantiles in cases.items():
    try:
        pred = model.predict(steps=3, context=y, quantiles=quantiles)
        print(f"  {label}: OK columns={[c for c in pred.columns if c != 'level']}")
    except Exception as exc:
        print(f"  {label}: {type(exc).__name__}: {str(exc)[:150]}")
