"""
Do quantile levels given as numpy scalars or integers reach each backend, and
are the predictions those of the same levels given as Python floats? One model
per process, with the real weights, through FoundationModel (plan 02, 3.3).

Run from the repository root, once per model id:

    python dev/foundation_adapters_review/evidence/cross_cutting/quantile_levels_conversion.py <model_id>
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
print(
    f"model_id={model_id} adapter={adapter_cls.__name__} "
    f"backend={distribution} {backend_version}"
)

idx = pd.date_range("2024-01-01", periods=200, freq="h")
y = pd.Series(50 + 5 * np.sin(np.arange(200) * 2 * np.pi / 24), index=idx, name="y")

levels_32 = np.array([0.1, 0.5, 0.9], dtype=np.float32)
reference = model.predict(steps=3, context=y, quantiles=[0.1, 0.5, 0.9])
reference = reference.drop(columns="level").to_numpy()

cases = {
    "numpy.float64": [np.float64(0.1), np.float64(0.5), np.float64(0.9)],
    "numpy.float32": list(levels_32),
    "numpy.float32 + include_point": list(levels_32),
    "float32 array .tolist()": levels_32.tolist(),
    "int and float [0, 0.5, 1]": [0, 0.5, 1],
}
for label, quantiles in cases.items():
    kwargs = {"include_point": True} if "include_point" in label else {}
    try:
        pred = model.predict(steps=3, context=y, quantiles=quantiles, **kwargs)
        columns = [c for c in pred.columns if c not in ("level", "pred")]
        line = f"  {label}: OK columns={columns}"
        if len(columns) == 3 and "[0, 0.5, 1]" not in label:
            values = pred[columns].to_numpy()
            line += f" max_abs_diff_vs_float={np.max(np.abs(values - reference)):.3g}"
        print(line)
    except Exception as exc:
        print(f"  {label}: {type(exc).__name__}: {str(exc)[:150]}")
