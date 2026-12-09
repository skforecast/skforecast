"""
What does each backend return, through FoundationModel, when the context window
of a series has no observed value (its last `context_length` observations are
all NaN)? One model per process, with the real weights.

Run from the repository root, once per model id, in an environment that has the
backend installed:

    python dev/foundation_adapters_review/evidence/cross_cutting/all_nan_context_backends.py <model_id>

Two calls are made: the series without observations alone, and together with a
healthy series (does it change the forecast of the healthy one?).
"""

import platform
import sys
import warnings
from importlib.metadata import PackageNotFoundError, version

import numpy as np
import pandas as pd

import skforecast
from skforecast.foundation import FoundationModel

model_id = sys.argv[1]
CONTEXT_LENGTH = 64
STEPS = 4
QUANTILES = [0.1, 0.5, 0.9]

model = FoundationModel(model_id, context_length=CONTEXT_LENGTH)
adapter_cls = type(model.adapter)
distribution = adapter_cls.backend_package.split("[")[0].split(">")[0].split(" ")[0]
try:
    backend_version = version(distribution)
except PackageNotFoundError:
    backend_version = "unknown"
print(
    f"model_id={model_id} adapter={adapter_cls.__name__} "
    f"backend={distribution} {backend_version} | python {platform.python_version()} "
    f"numpy {np.__version__} pandas {pd.__version__} skforecast {skforecast.__version__}"
)
print(f"supports_nan_in_series={adapter_cls.supports_nan_in_series}")

rng = np.random.default_rng(0)
idx = pd.date_range("2024-01-01", periods=300, freq="h")
healthy = pd.Series(
    50 + 5 * np.sin(np.arange(300) * 2 * np.pi / 24) + rng.normal(0, 0.5, 300),
    index=idx, name="healthy",
)
gap = healthy.copy().rename("gap")
gap.iloc[-80:] = np.nan  # the last 64 observations (the context window) are NaN


def call(label, context):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            out = model.predict(steps=STEPS, context=context, quantiles=QUANTILES)
        except Exception as exc:  # noqa: BLE001
            print(f"{label}: raised {type(exc).__name__}: {str(exc).splitlines()[0][:160]}")
            return None
    kinds = sorted({w.category.__name__ for w in caught})
    print(f"{label}: predict returned, warnings={kinds}")
    for level in out["level"].unique():
        values = out.loc[out["level"] == level, ["q_0.1", "q_0.5", "q_0.9"]].to_numpy(float)
        print(
            f"    {level}: q0.1 [{values[:, 0].min():.4g}, {values[:, 0].max():.4g}] "
            f"q0.5 [{values[:, 1].min():.4g}, {values[:, 1].max():.4g}] "
            f"q0.9 [{values[:, 2].min():.4g}, {values[:, 2].max():.4g}] "
            f"nan={bool(np.isnan(values).any())}"
        )
    return out


alone = call("healthy alone", {"healthy": healthy})
call("gap alone (window all NaN)", {"gap": gap})
joint = call("healthy + gap", {"healthy": healthy, "gap": gap})
if alone is not None and joint is not None:
    a = alone.loc[alone["level"] == "healthy", "q_0.5"].to_numpy(float)
    j = joint.loc[joint["level"] == "healthy", "q_0.5"].to_numpy(float)
    print(f"healthy q0.5, joint vs alone: max_abs_diff={np.max(np.abs(a - j)):.3e}")
