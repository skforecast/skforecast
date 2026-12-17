"""
Can a backend give a useful forecast for a series whose context window has no
observed value, when it has (1) other series of the same process in the call,
with or without cross learning, or (2) a covariate with future values?

Three series of the same process (level 55, a binary covariate that adds 10):
`h1` and `h2` are healthy and the last 80 observations of `gap` are NaN, so its
context window (`context_length=64`) is all NaN. The forecast of each series is
compared with its true future values.

Run from the repository root, once per model id, in an environment that has the
backend installed. The optional argument `cross` creates the model with
`cross_learning=True` (Chronos-2 only):

    python dev/foundation_adapters_review/evidence/cross_cutting/all_nan_cold_start.py <model_id> [cross]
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
cross = len(sys.argv) > 2 and sys.argv[2] == "cross"
CONTEXT_LENGTH = 64
STEPS = 24
N = 300
QUANTILES = [0.1, 0.5, 0.9]

model_kwargs = {"cross_learning": True} if cross else {}
model = FoundationModel(model_id, context_length=CONTEXT_LENGTH, **model_kwargs)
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
print(f"model_kwargs={model_kwargs} context_length={CONTEXT_LENGTH} steps={STEPS}")

idx = pd.date_range("2024-01-01", periods=N + STEPS, freq="h")
t = np.arange(N + STEPS)


def make_series(name, seed):
    rng = np.random.default_rng(seed)
    x = (rng.random(N + STEPS) > 0.5).astype(float)
    y = 50 + 5 * np.sin(t * 2 * np.pi / 24) + 10 * x + rng.normal(0, 0.5, N + STEPS)
    return pd.Series(y, index=idx, name=name), pd.DataFrame({"x": x}, index=idx)


series, exogs = {}, {}
for i, name in enumerate(["h1", "h2", "gap"]):
    series[name], exogs[name] = make_series(name, 10 + i)

truth = {name: s.iloc[N:] for name, s in series.items()}
context = {name: s.iloc[:N].copy() for name, s in series.items()}
context["gap"].iloc[-80:] = np.nan  # the context window of `gap` is all NaN
context_exog = {name: e.iloc[:N] for name, e in exogs.items()}
exog = {name: e.iloc[N:] for name, e in exogs.items()}


def call(label, names, with_exog):
    exog_kwargs = {}
    if with_exog:
        exog_kwargs = {
            "context_exog": {name: context_exog[name] for name in names},
            "exog": {name: exog[name] for name in names},
        }
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            out = model.predict(
                steps=STEPS,
                context={name: context[name] for name in names},
                quantiles=QUANTILES,
                **exog_kwargs,
            )
        except Exception as exc:  # noqa: BLE001
            print(f"{label}: raised {type(exc).__name__}: {str(exc).splitlines()[0][:160]}")
            return
    kinds = sorted({w.category.__name__ for w in caught})
    print(f"{label}: predict returned, warnings={kinds}")
    for name in names:
        rows = out.loc[out["level"] == name]
        median = rows["q_0.5"].to_numpy(float)
        width = (rows["q_0.9"].to_numpy(float) - rows["q_0.1"].to_numpy(float)).mean()
        mae = np.abs(median - truth[name].to_numpy()).mean()
        print(
            f"    {name}: q0.5 [{median.min():.4g}, {median.max():.4g}] "
            f"mean(q0.9 - q0.1)={width:.4g} MAE={mae:.4g} "
            f"(mean of the true values {truth[name].mean():.4g}) "
            f"nan={bool(np.isnan(median).any())}"
        )


call("no exog, gap alone", ["gap"], False)
call("no exog, h1 + h2 + gap", ["h1", "h2", "gap"], False)
call("exog, gap alone", ["gap"], True)
call("exog, h1 + h2 + gap", ["h1", "h2", "gap"], True)
