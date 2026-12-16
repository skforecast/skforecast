"""
Is the forecast of a series the same when it is predicted alone and when it
shares the call with other series? Relative difference of series `a` (max of
|batched - alone| / max |alone|) in three cases: without exog, with the same
exog columns in every series, and with other exog columns in series `b`. One
model per process, with the real weights, through FoundationModel (plan 02,
3.6, X-8).

Run from the repository root, once per model id:

    python dev/foundation_adapters_review/evidence/cross_cutting/batch_vs_alone.py <model_id> [--device DEVICE] [--cross-learning]

`--device` is passed as `device` (or `device_map` in Chronos-2); `--cross-learning` sets
`cross_learning=True` (Chronos-2 only).
"""

import argparse
import inspect
import warnings

import numpy as np
import pandas as pd

from skforecast.foundation import FoundationModel

warnings.simplefilter("ignore")
parser = argparse.ArgumentParser()
parser.add_argument("model_id")
parser.add_argument("--device", default=None)
parser.add_argument("--cross-learning", action="store_true")
args = parser.parse_args()

kwargs = {"context_length": 128}
adapter_params = inspect.signature(
    type(FoundationModel(args.model_id).adapter).__init__
).parameters
if args.device is not None:
    if "device" in adapter_params:
        kwargs["device"] = args.device
    elif "device_map" in adapter_params:
        kwargs["device_map"] = args.device
if args.cross_learning:
    kwargs["cross_learning"] = True
model = FoundationModel(args.model_id, **kwargs)
print(
    f"model_id={args.model_id} adapter={type(model.adapter).__name__} "
    f"kwargs={kwargs}"
)

steps = 12
n = 200
idx = pd.date_range("2024-01-01", periods=n + steps, freq="h")
rng = np.random.default_rng(123)
t = np.arange(n + steps)
series_full = {
    "a": 50 + 5 * np.sin(t * 2 * np.pi / 24) + rng.normal(0, 1, n + steps),
    "b": 80 + 10 * np.cos(t * 2 * np.pi / 24) + rng.normal(0, 2, n + steps),
    "c": 20 + 3 * np.sin(t * 2 * np.pi / 12) + rng.normal(0, 0.5, n + steps),
}
temp = 15 + 5 * np.sin(t * 2 * np.pi / 24 + 1) + rng.normal(0, 0.3, n + steps)
price = 3 + 0.5 * np.cos(t * 2 * np.pi / 48) + rng.normal(0, 0.1, n + steps)
context = {k: pd.Series(v[:n], index=idx[:n], name=k) for k, v in series_full.items()}


def exog_of(name, case):
    if case == "no exog":
        return None
    df = pd.DataFrame({"temp": temp}, index=idx)
    if case == "other columns in b" and name == "b":
        df["price"] = price
    return df


def forecast_a(names, case):
    ctx = {k: context[k] for k in names}
    exogs = {k: exog_of(k, case) for k in names}
    if case == "no exog":
        ctx_exog, fut_exog = None, None
    else:
        ctx_exog = {k: v.iloc[:n] for k, v in exogs.items()}
        fut_exog = {k: v.iloc[n:] for k, v in exogs.items()}
    pred = model.predict(
        steps=steps, context=ctx, context_exog=ctx_exog, exog=fut_exog
    )
    return pred.loc[pred["level"] == "a", "pred"].to_numpy()


for case in ["no exog", "same columns", "other columns in b"]:
    try:
        alone = forecast_a(["a"], case)
        batched = forecast_a(["a", "b", "c"], case)
        rel = np.max(np.abs(batched - alone)) / np.max(np.abs(alone))
        print(f"  {case}: relative_diff={rel:.2g}")
    except Exception as exc:
        print(f"  {case}: {type(exc).__name__}: {str(exc)[:150]}")
