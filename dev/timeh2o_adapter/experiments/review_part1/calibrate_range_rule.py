"""
Review of part 1: calibration of the rule that replaces the 20 standard
deviations of the flat covariate warning of TimeH2OAdapter.

Candidate rule: how far the future values of a known covariate go beyond the
range seen in the context, in standard deviations of the context
(`new` below; infinite when the context is constant and the future differs).
`old` is the statistic of the rule it replaces: the largest distance between
the future values and the mean of the context, in the same unit.

Harm is measured against the forecast of the same series without the
covariate: `width` is the ratio between the widths of the 0.1 to 0.9
interval (largest over the horizon) and `shift` the largest change of the
median, in widths of the interval without the covariate. Every group holds
several series (seeds); the table gives the range of each figure over them.

1. The cases of exp8 (32 Poisson(2) series, 1024 points, 28 steps).
2. Synthetic covariates on a daily series with a weekly pattern.
3. The folds of the user guide backtesting of exp9 (vic_electricity).

Usage (from this folder, with the branch on PYTHONPATH):
    HF_HUB_OFFLINE=1 python -W ignore calibrate_range_rule.py > calibrate_range_rule.log
"""
import sys
import warnings
from collections import defaultdict
import numpy as np
import pandas as pd
import torch
from h2ofm import TimeH2O

warnings.filterwarnings("ignore")
sys.path.insert(0, "..")
from common import versions  # noqa: E402

print(versions(), flush=True)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
if DEVICE == "cuda":
    torch.cuda.set_per_process_memory_fraction(0.9)
print("device:", DEVICE, flush=True)
model = TimeH2O.from_pretrained("h2oai/timeh2o-v1", device=DEVICE, batch_size=64)
Q = [0.1, 0.5, 0.9]


def rule_stats(history, future):
    """Statistic of the old rule and of the candidate one."""
    history = history[np.isfinite(history)]
    future = future[np.isfinite(future)]
    std = history.std()
    deviation = np.abs(future - history.mean()).max()
    excess = max(future.max() - history.max(), history.min() - future.min(), 0.0)
    if std == 0:
        return (np.inf if deviation > 0 else 0.0), (np.inf if excess > 0 else 0.0)
    return deviation / std, excess / std


def span(values, fmt):
    low, high = min(values), max(values)
    if low == high:
        return format(low, fmt)
    return f"{format(low, fmt)} to {format(high, fmt)}"


def run(cases):
    """Forecast every case with and without its covariate; print per group."""
    by_horizon = defaultdict(list)
    for case in cases:
        by_horizon[case["h"]].append(case)
    rows = defaultdict(list)
    for horizon, group in by_horizon.items():
        contexts = [case["y"] for case in group]
        base = model.forecast_many(contexts, horizon=horizon, quantile_levels=Q)
        pred = model.forecast_many(
            contexts,
            horizon=horizon,
            future_covariates=[[case["x"]] for case in group],
            quantile_levels=Q,
        )
        for case, b, p in zip(group, base, pred):
            base_width = b.quantiles[:, 2] - b.quantiles[:, 0]
            width = (p.quantiles[:, 2] - p.quantiles[:, 0]) / base_width
            shift = np.abs(p.quantiles[:, 1] - b.quantiles[:, 1]) / base_width
            old, new = rule_stats(case["x"][:-horizon], case["x"][-horizon:])
            rows[case["group"]].append((old, new, width.max(), shift.max()))
    for name in dict.fromkeys(case["group"] for case in cases):
        old, new, width, shift = zip(*rows[name])
        print(
            f"{name:<44} n={len(old):<3} old {span(old, '.1f'):<14} "
            f"new {span(new, '.2f'):<14} width x{span(width, '.1f'):<14} "
            f"shift {span(shift, '.1f')}",
            flush=True,
        )


# ------------------------------------------------------------------------------
print("\n== 1. Cases of exp8 (32 Poisson(2) series, context 1024, 28 steps)")
rng = np.random.default_rng(7)
T, H = 1024, 28
counts = rng.poisson(2, (32, T)).astype(float)
cases = []
noise_rng = np.random.default_rng(11)
for s in (1e-4, 1e-3, 1e-2, 3e-2, 1e-1):
    price = np.full((32, T + H), 2.50)
    price[:, :T] += noise_rng.normal(0, s, (32, T))
    price[:, T + 5:] = 2.56
    for i in range(32):
        cases.append({
            "group": f"price, noise s={s:g} (change / s = {0.06 / s:g})",
            "y": counts[i], "x": price[i], "h": H,
        })
for k in (0, 1, 4, 16, 64):
    indicator = np.zeros((32, T + H))
    positions = np.linspace(0, T - 1, k + 2)[1:-1].astype(int)
    indicator[:, positions] = 1.0
    indicator[:, T + 10:T + 12] = 1.0
    for i in range(32):
        cases.append({
            "group": f"indicator with {k} ones in the context",
            "y": counts[i], "x": indicator[i], "h": H,
        })
run(cases)


# ------------------------------------------------------------------------------
def weekly_series(n, seed, slope=0.0):
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    return 100 + slope * t + 5 * np.sin(2 * np.pi * t / 7) + rng.normal(0, 1, n)


print("\n== 2a. Gaussian covariate unrelated to the series, held in the horizon"
      " at the context mean + k standard deviations (14 steps, 5 seeds)")
cases = []
for n in (200, 600, 2000):
    for k in (0, 2, 2.5, 3, 3.5, 4, 5, 6):
        for seed in range(5):
            rng = np.random.default_rng(1000 + seed)
            x = rng.normal(50, 3, n + 14)
            if k > 0:
                x[n:] = x[:n].mean() + k * x[:n].std()
            cases.append({
                "group": f"shift, context {n}, k={k:g}",
                "y": weekly_series(n, seed), "x": x, "h": 14,
            })
run(cases)

print("\n== 2b. The same covariate with one horizon step at mean + k"
      " standard deviations (context 600, 14 steps, 5 seeds)")
cases = []
for k in (3, 4, 6, 10, 20, 30):
    for seed in range(5):
        rng = np.random.default_rng(1000 + seed)
        n = 600
        x = rng.normal(50, 3, n + 14)
        x[n + 5] = x[:n].mean() + k * x[:n].std()
        cases.append({
            "group": f"spike, context 600, k={k:g}",
            "y": weekly_series(n, seed), "x": x, "h": 14,
        })
run(cases)

print("\n== 2c. Time index as covariate (a trend that goes on), series with"
      " and without trend (3 seeds)")
cases = []
for slope in (0.0, 0.05):
    for n in (40, 60, 120, 400):
        for h in (14, 28):
            for seed in range(3):
                cases.append({
                    "group": f"time index, slope {slope:g}, context {n}, {h} steps",
                    "y": weekly_series(n + h, seed, slope)[:n],
                    "x": np.arange(n + h, dtype=float), "h": h,
                })
run(cases)

print("\n== 2d. Random walk covariate that goes on (context 600, 28 steps,"
      " 20 seeds, grouped by how far it leaves the range)")
cases = []
for seed in range(20):
    rng = np.random.default_rng(2000 + seed)
    n, h = 600, 28
    x = 50 + np.cumsum(rng.normal(0, 1, n + h))
    _, new = rule_stats(x[:n], x[n:])
    if new == 0:
        label = "random walk, new = 0"
    elif new <= 0.5:
        label = "random walk, 0 < new <= 0.5"
    elif new <= 1:
        label = "random walk, 0.5 < new <= 1"
    else:
        label = "random walk, new > 1"
    cases.append({"group": label, "y": weekly_series(n, seed), "x": x, "h": h})
cases.sort(key=lambda case: case["group"])
run(cases)

print("\n== 2e. Yearly sinusoid plus noise (temperature like), daily, context"
      " of 120 days ending at four points of the year, 28 steps (3 seeds)")
cases = []
for end in (90, 180, 270, 360):
    for seed in range(3):
        rng = np.random.default_rng(3000 + seed)
        n, h = 120, 28
        t = np.arange(end - n, end + h)
        x = 15 + 10 * np.sin(2 * np.pi * t / 365.25) + rng.normal(0, 2, n + h)
        cases.append({
            "group": f"yearly sinusoid, context ends on day {end}",
            "y": weekly_series(n, seed), "x": x, "h": h,
        })
run(cases)

print("\n== 2f. Calendar features, daily, 14 steps from 2023-12-25 (crossing"
      " the new year) and from 2023-06-25 (3 seeds)")
cases = []
for first in ("2023-12-25", "2023-06-25"):
    for n in (120, 200, 400, 800):
        index = pd.date_range(end=first, periods=n + 1, freq="D")[:-1].append(
            pd.date_range(first, periods=14, freq="D")
        )
        for name, values in (
            ("month", index.month),
            ("day_of_year", index.day_of_year),
            ("day_of_week", index.day_of_week),
        ):
            for seed in range(3):
                cases.append({
                    "group": f"{name}, from {first}, context {n}",
                    "y": weekly_series(n, seed),
                    "x": np.asarray(values, dtype=float), "h": 14,
                })
run(cases)

# ------------------------------------------------------------------------------
print("\n== 3. Folds of the user guide backtesting (exp9): vic_electricity,"
      " December 2014, 30 folds of 24 steps")
try:
    from skforecast.datasets import fetch_dataset

    data = fetch_dataset(name="vic_electricity", verbose=False).drop(columns="Date")
except Exception as exc:  # noqa: BLE001
    print(f"dataset not available ({type(exc).__name__}: {exc}); part 3 skipped")
    sys.exit(0)

data = data.resample(rule="h", closed="left", label="right").agg(
    {"Demand": "mean", "Temperature": "mean", "Holiday": "mean"}
)
data = data.loc["2012-01-01 00:00:00":"2014-12-30 23:00:00"]
start = data.index.get_loc(data.loc["2014-12-01 00:00:00":].index[0])
demand = data["Demand"].to_numpy()

for context_length in (500, 4096, 16384):
    flagged = set()
    for col in ("Temperature", "Holiday"):
        x = data[col].to_numpy()
        stats = [
            rule_stats(
                x[start + 24 * fold - context_length:start + 24 * fold],
                x[start + 24 * fold:start + 24 * fold + 24],
            )
            for fold in range(30)
        ]
        new = np.array([s[1] for s in stats])
        old = np.array([s[0] for s in stats])
        print(
            f"context {context_length}, {col}: old max {old.max():.1f} | new max "
            f"{new.max():.2f} | folds with new > 0: "
            f"{[(int(f), round(float(new[f]), 2)) for f in np.flatnonzero(new > 0)]}",
            flush=True,
        )
        flagged.update(int(f) for f in np.flatnonzero(new > 0.25))
    for fold in sorted(flagged):
        origin = start + 24 * fold
        y = demand[origin - context_length:origin]
        truth = demand[origin:origin + 24]
        rows = {
            col: data[col].to_numpy()[origin - context_length:origin + 24]
            for col in ("Temperature", "Holiday")
        }
        variants = {
            "Temperature and Holiday": [rows["Temperature"], rows["Holiday"]],
            "Temperature only": [rows["Temperature"]],
            "Holiday only": [rows["Holiday"]],
            "no exog": None,
        }
        for name, cov in variants.items():
            q = model.forecast(
                y, horizon=24, future_covariates=cov, quantile_levels=Q
            ).quantiles
            print(
                f"  fold {fold} (origin {data.index[origin]}), {name:23s}: "
                f"MAE {np.mean(np.abs(q[:, 1] - truth)):7.2f} | mean width 80% "
                f"{np.mean(q[:, 2] - q[:, 0]):7.1f} | max q0.9 {q[:, 2].max():8.1f} "
                f"| max demand {truth.max():7.1f}",
                flush=True,
            )
