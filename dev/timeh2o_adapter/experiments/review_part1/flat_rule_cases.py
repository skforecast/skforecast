"""
Review of part 1: cases where the flat covariate rule of TimeH2OAdapter warns
without harm, or stays silent while the intervals widen. Real weights, CPU.

For each case: whether the adapter warned, the distance of the future values
to the context mean and their excess beyond the context range (both in
context standard deviations), and the largest ratio between the width of the
0.1 to 0.9 interval with and without the covariate.

Usage (from this folder, with the branch on PYTHONPATH):
    HF_HUB_OFFLINE=1 python -W ignore flat_rule_cases.py > flat_rule_cases.log
"""
import warnings
import numpy as np
import pandas as pd
import skforecast
from skforecast.exceptions import FeatureOutOfRangeWarning
from skforecast.foundation import FoundationModel

print(skforecast.__file__)
Q = [0.1, 0.5, 0.9]
STEPS = 14
model = FoundationModel("h2oai/timeh2o-v1", device="cpu")


def make_y(n, seed=0, effect=None):
    rng = np.random.default_rng(seed)
    t = np.arange(n + STEPS)
    y = 100 + 5 * np.sin(2 * np.pi * t / 7) + rng.normal(0, 1, n + STEPS)
    if effect is not None:
        y = y + effect
    idx = pd.date_range("2022-01-01", periods=n + STEPS, freq="D")
    return pd.Series(y, index=idx, name="y")


def run(y_full, cov_full, n):
    y = y_full.iloc[:n]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        base = model.predict(steps=STEPS, context=y, quantiles=Q)
    exog = cov_full.to_frame("x")
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        pred = model.predict(
            steps=STEPS, context=y, context_exog=exog.iloc[:n],
            exog=exog.iloc[n:], quantiles=Q,
        )
    warned = any(issubclass(w.category, FeatureOutOfRangeWarning) for w in rec)
    return base, pred, warned


def cols(df):
    num = df.select_dtypes("number")
    return num.iloc[:, 0].to_numpy(), num.iloc[:, 1].to_numpy(), num.iloc[:, 2].to_numpy()


def report(label, y_full, cov_full, n, step=None):
    base, pred, warned = run(y_full, cov_full, n)
    b10, b50, b90 = cols(base)
    p10, p50, p90 = cols(pred)
    ratio = (p90 - p10) / (b90 - b10)
    h = cov_full.to_numpy(dtype=float)[:n]
    f = cov_full.to_numpy(dtype=float)[n:]
    std = h.std()
    dev = np.abs(f - h.mean()).max() / std if std > 0 else np.inf
    excess = max(f.max() - h.max(), h.min() - f.min(), 0.0)
    exc = excess / std if std > 0 else (np.inf if excess > 0 else 0.0)
    line = (
        f"{label:<46} warned={str(warned):<5} dev/std={dev:7.1f} "
        f"range_excess/std={exc:6.2f} width ratio max={ratio.max():6.2f}"
    )
    if step is not None:
        truth = y_full.to_numpy()[n + step]
        line += (
            f" | step {step}: truth={truth:6.1f} q10/q50/q90="
            f"{p10[step]:6.1f}/{p50[step]:6.1f}/{p90[step]:6.1f}"
            f" (no exog {b10[step]:6.1f}/{b50[step]:6.1f}/{b90[step]:6.1f})"
        )
    print(line, flush=True)


print("\n== A. 0/1 dummy seen twice in 900 (positions 100, 465), one 1 at step 5")
n = 900
for eff in (25.0, 0.0):
    d = np.zeros(n + STEPS)
    d[[100, 465, n + 5]] = 1
    y = make_y(n, effect=eff * d)
    report(f"A seen twice, effect {eff:+.0f}", y, pd.Series(d, index=y.index), n, step=5)

print("\n== B. 0/1 dummy seen once in 900 (position 465), one 1 at step 5")
for eff in (25.0, 0.0):
    d = np.zeros(n + STEPS)
    d[[465, n + 5]] = 1
    y = make_y(n, effect=eff * d)
    report(f"B seen once, effect {eff:+.0f}", y, pd.Series(d, index=y.index), n, step=5)

print("\n== B2. 0/1 dummy seen 5 times in 2500, one 1 at step 5")
n2 = 2500
for eff in (25.0, 0.0):
    d = np.zeros(n2 + STEPS)
    d[[300, 800, 1300, 1800, 2300, n2 + 5]] = 1
    y = make_y(n2, effect=eff * d)
    report(f"B2 seen 5 times, effect {eff:+.0f}", y, pd.Series(d, index=y.index), n2, step=5)

print("\n== C. dummy never seen (constant 0), one 1 at step 5")
for eff in (25.0, 0.0):
    d = np.zeros(n + STEPS)
    d[n + 5] = 1
    y = make_y(n, effect=eff * d)
    report(f"C never seen, effect {eff:+.0f}", y, pd.Series(d, index=y.index), n, step=5)

print("\n== D. gaussian covariate unrelated to y, horizon held at mean + k std")
n = 600
for seed in (0, 1, 2):
    for k in (0, 2, 4, 6, 10, 20, 30):
        rng = np.random.default_rng(100 + seed)
        x = rng.normal(50, 3, n + STEPS)
        if k > 0:
            x[n:] = x[:n].mean() + k * x[:n].std()
        y = make_y(n, seed=seed)
        report(f"D seed {seed} k={k}", y, pd.Series(x, index=y.index), n)

print("\n== E. calendar features, daily series, horizon crossing the new year")
for n in (120, 400):
    idx = pd.date_range(end="2023-12-24", periods=n, freq="D")
    idx = idx.append(pd.date_range("2023-12-25", periods=STEPS, freq="D"))
    rng = np.random.default_rng(5)
    t = np.arange(n + STEPS)
    y = pd.Series(
        100 + 5 * np.sin(2 * np.pi * t / 7) + rng.normal(0, 1, n + STEPS), index=idx
    )
    report(f"E month, context {n}", y, pd.Series(idx.month.astype(float), index=idx), n)
    report(
        f"E day_of_year, context {n}", y,
        pd.Series(idx.day_of_year.astype(float), index=idx), n,
    )
    report(f"E time index (trend), context {n}", y, pd.Series(t.astype(float), index=idx), n)
