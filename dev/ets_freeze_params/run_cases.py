"""
Fit, predict and backtest a battery of Ets models with the skforecast found
on PYTHONPATH and save the results to a pickle.

Usage: python run_cases.py <out.pkl>

See README.md: run it once with the base and once with the branch, then
compare the two pickles with compare.py, fitdiff.py and folddiff.py.
"""
import sys
import pickle
import warnings
import numpy as np
import pandas as pd
import skforecast
from skforecast.stats import Ets
from skforecast.recursive import ForecasterStats
from skforecast.model_selection import backtesting_stats
from skforecast.model_selection._split import TimeSeriesFold

print("skforecast from", skforecast.__file__, flush=True)
out_path = sys.argv[1]


def make_series():
    series = {}
    # 1. Quarterly, decreasing trend, multiplicative seasonality (bug family)
    for seed in range(20):
        rng = np.random.default_rng(seed)
        t = np.arange(80)
        y = (100 - 0.3 * t) * np.tile([1.2, 0.9, 0.85, 1.05], 20) * (1 + rng.normal(0, 0.15, 80))
        series[f"q_dec_{seed}"] = (y, 4)
    # 2. Monthly, increasing trend, multiplicative seasonality
    for seed in range(8):
        rng = np.random.default_rng(100 + seed)
        t = np.arange(144)
        season = 1 + 0.25 * np.sin(2 * np.pi * t / 12)
        y = (100 + 2 * t) * season * (1 + rng.normal(0, 0.05, 144))
        series[f"m_inc_mult_{seed}"] = (y, 12)
    # 3. Monthly, additive seasonality around a level
    for seed in range(8):
        rng = np.random.default_rng(200 + seed)
        t = np.arange(120)
        y = 50 + 10 * np.sin(2 * np.pi * t / 12) + np.cumsum(rng.normal(0, 1, 120)) + rng.normal(0, 2, 120)
        series[f"m_add_{seed}"] = (y, 12)
    # 4. Non-seasonal positive random walk
    for seed in range(8):
        rng = np.random.default_rng(300 + seed)
        y = 100 + np.cumsum(rng.normal(0, 2, 100))
        series[f"rw_{seed}"] = (y, 1)
    # 5. Low positive level, weekly seasonality on daily data
    for seed in range(8):
        rng = np.random.default_rng(400 + seed)
        t = np.arange(140)
        y = np.abs(3 + 1.5 * np.tile([1, 1.2, 1.1, 0.9, 1.3, 0.6, 0.4], 20) * (1 + rng.normal(0, 0.3, 140)))
        y = y + 0.05
        series[f"d_low_{seed}"] = (y, 7)
    # 6. Quarterly, decreasing trend towards zero, strong noise
    for seed in range(8):
        rng = np.random.default_rng(500 + seed)
        t = np.arange(60)
        y = np.maximum(40 - 0.6 * t, 2) * np.tile([1.3, 0.8, 0.7, 1.2], 15) * (1 + rng.normal(0, 0.2, 60))
        y = np.abs(y) + 0.5
        series[f"q_tozero_{seed}"] = (y, 4)
    # 7. Weekly data with m=52
    for seed in range(4):
        rng = np.random.default_rng(600 + seed)
        t = np.arange(208)
        y = 200 + 30 * np.sin(2 * np.pi * t / 52) + rng.normal(0, 5, 208)
        series[f"w52_{seed}"] = (y, 52)
    # 8. Real data
    from skforecast.stats.tests.tests_arima.fixtures_arima import air_passengers
    series["air_passengers"] = (np.asarray(air_passengers, dtype=float), 12)
    import statsmodels.api as sm
    co2 = sm.datasets.co2.load_pandas().data["co2"].resample("MS").mean().interpolate()
    series["co2_monthly"] = (co2.to_numpy()[-240:], 12)
    elnino = sm.datasets.elnino.load_pandas().data.drop(columns="YEAR").to_numpy().ravel()
    series["elnino"] = (elnino[-240:], 12)
    nile = sm.datasets.nile.load_pandas().data["volume"].to_numpy(dtype=float)
    series["nile"] = (nile, 1)
    sun = sm.datasets.sunspots.load_pandas().data["SUNACTIVITY"].to_numpy(dtype=float)
    series["sunspots_pos"] = (sun[-150:] + 1.0, 1)
    return series


FIXED_MODELS = [
    ("ANN", False), ("AAN", False), ("AAN", True), ("MNN", False),
    ("MAN", False), ("MAN", True),
    ("ANA", False), ("AAA", False), ("AAA", True), ("MNA", False),
    ("MAA", False), ("MNM", False), ("MAM", False), ("MAM", True),
]
GIVEN_PARAMS = [
    # Fixed smoothing parameters (the path of the extra starts)
    ("AAN", False, dict(alpha=0.2, beta=0.02)),
    ("MAN", False, dict(alpha=0.2, beta=0.02)),
    ("AAA", False, dict(alpha=0.2, beta=0.02, gamma=0.05)),
    ("MAM", False, dict(alpha=0.2, beta=0.02, gamma=0.05)),
    ("MAM", True, dict(alpha=0.1, beta=0.01, gamma=0.01, phi=0.95)),
    ("MNM", False, dict(alpha=0.1, gamma=0.01)),
]


def model_info(est):
    mod = est.model_
    cfg = mod.config
    # `states` holds only the final state vector: level, trend, seasonal.
    states = np.atleast_1d(np.asarray(mod.states, dtype=float))
    fitted = np.asarray(mod.fitted, dtype=float)
    mult = cfg.error == "M" or cfg.season == "M"
    degenerate = False
    if mult:
        degenerate = bool(states[0] <= 0 or np.nanmin(fitted) <= 0)
        if cfg.season == "M":
            degenerate = degenerate or bool(np.nanmin(states[-cfg.m:]) <= 0)
    return {
        "model": f"{cfg.error}{cfg.trend}{'d' if cfg.damped else ''}{cfg.season}",
        "params": {k: v for k, v in est.params_.items() if k != "init_states"},
        "init_states": np.asarray(mod.params.init_states, dtype=float),
        "loglik": float(mod.loglik),
        "aicc": float(mod.aicc),
        "degenerate": degenerate,
    }


def run_fit(y, m, kwargs, steps):
    rec = {}
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try:
            est = Ets(m=m, **kwargs)
            est.fit(y)
            rec.update(model_info(est))
            rec["pred"] = np.asarray(est.predict(steps=steps), dtype=float)
            rec["error"] = None
        except Exception as exc:
            rec["error"] = f"{type(exc).__name__}: {exc}"
    rec["warnings"] = sorted({f"{x.category.__name__}: {str(x.message)[:80]}" for x in w})
    return rec


def run_manual_refits(y, m, kwargs, steps, initial, freeze):
    """Emulate the refits of backtesting_stats to inspect each fit."""
    folds = []
    est0 = Ets(m=m, **kwargs)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        est0.fit(y[:initial])
    folds.append({**model_info(est0), "pred": np.asarray(est0.predict(steps=steps), float), "error": None})
    params = est0.best_params_ if (freeze and est0.best_params_) else None
    for end in range(initial + steps, len(y), steps):
        rec = {}
        try:
            est = Ets(m=m, **kwargs)
            if params:
                est.set_params(**params)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                est.fit(y[:end])
            rec.update(model_info(est))
            rec["pred"] = np.asarray(est.predict(steps=min(steps, len(y) - end)), float)
            rec["error"] = None
        except Exception as exc:
            rec["error"] = f"{type(exc).__name__}: {exc}"
        folds.append(rec)
    return folds


def run_backtest(y, m, kwargs, steps, initial, freeze):
    ys = pd.Series(y, index=pd.RangeIndex(len(y)), name="y")
    rec = {}
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try:
            forecaster = ForecasterStats(estimator=Ets(m=m, **kwargs))
            cv = TimeSeriesFold(steps=steps, initial_train_size=initial, refit=True,
                                fixed_train_size=False)
            metric, preds = backtesting_stats(
                forecaster=forecaster, y=ys, cv=cv, metric="mean_absolute_error",
                freeze_params=freeze, n_jobs=1, show_progress=False,
            )
            rec["mae"] = float(metric["mean_absolute_error"].iloc[0])
            rec["pred"] = preds["pred"].to_numpy(dtype=float)
            rec["error"] = None
        except Exception as exc:
            rec["error"] = f"{type(exc).__name__}: {exc}"
    rec["warnings"] = sorted({f"{x.category.__name__}: {str(x.message)[:80]}" for x in w})
    return rec


results = {"fit": {}, "backtest": {}, "refits": {}}
series = make_series()
for name, (y, m) in series.items():
    y = np.asarray(y, dtype=float)
    steps = m if m > 1 else 4
    steps = min(steps, 12)
    cases = [("auto", {})]
    for model, damped in FIXED_MODELS:
        if m == 1 and model[2] != "N":
            continue
        if m > 24 and model[2] != "N":
            continue
        cases.append((f"{model}{'d' if damped else ''}", dict(model=model, damped=damped)))
    for model, damped, params in GIVEN_PARAMS:
        if (m == 1 or m > 24) and model[2] != "N":
            continue
        cases.append((f"{model}{'d' if damped else ''}_given", dict(model=model, damped=damped, **params)))
    for case, kwargs in cases:
        results["fit"][(name, case)] = run_fit(y, m, kwargs, steps)
    initial = len(y) - 4 * steps
    bt_cases = [c for c in cases if c[0] in ("auto", "AAA", "MAM", "MAN", "MAMd", "ANN", "MNN", "MAM_given")]
    for case, kwargs in bt_cases:
        for freeze in (True, False):
            results["backtest"][(name, case, freeze)] = run_backtest(y, m, kwargs, steps, initial, freeze)
            try:
                results["refits"][(name, case, freeze)] = run_manual_refits(y, m, kwargs, steps, initial, freeze)
            except Exception as exc:
                results["refits"][(name, case, freeze)] = f"{type(exc).__name__}: {exc}"
    print(name, flush=True)

with open(out_path, "wb") as f:
    pickle.dump(results, f)
print("done", len(results["fit"]), len(results["backtest"]))
