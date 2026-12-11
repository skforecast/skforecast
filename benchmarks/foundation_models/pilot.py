"""
Pilot of a benchmark of the foundation models of skforecast.

It answers two questions before a benchmark page is written:

1. Does the ranking of one dataset (the table at the end of the foundation
   user guide) hold across datasets? Suite `static`: the cases of the
   forecaster finder study (`benchmarks/forecaster_finder`), 25 public datasets
   of `skforecast.datasets`.
2. How much of the accuracy on public data comes from data the models may have
   seen in pretraining? Suite `fresh`: public series downloaded up to this
   month (`fresh_data.py`), each evaluated on two test windows of the same
   months of the year: one in 2022 (`pre`, old enough to be in a pretraining
   corpus) and one in 2026 (`post`, after the weights were published).

One process per model, so that each backend can run in its own environment. A
run writes `results/<suite>/<model>[__exog].csv` (one row per case) and
`results/<suite>/detail/` (one row per series), case by case: a second run
continues after the last case written.

Memory: every case creates a new forecaster, and with some backends (TimesFM
2.5) the weights of the previous one are only freed by the garbage collector,
so it is called after every case. As a
safeguard, the process stops itself (exit code 3) above `--max-rss-gb`; run it
again to continue. `run.sh` does both.

Metric: MASE, the MAE of each series divided by the MAE of the one-step naive
forecast over the observations before the test window, averaged across the
series of the case. `summarize.py` divides it by the MASE of the seasonal
naive of the same case.

Usage:
    python pilot.py --model naive --suite static
    python pilot.py --model autogluon/chronos-2-small --suite static
    python pilot.py --model autogluon/chronos-2-small --suite static --exog
    python pilot.py --model google/timesfm-2.5-200m-pytorch --suite fresh
"""

from __future__ import annotations

import argparse
import gc
import importlib.metadata
import json
import os
import platform
import sys
import threading
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import psutil

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "forecaster_finder"))
warnings.filterwarnings("ignore")

CONTEXT_LENGTH = 2048


def static_cases(exog: bool) -> list[dict]:
    """
    Cases of the forecaster finder study. Without `exog`, every case is run
    with the target series only, once per dataset loader. With `exog`, only
    the cases with variables known in advance.
    """
    from cases import CASES
    from cases_d4 import D4_CASES

    cases, seen = [], set()
    for case in CASES + [c[0] for c in D4_CASES]:
        if exog and case.exog_mode != "future":
            continue
        if not exog and (case.loader in seen or case.exog_mode == "past"):
            continue
        seen.add(case.loader)
        series, x = case.loader()
        n_test = case.steps * case.n_folds
        cases.append({
            "case": case.name, "window": "", "series": series,
            "exog": x if exog else None, "steps": case.steps,
            "season": case.season, "test_start": len(series) - n_test,
        })
    return cases


def fresh_cases() -> list[dict]:
    """Each group of fresh series, with a test window in 2022 and one in 2026."""
    from fresh_data import GROUPS, load_group

    cases = []
    for name, group in GROUPS.items():
        series = load_group(name)
        for window, start in group["windows"].items():
            n_test = group["steps"] * group["n_folds"]
            test_start = series.index.get_loc(pd.Timestamp(start))
            first = max(0, test_start - CONTEXT_LENGTH - group["season"])
            cases.append({
                "case": name, "window": window,
                "series": series.iloc[first:test_start + n_test], "exog": None,
                "steps": group["steps"], "season": group["season"],
                "test_start": test_start - first,
            })
    return cases


def seasonal_naive(series: pd.DataFrame, test_start: int, steps: int, season: int):
    """Repeat the last season observed before the origin of each fold."""
    values = series.to_numpy()
    pred = np.full_like(values[test_start:], np.nan, dtype=float)
    for origin in range(test_start, len(values), steps):
        for h in range(min(steps, len(values) - origin)):
            pred[origin - test_start + h] = values[origin - season + h % season]
    return pd.DataFrame(pred, index=series.index[test_start:], columns=series.columns)


def foundation(model_id: str, case: dict) -> pd.DataFrame:
    from skforecast.foundation import ForecasterFoundation, FoundationModel
    from skforecast.model_selection import TimeSeriesFold, backtesting_foundation

    forecaster = ForecasterFoundation(
        estimator=FoundationModel(model_id, context_length=CONTEXT_LENGTH)
    )
    cv = TimeSeriesFold(
        steps=case["steps"], initial_train_size=case["test_start"], refit=False,
        verbose=False,
    )
    series = case["series"]
    _, pred = backtesting_foundation(
        forecaster, series=series, cv=cv, exog=case["exog"],
        metric="mean_absolute_error", show_progress=False, suppress_warnings=True,
    )
    if "level" not in pred.columns:
        pred["level"] = series.columns[0]
    wide = pred.pivot_table(index=pred.index, columns="level", values="pred")
    return wide[series.columns]


def evaluate(case: dict, pred: pd.DataFrame) -> pd.DataFrame:
    """MAE and MASE of each series of the case."""
    series, test_start = case["series"], case["test_start"]
    scale = series.iloc[:test_start].diff().abs().mean()
    error = (series.iloc[test_start:] - pred).abs().mean()
    out = pd.DataFrame({"mae": error, "scale": scale})
    out["mase"] = out["mae"] / out["scale"]
    out.index.name = "level"
    return out.reset_index()


def watch_memory(limit_gb: float) -> None:
    """Stop the process when its memory exceeds the limit."""
    process = psutil.Process(os.getpid())

    def loop() -> None:
        while True:
            if process.memory_info().rss / 1e9 > limit_gb:
                print(f"STOPPED: more than {limit_gb} GB of memory", flush=True)
                os._exit(3)
            time.sleep(0.5)

    threading.Thread(target=loop, daemon=True).start()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="model_id, or 'naive'")
    parser.add_argument("--suite", choices=["static", "fresh"], default="static")
    parser.add_argument("--exog", action="store_true")
    parser.add_argument("--cases", nargs="*", default=[])
    parser.add_argument("--max-rss-gb", type=float, default=6.0)
    args = parser.parse_args()

    out = HERE / "results" / args.suite
    (out / "detail").mkdir(parents=True, exist_ok=True)
    slug = args.model.replace("/", "__") + ("__exog" if args.exog else "")
    path, detail_path = out / f"{slug}.csv", out / "detail" / f"{slug}.csv"
    running = out / f"{slug}.running"

    cases = static_cases(args.exog) if args.suite == "static" else fresh_cases()
    cases = [c for c in cases if not args.cases or any(w in c["case"] for w in args.cases)]
    done = set()
    if path.exists():
        previous = pd.read_csv(path, dtype={"window": "string"}).fillna("")
        done = set(zip(previous["case"], previous["window"]))
    # A case that was running when the process was stopped and that was the
    # first one of that process does not fit in memory on its own: skip it.
    skip = set()
    if running.exists():
        name, window, first = running.read_text().split("|")
        if first == "True":
            skip.add((name, window))
            print(f"{name:<34}{window:<5} SKIPPED: stopped by the memory limit", flush=True)
    watch_memory(args.max_rss_gb)
    process = psutil.Process(os.getpid())

    first = True
    for case in cases:
        key = (case["case"], case["window"])
        if key in done or key in skip:
            continue
        running.write_text(f"{key[0]}|{key[1]}|{first}")
        first = False
        start = time.perf_counter()
        try:
            if args.model == "naive":
                pred = seasonal_naive(
                    case["series"], case["test_start"], case["steps"], case["season"]
                )
            else:
                pred = foundation(args.model, case)
        except Exception as exc:  # a failed case must not stop the other cases
            print(f"{case['case']:<34}{case['window']:<5} FAILED: {exc!r}"[:200], flush=True)
            continue
        seconds = time.perf_counter() - start
        detail = evaluate(case, pred)
        detail.insert(0, "window", case["window"])
        detail.insert(0, "case", case["case"])
        detail = detail.assign(model=args.model, exog=args.exog)
        row = pd.DataFrame([{
            "case": case["case"], "window": case["window"], "model": args.model,
            "exog": args.exog, "n_series": case["series"].shape[1],
            "n_test": len(case["series"]) - case["test_start"],
            "steps": case["steps"], "mase": detail["mase"].mean(), "seconds": seconds,
        }])
        row.to_csv(path, mode="a", header=not path.exists(), index=False)
        detail.to_csv(detail_path, mode="a", header=not detail_path.exists(), index=False)
        del pred
        gc.collect()
        print(f"{case['case']:<34}{case['window']:<5} MASE {row['mase'].iloc[0]:7.3f}"
              f" {seconds:7.1f} s  {process.memory_info().rss / 1e9:5.1f} GB", flush=True)
    running.unlink(missing_ok=True)

    packages = ["skforecast", "numpy", "pandas", "torch", "chronos-forecasting",
                "timesfm", "tabicl", "tfc-t0", "tirex-2", "synthefy-nori", "uni2ts"]
    env = {"python": platform.python_version(), "machine": platform.processor()}
    for package in packages:
        try:
            env[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            pass
    (out / f"environment__{slug}.json").write_text(json.dumps(env, indent=2))


if __name__ == "__main__":
    main()
