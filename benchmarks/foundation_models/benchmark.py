"""
Benchmark of the foundation models of skforecast. Runs one model on one suite
of cases and writes one row per case.

- Suite `static`: the cases of the forecaster finder study
  (`benchmarks/forecaster_finder`), public datasets of `skforecast.datasets`.
  With `--exog`, only the cases with variables known in advance, which the
  model then receives.
- Suite `fresh`: public series downloaded up to this month (`fresh_data.py`),
  each evaluated on two test windows of the same days of the year: one in 2022
  (`pre`, old enough to be in a pretraining corpus) and one in 2026 (`post`,
  after the weights of most of the models were published).

The data of the cases is written by `prepare_data.py`, so this file only needs
skforecast, the backend of the model and `psutil`: one process per model, each
backend in its own environment (`envs.py`).

What is measured:

- The model as a user gets it: `FoundationModel(model_id)` with its default
  arguments. `--context 2048` sets the same `context_length` for every model,
  to tell the model apart from its default. One exception, which changes the
  time and not the forecasts: TabICL and TabPFN-TS run in one process
  (`one_process`).
- The forecast of each fold is made by `backtesting_foundation` with the
  quantiles 0.1 to 0.9, which every model can forecast. The point forecast is
  the median (quantile 0.5).
- MASE: the MAE of each series divided by the MAE of the one-step naive
  forecast over the observations before the test window.
- Scaled quantile loss: the pinball loss averaged over the nine quantiles,
  divided by the same scale. It scores the whole predictive distribution.
- Both are averaged across the series of the case. `summarize.py` divides them
  by those of the seasonal naive of the same case (`--model naive`), whose
  quantiles are the empirical quantiles of its errors before the test window.
- Seconds of the whole backtest of the case, which includes loading the
  weights: every case creates a new forecaster.

The times depend on the machine and on the device, which each backend chooses
(`device` in `environment__<run>.json`): the published run was made on a
laptop with other applications open, so they only give the order of magnitude.

A run writes `results/<suite>/<run>.csv` (one row per case) and
`results/<suite>/detail/<run>.csv` (one row per series), case by case: a
second run continues after the last case written. The process stops itself
above `--max-memory-gb` of memory or when a case fails (exit code 3) and when
a case takes more than `--max-seconds` (exit code 4), and that case is written
to `results/<suite>/<run>.skipped.csv` when it cannot be run: `run.sh` calls
this file again until every case is written or skipped. A case that fails or
goes above the memory limit after other cases is tried again in a new
process, where it does not find what they left (a failed case does not free
the memory of the GPU), and it is only given up there.

Two things are not computed, because they would not change any result:

- With `--context`, the cases whose series fit both in that context and in the
  default one of the model: the model receives the same observations, so the
  result of the default run is copied (`copy_default`). Run the default first.
- In the suite `fresh`, the cases left after one that the model could not run:
  the leakage test only compares the models that run every series
  (`out_of_comparison`).

A run is made with one version of the backend, on one machine. It stops when
the results already written come from others: delete the files of that model
to measure it again (see "When to run it again" in the README).

Memory: it is that of this process and of the processes it starts (TabICL
and TabPFN-TS start up to eight when there is no NVIDIA GPU, each with a copy
of the model). On macOS it is the physical footprint, which also counts the
compressed memory and the memory of the GPU; the resident size does not, and
it goes down when the machine runs out of memory. The highest value of each
case is written in `memory_gb`. With some backends (TimesFM 2.5) the weights
of the previous forecaster are only freed by the garbage collector, so it is
called after every case.

Usage:
    python benchmark.py --model naive --suite static
    python benchmark.py --model autogluon/chronos-2-small --suite static
    python benchmark.py --model autogluon/chronos-2-small --suite static --context 2048
    python benchmark.py --model autogluon/chronos-2-small --suite static --exog
    python benchmark.py --model google/timesfm-2.5-200m-pytorch --suite fresh
"""

from __future__ import annotations

import argparse
import ctypes
import datetime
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
from summarize import MACHINE_KEYS, MIN_SERIES

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
warnings.filterwarnings("ignore")

QUANTILES = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
Q_COLUMNS = [f"q_{q}" for q in QUANTILES]
BACKENDS = [
    "chronos-forecasting", "timesfm", "uni2ts", "tabicl", "tabpfn-time-series",
    "tfc-t0", "synthefy-nori", "tsicl", "timestral", "tirex-2", "h2ofm",
    "yhatmodels", "continuousintelligence",
]


def load_cases(suite: str, exog: bool) -> list[dict]:
    """Cases of a suite, with their data, as written by `prepare_data.py`."""
    path = DATA / "cases.json"
    if not path.exists():
        sys.exit(f"{path} not found: run prepare_data.py first")
    cases = []
    for meta in json.loads(path.read_text()):
        if meta["suite"] != suite or not meta["with_exog" if exog else "target_only"]:
            continue
        series = pd.read_csv(DATA / meta["file"], index_col=0, parse_dates=True)
        x = None
        if exog:
            x = pd.read_csv(DATA / meta["exog_file"], index_col=0, parse_dates=True)
            x = x.asfreq(meta["freq"])
        cases.append({**meta, "series": series.asfreq(meta["freq"]), "exog": x})
    return cases


def seasonal_naive(case: dict) -> pd.DataFrame:
    """
    Repeat the last season observed before the origin of each fold. Its
    quantiles add the empirical quantiles of the errors of the same forecast
    one season ahead, over the observations before the test window.
    """
    series, test_start = case["series"], case["test_start"]
    steps, season = case["steps"], case["season"]
    frames = []
    for level in series.columns:
        values = series[level].to_numpy(dtype=float)
        point = np.full(len(values) - test_start, np.nan)
        for origin in range(test_start, len(values), steps):
            for h in range(min(steps, len(values) - origin)):
                point[origin - test_start + h] = values[origin - season + h % season]
        history = values[:test_start]
        errors = history[season:] - history[:-season]
        errors = errors[~np.isnan(errors)]
        shift = np.quantile(errors, QUANTILES) if len(errors) else np.zeros(len(QUANTILES))
        frame = pd.DataFrame(
            point[:, None] + shift[None, :], index=series.index[test_start:],
            columns=Q_COLUMNS,
        )
        frame["q_0.5"] = point
        frame.insert(0, "level", level)
        frames.append(frame)
    return pd.concat(frames)


def one_process(adapter: str) -> None:
    """
    Make TabICL and TabPFN-TS forecast the series one after another in this
    process. Without an NVIDIA GPU their packages start up to eight processes,
    one per series, each with a copy of the model (5 to 7.5 GB each with
    TabICL): more memory than the laptop of the published run has. Neither
    forecaster has an argument for it, so the default of the class that
    distributes the series is changed. The forecasts are the same, only the
    time changes.
    """
    if adapter == "TabICLAdapter":
        from tabicl.forecast._dispatch import SeriesDispatcher as cls
    elif adapter == "TabPFNAdapter":
        from tabpfn_time_series.worker.parallel_workers.cpu_worker import (
            CPUParallelWorker as cls,
        )
    else:
        return
    init = cls.__init__
    if getattr(init, "one_process", False):
        return

    def one_process_init(self, *args, **kwargs):
        kwargs["num_workers"] = 1
        init(self, *args, **kwargs)

    one_process_init.one_process = True
    cls.__init__ = one_process_init


def new_estimator(model_id: str, context: str):
    from skforecast.foundation import FoundationModel

    kwargs = {} if context == "default" else {"context_length": int(context)}
    estimator = FoundationModel(model_id, **kwargs)
    one_process(type(estimator.adapter).__name__)
    return estimator


def foundation(model_id: str, context: str, case: dict) -> pd.DataFrame:
    from skforecast.foundation import ForecasterFoundation
    from skforecast.model_selection import TimeSeriesFold, backtesting_foundation

    forecaster = ForecasterFoundation(estimator=new_estimator(model_id, context))
    cv = TimeSeriesFold(
        steps=case["steps"], initial_train_size=case["test_start"], refit=False,
        verbose=False,
    )
    _, pred = backtesting_foundation(
        forecaster, series=case["series"], cv=cv, exog=case["exog"],
        metric="mean_absolute_error", quantiles=QUANTILES, show_progress=False,
        suppress_warnings=True,
    )
    if "level" not in pred.columns:
        pred["level"] = case["series"].columns[0]
    return pred[["level", *Q_COLUMNS]]


def evaluate(case: dict, pred: pd.DataFrame) -> pd.DataFrame:
    """MAE, MASE and scaled quantile loss of each series of the case."""
    series, test_start = case["series"], case["test_start"]
    rows = []
    for level, frame in pred.groupby("level", sort=False):
        y = series[level].iloc[test_start:].reindex(frame.index).to_numpy(dtype=float)
        scale = series[level].iloc[:test_start].diff().abs().mean()
        forecast = frame[Q_COLUMNS].to_numpy(dtype=float)
        diff = y[:, None] - forecast
        pinball = np.maximum(np.array(QUANTILES) * diff, (np.array(QUANTILES) - 1) * diff)
        mae = np.nanmean(np.abs(y - frame["q_0.5"].to_numpy(dtype=float)))
        rows.append({
            "level": level, "mae": mae, "scale": scale, "mase": mae / scale,
            # Twice the pinball loss, so that it is on the scale of the MAE
            "sql": 2 * np.nanmean(pinball) / scale,
        })
    return pd.DataFrame(rows)


def find_device(obj, depth: int = 0, seen: set | None = None) -> str | None:
    """Device of the first torch module found in the attributes of an object."""
    import torch

    seen = set() if seen is None else seen
    if id(obj) in seen or depth > 4:
        return None
    seen.add(id(obj))
    if isinstance(obj, torch.nn.Module):
        parameter = next(obj.parameters(), None)
        return None if parameter is None else str(parameter.device)
    children = []
    if isinstance(obj, dict):
        children = list(obj.values())
    elif isinstance(obj, (list, tuple)):
        children = list(obj)
    elif hasattr(obj, "__dict__") and not isinstance(obj, (type, pd.DataFrame, pd.Series)):
        children = list(vars(obj).values())
    for child in children:
        device = find_device(child, depth + 1, seen)
        if device:
            return device
    return None


def used_device() -> str:
    """
    Device a backend has used, for the adapters that do not keep the model:
    the accelerator whose memory this process has allocated, or the CPU.
    """
    import torch

    if torch.cuda.is_available() and torch.cuda.memory_reserved() > 0:
        return "cuda"
    if torch.backends.mps.is_available() and torch.mps.driver_allocated_memory() > 0:
        return "mps"
    return "cpu"


def probe(model_id: str, context: str) -> dict:
    """Device, default context and revision of the weights of a model."""
    from skforecast.foundation import get_model_info

    info = get_model_info(model_id)
    out = {
        "adapter": info.adapter,
        "context_length": info.default_context_length if context == "default" else int(context),
        "weights_repo_id": info.weights_repo_id,
    }
    index = pd.date_range("2024-01-01", periods=256, freq="D")
    y = pd.Series(np.sin(np.arange(256) / 7 * 2 * np.pi), index=index, name="y")
    estimator = new_estimator(model_id, context)
    try:
        estimator.fit(y)
        estimator.predict(steps=7)
        out["device"] = find_device(estimator.adapter) or used_device()
    except Exception as exc:
        out["device"] = f"probe failed: {exc!r}"[:120]
    try:
        from huggingface_hub import HfApi

        hub = HfApi().model_info(info.weights_repo_id)
        out["weights_revision"] = hub.sha
        out["weights_last_modified"] = hub.last_modified.strftime("%Y-%m-%d")
    except Exception as exc:
        out["weights_revision"] = f"not read: {type(exc).__name__}"
    return out


def gpu_name() -> str | None:
    """Name of the NVIDIA GPU, if there is one."""
    try:
        import torch
    except ImportError:  # the seasonal naive does not need it
        return None
    return torch.cuda.get_device_name() if torch.cuda.is_available() else None


def environment(model_id: str, context: str, previous: dict) -> dict:
    env = {
        "date": datetime.date.today().isoformat(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "memory_gb": round(psutil.virtual_memory().total / 1e9),
        "gpu": gpu_name(),
    }
    for package in ["skforecast", "numpy", "pandas", "torch", *BACKENDS]:
        try:
            env[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            pass
    if model_id != "naive":
        keys = ("adapter", "context_length", "device", "weights_repo_id",
                "weights_revision", "weights_last_modified")
        if previous.get("device", "probe failed").startswith(("probe failed", "not found")):
            env.update(probe(model_id, context))
        else:
            env.update({k: previous[k] for k in keys if k in previous})
    return env


def differences(env: dict, other: dict, keys: list[str]) -> list[str]:
    """Keys with another value in two environments, among those both have."""
    return [k for k in keys if k in env and k in other and env[k] != other[k]]


def copy_default(args, pending: list[dict], env: dict, out: Path, run: str) -> list[dict]:
    """
    Copy from the default run the cases in which `--context` does not change
    the observations the model receives. Returns the cases left to run.
    """
    default = run.replace(f"__ctx-{args.context}", "__ctx-default")
    env_path = out / f"environment__{default}.json"
    if not env_path.exists():
        return pending
    default_env = json.loads(env_path.read_text())
    if differences(env, default_env, ["weights_revision", *BACKENDS]):
        return pending
    contexts = (default_env["context_length"], int(args.context))
    same = {
        case["case"] for case in pending
        if len({min(len(case["series"]), context) for context in contexts}) == 1
    }
    copied = set()
    for name in (f"{default}.csv", f"detail/{default}.csv", f"{default}.skipped.csv"):
        source, target = out / name, out / name.replace(default, run)
        if not source.exists():
            continue
        rows = pd.read_csv(source, dtype={"window": "string"})
        rows = rows.loc[rows["case"].isin(same)]
        if rows.empty:
            continue
        if "context" in rows.columns:
            rows = rows.assign(context=args.context)
        rows.to_csv(target, mode="a", header=not target.exists(), index=False)
        copied |= set(rows["case"])
    print(f"{len(copied)} cases copied from the default run", flush=True)
    return [case for case in pending if case["case"] not in copied]


def out_of_comparison(cases: list[dict], skipped: Path) -> str | None:
    """
    Case of the suite `fresh` that leaves the model out of the leakage test,
    which needs every series of the groups with several.
    """
    if not skipped.exists():
        return None
    given_up = set(pd.read_csv(skipped)["case"])
    return next((
        case["case"] for case in cases
        if case["case"] in given_up and case["series"].shape[1] >= MIN_SERIES
    ), None)


class _RusageInfo(ctypes.Structure):
    """`rusage_info_v0` of macOS (`sys/resource.h`)."""

    _fields_ = [("ri_uuid", ctypes.c_uint8 * 16)] + [
        (name, ctypes.c_uint64) for name in (
            "ri_user_time", "ri_system_time", "ri_pkg_idle_wkups",
            "ri_interrupt_wkups", "ri_pageins", "ri_wired_size",
            "ri_resident_size", "ri_phys_footprint", "ri_proc_start_abstime",
            "ri_proc_exit_abstime",
        )
    ]


_LIBPROC = ctypes.CDLL("libproc.dylib") if sys.platform == "darwin" else None


def process_memory(process: psutil.Process) -> int:
    """
    Bytes of memory of one process: the physical footprint on macOS (what
    Activity Monitor shows), the resident size elsewhere.
    """
    if _LIBPROC is not None:
        info = _RusageInfo()
        if _LIBPROC.proc_pid_rusage(process.pid, 0, ctypes.byref(info)) == 0:
            return info.ri_phys_footprint
    return process.memory_info().rss


def tree_memory_gb(process: psutil.Process) -> float:
    """Memory of a process and of every process it has started, in GB."""
    total = 0
    try:
        processes = [process, *process.children(recursive=True)]
    except psutil.Error:
        processes = [process]
    for item in processes:
        try:
            total += process_memory(item)
        except psutil.Error:  # it ended in the meantime
            pass
    return total / 1e9


class Guard:
    """
    Stops the process when it uses too much memory or a case takes too long,
    and records the cases that cannot be run. `peak` is the highest memory of
    the process tree since it was last set to zero.
    """

    def __init__(self, skipped: Path, max_memory_gb: float, max_seconds: float):
        self.skipped, self.max_memory_gb = skipped, max_memory_gb
        self.max_seconds = max_seconds
        self.case, self.start, self.first, self.peak = None, None, True, 0.0
        self.process = psutil.Process(os.getpid())
        threading.Thread(target=self._loop, daemon=True).start()

    def stop(self, code: int) -> None:
        """End this process and the processes it has started."""
        for child in self.process.children(recursive=True):
            try:
                child.kill()
            except psutil.Error:
                pass
        os._exit(code)

    def skip(self, reason: str) -> None:
        row = pd.DataFrame([{"case": self.case[0], "window": self.case[1], "reason": reason}])
        row.to_csv(self.skipped, mode="a", header=not self.skipped.exists(), index=False)

    def _loop(self) -> None:
        while True:
            time.sleep(0.5)
            if self.case is None:
                continue
            memory = tree_memory_gb(self.process)
            self.peak = max(self.peak, memory)
            if time.perf_counter() - self.start > self.max_seconds:
                self.skip(f"more than {self.max_seconds:.0f} seconds")
                print(f"STOPPED: {self.case[0]} over the time limit", flush=True)
                self.stop(4)
            if memory > self.max_memory_gb:
                # In a new process the case has all the memory for itself: it
                # is only given up when it was the first one of this process.
                if self.first:
                    self.skip(f"more than {self.max_memory_gb:.0f} GB of memory")
                print(f"STOPPED: {memory:.1f} GB of memory, more than "
                      f"{self.max_memory_gb:.0f}", flush=True)
                self.stop(3)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="model_id, or 'naive'")
    parser.add_argument("--suite", choices=["static", "fresh"], default="static")
    parser.add_argument("--exog", action="store_true")
    parser.add_argument("--context", default="default",
                        help="'default' (that of the model) or a context_length")
    parser.add_argument("--cases", nargs="*", default=[])
    parser.add_argument("--max-memory-gb", type=float, default=12.0)
    parser.add_argument("--max-seconds", type=float, default=1800.0)
    args = parser.parse_args()

    out = HERE / "results" / args.suite
    (out / "detail").mkdir(parents=True, exist_ok=True)
    run = args.model.replace("/", "__")
    if args.model != "naive":
        run += f"__ctx-{args.context}"
    run += "__exog" if args.exog else ""
    path, detail_path = out / f"{run}.csv", out / "detail" / f"{run}.csv"
    skipped_path, env_path = out / f"{run}.skipped.csv", out / f"environment__{run}.json"

    done = set()
    for file in (path, skipped_path):
        if file.exists():
            previous = pd.read_csv(file, dtype={"window": "string"}).fillna("")
            done |= set(zip(previous["case"], previous["window"]))
    cases = load_cases(args.suite, args.exog)
    cases = [c for c in cases if not args.cases or any(w in c["case"] for w in args.cases)]
    pending = [c for c in cases if (c["case"], c["window"]) not in done]

    guard = Guard(skipped_path, args.max_memory_gb, args.max_seconds)
    if args.suite == "fresh" and (reason := out_of_comparison(cases, skipped_path)):
        for case in pending:
            guard.case, guard.start = (case["case"], case["window"]), time.perf_counter()
            guard.skip(f"not run: without {reason} the model is out of the comparison")
        return
    # Only that of the results already written: without them, it is a new run
    previous_env = json.loads(env_path.read_text()) if done and env_path.exists() else {}
    if not pending and not previous_env.get("device", "").startswith("probe failed"):
        return  # the environment file keeps the date and the versions of the run

    env = environment(args.model, args.context, previous_env)
    env.update({"max_memory_gb": args.max_memory_gb, "max_seconds": args.max_seconds})
    changed = differences(env, previous_env, [*MACHINE_KEYS, *BACKENDS])
    if done and changed:
        sys.exit(f"{run}: the results already written have another {', '.join(changed)}. "
                 f"Delete the files of this model in results/ to measure it again.")
    env_path.write_text(json.dumps(env, indent=2))
    if args.context != "default":
        pending = copy_default(args, pending, env, out, run)

    for case in pending:
        guard.peak = 0.0
        guard.case, guard.start = (case["case"], case["window"]), time.perf_counter()
        start = time.perf_counter()
        try:
            if args.model == "naive":
                pred = seasonal_naive(case)
            else:
                pred = foundation(args.model, args.context, case)
        except Exception as exc:
            # The error can come from what the previous cases left in the
            # process (memory of the GPU that a failed case does not free), and
            # it can leave the same to the next ones: as with the memory limit,
            # the case is only given up when it was the first one of this
            # process, and the run continues in a new process.
            print(f"{case['case']:<34}{case['window']:<5} FAILED: {exc!r}"[:200], flush=True)
            if guard.first:
                guard.skip(f"error: {exc!r}"[:300])
            guard.stop(3)
        seconds = time.perf_counter() - start
        memory = max(guard.peak, tree_memory_gb(guard.process))
        guard.case, guard.first = None, False
        detail = evaluate(case, pred)
        detail.insert(0, "window", case["window"])
        detail.insert(0, "case", case["case"])
        row = pd.DataFrame([{
            "case": case["case"], "window": case["window"], "model": args.model,
            "context": args.context, "exog": args.exog,
            "n_series": case["series"].shape[1],
            "n_test": len(case["series"]) - case["test_start"], "steps": case["steps"],
            "mase": detail["mase"].mean(), "sql": detail["sql"].mean(),
            "seconds": round(seconds, 2), "memory_gb": round(memory, 2),
        }])
        row.to_csv(path, mode="a", header=not path.exists(), index=False)
        detail.to_csv(detail_path, mode="a", header=not detail_path.exists(), index=False)
        del pred
        gc.collect()
        print(f"{case['case']:<34}{case['window']:<5} MASE {row['mase'].iloc[0]:7.3f}"
              f"  SQL {row['sql'].iloc[0]:7.3f} {seconds:7.1f} s"
              f"  {memory:5.1f} GB", flush=True)


if __name__ == "__main__":
    main()
