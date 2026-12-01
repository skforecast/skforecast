"""
Experiment 10: TimeH2O on CUDA (decisions D7 and D9 of the report).

1. Same forecast on CPU and on CUDA (backend called directly).
2. Time per call on CUDA and on the CPU of the same machine, with and without
   the patch ensemble.
3. Peak GPU memory and time by `batch_size`, with long series, with
   covariates and with many short series. The memory torch can use is capped
   below the size of the GPU, so that a call that does not fit raises
   `OutOfMemoryError` instead of spilling to shared system memory (Windows).
4. Backtesting of the user guide on CUDA, through the prototype adapter
   registered at runtime (as exp2), next to the CPU figures of
   results_exp2.csv.
5. Time and peak GPU memory by `batch_size` in cases where every value fits
   (default of the adapter, decision D9): best of two calls.
6. Peak GPU memory with the `batch_size` of h2ofm (256) and with the one of
   the adapter (64), for 300 series of common lengths (365 to 2048 steps).

Part 4 downloads vic_electricity with `fetch_dataset`, so it needs network
access even with the weights in the cache.

Usage: HF_HUB_OFFLINE=1 python -W ignore exp10_gpu.py > exp10.log 2>&1

The numbers of the parts to run can be passed as arguments (all by default):
`python -W ignore exp10_gpu.py 1` only compares CPU and CUDA. exp10_triton.log
is part 1 in an environment with Triton installed, where h2ofm uses its Triton
kernel on CUDA. Parts 5 and 6 were added after the first run: their output was
appended to exp10.log with `python -W ignore exp10_gpu.py 5 >> exp10.log 2>&1`
and the same with 6, so the two header lines appear three times in the log.
"""
import importlib.util
import sys
import time
import warnings
import numpy as np
import pandas as pd
import torch

warnings.filterwarnings("ignore")
sys.path.insert(0, ".")
from common import hourly_series, timeit, versions  # noqa: E402
from h2ofm import TimeH2O  # noqa: E402

V1, TINY = "h2oai/timeh2o-v1", "h2oai/timeh2o-v1-tiny"
HORIZON = 24

print(versions(), flush=True)
properties = torch.cuda.get_device_properties(0)
print(
    f"GPU: {properties.name} | {properties.total_memory / 1024**3:.1f} GB "
    f"| compute capability {properties.major}.{properties.minor} "
    f"| CUDA {torch.version.cuda} "
    f"| triton installed: {importlib.util.find_spec('triton') is not None}",
    flush=True,
)


def covariate(n: int, seed: int = 0) -> pd.Series:
    """
    Numeric covariate of `n` values (history followed by the horizon).
    """
    rng = np.random.default_rng(1000 + seed)
    return pd.Series(15 + 8 * np.sin(2 * np.pi * np.arange(n) / 24) + rng.normal(0, 1, n))


def part1():
    """
    1. Same forecast on CPU and on CUDA
    """
    print("\n# 1. CPU and CUDA forecasts (800 steps of context, 24 steps)", flush=True)
    y = hourly_series(800)
    for model_id in (TINY, V1):
        outputs = {}
        for device in ("cpu", "cuda"):
            model = TimeH2O.from_pretrained(model_id, device=device)
            covariates = [[covariate(800 + HORIZON)]] if model_id == V1 else None
            outputs[device] = model.forecast_many(
                [y], HORIZON, future_covariates=covariates, quantile_levels=[0.1, 0.5, 0.9]
            )[0].quantiles
            del model
        diff = float(np.max(np.abs(outputs["cpu"] - outputs["cuda"])))
        print(
            f"{model_id}: max abs diff CPU vs CUDA {diff:.2e} "
            f"(level {float(np.mean(outputs['cpu'][:, 1])):.1f})",
            flush=True,
        )


def part2():
    """
    2. Time per call
    """
    print("\n# 2. Seconds per call, v1, no covariates, 24 steps (median of 3 after a warm-up)", flush=True)
    cases = [("1 x 512", 1, 512), ("100 x 512", 100, 512), ("1 x 4096", 1, 4096), ("1 x 16384", 1, 16384)]
    for device in ("cuda", "cpu"):
        model = TimeH2O.from_pretrained(V1, device=device)
        for patch_ensemble in (True, False):
            row = []
            for label, n_series, length in cases:
                series = [hourly_series(length, seed=i) for i in range(n_series)]
                slow = device == "cpu" and n_series == 100 and patch_ensemble
                seconds = timeit(
                    lambda: model.forecast_many(series, HORIZON, patch_ensemble=patch_ensemble),
                    repeat=1 if slow else 3,
                )
                row.append(f"{label}: {seconds:.2f}")
            print(f"{device}, patch_ensemble={patch_ensemble} | " + " | ".join(row), flush=True)


def part3():
    """
    3. GPU memory and time by batch_size
    """
    print("\n# 3. Peak GPU memory by batch_size (v1, 24 steps)", flush=True)
    # On Windows the NVIDIA driver moves the allocations that do not fit in the
    # GPU to shared system memory instead of failing, and the call becomes
    # extremely slow (256 series of 16384 steps with batch_size=256 did not finish
    # in 8 minutes). The cap makes torch raise OutOfMemoryError instead.
    memory_fraction = 0.9
    torch.cuda.set_per_process_memory_fraction(memory_fraction)
    print(f"GPU memory available to torch capped at {memory_fraction:.0%} of the device", flush=True)

    def gpu_run(label, batch_size, series, covariates=None, **kwargs):
        """
        One `forecast_many` call on CUDA: status, seconds and peak GPU memory.
        """
        model = TimeH2O.from_pretrained(V1, device="cuda", batch_size=batch_size)
        model.forecast_many(series[:1], HORIZON)  # warm-up
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        try:
            model.forecast_many(series, HORIZON, future_covariates=covariates, **kwargs)
            status = "ok"
        except torch.cuda.OutOfMemoryError:
            status = "OutOfMemoryError"
        seconds = time.perf_counter() - start
        print(
            f"{label}, batch_size={batch_size}: {status}, {seconds:.1f} s, "
            f"peak allocated {torch.cuda.max_memory_allocated() / 1024**3:.2f} GB, "
            f"peak reserved {torch.cuda.max_memory_reserved() / 1024**3:.2f} GB",
            flush=True,
        )
        del model
        torch.cuda.empty_cache()

    long_series = [hourly_series(16384, seed=i) for i in range(256)]
    for batch_size in (16, 64, 256):
        gpu_run("256 series x 16384 (one pass, patch 16)", batch_size, long_series)
    mid_series = [hourly_series(4096, seed=i) for i in range(100)]
    mid_covariates = [
        [covariate(4096 + HORIZON, seed=i), covariate(4096 + HORIZON, seed=500 + i)]
        for i in range(100)
    ]
    for batch_size in (64, 256):
        gpu_run("100 series x 4096 with 2 covariates (300 rows, ensemble)", batch_size,
                mid_series, mid_covariates)
    short_series = [hourly_series(512, seed=i) for i in range(1000)]
    for batch_size in (256, 1024):
        gpu_run("1000 series x 512 (ensemble)", batch_size, short_series)
    gpu_run("1000 series x 512 (patch_ensemble=False)", 256, short_series, patch_ensemble=False)


def part4():
    """
    4. Backtesting of the user guide on CUDA
    """
    print("\n# 4. Backtesting of the user guide (vic_electricity, 30 folds of 24 steps, exog)", flush=True)
    from timeh2o_proto import register as register_timeh2o
    from skforecast.datasets import fetch_dataset
    from skforecast.foundation import FoundationModel, ForecasterFoundation
    from skforecast.model_selection import TimeSeriesFold, backtesting_foundation

    register_timeh2o()
    data = fetch_dataset(name="vic_electricity", verbose=False)
    data = data.drop(columns="Date")
    data = (
        data.resample(rule="h", closed="left", label="right")
        .agg({"Demand": "mean", "Temperature": "mean", "Holiday": "mean"})
    )
    data = data.loc["2012-01-01 00:00:00":"2014-12-30 23:00:00", :].copy()
    end_train = "2014-11-30 23:59:00"
    cv = TimeSeriesFold(steps=24, initial_train_size=len(data.loc[:end_train]), refit=False)
    y_true = data.loc[end_train:, "Demand"]
    reference = pd.read_csv("results_exp2.csv", keep_default_na=False)

    for context_length, patch_ensemble, device in [
        (500, True, "cuda"),
        (4096, True, "cuda"),
        (16384, True, "cuda"),
        (500, False, "cuda"),
        (16384, True, "cpu"),
    ]:
        forecaster = ForecasterFoundation(
            estimator=FoundationModel(
                model_id=V1, context_length=context_length, device=device,
                predict_kwargs={"patch_ensemble": patch_ensemble},
            )
        )
        forecaster.fit(series=data.loc[:end_train, "Demand"])
        forecaster.predict(steps=24)  # load of the weights, outside the timing
        start = time.perf_counter()
        _, preds = backtesting_foundation(
            forecaster        = forecaster,
            series            = data["Demand"],
            exog              = data[["Temperature", "Holiday"]],
            cv                = cv,
            metric            = "mean_absolute_error",
            quantiles         = [0.1, 0.5, 0.9],
            show_progress     = False,
            suppress_warnings = True,
        )
        seconds = time.perf_counter() - start
        p = preds.loc[y_true.index]
        mae = float(np.mean(np.abs(p["q_0.5"] - y_true)))
        cov80 = float(np.mean((y_true >= p["q_0.1"]) & (y_true <= p["q_0.9"])))
        ref = reference[
            (reference.model_id == V1) & (reference.context_length == context_length)
            & (reference.exog == "num") & (reference.patch_ensemble == str(patch_ensemble))
        ]
        ref_text = (
            f"exp2 on CPU (Linux, 4 threads): MAE {ref.mae.iloc[0]}, cov80 {ref.cov80.iloc[0]}, "
            f"{ref.seconds.iloc[0]} s" if len(ref) else "not in exp2"
        )
        print(
            f"context {context_length}, patch_ensemble={patch_ensemble}, {device}: MAE {mae:.2f}, "
            f"cov80 {cov80:.3f}, {seconds:.1f} s | {ref_text}",
            flush=True,
        )


def part5():
    """
    5. Time and peak GPU memory by batch_size when every value fits
    """
    print(
        "\n# 5. Time and peak GPU memory by batch_size when every value fits "
        "(v1, 24 steps, best of 2)",
        flush=True,
    )
    torch.cuda.set_per_process_memory_fraction(0.9)
    short_series = [hourly_series(512, seed=i) for i in range(1000)]
    cases = [
        ("1000 series x 512 (ensemble)", short_series, {}),
        ("1000 series x 512 (patch_ensemble=False)", short_series, {"patch_ensemble": False}),
        ("60 series x 4096 (ensemble)", [hourly_series(4096, seed=i) for i in range(60)], {}),
    ]
    for label, series, kwargs in cases:
        for batch_size in (32, 64, 128, 256):
            model = TimeH2O.from_pretrained(V1, device="cuda", batch_size=batch_size)
            model.forecast_many(series[:1], HORIZON)  # warm-up
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            times = []
            for _ in range(2):
                start = time.perf_counter()
                model.forecast_many(series, HORIZON, **kwargs)
                times.append(time.perf_counter() - start)
            print(
                f"{label}, batch_size={batch_size}: {min(times):.1f} s, "
                f"peak allocated {torch.cuda.max_memory_allocated() / 1024**3:.2f} GB",
                flush=True,
            )
            del model
            torch.cuda.empty_cache()


def part6():
    """
    6. Peak GPU memory with 256 and 64 for series of common lengths
    """
    print(
        "\n# 6. batch_size 256 (h2ofm) and 64 (adapter) with 300 series of common "
        "lengths (v1, ensemble, 24 steps)",
        flush=True,
    )
    torch.cuda.set_per_process_memory_fraction(0.9)
    for length in (365, 730, 1024, 1500, 2048):
        series = [hourly_series(length, seed=i) for i in range(300)]
        for batch_size in (256, 64):
            model = TimeH2O.from_pretrained(V1, device="cuda", batch_size=batch_size)
            model.forecast_many(series[:1], HORIZON)  # warm-up
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            try:
                model.forecast_many(series, HORIZON)
                status = "ok"
            except torch.cuda.OutOfMemoryError:
                status = "OutOfMemoryError"
            seconds = time.perf_counter() - start
            print(
                f"300 series x {length}, batch_size={batch_size}: {status}, {seconds:.1f} s, "
                f"peak allocated {torch.cuda.max_memory_allocated() / 1024**3:.2f} GB",
                flush=True,
            )
            del model
            torch.cuda.empty_cache()


PARTS = {1: part1, 2: part2, 3: part3, 4: part4, 5: part5, 6: part6}
for number in [int(arg) for arg in sys.argv[1:]] or sorted(PARTS):
    PARTS[number]()
