"""
Chart of the error and the time of foundation models against the context length.

Generates `docs/img/error_and_time_vs_context_length.png`, used in
`docs/user_guides/foundation-forecasting-models.ipynb`. The case is the hourly
electricity demand of `vic_electricity`, with the temperature and the holidays as
exogenous variables: 28 forecasts of 24 hours in each of four months of 2014. The
chart shows the mean of the months, because the error of a single month can hide
the effect of the context. The time is that of one forecast, without loading the
model.

The message of the chart is that the error stops improving after some weeks of
context and drops again when the context covers a year, so the year is marked, with
contexts below and above it. The week is not marked: with 48, 120 and 250 hours
the error falls all the way, without a step at 168. The error is relative to that
of the shortest context, because one dataset does not rank models (the benchmark
page does). The time is only that of Chronos-3, the model of the guide, in bars
because a line over a logarithmic axis makes a proportional cost look explosive.
The bars leave out 2,000 and 7,000 hours: Chronos-3 upsamples contexts of up to
1,024 observations four times, so 2,000 hours take less than 1,000, a detail that
would need an explanation. Both are in `context_length.csv`.

Every model uses the exogenous variables and runs on CPU, so their errors and
their times are comparable. Each one needs its own environment, those of the
benchmark of foundation models
(`python benchmarks/foundation_models/envs.py chronos3 timesfm3 timeh2o`).

Usage (from the repository root):

    python tools/docs/figures/context_length.py --measure  # models, then chart
    python tools/docs/figures/context_length.py            # only the chart

`--measure` takes about half an hour and writes `context_length.csv`, next to this
script. Do not use the computer for anything else meanwhile: it measures times.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
ENVS = ROOT / "benchmarks" / "foundation_models" / "envs"
IMG = ROOT / "docs" / "img" / "error_and_time_vs_context_length.png"
RESULTS = HERE / "context_length.csv"

# Name in the chart: (environment, model_id, arguments to run on CPU, color)
MODELS = {
    "Chronos-3": (
        "chronos3", "amazon/chronos-3-small", {"device_map": "cpu"}, "#d95926"
    ),
    "TimesFM 3.0": ("timesfm3", "google/timesfm-3.0-pytorch", {}, "#3987e5"),
    "TimeH2O": ("timeh2o", "h2oai/timeh2o-v1", {"device": "cpu"}, "#199e70"),
}
CONTEXT_LENGTHS = [250, 1000, 2000, 4000, 7000, 10000, 15000]
TIME_CONTEXT_LENGTHS = [250, 1000, 4000, 10000, 15000]  # Bars of the time
YEAR = 24 * 365
HIGHLIGHTED = "Chronos-3"
# Vertical shift of the name of each model, in points, so that they do not overlap
LABEL_SHIFT = {"TimeH2O": 9, "Chronos-3": 0, "TimesFM 3.0": -11}
MONTHS = ["2014-03", "2014-06", "2014-09", "2014-12"]


def measure_model(name: str) -> None:
    """Backtest one model in each month with each context length, a CSV row each."""
    from skforecast.datasets import fetch_dataset
    from skforecast.foundation import ForecasterFoundation, FoundationModel
    from skforecast.model_selection import TimeSeriesFold, backtesting_foundation

    _, model_id, kwargs, _ = MODELS[name]
    data = fetch_dataset(name="vic_electricity", verbose=False).drop(columns="Date")
    data = data.resample(rule="h", closed="left", label="right").mean()
    estimator = FoundationModel(model_id=model_id, **kwargs)
    forecaster = ForecasterFoundation(estimator=estimator)
    runs = [(length, month) for length in CONTEXT_LENGTHS for month in MONTHS]
    # The first run is repeated: the first time loads the model and is discarded
    for i, (context_length, month) in enumerate([runs[0], *runs]):
        n_train = len(data.loc[: f"{month}-01 00:00:00"]) - 1
        data_month = data.iloc[: n_train + 24 * 28]
        cv = TimeSeriesFold(
            steps=24, initial_train_size=n_train, refit=False, verbose=False
        )
        forecaster.set_params({"context_length": context_length})
        start = time.perf_counter()
        metric, predictions = backtesting_foundation(
            forecaster=forecaster,
            series=data_month["Demand"],
            exog=data_month[["Temperature", "Holiday"]],
            cv=cv,
            metric="mean_absolute_error",
            suppress_warnings=True,
            show_progress=False,
        )
        seconds = (time.perf_counter() - start) / predictions["fold"].nunique()
        mae = metric["mean_absolute_error"].iloc[0]
        if i > 0:
            row = f"{name},{context_length},{month},{mae:.2f},{seconds:.4f}"
            print(f"ROW,{row}", flush=True)


def measure() -> None:
    """Run each model in its environment and write the results."""
    rows = []
    for name, (env, *_) in MODELS.items():
        output = subprocess.run(
            [str(ENVS / env / "bin" / "python"), __file__, "--model", name],
            check=True, stdout=subprocess.PIPE, text=True,
            env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "PYTHONPATH": str(ROOT)},
        ).stdout
        new = [line.split(",")[1:] for line in output.splitlines() if line[:4] == "ROW,"]
        print("\n".join(" ".join(row) for row in new), flush=True)
        rows += new
    columns = ["model", "context_length", "month", "mae", "seconds"]
    pd.DataFrame(rows, columns=columns).to_csv(RESULTS, index=False)


def tick_label(n: int) -> str:
    """Short label of a context length: 250, 1k, 15k."""
    return f"{n // 1000}k" if n >= 1000 else str(n)


def plot() -> None:
    """Draw the chart from the results: the error and the time, side by side."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from skforecast.plot import set_dark_theme

    set_dark_theme()
    results = pd.read_csv(RESULTS)
    results = results.groupby(["model", "context_length"])[["mae", "seconds"]].mean()
    fig, (ax_error, ax_time) = plt.subplots(
        1, 2, figsize=(10, 4), width_ratios=[1.9, 1], layout="constrained"
    )
    fig.get_layout_engine().set(w_pad=0.15, h_pad=0.12, wspace=0.04)

    for name, (*_, color) in MODELS.items():
        mae = results.loc[name, "mae"]
        error = 100 * mae / mae[CONTEXT_LENGTHS[0]]
        main = name == HIGHLIGHTED
        ax_error.plot(
            error.index, error, marker="o", markersize=6 if main else 4,
            linewidth=2.5 if main else 1.5, color=color, zorder=3 if main else 2,
        )
        ax_error.annotate(
            name, (error.index[-1], error.iloc[-1]),
            xytext=(9, LABEL_SHIFT[name]), textcoords="offset points", va="center",
            color=color, fontsize=10, fontweight="bold" if main else "normal",
        )
    ax_error.axvline(YEAR, color="white", linestyle="--", linewidth=1, alpha=0.6)
    ax_error.annotate(
        "1 year", (YEAR, 1), xycoords=("data", "axes fraction"), xytext=(0, 4),
        textcoords="offset points", ha="center", color="white", fontsize=9,
    )
    ax_error.set_xscale("log")
    ax_error.set_xticks(CONTEXT_LENGTHS, [tick_label(n) for n in CONTEXT_LENGTHS])
    ax_error.minorticks_off()
    ax_error.set_ylim(50, 104)
    ax_error.yaxis.set_major_formatter("{x:.0f}%")
    ax_error.set_title(
        f"MAE (100% = context of {CONTEXT_LENGTHS[0]} hours)",
        fontsize=12, loc="left", pad=20,
    )

    seconds = results.loc[HIGHLIGHTED, "seconds"].loc[TIME_CONTEXT_LENGTHS]
    bars = ax_time.bar(
        [tick_label(n) for n in seconds.index], seconds, width=0.65,
        color=MODELS[HIGHLIGHTED][-1],
    )
    ax_time.bar_label(bars, fmt="%.2f s", padding=3, color="white", fontsize=9)
    ax_time.set_yticks([])
    ax_time.set_title(
        f"Prediction time, {HIGHLIGHTED}", fontsize=12, loc="left", pad=20
    )

    for ax in (ax_error, ax_time):
        ax.grid(axis="x", visible=False)
        ax.set_xlabel("Context length", fontsize=10)
        ax.tick_params(labelsize=9)
    fig.savefig(IMG, dpi=160)
    print(f"Written {IMG.relative_to(ROOT)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--measure", action="store_true", help="Run the models first.")
    parser.add_argument("--model", choices=list(MODELS), help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.model:
        sys.exit(measure_model(args.model))
    if args.measure:
        measure()
    plot()
