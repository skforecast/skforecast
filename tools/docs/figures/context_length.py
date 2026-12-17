"""
Chart of the error and the time of foundation models against the context length.

Generates `docs/img/error_and_time_vs_context_length.png`, used in
`docs/user_guides/foundation-forecasting-models.ipynb`. The case is the hourly
electricity demand of `vic_electricity`, with the temperature and the holidays as
exogenous variables: 28 forecasts of 24 hours in each of four months of 2014. The
chart shows the mean of the months, because the error of a single month can hide
the effect of the context. The time is that of one forecast, without loading the
model.

Every model uses the exogenous variables and runs on CPU, so their errors and
their times are comparable. Each one needs its own environment, those of the
benchmark of foundation models
(`python benchmarks/foundation_models/envs.py chronos3 timesfm3 timeh2o`).

Usage (from the repository root):

    python tools/docs/figures/context_length.py --measure  # models, then chart
    python tools/docs/figures/context_length.py            # only the chart

`--measure` takes several minutes and writes `context_length.csv`, next to this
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
CONTEXT_LENGTHS = [250, 1000, 4000]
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


def plot() -> None:
    """Draw the chart from the results: the error and the time, side by side."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from skforecast.plot import set_dark_theme

    set_dark_theme()
    results = pd.read_csv(RESULTS)
    results = results.groupby(["model", "context_length"], as_index=False)[
        ["mae", "seconds"]
    ].mean()
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    panels = [("mae", "Error (MAE, MW)"), ("seconds", "Time per forecast (seconds)")]
    for ax, (column, title) in zip(axes, panels):
        for name, (*_, color) in MODELS.items():
            values = results.loc[results["model"] == name]
            ax.plot(
                values["context_length"], values[column], marker="o", markersize=6,
                linewidth=2, color=color, label=name,
            )
        ax.set_xscale("log")
        ax.set_xticks(CONTEXT_LENGTHS, [f"{n:,}" for n in CONTEXT_LENGTHS])
        ax.minorticks_off()
        ax.grid(axis="x", visible=False)
        ax.set_title(title, fontsize=12, loc="left")
        ax.set_xlabel("Context length (observations)", fontsize=10)
        ax.tick_params(labelsize=9)
        ax.set_ylim(bottom=0)
    fig.legend(
        *axes[0].get_legend_handles_labels(), loc="lower center", ncol=len(MODELS),
        frameon=False, fontsize=10,
    )
    fig.tight_layout(rect=(0, 0.08, 1, 1))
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
