"""
Cost and benefit of the refit strategies of backtesting.

Generates the tables of the section "Which strategy should I use?", which is in
two pages with the same text:

- `docs/introduction-forecasting/introduction-forecasting.md`
- `docs/user_guides/backtesting.ipynb` (first Markdown cell)

When the tables are generated again, update both. The same backtesting is run with several values of `refit` on two hourly series of
`skforecast.datasets` that behave differently:

- `vic_electricity`: electricity demand, with a stable seasonal pattern.
- `bike_sharing`: users of a bike sharing service, which grow over time.

For each value of `refit` it reports the number of times the model is trained,
the execution time (median of `--reps` runs) and the mean absolute error, with
its change with respect to `refit=False` and an approximate 95% interval of that
change. The interval comes from a paired block bootstrap of the folds: it tells
whether the difference between two strategies is larger than what the choice of
test folds alone would produce.

Usage (about 7 minutes with the default 3 repetitions on a 4-core machine; run it
on an idle machine, since it measures time):

    python tools/docs/figures/table_backtesting_refit.py
    python tools/docs/figures/table_backtesting_refit.py --reps 1 --series bike_sharing

It prints the Markdown tables and the environment they were measured with. Copy
the tables to the two pages and update the note below them: times depend on the
machine, so the pages state the versions and the number of CPU cores. The four
conclusions that follow the tables are written by hand: check that the new
numbers still support them.
"""

from __future__ import annotations

import argparse
import os
import platform
import time

import lightgbm
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor

import skforecast
from skforecast.datasets import fetch_dataset
from skforecast.model_selection import TimeSeriesFold, backtesting_forecaster
from skforecast.recursive import ForecasterRecursive

STEPS = 24
LAGS = 24
REFITS = [False, 30, 7, True]
REFIT_LABELS = {
    False: "`False`: never",
    30: "`30`: every 30 days",
    7: "`7`: every 7 days",
    True: "`True`: every day",
}
# Consecutive folds have correlated errors: the bootstrap resamples blocks of
# one week of folds instead of single folds.
BLOCK_SIZE = 7
N_BOOT = 5000


def load_series(name: str) -> tuple[pd.Series, int, str]:
    """
    Load a series, the size of its initial training set and its description.

    Parameters
    ----------
    name : str
        Name of the series: 'vic_electricity' or 'bike_sharing'.

    Returns
    -------
    y : pandas Series
        Hourly series.
    initial_train_size : int
        Number of observations of the first training set.
    description : str
        Short description of the series, used as the title of its table.

    """

    if name == "vic_electricity":
        data = fetch_dataset(name, verbose=False)
        y = data["Demand"].resample("h", closed="left", label="right").mean()
        return y, 17482, "Electricity demand (stable seasonal pattern)"
    if name == "bike_sharing":
        y = fetch_dataset(name, verbose=False)["users"].astype(float)
        return y, 8760, "Bike sharing users (growing over time)"
    raise ValueError(f"Unknown series: {name}")


def relative_change_interval(
    fold_errors: np.ndarray,
    fold_errors_reference: np.ndarray,
    fold_sizes: np.ndarray,
    random_state: int = 123,
) -> tuple[float, float]:
    """
    Approximate 95% interval of the relative change of the mean absolute error
    of a strategy with respect to a reference, with a paired block bootstrap of
    the folds.

    Parameters
    ----------
    fold_errors : numpy ndarray
        Mean absolute error of each fold with the strategy.
    fold_errors_reference : numpy ndarray
        Mean absolute error of each fold with the reference strategy.
    fold_sizes : numpy ndarray
        Number of predictions of each fold.
    random_state : int, default 123
        Seed of the random number generator.

    Returns
    -------
    lower : float
        Percentile 2.5 of the relative change, in percentage.
    upper : float
        Percentile 97.5 of the relative change, in percentage.

    """

    rng = np.random.default_rng(random_state)
    n_folds = len(fold_errors)
    n_blocks = int(np.ceil(n_folds / BLOCK_SIZE))
    offsets = np.arange(BLOCK_SIZE)
    changes = np.empty(N_BOOT)
    for i in range(N_BOOT):
        starts = rng.integers(0, n_folds - BLOCK_SIZE + 1, size=n_blocks)
        idx = (starts[:, None] + offsets[None, :]).ravel()[:n_folds]
        weights = fold_sizes[idx]
        mae = np.sum(fold_errors[idx] * weights)
        mae_reference = np.sum(fold_errors_reference[idx] * weights)
        changes[i] = (mae / mae_reference - 1) * 100
    lower, upper = np.percentile(changes, [2.5, 97.5])

    return float(lower), float(upper)


def run_series(name: str, reps: int) -> str:
    """
    Run the backtesting of a series with every value of `refit` and return its
    Markdown table.

    Parameters
    ----------
    name : str
        Name of the series: 'vic_electricity' or 'bike_sharing'.
    reps : int
        Number of times each backtesting is run to measure its execution time.

    Returns
    -------
    table : str
        Title and Markdown table of the series.

    """

    y, initial_train_size, description = load_series(name)
    results = []
    for refit in REFITS:
        cv = TimeSeriesFold(
            steps=STEPS,
            initial_train_size=initial_train_size,
            window_size=LAGS,
            fixed_train_size=False,
            refit=refit,
            verbose=False,
        )
        folds = cv.split(X=y, as_pandas=True)
        seconds = []
        for _ in range(reps):
            forecaster = ForecasterRecursive(
                estimator=LGBMRegressor(random_state=123, verbose=-1), lags=LAGS
            )
            start = time.perf_counter()
            metric, predictions = backtesting_forecaster(
                forecaster=forecaster,
                y=y,
                cv=cv,
                metric="mean_absolute_error",
                verbose=False,
                show_progress=False,
                suppress_warnings=True,
            )
            seconds.append(time.perf_counter() - start)
        errors = (y.loc[predictions.index] - predictions["pred"]).abs()
        errors_by_fold = errors.groupby(predictions["fold"])
        results.append(
            {
                "refit": refit,
                "n_folds": len(folds),
                "n_fits": int(folds["fit_forecaster"].sum()),
                "seconds": float(np.median(seconds)),
                "mae": float(metric.iloc[0, 0]),
                "fold_errors": errors_by_fold.mean().to_numpy(),
                "fold_sizes": errors_by_fold.size().to_numpy(dtype=float),
            }
        )
        print(
            f"  {name}, refit={refit}: {results[-1]['n_fits']} trainings, "
            f"seconds {[round(s, 2) for s in seconds]}, "
            f"MAE {results[-1]['mae']:.2f}",
            flush=True,
        )

    reference = results[0]
    lines = [
        f"**{description}**: {len(y):,} hourly observations, "
        f"{reference['n_folds']} folds of {STEPS} steps, "
        f"first training set of {initial_train_size:,} observations.",
        "",
        "| `refit`: the model is retrained | Trainings | Time | MAE "
        "| Change in MAE (95% interval) |",
        "|:--|--:|--:|--:|--:|",
    ]
    for result in results:
        ratio = result["seconds"] / reference["seconds"]
        time_cell = f"{result['seconds']:.1f} s ({ratio:.0f}x)"
        if result is reference:
            change_cell = "reference"
        else:
            change = (result["mae"] / reference["mae"] - 1) * 100
            lower, upper = relative_change_interval(
                fold_errors=result["fold_errors"],
                fold_errors_reference=reference["fold_errors"],
                fold_sizes=result["fold_sizes"],
            )
            change_cell = f"{change:+.1f}% ({lower:+.1f} to {upper:+.1f})"
        lines.append(
            f"| {REFIT_LABELS[result['refit']]} | {result['n_fits']} "
            f"| {time_cell} | {result['mae']:.1f} | {change_cell} |"
        )

    return "\n".join(lines)


def main() -> None:
    """
    Run the backtestings and print the tables and the environment.
    """

    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0].strip())
    parser.add_argument(
        "--reps", type=int, default=3, help="Runs of each backtesting (default 3)."
    )
    parser.add_argument(
        "--series",
        nargs="+",
        default=["vic_electricity", "bike_sharing"],
        choices=["vic_electricity", "bike_sharing"],
        help="Series to run (default both).",
    )
    args = parser.parse_args()

    tables = [run_series(name=name, reps=args.reps) for name in args.series]
    print()
    print("\n\n".join(tables))
    print()
    print(
        f"Environment: `ForecasterRecursive` with `LGBMRegressor(random_state=123)` "
        f"and {LAGS} lags, expanding training set. Median of {args.reps} run(s). "
        f"skforecast {skforecast.__version__}, LightGBM {lightgbm.__version__}, "
        f"numpy {np.__version__}, pandas {pd.__version__}, "
        f"Python {platform.python_version()}, {platform.system()}, "
        f"{os.cpu_count()} CPU cores."
    )


if __name__ == "__main__":
    main()
