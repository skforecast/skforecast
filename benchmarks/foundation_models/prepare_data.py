"""
Write the data of every case of the benchmark to `data/` (not committed), so
that `benchmark.py` only needs pandas to read it. Each backend runs in its own
environment, and the cases of the forecaster finder study import LightGBM,
statsmodels and pyarrow, which those environments do not have.

- Suite `static`: the cases of the forecaster finder study
  (`benchmarks/forecaster_finder`), public datasets of `skforecast.datasets`.
  Every case once with the target series only, and the cases with variables
  known in advance a second time with them. A case that repeats the series of
  another one is left out (`DUPLICATED_CASES` in `summarize.py`).
- Suite `fresh`: the series of `fresh_data.py`, each with a test window in
  2022 and one in 2026, both with the same length of history.

`data/cases.json` lists the cases: file of the series, file of the variables
known in advance, steps, season, first test observation and frequency.

Usage (in an environment with the requirements of the forecaster finder study):
    python prepare_data.py
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
sys.path.insert(0, str(HERE.parent / "forecaster_finder"))
warnings.filterwarnings("ignore")

# History kept before each test window of the suite `fresh`, plus one season.
# It is the same in the two windows, so that a model is not given more history
# in 2026 than in 2022.
FRESH_HISTORY = 2048


def write(suite: str, name: str, series: pd.DataFrame, exog: pd.DataFrame | None,
          meta: dict) -> dict:
    folder = DATA / suite
    folder.mkdir(parents=True, exist_ok=True)
    series.to_csv(folder / f"{name}.csv")
    if exog is not None:
        exog.to_csv(folder / f"{name}__exog.csv")
    return {
        "suite": suite, "file": f"{suite}/{name}.csv",
        "exog_file": f"{suite}/{name}__exog.csv" if exog is not None else None,
        "freq": series.index.freqstr, "n_series": series.shape[1],
        "n_obs": len(series), **meta,
    }


def static_cases() -> list[dict]:
    from cases import CASES
    from cases_d4 import D4_CASES
    from summarize import DUPLICATED_CASES

    out, seen = [], set()
    for case in CASES + [c[0] for c in D4_CASES]:
        target_only = case.loader not in seen and case.exog_mode != "past"
        with_exog = case.exog_mode == "future"
        if not (target_only or with_exog) or case.name in DUPLICATED_CASES:
            continue
        seen.add(case.loader)
        series, exog = case.loader()
        meta = {
            "case": case.name, "window": "", "steps": case.steps,
            "season": case.season, "test_start": len(series) - case.steps * case.n_folds,
            "target_only": target_only, "with_exog": with_exog,
        }
        out.append(write("static", case.name, series, exog if with_exog else None, meta))
        print(f"static  {case.name:<34}{series.shape}", flush=True)
    return out


def fresh_cases() -> list[dict]:
    from fresh_data import GROUPS, load_group

    out = []
    for name, group in GROUPS.items():
        series = load_group(name)
        for window, start in group["windows"].items():
            test_start = series.index.get_loc(pd.Timestamp(start))
            first = max(0, test_start - FRESH_HISTORY - group["season"])
            last = test_start + group["steps"] * group["n_folds"]
            meta = {
                "case": name, "window": window, "steps": group["steps"],
                "season": group["season"], "test_start": test_start - first,
                "target_only": True, "with_exog": False,
            }
            out.append(write("fresh", f"{name}__{window}", series.iloc[first:last], None, meta))
            print(f"fresh   {name:<34}{window:<5}{series.iloc[first:last].shape}", flush=True)
    return out


if __name__ == "__main__":
    cases = static_cases() + fresh_cases()
    (DATA / "cases.json").write_text(json.dumps(cases, indent=1))
    print(f"{len(cases)} cases written to {DATA}")
