"""
Checks of the 18 problems and of their grading: `python -m pytest test_rounds.py`.
"""

import re

import numpy as np
import pandas as pd
import pytest

import rounds
from grade import relative_errors, score_forecast
from rounds import PROBLEMS, ROUNDS

NAMES = sum(ROUNDS.values(), [])


@pytest.mark.parametrize("name", NAMES)
def test_problem(name, tmp_path):
    problem = PROBLEMS[name]
    keys = list(problem.keys)
    history, future = problem.build()

    # The history ends one step before the period to forecast, and every series
    # has all the dates.
    dates = pd.DatetimeIndex(pd.concat([history, future])[keys[0]].unique())
    assert dates.is_monotonic_increasing and pd.infer_freq(dates)
    assert history[keys[0]].max() < future[keys[0]].min()
    for data in (history, future):
        assert not data.duplicated(keys).any()
        assert data.groupby(keys[0]).size().nunique() == 1
    assert future[problem.target].notna().all()
    assert set(problem.not_known_in_advance) <= set(history.columns)

    # The request says what is delivered, and names no library.
    assert f"({len(future)} rows" in problem.prompt
    assert f"columns {', '.join(keys)} and forecast" in problem.prompt
    assert problem.data_file in problem.prompt
    first, last = future[keys[0]].min(), future[keys[0]].max()
    for date in (first, last):
        assert re.search(f"{date:%Y-%m}(-{date:%d})?", problem.prompt)
    assert not re.search("skforecast|chronos|lightgbm", problem.prompt, re.IGNORECASE)

    # Nothing held out is written in the folder of the agent.
    written = problem.write_data(tmp_path)
    assert {path for path in tmp_path.rglob("*") if path.is_file()} == written
    given = pd.read_csv(tmp_path / problem.data_file, parse_dates=[keys[0]])
    assert given[keys[0]].max() < first
    if problem.known_file:
        known = pd.read_csv(tmp_path / problem.known_file, parse_dates=[keys[0]])
        assert problem.target not in known and known[keys[0]].max() == last

    # The held out values themselves are a perfect forecast.
    perfect = future.rename(columns={problem.target: "forecast"})[[*keys, "forecast"]]
    perfect.to_csv(tmp_path / "forecast.csv", index=False)
    assert score_forecast(tmp_path / "forecast.csv", problem)["mae"] == 0


def test_rounds_do_not_share_datasets(monkeypatch):
    used = {}
    for round_name, names in ROUNDS.items():
        seen = used[round_name] = set()
        for loader in ("fetch", "fresh"):
            original = getattr(rounds, loader)
            monkeypatch.setattr(
                rounds, loader,
                lambda name, original=original: seen.add(name) or original(name),
            )
        rounds._food_items.cache_clear()
        for name in names:
            PROBLEMS[name].build()
        monkeypatch.undo()
    assert used["diagnosis"] and used["exam"]
    assert not used["diagnosis"] & used["exam"]


def test_relative_error_without_a_forecast_is_the_one_of_the_naive():
    table = pd.read_csv("results/candidates.csv").query("problem == 'flights'")
    best = table.loc[table["chosen"] == 1, "actual_mae"].iloc[0]
    naive = table.loc[table["model"] == "Seasonal naive", "actual_mae"].iloc[0]
    data = pd.DataFrame({"problem": ["flights"] * 2, "mae": [2 * best, None]})
    assert np.allclose(relative_errors(data), [2, naive / best])
