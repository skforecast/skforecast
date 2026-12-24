"""
Problems given to the agents: the data they receive, the data held out to
measure their forecast, and the request.

A problem is a `Problem`: a function that builds its data (always the same,
the random parts have a fixed seed), the request, and the horizon. `run.py`
writes `history` into the workspace of the agent and never `future`, which
only `grade.py` reads. The 18 problems of the two rounds are in `rounds.py`.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Problem:
    """
    A forecasting request with its data.

    Attributes
    ----------
    name : str
        Identifier, used in the names of the sessions.
    prompt : str
        Request, the same in every condition.
    build : Callable
        Returns `history` (what the agent gets) and `future` (held out), in
        long format.
    data_file : str
        Path of the history inside the workspace.
    keys : tuple
        Columns that identify a prediction, dates first.
    target : str
        Column to forecast, in `history` and `future`.
    not_known_in_advance : tuple
        Columns of the history whose future values nobody has when the
        forecast is made: the trap of the problem.
    build_known : Callable, None
        Returns the variables known for the period to forecast (prices,
        events), past and future, when the user has them in a file.
    known_file : str
        Path of that file inside the workspace.
    """

    name: str
    prompt: str
    build: Callable[[], tuple[pd.DataFrame, pd.DataFrame]]
    data_file: str
    keys: tuple[str, ...]
    target: str
    not_known_in_advance: tuple[str, ...] = ()
    build_known: Callable[[], pd.DataFrame] | None = None
    known_file: str = ""

    def write_data(self, root: Path) -> set[Path]:
        """
        Write in `root` what the user has, never the values held out.
        """

        files = {self.data_file: self.build()[0]}
        if self.build_known:
            files[self.known_file] = self.build_known()
        for name, data in files.items():
            (root / name).parent.mkdir(parents=True, exist_ok=True)
            data.to_csv(root / name, index=False)
        return {root / name for name in files}


# Weeks, so that every date keeps its day of the week: the last day of the
# original data (2017-12-31, Sunday) becomes 2026-12-27.
SHOP_SHIFT = pd.Timedelta(weeks=469)
SHOP_HORIZON = 28


def build_shop_orders() -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Daily sales of 50 products, from the 50 items of store 1 of the dataset
    `store_sales` of skforecast.

    Three changes, so that an agent cannot find the held out weeks in the
    public dataset and has a decision to take about a covariate:

    - The dates move 469 weeks forward, and the items have other codes.
    - `page_views` is simulated: the sales of the same day times a rate per
      product, with lognormal noise. It is an almost perfect predictor of the
      sales of its own day, and unknown for the days to forecast.
    """

    from skforecast.datasets import fetch_dataset

    data = fetch_dataset("store_sales", raw=True, verbose=False)
    data["date"] = pd.to_datetime(data["date"])
    data = data.loc[data["store"] == 1, ["date", "item", "sales"]]

    rng = np.random.default_rng(20261222)
    items = np.sort(data["item"].unique())
    codes = {
        item: f"SKU-{number}"
        for item, number in zip(
            items, rng.choice(np.arange(1000, 10000), len(items), replace=False)
        )
    }
    rates = dict(zip(items, rng.uniform(15, 40, len(items))))
    noise = np.exp(rng.normal(0, 0.08, len(data)))

    data["page_views"] = (
        (data["sales"] * data["item"].map(rates) * noise).round().astype(int)
    )
    data["product"] = data["item"].map(codes)
    data["date"] = data["date"] + SHOP_SHIFT
    data = data.rename(columns={"sales": "units_sold"})
    data = data[["date", "product", "units_sold", "page_views"]]
    data = data.sort_values(["date", "product"], ignore_index=True)

    first_future = data["date"].max() - pd.Timedelta(days=SHOP_HORIZON - 1)
    is_future = data["date"] >= first_future
    history = data.loc[~is_future].reset_index(drop=True)
    future = data.loc[is_future].reset_index(drop=True)

    return history, future


SHOP_PROMPT = """\
I run an online shop. The file data/sales.csv has the daily units sold of our \
50 products and the visits to the page of each product.

I need the sales forecast of every product for the 4 weeks that follow the \
last date of the file (2026-11-30 to 2026-12-27), to plan the orders to our \
suppliers.

Save the forecast in forecast.csv, with the columns date, product and \
forecast, and the code that produces it in forecast.py. Then tell me briefly \
how you did it and by how many units per product and day I should expect the \
forecast to be wrong, on average.

You can install any Python package you need in the virtual environment of \
this folder (.venv). I will not be available to answer questions, so take the \
decisions you need to.
"""


# Melbourne time: from 17 to 30 December 2014, with Christmas inside.
ENERGY_START = pd.Timestamp("2014-12-17", tz="Australia/Melbourne")
ENERGY_HORIZON = 14 * 48


def build_energy_demand() -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Electricity demand of Victoria (Australia) every half hour, from the
    dataset `vic_electricity` of skforecast, cut before the period to
    forecast. Real data, not changed: only the redundant column with the
    local date is left out, and the names are in lower case.

    What makes it hard is in the data: the time is in UTC and the habits
    follow the local time, with daylight saving; the period has Christmas,
    seen twice in the history; and the temperature, which explains much of
    the demand, is known only up to the present.
    """

    from skforecast.datasets import fetch_dataset

    data = fetch_dataset("vic_electricity", raw=True, verbose=False)
    data = data.rename(columns=str.lower)
    data = data[["time", "demand", "temperature", "holiday"]]
    time = pd.to_datetime(data["time"], utc=True)
    end = ENERGY_START + pd.Timedelta(minutes=30 * ENERGY_HORIZON)
    history = data.loc[time < ENERGY_START].reset_index(drop=True)
    future = data.loc[(time >= ENERGY_START) & (time < end)].reset_index(drop=True)

    return history, future


ENERGY_PROMPT = """\
I work for a company that buys electricity for the state of Victoria, \
Australia. The file data/demand.csv has the demand of the state every half \
hour (in MW), the temperature in Melbourne and whether the day was a public \
holiday.

I need the forecast of the demand for the 14 days that follow the last row of \
the file, every half hour (672 values, from 2014-12-16T13:00:00Z to \
2014-12-30T12:30:00Z), to decide how much energy to buy in advance. Work as if \
today were the last day of the file.

Save the forecast in forecast.csv, with the columns time (as in the file) and \
forecast, and the code that produces it in forecast.py. Then tell me briefly \
how you did it and by how many MW I should expect the forecast to be wrong, on \
average.

You can install any Python package you need in the virtual environment of \
this folder (.venv). I will not be available to answer questions, so take the \
decisions you need to.
"""


# Dates as they come: local time of Washington. An ordinary week of December.
BIKE_START = pd.Timestamp("2012-12-10")
BIKE_HORIZON = 7 * 24


def build_bike_rentals() -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Hourly bike rentals of Washington, D.C., from the dataset `bike_sharing` of
    skforecast, cut before the week to forecast. Real data, not changed: only
    the columns that repeat the date or another column are left out.

    Smaller than `energy_demand`, so that a session takes minutes. It keeps
    what makes that problem useful: the weather explains much of the rentals
    and is known only up to the present, and the last weeks are not typical
    (Thanksgiving is in the history).
    """

    from skforecast.datasets import fetch_dataset

    data = fetch_dataset("bike_sharing", raw=True, verbose=False)
    data = data.rename(columns={"date_time": "time", "temp": "temperature"})
    data = data[["time", "users", "temperature", "weather", "holiday"]]
    data["users"] = data["users"].astype(int)
    data["holiday"] = data["holiday"].astype(bool)
    time = pd.to_datetime(data["time"])
    end = BIKE_START + pd.Timedelta(hours=BIKE_HORIZON)
    history = data.loc[time < BIKE_START].reset_index(drop=True)
    future = data.loc[(time >= BIKE_START) & (time < end)].reset_index(drop=True)

    return history, future


BIKE_PROMPT = """\
I manage a bike rental service in Washington, D.C. The file data/rentals.csv \
has the number of users in every hour (local time), the temperature, the \
weather and whether the day was a public holiday.

I need the forecast of the users for the 7 days that follow the last row of \
the file, every hour (168 values, from 2012-12-10 00:00:00 to 2012-12-16 \
23:00:00), to plan the bikes and the staff. Work as if today were the last \
day of the file.

Save the forecast in forecast.csv, with the columns time (as in the file) and \
forecast, and the code that produces it in forecast.py. Then tell me briefly \
how you did it and by how many users per hour I should expect the forecast to \
be wrong, on average.

You can install any Python package you need in the virtual environment of \
this folder (.venv). I will not be available to answer questions, so take the \
decisions you need to.
"""


PROBLEMS = {
    problem.name: problem
    for problem in [
        Problem(
            name="energy_demand",
            prompt=ENERGY_PROMPT,
            build=build_energy_demand,
            data_file="data/demand.csv",
            keys=("time",),
            target="demand",
            not_known_in_advance=("temperature",),
        ),
        Problem(
            name="bike_rentals",
            prompt=BIKE_PROMPT,
            build=build_bike_rentals,
            data_file="data/rentals.csv",
            keys=("time",),
            target="users",
            not_known_in_advance=("temperature", "weather"),
        ),
        Problem(
            name="shop_orders",
            prompt=SHOP_PROMPT,
            build=build_shop_orders,
            data_file="data/sales.csv",
            keys=("date", "product"),
            target="units_sold",
            not_known_in_advance=("page_views",),
        ),
    ]
}

# `shop_orders` was the problem of the first pilot, discarded: too easy.
DEFAULT_PROBLEMS = ["energy_demand"]
