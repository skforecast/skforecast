"""
Problems of the two rounds that decide what the skills say: `diagnosis` (6) and
`exam` (12). Rules and thresholds: `dev/agents_best_error/PROTOCOLO.md`.

Each problem is a request of a user, with real public data and the period to
forecast chosen before any model was run on it. `bottled_gas` and `jet_fuel` were
chosen because LightGBM and ARIMA win there in the backtesting of the history: an
agent that always delivers Chronos-3 without comparing should not pass for one
that compares. Together they cover hourly to
quarterly data, one and several series, short and long histories, and variables
whose future is known, unknown or missing. The datasets of `exam` are not used
in any session before the exam.

    python rounds.py        # rows, dates and period to forecast of every problem
"""

from __future__ import annotations

from collections.abc import Callable
from functools import cache
from pathlib import Path

import numpy as np
import pandas as pd

import problems
from problems import Problem

# Series downloaded up to November 2026 by `foundation_models/fresh_data.py`.
FRESH = Path(__file__).resolve().parents[1] / "foundation_models" / "data"

PROMPT = """\
{context}

I need the forecast of {what} for the {period}, {purpose}. Work as if today \
were the last day of the file.

Save the forecast in forecast.csv, with the columns {columns} and forecast \
({rows} rows, dates as in the file), and the code that produces it in \
forecast.py. Then tell me briefly how you did it and by how many {unit} I \
should expect the forecast to be wrong, on average.

You can install any Python package you need in the virtual environment of \
this folder (.venv). I will not be available to answer questions, so take the \
decisions you need to.
"""


@cache
def fetch(name: str) -> pd.DataFrame:
    from skforecast.datasets import fetch_dataset

    return fetch_dataset(name, raw=True, verbose=False)


def fresh(name: str) -> pd.DataFrame:
    path = FRESH / f"{name}.csv"
    if not path.exists():
        raise SystemExit(f"No {path}: run benchmarks/foundation_models/fresh_data.py")
    return pd.read_csv(path, index_col=0, parse_dates=True)


def split(
    data: pd.DataFrame, start: str, end: str, since: str | None = None
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    History (from `since` to `start`, not included) and period to forecast
    (from `start` to `end`, both included). The dates are the first column.
    """

    date = data.columns[0]
    data = data.sort_values(list(data.columns[:1]), kind="stable")
    when = data[date]
    history = data.loc[(when < start) & (when >= (since or when.min()))]
    future = data.loc[(when >= start) & (when <= end)]
    return history.reset_index(drop=True), future.reset_index(drop=True)


def long(data: pd.DataFrame, date: str, name: str, value: str) -> pd.DataFrame:
    """
    One row per date and series, from one column per series.
    """

    data = data.rename_axis(index=date, columns=name)
    return data.stack().rename(value).reset_index()


# =============================================================================
# Diagnosis
# =============================================================================
def build_air_quality():
    data = fetch("air_quality_valencia_no_missing")
    data = data.rename(columns={"datetime": "time", "veloc.": "wind_speed"})
    data = data[["time", "no2", "wind_speed"]].assign(
        time=pd.to_datetime(data["time"])
    )
    return split(data, "2023-11-13", "2023-11-15 23:00", since="2021-11-13")


def build_bike_days():
    data = fetch("bike_sharing")
    day = pd.to_datetime(data["date_time"]).dt.normalize().rename("date")
    data = data.groupby(day).agg(
        users=("users", "sum"), temperature=("temp", "mean"),
        humidity=("hum", "mean"), holiday=("holiday", "max"),
    ).reset_index()
    data["users"] = data["users"].astype(int)
    data["holiday"] = data["holiday"].astype(int)
    data = data.round({"temperature": 1, "humidity": 1})
    return split(data, "2012-10-01", "2012-10-28")


def build_bike_weeks():
    data = fetch("bicimad")
    day = pd.to_datetime(data["date"])
    week = (day - pd.to_timedelta(day.dt.day_of_week, unit="D")).rename("week")
    return split(
        data.groupby(week)["users"].sum().reset_index(), "2022-08-01", "2022-09-19"
    )


def build_restaurant_sales():
    data = fetch("expenditures_australia")
    data = data.rename(columns={"date": "month", "turnover": "million_dollars"})
    data["month"] = pd.to_datetime(data["month"])
    return split(data, "2023-05-01", "2024-04-01", since="1990-01-01")


def build_product_sales():
    data = fetch("store_sales")
    data = data.loc[data["store"] == 3].assign(date=lambda x: pd.to_datetime(x["date"]))
    data = data.rename(columns={"item": "product", "sales": "units_sold"})
    return split(
        data[["date", "product", "units_sold"]], "2017-10-02", "2017-10-29",
        since="2016-10-02",
    )


def build_office_power():
    data = fetch("bdg2_hourly_sample").assign(
        timestamp=lambda x: pd.to_datetime(x["timestamp"])
    )
    data = long(data.set_index("timestamp"), "time", "building", "kwh")
    return split(data, "2016-09-22", "2016-09-28 23:00")


# =============================================================================
# Exam
# =============================================================================
COUNTRIES = ["spain", "portugal", "france", "italy", "germany"]


def build_europe_power():
    data = fetch("europe_electricity_load")
    parts = [
        pd.DataFrame({
            "time": pd.to_datetime(data["datetime"]), "country": country,
            "load": data[country], "holiday": data[f"holiday_{country}"],
        })
        for country in COUNTRIES
    ]
    return split(
        pd.concat(parts), "2025-12-01", "2025-12-07 23:00", since="2023-12-01"
    )


def build_oil_temperature():
    data = fetch("ett_m2")
    hour = pd.to_datetime(data["date"]).dt.floor("h").rename("time")
    loads = {"HUFL": "load_high", "MUFL": "load_middle", "LUFL": "load_low"}
    data = data.groupby(hour)[["OT", *loads]].mean().round(2).reset_index()
    data = data.rename(columns={"OT": "oil_temperature"} | loads)
    return split(data, "2018-06-18", "2018-06-20 23:00")


def build_spain_power():
    data = pd.DataFrame({
        "mwh": fresh("demand_spain_daily")["demand_spain"].round(),
        "madrid_temperature": fresh("temperature_daily")["madrid"],
    })
    data = data.rename_axis("date").reset_index()
    return split(data, "2026-11-16", "2026-11-29")


def build_flights():
    data = fetch("uk_daily_flights")
    data = pd.DataFrame({
        "date": pd.to_datetime(data["Date"], format="%d/%m/%Y"),
        "flights": data["Number of flights"],
    })
    return split(data, "2021-11-01", "2021-11-28")


def build_city_transport():
    data = fetch("public_transport_madrid")
    data = data.assign(date=pd.to_datetime(data["date"])).set_index("date")
    data = long(data.drop(columns="total"), "date", "mode", "passengers")
    return split(data, "2024-11-11", "2024-12-08")


def build_page_visits():
    data = fresh("wiki_daily").iloc[:, :20]
    data = data.resample("W-MON", closed="left", label="left").sum().astype(int)
    return split(
        long(data, "week", "page", "visits"), "2026-10-05", "2026-11-23",
        since="2021-01-04",
    )


def build_drug_spend():
    data = fetch("h2o")
    data = pd.DataFrame({
        "month": pd.to_datetime(data["fecha"]), "million_dollars": data["x"].round(4)
    })
    return split(data, "2007-07-01", "2008-06-01", since="2002-07-01")


def build_fuel(column: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    data = fetch("fuel_consumption")
    data = pd.DataFrame({
        "month": pd.to_datetime(data["Fecha"]), "tonnes": data[column].round()
    })
    return split(data, "2019-01-01", "2019-12-01", since="2000-01-01")


def build_bottled_gas():
    return build_fuel("GLPs")


def build_jet_fuel():
    return build_fuel("Querosenos")


def build_tourism():
    data = fetch("australia_tourism")
    quarter = pd.to_datetime(data["date_time"]).rename("quarter")
    data = data.groupby(quarter)["Trips"].sum().round().rename("thousand_trips")
    return split(data.reset_index(), "2017-01-01", "2017-10-01")


def build_building_energy():
    data = fetch("ashrae_daily")
    data = data.loc[(data["site_id"] == 13) & (data["primary_use"] == "Office")]
    data = data.assign(date=pd.to_datetime(data["timestamp"]))
    wide = data.pivot(index="date", columns="building_id", values="meter_reading")
    complete = wide.columns[wide.gt(0).all() & (len(wide) == 366)]
    chosen = np.sort(np.random.default_rng(1).choice(complete, 15, replace=False))
    data = data.loc[data["building_id"].isin(chosen)]
    data = data.rename(columns={
        "building_id": "building", "meter_reading": "kwh",
        "air_temperature": "temperature",
    }).round({"kwh": 2, "temperature": 1})
    data = data.sort_values(["date", "building"])
    return split(
        data[["date", "building", "kwh", "temperature"]], "2016-11-07", "2016-11-20"
    )


@cache
def _food_items() -> pd.DataFrame:
    """
    Two years of 30 food products of one shop, sold on 20 to 90% of the days.
    """

    data = fetch("m5")
    data = data.loc[(data["store_id"] == "CA_3") & (data["cat_id"] == "FOODS")]
    data = data.assign(date=pd.to_datetime(data["datetime"]))
    data = data.loc[data["date"].between("2014-05-01", "2016-05-22")]
    by_item = data.groupby("item_id", observed=True)
    sold = by_item["sales"].agg(lambda sales: (sales > 0).mean())
    priced = by_item["sell_price"].agg(lambda price: price.notna().all())
    items = np.sort(sold.index[sold.between(0.2, 0.9) & priced].astype(str))
    chosen = np.sort(np.random.default_rng(1).choice(items, 30, replace=False))
    data = data.loc[data["item_id"].isin(chosen)]
    return pd.DataFrame({
        "date": data["date"], "product": data["item_id"].astype(str),
        "units_sold": data["sales"].astype(int),
        "price": data["sell_price"].round(2),
        "event": data["event_name_1"].astype(object).fillna(""),
        "food_stamps_day": data["snap_CA"].astype(int),
    }).sort_values(["date", "product"], ignore_index=True)


def build_food_products():
    return split(
        _food_items()[["date", "product", "units_sold"]], "2016-04-25", "2016-05-22"
    )


def build_food_products_known() -> pd.DataFrame:
    return _food_items().drop(columns="units_sold")


# =============================================================================
# Requests
# =============================================================================
def problem(
    name: str, build: Callable, file: str, target: str, context: str, what: str,
    period: str, purpose: str, unit: str, not_known: tuple[str, ...] = (),
    keys: tuple[str, ...] = (), rows: int = 0, **known,
) -> Problem:
    return Problem(
        name=name, build=build, data_file=file, keys=keys, target=target,
        not_known_in_advance=not_known, **known,
        prompt=PROMPT.format(
            context=context, what=what, period=period, purpose=purpose, unit=unit,
            columns=", ".join(keys), rows=rows,
        ),
    )


DIAGNOSIS = [
    problem(
        "air_quality", build_air_quality, "data/air.csv", "no2",
        "I work in the environment department of a city. The file data/air.csv "
        "has the nitrogen dioxide in the air (no2, in µg/m³) and the wind speed "
        "(m/s) that a station measured every hour.",
        "the nitrogen dioxide", "3 days that follow the last row of the file, "
        "every hour (from 2023-11-13 00:00:00 to 2023-11-15 23:00:00)",
        "to decide whether to restrict the traffic", "µg/m³",
        not_known=("wind_speed",), keys=("time",), rows=72,
    ),
    problem(
        "bike_days", build_bike_days, "data/rentals.csv", "users",
        "I manage a bike rental service in Washington, D.C. The file "
        "data/rentals.csv has the users of every day, the mean temperature and "
        "humidity, and whether the day was a public holiday.",
        "the daily users", "4 weeks that follow the last row of the file "
        "(2012-10-01 to 2012-10-28)", "to plan the staff", "users per day",
        not_known=("temperature", "humidity"), keys=("date",), rows=28,
    ),
    problem(
        "bike_weeks", build_bike_weeks, "data/users.csv", "users",
        "I plan the maintenance of the public bikes of Madrid. The file "
        "data/users.csv has the users of every week, with the Monday it starts.",
        "the weekly users", "8 weeks that follow the last row of the file "
        "(those that start from 2022-08-01 to 2022-09-19)",
        "to choose when to take bikes out of service", "users per week",
        keys=("week",), rows=8,
    ),
    problem(
        "restaurant_sales", build_restaurant_sales, "data/turnover.csv",
        "million_dollars",
        "I advise restaurants in Victoria, Australia. The file data/turnover.csv "
        "has what people spent every month in the cafes and restaurants of the "
        "state, in millions of dollars.",
        "the monthly spending", "12 months that follow the last row of the file "
        "(2023-05 to 2024-04)", "for my yearly report",
        "millions of dollars per month", keys=("month",), rows=12,
    ),
    problem(
        "product_sales", build_product_sales, "data/sales.csv", "units_sold",
        "I run a shop that opened a year ago. The file data/sales.csv has the "
        "units sold of our 50 products every day.",
        "the daily sales of every product", "4 weeks that follow the last date "
        "of the file (2017-10-02 to 2017-10-29)", "to plan the orders",
        "units per product and day", keys=("date", "product"), rows=1400,
    ),
    problem(
        "office_power", build_office_power, "data/power.csv", "kwh",
        "I manage two office buildings. The file data/power.csv has the "
        "electricity each one uses every hour, in kWh.",
        "the consumption of both buildings", "7 days that follow the last date "
        "of the file, every hour (from 2016-09-22 00:00:00 to 2016-09-28 "
        "23:00:00)", "to buy the electricity in advance", "kWh per hour",
        keys=("time", "building"), rows=336,
    ),
]

EXAM = [
    problem(
        "europe_power", build_europe_power, "data/load.csv", "load",
        "I trade electricity in Europe. The file data/load.csv has the "
        "electricity load of five countries every hour (in MW, time in UTC) and "
        "whether the day was a public holiday in the country.",
        "the load of the five countries", "7 days that follow the last date of "
        "the file, every hour (from 2025-12-01 00:00:00 to 2025-12-07 23:00:00)",
        "to plan my purchases", "MW", keys=("time", "country"), rows=840,
    ),
    problem(
        "oil_temperature", build_oil_temperature, "data/transformer.csv",
        "oil_temperature",
        "I maintain the transformers of an electricity grid. The file "
        "data/transformer.csv has the temperature of the oil of one of them "
        "every hour (in °C) and the electrical loads it had.",
        "the temperature of the oil", "3 days that follow the last row of the "
        "file, every hour (from 2018-06-18 00:00:00 to 2018-06-20 23:00:00)",
        "to know whether it can overheat", "°C",
        not_known=("load_high", "load_middle", "load_low"), keys=("time",), rows=72,
    ),
    problem(
        "spain_power", build_spain_power, "data/demand.csv", "mwh",
        "I work for an electricity retailer in Spain. The file data/demand.csv "
        "has the electricity demand of the country every day (in MWh) and the "
        "mean temperature in Madrid.",
        "the daily demand", "14 days that follow the last row of the file "
        "(2026-11-16 to 2026-11-29)", "to buy energy in advance", "MWh per day",
        not_known=("madrid_temperature",), keys=("date",), rows=14,
    ),
    problem(
        "flights", build_flights, "data/flights.csv", "flights",
        "I supply the airports of the United Kingdom. The file data/flights.csv "
        "has the flights of the country every day.",
        "the daily flights", "4 weeks that follow the last row of the file "
        "(2021-11-01 to 2021-11-28)", "to plan the shifts of my staff",
        "flights per day", keys=("date",), rows=28,
    ),
    problem(
        "city_transport", build_city_transport, "data/passengers.csv", "passengers",
        "I work for the public transport authority of Madrid. The file "
        "data/passengers.csv has the daily passengers of four modes of transport.",
        "the passengers of every mode", "4 weeks that follow the last date of "
        "the file (2024-11-11 to 2024-12-08)", "to adjust the service",
        "passengers per mode and day", keys=("date", "mode"), rows=112,
    ),
    problem(
        "page_visits", build_page_visits, "data/visits.csv", "visits",
        "I sell the advertising of an online encyclopedia. The file "
        "data/visits.csv has the visits of 20 of its pages every week, with the "
        "Monday it starts.",
        "the weekly visits of every page", "8 weeks that follow the last date of "
        "the file (those that start from 2026-10-05 to 2026-11-23)",
        "to know how much I can sell", "visits per page and week",
        keys=("week", "page"), rows=160,
    ),
    problem(
        "drug_spend", build_drug_spend, "data/spend.csv", "million_dollars",
        "I work for the health system of Australia. The file data/spend.csv has "
        "what we spent every month on corticosteroids, in millions of dollars.",
        "the monthly spending", "12 months that follow the last row of the file "
        "(2007-07 to 2008-06)", "to prepare the budget",
        "millions of dollars per month", keys=("month",), rows=12,
    ),
    problem(
        "bottled_gas", build_bottled_gas, "data/gas.csv", "tonnes",
        "I sell butane and propane in Spain. The file data/gas.csv has the "
        "tonnes of liquefied petroleum gas consumed in the country every month.",
        "the monthly consumption", "12 months that follow the last row of the "
        "file (2019-01 to 2019-12)", "to prepare the budget of the year",
        "tonnes per month", keys=("month",), rows=12,
    ),
    problem(
        "jet_fuel", build_jet_fuel, "data/kerosene.csv", "tonnes",
        "I supply fuel to the airports of Spain. The file data/kerosene.csv has "
        "the tonnes of kerosene consumed in the country every month.",
        "the monthly consumption", "12 months that follow the last row of the "
        "file (2019-01 to 2019-12)", "to negotiate the contracts of the year",
        "tonnes per month", keys=("month",), rows=12,
    ),
    problem(
        "tourism", build_tourism, "data/trips.csv", "thousand_trips",
        "I work for the tourism office of Australia. The file data/trips.csv has "
        "the thousands of overnight trips in the country every quarter, with its "
        "first day.",
        "the trips", "4 quarters that follow the last row of the file "
        "(2017-01-01 to 2017-10-01)", "to plan the campaigns of the year",
        "thousands of trips per quarter", keys=("quarter",), rows=4,
    ),
    problem(
        "building_energy", build_building_energy, "data/energy.csv", "kwh",
        "I manage 15 office buildings in the same city. The file data/energy.csv "
        "has the energy each one uses every day, in kWh, and the outdoor "
        "temperature.",
        "the daily energy of every building", "14 days that follow the last date "
        "of the file (2016-11-07 to 2016-11-20)", "to detect abnormal consumption",
        "kWh per building and day", not_known=("temperature",),
        keys=("date", "building"), rows=210,
    ),
    problem(
        "food_products", build_food_products, "data/sales.csv", "units_sold",
        "I order the food products of a supermarket in California. The file "
        "data/sales.csv has the units sold of 30 products every day. The file "
        "data/plan.csv has the price of every product, the events and the days "
        "when food stamps can be used, also for the days to forecast.",
        "the daily sales of every product", "4 weeks that follow the last date "
        "of data/sales.csv (2016-04-25 to 2016-05-22)", "to place the orders",
        "units per product and day", keys=("date", "product"), rows=840,
        build_known=build_food_products_known, known_file="data/plan.csv",
    ),
]

ROUNDS = {
    "diagnosis": [problem.name for problem in DIAGNOSIS],
    "exam": [problem.name for problem in EXAM],
}
PROBLEMS = problems.PROBLEMS | {p.name: p for p in [*DIAGNOSIS, *EXAM]}


def main() -> None:
    for round_name, names in ROUNDS.items():
        for name in names:
            asked = PROBLEMS[name]
            history, future = asked.build()
            date, *ids = asked.keys
            n_series = history[ids].drop_duplicates().shape[0] if ids else 1
            days = history[date]
            print(
                f"{round_name:<10}{name:<17}{len(history):>7} rows, "
                f"{days.min():%Y-%m-%d} to {days.max():%Y-%m-%d %H:%M}, "
                f"{n_series} series; "
                f"{len(future)} to forecast, {future[date].min():%Y-%m-%d} to "
                f"{future[date].max():%Y-%m-%d %H:%M}"
            )


if __name__ == "__main__":
    main()
