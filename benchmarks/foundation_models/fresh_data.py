"""
Public series downloaded up to the current month, for the suite `fresh` of
`benchmark.py`. None of the sources needs an account:

- Wikipedia page views (Wikimedia REST API), daily, 40 articles.
- Air temperature (Open-Meteo archive, ERA5 reanalysis), daily and hourly.
- Electricity demand of Spain (REE, apidatos.ree.es), daily.

The files are cached in `data/` (not committed). Each group has two test
windows over the same days of the year: `pre` in 2022 and `post` in 2026.

Usage:
    python fresh_data.py        # download what is not in the cache
"""

from __future__ import annotations

import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

DATA = Path(__file__).resolve().parent / "data"
START, END = "2016-07-01", "2026-11-30"
HOURLY_START = "2022-06-01"
USER_AGENT = "ts-benchmark-pilot/0.1 (research script)"

ARTICLES = [
    "Python_(programming_language)", "Weather", "Photosynthesis", "World_War_II",
    "Albert_Einstein", "Climate_change", "Machine_learning", "Solar_System",
    "Periodic_table", "Diabetes", "Influenza", "Bitcoin", "Association_football",
    "Olympic_Games", "Mathematics", "William_Shakespeare", "Moon", "Earthquake",
    "Tropical_cyclone", "Christmas", "Halloween", "Tax", "Inflation",
    "Unemployment", "Stock_market", "Electric_car", "Solar_energy", "Volcano",
    "DNA", "Vaccine", "Coffee", "Pizza", "Cat", "Dog", "New_York_City", "London",
    "Tokyo", "Madrid", "Spain", "India",
]
CITIES = {
    "madrid": (40.42, -3.70), "london": (51.51, -0.13), "new_york": (40.71, -74.01),
    "tokyo": (35.68, 139.69), "sydney": (-33.87, 151.21), "sao_paulo": (-23.55, -46.63),
    "cairo": (30.04, 31.24), "mumbai": (19.08, 72.88), "moscow": (55.76, 37.62),
    "nairobi": (-1.29, 36.82), "mexico_city": (19.43, -99.13), "toronto": (43.65, -79.38),
    "berlin": (52.52, 13.41), "beijing": (39.90, 116.41), "singapore": (1.35, 103.82),
    "reykjavik": (64.15, -21.94), "cape_town": (-33.92, 18.42), "lima": (-12.05, -77.04),
    "anchorage": (61.22, -149.90), "dubai": (25.20, 55.27),
}
DAILY_WINDOWS = {"pre": "2022-06-01", "post": "2026-06-01"}
GROUPS = {
    "wiki_daily": {"steps": 14, "n_folds": 12, "season": 7, "windows": DAILY_WINDOWS},
    "temperature_daily": {"steps": 14, "n_folds": 12, "season": 1,
                          "windows": DAILY_WINDOWS},
    "demand_spain_daily": {"steps": 14, "n_folds": 12, "season": 7,
                           "windows": DAILY_WINDOWS},
    "temperature_hourly": {"steps": 24, "n_folds": 28, "season": 24,
                           "windows": {"pre": "2022-10-01", "post": "2026-10-01"}},
}


def get(url: str) -> dict:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    for attempt in range(4):
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                return json.loads(response.read())
        except Exception:
            if attempt == 3:
                raise
            time.sleep(20 * (attempt + 1))


def wiki_daily() -> pd.DataFrame:
    # One file per article, so that a run stopped by the rate limit of the API
    # (HTTP 429) continues where it stopped.
    series = {}
    first, last = START.replace("-", ""), END.replace("-", "")
    cache = DATA / "wiki"
    cache.mkdir(parents=True, exist_ok=True)
    for article in ARTICLES:
        path = cache / f"{article}.json"
        if not path.exists():
            url = (
                "https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/"
                f"en.wikipedia/all-access/user/{urllib.parse.quote(article, safe='')}"
                f"/daily/{first}/{last}"
            )
            path.write_text(json.dumps(get(url)["items"]))
            time.sleep(3)
        items = json.loads(path.read_text())
        index = pd.to_datetime([i["timestamp"][:8] for i in items])
        series[article] = pd.Series([i["views"] for i in items], index=index)
    return pd.DataFrame(series).asfreq("D").astype(float)


def temperature(freq: str) -> pd.DataFrame:
    series = {}
    cities = CITIES if freq == "daily" else dict(list(CITIES.items())[:10])
    variable = "daily=temperature_2m_mean" if freq == "daily" else "hourly=temperature_2m"
    start = START if freq == "daily" else HOURLY_START
    for city, (lat, lon) in cities.items():
        url = (
            "https://archive-api.open-meteo.com/v1/archive?"
            f"latitude={lat}&longitude={lon}&start_date={start}&end_date={END}"
            f"&{variable}&timezone=UTC"
        )
        data = get(url)[freq]
        key = [k for k in data if k != "time"][0]
        series[city] = pd.Series(data[key], index=pd.to_datetime(data["time"]))
        time.sleep(1)
    return pd.DataFrame(series).asfreq("D" if freq == "daily" else "h").astype(float)


def demand_spain_daily() -> pd.DataFrame:
    values = {}
    for year in range(int(START[:4]), int(END[:4]) + 1):
        url = (
            "https://apidatos.ree.es/es/datos/demanda/evolucion?"
            f"start_date={year}-01-01T00:00&end_date={year}-12-31T23:59&time_trunc=day"
        )
        for item in get(url)["included"][0]["attributes"]["values"]:
            values[pd.Timestamp(item["datetime"][:10])] = item["value"]
        time.sleep(0.5)
    series = pd.Series(values).sort_index().loc[START:END]
    return series.to_frame("demand_spain").asfreq("D").astype(float)


LOADERS = {
    "wiki_daily": wiki_daily,
    "temperature_daily": lambda: temperature("daily"),
    "temperature_hourly": lambda: temperature("hourly"),
    "demand_spain_daily": demand_spain_daily,
}


def load_group(name: str) -> pd.DataFrame:
    path = DATA / f"{name}.csv"
    if not path.exists():
        DATA.mkdir(exist_ok=True)
        LOADERS[name]().to_csv(path)
    series = pd.read_csv(path, index_col=0, parse_dates=True)
    return series.asfreq(pd.infer_freq(series.index[:10])).interpolate(limit=3)


if __name__ == "__main__":
    for group in GROUPS:
        data = load_group(group)
        print(f"{group:<22}{data.shape}  {data.index[0]} to {data.index[-1]}  "
              f"NaN: {int(data.isna().sum().sum())}")
