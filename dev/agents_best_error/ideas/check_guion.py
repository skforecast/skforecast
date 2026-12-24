"""
Ejecuta los guiones de las skills en una carpeta temporal, cambiando solo sus parámetros:
`python check_guion.py <problema>`.

- `energy` y `bike`: el guion de una serie y el ejemplo de la variable de futuro desconocido.
- `air`: el guion de una serie con el viento conocido solo hasta hoy (`past_only_exog`).
- `restaurant`: el guion de una serie con ARIMA, ETS, una función propia y una media.
- `products`: el guion de varias series.
"""

import os
import re
import sys
import tempfile
import time
import warnings
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "benchmarks" / "agent_forecasting"))
import rounds  # noqa: E402
from problems import PROBLEMS  # noqa: E402

NAIVE = {
    '.tz_convert("America/New_York")': "", 'tz_convert("UTC").': "",
    'exog = data[["holiday"]].astype(int)': "exog = None",
    "\n\n\ndef forecast_future": "\nexog_future = None\n\n\ndef forecast_future",
}
CHANGES = {
    "energy": {
        "day = 24 ": "day = 48 ", "n_folds = 13": "n_folds = 26",
        'asfreq("h").tz_convert("America/New_York")':
            'asfreq("30min").tz_convert("Australia/Melbourne")',
        '"2013-01-01"': '"2014-12-25", "2014-12-26"',
    },
    "bike": {},
    "air": {**NAIVE, "steps = 14 * day": "steps = 3 * day", "n_folds = 13": "n_folds = 40"},
    "restaurant": {
        **NAIVE, "week = 7 * day": "week = 12", "steps = 14 * day": "steps = 12",
        "n_folds = 13": "n_folds = 6", 'asfreq("h")': 'asfreq("MS")',
        "[1, 2, 3, day, week, 2 * week]": "[1, 2, 3, 12]",
        '["hour", "minute", "day_of_week", "day_of_year"]': '["month"]',
    },
    "products": {},
}


def snippets(skill: str, section: str) -> list[str]:
    path = HERE.parents[2] / "skills" / skill / "SKILL.md"
    text = path.read_text(encoding="utf-8").split(f"## {section}")[1].split("\n## ")[0]
    return re.findall(r"```python\n(.*?)```", text, re.DOTALL)


problem = sys.argv[1]
if problem == "energy":
    data = PROBLEMS["energy_demand"].build()[0].set_index("time")
    data.index = pd.to_datetime(data.index, utc=True)
elif problem == "bike":
    data = PROBLEMS["bike_rentals"].build()[0].rename(columns={"users": "demand"})
    data = data.set_index(pd.DatetimeIndex(data["time"])).drop(columns="time")
    data = data.tz_localize("America/New_York", ambiguous="NaT", nonexistent="NaT")
    data = data[data.index.notna()].tz_convert("UTC").asfreq("h").ffill()
elif problem == "products":
    data = rounds.build_product_sales()[0].rename(columns={"units_sold": "units"})
    data = data.set_index("date")
else:
    build = {"air": rounds.build_air_quality, "restaurant": rounds.build_restaurant_sales}
    data = build[problem]()[0]
    data = data.set_index(data.columns[0]).rename(
        columns={"no2": "demand", "million_dollars": "demand", "wind_speed": "wind"}
    )

if problem == "products":
    parts = snippets("forecasting-multiple-series", "From the data file to the forecast")
else:
    skill = "forecasting-single-series"
    code = snippets(skill, "From the data file to the forecast")[0]
    for old, new in CHANGES[problem].items():
        assert old in code, old
        code = code.replace(old, new)
    parts = [code]
    own, average = snippets(skill, "Add your own candidates to the same comparison")
    statistical, wind, function = re.split(r"\n(?=# A variable|\n# Any function)", own)
    cut = "# 3. The same dates"
    if problem == "air":
        wind = wind.replace('exog.assign(wind=data["wind"])', 'data[["wind"]]')
        parts = [code.replace(cut, wind + "\n" + cut)]
    elif problem == "restaurant":
        parts = [code.replace(cut, statistical + "\n" + function + "\n" + cut), average]
    else:
        parts += snippets(skill, "A variable whose future you do not know")

os.chdir(tempfile.mkdtemp())
data.rename_axis("date" if problem == "products" else "time").to_csv("data.csv")
start = time.time()
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    names: dict = {}
    for part in parts:
        exec(compile(part, "guion", "exec"), names)
if "usual" in names:
    print("Con valores habituales:", names["forecast"].shape, "vacíos:",
          int(names["forecast"].isna().sum()))
forecast = pd.read_csv("forecast.csv")
print(f"{time.time() - start:.0f} s; {forecast.shape}, {list(forecast.columns)}, "
      f"{forecast['forecast'].isna().sum()} vacíos, desde {forecast.iloc[0, 0]}")
print("Avisos:", sorted({f"{w.category.__name__}: {w.message}"[:300] for w in caught}) or "ninguno")
