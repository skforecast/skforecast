"""
Ejecuta el guion de `skills/forecasting-single-series/SKILL.md` en una carpeta temporal,
cambiando solo sus parámetros: `python check_guion.py energy` o `python check_guion.py bike`.
Después ejecuta el ejemplo de la variable de futuro desconocido, que continúa el guion.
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
from problems import PROBLEMS  # noqa: E402

CHANGES = {
    "energy": {
        "day = 24 ": "day = 48 ", "n_folds = 13": "n_folds = 26",
        'asfreq("h").tz_convert("America/New_York")':
            'asfreq("30min").tz_convert("Australia/Melbourne")',
        '"2013-01-01"': '"2014-12-25", "2014-12-26"',
    },
    "bike": {},
}

problem = sys.argv[1]
if problem == "energy":
    data = PROBLEMS["energy_demand"].build()[0].set_index("time")
    data.index = pd.to_datetime(data.index, utc=True)
else:
    data = PROBLEMS["bike_rentals"].build()[0].rename(columns={"users": "demand"})
    data = data.set_index(pd.DatetimeIndex(data["time"])).drop(columns="time")
    data = data.tz_localize("America/New_York", ambiguous="NaT", nonexistent="NaT")
    data = data[data.index.notna()].tz_convert("UTC").asfreq("h").ffill()

skill = HERE.parents[2] / "skills" / "forecasting-single-series" / "SKILL.md"
text = skill.read_text(encoding="utf-8").split("## From the data file to the forecast")[1]
code, unknown = re.findall(r"```python\n(.*?)```", text, re.DOTALL)[:2]
assert "usual" in unknown
for old, new in CHANGES[problem].items():
    assert old in code, old
    code = code.replace(old, new)

os.chdir(tempfile.mkdtemp())
data.rename_axis("time").to_csv("data.csv")
start = time.time()
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    names: dict = {}
    exec(compile(code, "guion", "exec"), names)
    exec(compile(unknown, "futuro desconocido", "exec"), names)
print("Con valores habituales:", names["forecast"].shape, "vacíos:",
      int(names["forecast"].isna().sum()))
forecast = pd.read_csv("forecast.csv")
print(f"{time.time() - start:.0f} s; {forecast.shape}, {list(forecast.columns)}, "
      f"{forecast['forecast'].isna().sum()} vacíos, desde {forecast['time'][0]}")
print("Avisos:", sorted({f"{w.category.__name__}: {w.message}"[:300] for w in caught}) or "ninguno")
