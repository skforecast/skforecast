"""
Ejecuta el guion de `skills/forecasting-single-series/SKILL.md` en una carpeta temporal,
cambiando solo sus parámetros: `python check_guion.py energy` o `python check_guion.py bike`.
"""

import os
import re
import sys
import tempfile
import time
import warnings
from pathlib import Path

import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from bench import STATIC, load  # noqa: E402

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
    y, exog = load("energy")
    data = y.join(exog).tz_convert("UTC")
else:
    y = pd.read_csv(STATIC / "bike_sharing_hourly.csv", index_col=0, parse_dates=True)
    holidays = USFederalHolidayCalendar().holidays("2011", "2013")
    data = y.set_axis(["demand"], axis=1)
    data["holiday"] = data.index.normalize().isin(holidays).astype(int)
    data = data.tz_localize("America/New_York", ambiguous="NaT", nonexistent="NaT")
    data = data[data.index.notna()].tz_convert("UTC").asfreq("h").ffill()

skill = HERE.parents[2] / "skills" / "forecasting-single-series" / "SKILL.md"
text = skill.read_text(encoding="utf-8").split("## From the data file to the forecast")[1]
code = re.search(r"```python\n(.*?)```", text, re.DOTALL).group(1)
for old, new in CHANGES[problem].items():
    assert old in code, old
    code = code.replace(old, new)

os.chdir(tempfile.mkdtemp())
data.rename_axis("time").to_csv("data.csv")
start = time.time()
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    exec(compile(code, "guion", "exec"), {})
forecast = pd.read_csv("forecast.csv")
print(f"{time.time() - start:.0f} s; {forecast.shape}, {list(forecast.columns)}, "
      f"{forecast['forecast'].isna().sum()} vacíos, desde {forecast['time'][0]}")
print("Avisos:", sorted({f"{w.category.__name__}: {w.message}"[:300] for w in caught}) or "ninguno")
