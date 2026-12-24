# El guion de `forecasting-single-series` que se probó con agentes

Idea I-06 del [README](../README.md). **Está aplicado** en
`skills/forecasting-single-series/SKILL.md`, que es la versión que vale. El texto en inglés de
abajo es el que tuvieron las sesiones de E-12 y E-13, y lo usa `build_skills.py` para
repetirlas. La skill publicada cambia tres frases: el comentario sobre el contexto de
Chronos-3, qué hacer con fechas sin zona horaria, y a qué modelos ayudó estimar una variable.

`python ideas/check_guion.py energy` y `python ideas/check_guion.py bike` ejecutan el código
de la skill, cambiando solo sus parámetros.

## Qué cambia y por qué

- **Dónde**: al principio de `skills/forecasting-single-series/SKILL.md`, en lugar del
  "Complete Workflow" anterior, que usaba un bosque aleatorio a 10 pasos, no comparaba modelos,
  no entrenaba con todos los datos y no guardaba nada. Es la skill que el agente abre primero.
- **Chronos-3 es un candidato más**, con su contexto por defecto y solo las variables
  conocidas de antemano. La primera versión lo recortaba a 4096 y lo proponía solo dentro
  de una media.
- **La media de dos modelos no se recomienda**: empeora a Chronos-3 en 3 de los 4
  problemas del banco (E-04).
- **La variable de futuro desconocido** se explicaba en cuatro líneas y sin código, porque
  estimarla no siempre mejora (E-02). Desde el 2026-12-24 la skill tiene además un ejemplo que
  la evalúa con nuestro backtesting (E-16).
- El ejemplo no usa los datos del estudio: si los usara, daría la respuesta al agente al
  que se evalúa.
- `skills/choosing-a-forecaster/SKILL.md` envía a este guion desde "Where to start", y
  su punto 4 ya no dice "use only variables known in advance" sin dar otra salida.

## Cómo se prueba

`python ideas/build_skills.py` escribe en `local/skills_new` la versión candidata: las
skills de la 0.28.0 con este guion, con las dos ediciones de `choosing-a-forecaster` y sin
el recorte del contexto de Chronos-3 (I-04). `run.py` la usa en la condición `skills_new`.

La descripción nueva de la skill está en ese script. El ejemplo de `predict_interval` del
antiguo "Complete Workflow" pasa a la sección "Options of ForecasterRecursive".

## Texto

### From the data file to the forecast

Start from this script instead of writing your own evaluation loop: the lags never use
future values, every model is measured on the same dates, and the object you evaluate is
the one you deliver. Then try to beat it: add candidates to the dictionary.

```python
import pandas as pd
from lightgbm import LGBMRegressor
from skforecast.foundation import ForecasterFoundation, FoundationModel
from skforecast.model_selection import (
    TimeSeriesFold, backtesting_forecaster, backtesting_foundation
)
from skforecast.preprocessing import CalendarFeatures
from skforecast.recursive import ForecasterEquivalentDate, ForecasterRecursive

day = 24           # values per day: 24 with hourly data, 48 with half-hourly
week = 7 * day
steps = 14 * day   # horizon to forecast
n_folds = 13       # periods to test on: better if they cover a whole year

# 1. Series with a frequency, in the local time of the people behind it
data = pd.read_csv("data.csv", index_col="time", parse_dates=True)  # In UTC
data = data.asfreq("h").tz_convert("America/New_York")
y = data["demand"]
exog = data[["holiday"]].astype(int)  # Only what is known for the future dates

# 2. Candidates
candidates = {
    "last week": ForecasterEquivalentDate(offset=week),
    "LightGBM": ForecasterRecursive(
        LGBMRegressor(n_estimators=600, learning_rate=0.03, verbose=-1),
        lags=[1, 2, 3, day, week, 2 * week],
        calendar_features=CalendarFeatures(
            features=["hour", "minute", "day_of_week", "day_of_year"], encoding=None
        ),
    ),
    # Pre-trained. Do not shorten its context: it needs the long history
    "Chronos-3": ForecasterFoundation(FoundationModel("amazon/chronos-3-small")),
}

# 3. The same dates for all of them, training with everything before each one
cv = TimeSeriesFold(
    steps=steps, initial_train_size=len(y) - n_folds * steps, refit=True,
    fixed_train_size=False,
)
errors = {}
for name, forecaster in candidates.items():
    if isinstance(forecaster, ForecasterFoundation):
        metric, _ = backtesting_foundation(
            forecaster, series=y, exog=exog, cv=cv, metric="mean_absolute_error",
            suppress_warnings=True,
        )
    else:
        metric, _ = backtesting_forecaster(
            forecaster, y=y, cv=cv, metric="mean_absolute_error",
            exog=None if name == "last week" else exog,
        )
    errors[name] = metric["mean_absolute_error"].iloc[0]
print(errors)

# 4. Train the best one with all the data, and save its forecast
best = min(errors, key=errors.get)
dates = pd.date_range(y.index[-1], periods=steps + 1, freq=y.index.freq)[1:]
holidays = ["2013-01-01"]  # Those of the period to forecast
exog_future = pd.DataFrame(
    {"holiday": dates.strftime("%Y-%m-%d").isin(holidays).astype(int)}, index=dates
)
use_exog = best != "last week"
forecaster = candidates[best]
forecaster.fit(y, exog=exog if use_exog else None)
forecast = forecaster.predict(steps, exog=exog_future if use_exog else None)
if isinstance(forecast, pd.DataFrame):
    forecast = forecast["pred"]
forecast.tz_convert("UTC").rename_axis("time").rename("forecast").to_csv("forecast.csv")
```

Tell the user the backtesting error of the delivered model, and that of the periods most
like the one to forecast (same season, holidays).

### A variable whose future you do not know (weather, visits)

Never give its observed values to the backtesting: the error looks far better than the
real one. Leave it out first: that is the reference to beat. If it matters, train with
the observed values and predict with those of the same dates of past years, one forecast
per year or shifted week, and take the median. Keep it only if it wins when evaluated
that way.
