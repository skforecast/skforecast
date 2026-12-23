"""
AutoGluon-TimeSeries en los 26 bloques de la demanda eléctrica (experimento E-07).

    python autogluon_energy.py medium_quality 900 2
    python autogluon_energy.py high_quality 1800 2 3

Argumentos: preset, segundos por entrenamiento, entrenamientos y ventanas de validación.
Entrena antes del primer bloque y otra vez cada 26 / entrenamientos bloques; en los
demás predice con toda la historia, sin volver a entrenar. La temperatura solo entra
como variable pasada, y el calendario y los festivos como conocidos.

Necesita su propio entorno (sin skforecast, sus dependencias chocan):

    uv venv --python 3.12 ag && uv pip install --python ag/bin/python \\
        autogluon.timeseries==1.6.4

En macOS, además: `export DYLD_LIBRARY_PATH=/opt/homebrew/opt/libomp/lib`.
"""

import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
from autogluon.timeseries import TimeSeriesDataFrame, TimeSeriesPredictor

HERE = Path(__file__).resolve().parent
STEPS, FOLDS = 672, 26
KNOWN = ["holiday", "slot", "weekday", "year_day"]

preset, seconds, fits = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
windows = int(sys.argv[4]) if len(sys.argv) > 4 else 1

data = pd.read_csv(HERE / "local" / "energy.csv")
time_utc = pd.to_datetime(data.pop("time"), utc=True)
local = time_utc.dt.tz_convert("Australia/Melbourne").dt
data["timestamp"] = time_utc.dt.tz_localize(None)
data["holiday"] = data["holiday"].astype(int)
data["slot"] = local.hour * 2 + local.minute // 30
data["weekday"] = local.dayofweek
data["year_day"] = local.dayofyear
data["item_id"] = "vic"

errors: dict[str, list[float]] = {}
for fold in range(FOLDS):
    origin = len(data) - STEPS * (FOLDS - fold)
    history = TimeSeriesDataFrame.from_data_frame(data.iloc[:origin])
    future = data.iloc[origin:origin + STEPS]
    if fold % (FOLDS // fits) == 0:
        start = time.time()
        predictor = TimeSeriesPredictor(
            prediction_length=STEPS, target="demand", known_covariates_names=KNOWN,
            eval_metric="MAE", freq="30min", path=tempfile.mkdtemp(), verbosity=1,
        ).fit(
            history, presets=preset, time_limit=seconds, random_seed=1,
            num_val_windows=windows, refit_every_n_windows=windows,
        )
        print(f"Entrenado en {time.time() - start:.0f} s: {predictor.model_best}")
    known = TimeSeriesDataFrame.from_data_frame(
        future.drop(columns=["demand", "temperature"])
    )
    for model in predictor.model_names():
        pred = predictor.predict(history, known_covariates=known, model=model)
        error = np.abs(pred["mean"].to_numpy() - future["demand"].to_numpy()).mean()
        errors.setdefault(model, []).append(error)
        if model == predictor.model_best:
            errors.setdefault("(el que elige)", []).append(error)
    print(fold, {model: round(e[-1]) for model, e in errors.items()}, flush=True)

table = pd.DataFrame({m: e for m, e in errors.items() if len(e) == FOLDS})
print(table.agg(["mean", "median"]).T.round(0).sort_values("mean").to_string())
