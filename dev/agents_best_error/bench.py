"""
Banco de pruebas sin agentes: recetas de forecasting en varios problemas, con las
mismas fechas para todas y una regla fija para decidir si una mejora a otra.

    python bench.py run lgbm chronos          # calcula y guarda las predicciones
    python bench.py table                     # error de todo lo calculado
    python bench.py compare chronos lgbm+chronos   # base y candidata, con la regla
    python bench.py --held-out run chronos    # en los problemas guardados: una vez, al final

Una receta es una función de `RECIPES`. `a+b` es la media de dos recetas ya calculadas.
Las predicciones se guardan en `local/preds/` (fuera de git): lo calculado no se
repite, así que hay que borrar su fichero si se cambia la receta.

Los datos salen de `benchmarks/foundation_models/data/static/` (fuera de git, los crea
`prepare_data.py`) y de `benchmarks/agent_forecasting/problems.py`. En macOS, si
LightGBM y PyTorch chocan: `export DYLD_LIBRARY_PATH=/opt/homebrew/opt/libomp/lib`.
"""

from __future__ import annotations

import sys
import time
import warnings
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor

from skforecast.foundation import ForecasterFoundation, FoundationModel
from skforecast.preprocessing import CalendarFeatures, RollingFeatures
from skforecast.recursive import ForecasterRecursive, ForecasterRecursiveMultiSeries

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
STATIC = REPO / "benchmarks" / "foundation_models" / "data" / "static"
PREDS = HERE / "local" / "preds"

# Regla de decisión (PROTOCOLO.md): las tres condiciones a la vez.
MIN_GAIN = 0.03        # Mejora media entre problemas.
MAX_LOSS = 0.05        # Lo que puede empeorar un problema, como mucho.
CONFIDENCE = (5, 95)   # Intervalo del 90 %, entero por debajo de cero.


@dataclass(frozen=True)
class Problem:
    """
    Una serie o varias, con las fechas en las que se prueba: `folds` bloques
    seguidos de `steps` valores, los últimos de los datos.
    """

    freq: str
    steps: int
    folds: int
    season: int
    lags: list[int]
    calendar: list[str]
    file: str = ""
    window: int | None = None
    exog: list[str] = field(default_factory=list)


PROBLEMS = {
    "energy": Problem(
        freq="30min", steps=672, folds=26, season=336, exog=["holiday"],
        lags=[1, 2, 3, 48, 336, 672],
        calendar=["hour", "minute", "day_of_week", "day_of_year"],
    ),
    "bike": Problem(
        file="bike_sharing_hourly", freq="h", steps=168, folds=20, season=168,
        lags=[1, 2, 3, 24, 48, 168], window=24, calendar=["hour", "day_of_week"],
    ),
    "store": Problem(
        file="store_sales_50_items", freq="D", steps=28, folds=13, season=7,
        lags=[1, 2, 3, 4, 5, 6, 7, 14, 28, 364], window=28,
        calendar=["day_of_week", "month", "day_of_year"],
    ),
    "fuel": Problem(
        file="fuel_gasoline_monthly", freq="MS", steps=12, folds=20, season=12,
        lags=list(range(1, 13)), calendar=["month"],
    ),
}

# Problemas guardados: se miran una vez por versión candidata (PROTOCOLO.md).
HELD_OUT = {
    "spain": Problem(
        file="../demand_spain_daily", freq="D", steps=14, folds=26, season=7,
        lags=[1, 2, 3, 4, 5, 6, 7, 14, 364], window=28,
        calendar=["day_of_week", "month", "day_of_year"],
    ),
    "cities": Problem(
        file="../temperature_hourly", freq="h", steps=24, folds=20, season=24,
        lags=[1, 2, 3, 24, 48], window=24, calendar=["hour", "day_of_year"],
    ),
    "wiki": Problem(
        file="../wiki_daily", freq="MS", steps=12, folds=4, season=12,
        lags=list(range(1, 13)), calendar=["month"],
    ),
    "m5": Problem(
        file="m5_10_stores", freq="D", steps=28, folds=13, season=7,
        lags=[1, 2, 3, 4, 5, 6, 7, 14, 28, 364], window=28,
        calendar=["day_of_week", "month", "day_of_year"],
    ),
}


def load(name: str) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    """
    Series del problema, una por columna, y sus variables conocidas de antemano.
    """

    problem = PROBLEMS[name]
    if name != "energy":
        file = STATIC / f"{problem.file}.csv"
        data = pd.read_csv(file, index_col=0, parse_dates=True)
        if name == "wiki":  # Visitas diarias, sumadas por meses completos.
            data = data.loc["2016-07":"2026-11"].resample("MS").sum()
        return data.asfreq(problem.freq).astype(float), None

    copy = HERE / "local" / "energy.csv"
    if not copy.exists():
        sys.path.insert(0, str(REPO / "benchmarks" / "agent_forecasting"))
        from problems import build_energy_demand

        # Sin los 14 días reservados: son de la prueba con agentes.
        build_energy_demand()[0].to_csv(copy, index=False)
    data = pd.read_csv(copy)
    data.index = pd.DatetimeIndex(pd.to_datetime(data["time"], utc=True))
    data = data.asfreq("30min").tz_convert("Australia/Melbourne")
    return data[["demand"]].astype(float), data[["holiday"]].astype(int)


# =============================================================================
# Recetas: (problema, historia, exógenas de la historia y del futuro) -> predicción
# =============================================================================
def predict(forecaster, y, exog, future, steps: int) -> np.ndarray:
    single = y.shape[1] == 1
    forecaster.fit(y.iloc[:, 0] if single else y, exog=exog)
    pred = forecaster.predict(steps, exog=future)
    if isinstance(pred, pd.Series):
        return pred.to_numpy()[:, None]
    if single:
        return pred[["pred"]].to_numpy()
    return pred.pivot(columns="level", values="pred")[y.columns].to_numpy()


def naive(problem, y, exog, future):
    last = y.to_numpy()[-problem.season:]
    return np.tile(last, (problem.steps // len(last) + 1, 1))[: problem.steps]


def lgbm(problem, y, exog, future, **changes):
    estimator = LGBMRegressor(
        n_estimators=300, learning_rate=0.05, num_leaves=15, random_state=1,
        min_child_samples=5 if len(y) < 500 else 20, verbose=-1, n_jobs=2,
    )
    window = RollingFeatures("mean", problem.window) if problem.window else None
    options = {
        "estimator": estimator, "lags": problem.lags, "window_features": window,
        "calendar_features": CalendarFeatures(features=problem.calendar),
    } | changes
    forecaster = (
        ForecasterRecursive(**options) if y.shape[1] == 1
        else ForecasterRecursiveMultiSeries(encoding="ordinal", **options)
    )
    return predict(forecaster, y, exog, future, problem.steps)


def chronos(problem, y, exog, future, size="small", **options):
    key = (size, *options.items())
    if key not in _LOADED:  # Los pesos se cargan una vez, no en cada bloque.
        model = FoundationModel(f"amazon/chronos-3-{size}", **options)
        _LOADED[key] = ForecasterFoundation(model)
    return predict(_LOADED[key], y, exog, future, problem.steps)


_LOADED: dict[tuple, ForecasterFoundation] = {}
RECIPES: dict[str, Callable] = {
    "naive": naive,
    "lgbm": lgbm,
    "lgbm_diff": lambda *data: lgbm(*data, differentiation=1),
    "chronos": chronos,
    "chronos_base": lambda *data: chronos(*data, size="base"),
    "chronos_2048": lambda *data: chronos(*data, context_length=2048),
}


# =============================================================================
# Cálculo y comparación
# =============================================================================
def run(recipes: list[str]) -> None:
    PREDS.mkdir(parents=True, exist_ok=True)
    for name, problem in PROBLEMS.items():
        y, exog = load(name)
        origins = [len(y) - problem.steps * k for k in range(problem.folds, 0, -1)]
        actual = np.array([y.to_numpy()[o:o + problem.steps] for o in origins])
        np.save(PREDS / f"{name}__actual.npy", actual)
        for recipe in dict.fromkeys(["naive", *recipes]):
            file = PREDS / f"{name}__{recipe}.npy"
            if file.exists():
                continue
            start = time.time()
            preds = []
            for o in origins:
                known = (None, None) if exog is None else (
                    exog.iloc[:o], exog.iloc[o:o + problem.steps]
                )
                preds.append(RECIPES[recipe](problem, y.iloc[:o], *known))
            np.save(file, np.array(preds))
            print(f"{name} {recipe}: {time.time() - start:.0f} s", flush=True)


def errors(name: str, recipe: str) -> np.ndarray | None:
    """
    Error de cada bloque, en relación con el de repetir la última temporada.
    Cada serie se divide por el suyo, para que todas pesen igual.
    """

    files = [PREDS / f"{name}__{part}.npy" for part in recipe.split("+")]
    if not all(file.exists() for file in files):
        return None
    actual = np.load(PREDS / f"{name}__actual.npy")
    scale = np.abs(np.load(PREDS / f"{name}__naive.npy") - actual).mean((0, 1))
    pred = np.mean([np.load(file) for file in files], axis=0)
    return (np.abs(pred - actual).mean(1) / scale).mean(1)


def table() -> pd.DataFrame:
    recipes = sorted({f.stem.split("__")[1] for f in PREDS.glob("*.npy")} - {"actual"})
    recipes += ["lgbm+chronos"]
    found = {
        recipe: {
            name: e.mean() for name in PROBLEMS
            if (e := errors(name, recipe)) is not None
        }
        for recipe in recipes
    }
    result = pd.DataFrame(found).T
    result["geometric_mean"] = np.exp(np.log(result).mean(axis=1, skipna=False))
    return result.sort_values("geometric_mean").round(3)


def compare(base: str, candidate: str, draws: int = 20_000) -> None:
    """
    Aplica la regla. El intervalo remuestrea los bloques de cada problema: dice si
    la mejora es real en estos problemas, no si vale para otros.
    """

    rng = np.random.default_rng(0)
    samples, rows = [], {}
    for name in PROBLEMS:
        a, b = errors(name, base), errors(name, candidate)
        if a is None or b is None:
            raise SystemExit(f"Falta calcular {base} o {candidate} en {name}")
        picked = rng.integers(0, len(a), (draws, len(a)))
        samples.append(np.log(b[picked].mean(1) / a[picked].mean(1)))
        rows[name] = {
            "cambio": b.mean() / a.mean() - 1, "bloques ganados": int((b < a).sum()),
            "bloques": len(a),
        }
    result = pd.DataFrame(rows).T
    change = np.exp(np.log1p(result["cambio"]).mean()) - 1
    low, high = np.expm1(np.percentile(np.mean(samples, axis=0), CONFIDENCE))
    checks = {
        f"mejora media de al menos {MIN_GAIN:.0%}": change <= -MIN_GAIN,
        "intervalo por debajo de cero": high < 0,
        f"ningún problema empeora más de {MAX_LOSS:.0%}":
            result["cambio"].max() <= MAX_LOSS,
    }
    print(f"De {base} a {candidate}\n")
    print(result.to_string(formatters={
        "cambio": "{:+.1%}".format, "bloques ganados": "{:.0f}".format,
        "bloques": "{:.0f}".format,
    }))
    interval = f"{low:+.1%} a {high:+.1%}"
    print(f"\nCambio medio {change:+.1%} (intervalo del 90 %: {interval})")
    for text, passed in checks.items():
        print(f"  {'sí' if passed else 'NO'}: {text}")
    print("PASA" if all(checks.values()) else "NO PASA")


def main() -> None:
    warnings.filterwarnings("ignore")
    arguments = sys.argv[1:]
    if arguments[:1] == ["--held-out"]:
        arguments = arguments[1:]
        PROBLEMS.clear()
        PROBLEMS.update(HELD_OUT)
    match arguments:
        case ["run", *recipes] if recipes and set(recipes) <= set(RECIPES):
            run(recipes)
        case ["table"]:
            print(table().to_string())
        case ["compare", base, candidate]:
            compare(base, candidate)
        case _:
            raise SystemExit(f"{__doc__}\nRecetas: {', '.join(RECIPES)}")


if __name__ == "__main__":
    main()
