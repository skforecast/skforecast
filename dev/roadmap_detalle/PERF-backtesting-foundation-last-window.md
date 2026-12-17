# PERF-backtesting-foundation-last-window

Detalle de la fila PERF-backtesting-foundation-last-window de [`dev/ROADMAP.md`](../ROADMAP.md)
(sección 4). La prioridad, lo que requiere y el orden están en la fila. Este fichero se
borra con la PR que cierre la fila.

## Estado vigente (2026-12-09)

- **Qué pasa hoy**: `_backtesting_foundation` (`skforecast/model_selection/_validation.py`)
  configura el `TimeSeriesFold` con `window_size = forecaster.window_size`, que en un
  `ForecasterFoundation` es la longitud del contexto (`context_length`: 16.384 por defecto
  en ci-proto y TimeH2O, 32.768 en ChakraTS y TabPFN-TS). Con ese valor,
  `_extract_data_folds_multiseries` construye en cada fold la última ventana de todas las
  series, y `_backtesting_foundation` la descarta: el contexto de cada serie lo vuelve a
  cortar de `series`, hasta el final del tramo de entrenamiento.
- **La propuesta**: dar `window_size=1` a ese `TimeSeriesFold`. No cambia la API ni los
  resultados.
- **Por qué no cambian los folds** (comprobado el 2026-12-09 sobre `0.28.x` en
  `453bdbc3d`, leyendo el código y con la medida de abajo): de cada fold,
  `_backtesting_foundation` usa el tramo de entrenamiento, los dos tramos de test y el
  final de la última ventana (`fold[2][1]`, que es el inicio del test). Ninguno depende de
  `window_size`: solo depende de él el inicio de la última ventana. En la medida, esos
  valores son iguales con ventanas de 32.768, 16.384, 2.048 y 1.
- **Medida** (2026-12-09; portátil sin fijar núcleos, así que vale como orden de magnitud;
  Python 3.13.18, pandas 3.1.1, numpy 2.5.5). Tiempo de recorrer
  `_extract_data_folds_multiseries`, en milisegundos por fold: 50 folds de 24 pasos sobre
  series horarias de 50.000 observaciones, sin exog, el mejor de 3 intentos.

  | Series | Formato | Ventana 32.768 | 16.384 | 2.048 | 1 |
  |---|---|---|---|---|---|
  | 10 | DataFrame ancho | 0,30 | 0,30 | 0,30 | 0,30 |
  | 10 | `dict` de series | 1,65 | 1,30 | 0,90 | 0,89 |
  | 100 | DataFrame ancho | 0,88 | 0,87 | 0,89 | 0,86 |
  | 100 | `dict` de series | 14,88 | 11,02 | 7,38 | 6,91 |
  | 1.000 | DataFrame ancho | 6,43 | 6,40 | 6,33 | 6,29 |
  | 1.000 | `dict` de series | 149,84 | 111,02 | 76,61 | 72,73 |

  Con un DataFrame ancho no hay diferencia: la última ventana es un corte sin copia. Con un
  `dict` de series, la ventana de 32.768 cuesta el doble que la de 1: unos 0,08 ms por
  serie y fold, es decir, unos 4 s en un backtesting de 1.000 series y 50 folds.
- **Valoración (propuesta, por valorar)**: el ahorro es pequeño frente a lo que tarda el
  modelo en predecir cada fold (ci-proto, unos 0,4 s por serie con 512 observaciones en una
  GPU de portátil). Candidato a descarte. Si se hace, es un cambio de una línea, con un
  test que fije que los folds no cambian.
- **Sin comprobar**: series con exog, la memoria, y si lo que imprime `TimeSeriesFold` con
  `verbose=True` depende de `window_size`.
- **Origen**: revisión de la PR externa #1532 (ci-proto), 2026-12-08.

## Script de la medida

Se ejecuta con `PYTHONPATH` en la raíz del repositorio.

```python
import time
import numpy as np
import pandas as pd
from skforecast.model_selection import TimeSeriesFold
from skforecast.model_selection._utils import _extract_data_folds_multiseries


def run(series, window_size, n_obs, steps=24, n_folds=50):
    cv = TimeSeriesFold(
        steps=steps, initial_train_size=n_obs - steps * n_folds, refit=False
    )
    cv.set_params(
        {"window_size": window_size, "return_all_indexes": False, "verbose": False}
    )
    folds = cv.split(X=series, as_pandas=False)
    span_index = cv._extract_index(X=series)
    start = time.perf_counter()
    for _ in _extract_data_folds_multiseries(
        series=series, folds=folds, span_index=span_index, window_size=0,
        exog=None, dropna_last_window=False, externally_fitted=False,
    ):
        pass
    return 1000 * (time.perf_counter() - start) / len(folds), folds


rng = np.random.default_rng(0)
n_obs = 50_000
for n_series in (10, 100, 1000):
    wide = pd.DataFrame(
        rng.standard_normal((n_obs, n_series)),
        index=pd.date_range("2015-01-01", periods=n_obs, freq="h"),
        columns=[f"s{i}" for i in range(n_series)],
    )
    for label, data in (("ancho", wide), ("dict", {c: wide[c] for c in wide})):
        times = {
            ws: min(run(data, ws, n_obs)[0] for _ in range(3))
            for ws in (32768, 16384, 2048, 1)
        }
        print(n_series, label, times)
```
