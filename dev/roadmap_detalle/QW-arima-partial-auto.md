# QW-arima-partial-auto

Detalle de la fila QW-arima-partial-auto de [`dev/ROADMAP.md`](../ROADMAP.md) (sección 4).
La prioridad, lo que requiere y el orden están en la fila. Este fichero se borra con la PR
que cierre la fila.

## Estado vigente (2026-12-10)

- **Hecho en la rama `docs/forecaster-finder` (#1550)**, commits `3d1abeb6e`, `80bdddc9d` y
  `d40109e84`: la selección automática de `Arima` admite solo sus dos formas, `order=None`
  sola (no estacional, con `seasonal_order=(0, 0, 0)` y `m=1`) y
  `order=None, seasonal_order=None` (estacional con `m`). Cualquier otra mezcla de `None` y
  tupla lanza `ValueError` al crear el estimador o en `set_params`, con un mensaje que dice
  qué escribir. Los resultados de las dos formas admitidas no cambian (el cambio solo añade
  la comprobación). Con tests, nota de versión y aviso en "Before upgrading".
- **Falta**: que lo revise Joaquín. El 2026-12-10 se retiró de la rama junto con el arreglo
  de `Ets` y se recuperó el mismo día, tras la evaluación de abajo: de `Arima` no había
  ninguna evaluación escrita (la del 2026-12-01 es solo de `Ets`, BUG-ets-freeze-params).
- **Lo que se pierde**: fijar `d` o `D` a un valor concreto en la selección automática con
  la tupla del otro argumento, forma que ninguna guía, skill ni test usaba. Fijarlos a 0
  sigue siendo posible con `max_d=0`, `max_D=0` o `stationary=True`. Si hace falta fijar
  otro valor, la vía explícita son argumentos `d` y `D` como los de R, pmdarima y
  statsforecast (sin hacer; `auto_arima` ya los tiene).

## Qué hace `0.28.x` sin el cambio

`fit` llama a `auto_arima` si `order` o `seasonal_order` es `None`, y le pasa
`d = order[1]` y `D = seasonal_order[1]` del argumento que no es `None`. De esa tupla solo
se usa la diferenciación: sus órdenes AR y MA se buscan igualmente, sin aviso. Comprobado
el 2026-12-10 con una serie mensual sintética de 240 valores (tendencia, estacionalidad de
periodo 12 y ruido; skforecast 0.28.0, numpy 2.5.5, pandas 3.1.2):

| Llamada | Modelo ajustado en `0.28.x` | Con el cambio |
|---|---|---|
| `Arima(order=None, seasonal_order=None, m=12)` | `(1,0,0)(1,1,2)[12]` | Igual |
| `Arima(order=None)` | `(4,1,1)` | Igual |
| `Arima(order=None, m=12)` | `(2,1,0)(1,0,0)[12]`: `D=0` fijo | `ValueError` |
| `Arima(order=None, seasonal_order=(2,1,2), m=12)` | `(1,0,0)(1,1,2)[12]`: `P` y `Q` no se respetan | `ValueError` |
| `Arima(order=(3,0,2), seasonal_order=None, m=12)` | `(1,0,0)(1,1,2)[12]`: `p` y `q` no se respetan | `ValueError` |
| `Arima(seasonal_order=None, m=12)` | `(1,0,0)(1,1,2)[12]`: `d=0` fijo por el `order` por defecto, `(1,0,0)` | `ValueError` |
| `Arima(order=None, m=12, seasonal=False)` | `(4,1,1)` | `ValueError`; se escribe `order=None, seasonal_order=None, m=12, seasonal=False` |

`grid_search_stats` con `param_grid={"order": [(0,1,0), (1,1,1), (3,1,2)]}` sobre un
forecaster creado con `Arima(order=None, seasonal_order=None, m=12)`: en `0.28.x` devuelve
los tres candidatos con el mismo error (2,311391), porque cada uno vuelve a lanzar la
selección automática con `d=1` fijo. Con el cambio, los tres candidatos se descartan con el
`ValueError` (resultado vacío), y con `seasonal_order` también en la rejilla la búsqueda
funciona.

## Medida en las series del estudio del selector (2026-12-10)

Los 9 casos mensuales y trimestrales de una serie de `benchmarks/forecaster_finder/` (8
datasets), con los bloques del estudio, `backtesting_stats` con `refit=True` y
`freeze_params=True`. Cociente del MAE de cada forma entre el de la selección completa
(`order=None, seasonal_order=None, m`); mayor que 1 es peor. skforecast 0.28.0, Python
3.14.3, numpy 2.5.5, pandas 3.1.2.

| Caso | `m` | Selección completa | `order=None, m` | Cociente | `order=None` (`m=1`) | Cociente |
|---|---|---|---|---|---|---|
| `h2o_monthly` | 12 | `(2,0,2)(2,1,0)` | `(1,1,1)(0,0,2)` | 1,313 | `(1,1,2)` | 2,722 |
| `fuel_gasoline_monthly` | 12 | `(0,1,2)(0,1,1)` | `(1,1,0)(1,0,0)` | 0,683 | `(2,1,1)` | 1,816 |
| `expenditures_australia_monthly` | 12 | `(0,1,2)(0,1,1)` | `(2,1,0)(1,0,0)` | 1,269 | `(1,1,2)` | 2,209 |
| `air_passengers_monthly` | 12 | `(1,1,0)(0,1,0)` | `(0,1,0)(0,0,2)` | 1,351 | `(3,1,3)` | 1,741 |
| `elnino_monthly` | 12 | `(2,0,1)(2,1,1)` | `(3,0,0)(1,0,0)` | 1,149 | `(2,0,4)` | 0,961 |
| `macro_unemp_quarterly` | 4 | `(2,1,1)(1,0,2)` | `(2,1,1)(1,0,2)` | 1,000 | `(2,1,0)` | 1,052 |
| `macro_realcons_quarterly` | 4 | `(0,2,1)` | `(0,2,1)` | 1,000 | `(0,2,1)` | 1,000 |
| `tourism_total_quarterly` | 4 | `(2,1,0)(2,1,0)` | `(1,0,1)(2,0,0)` | 2,763 | `(0,0,5)` | 6,567 |
| `h2o_exog_monthly` | 12 | `(0,0,3)(0,1,2)` | `(2,1,1)(0,0,2)` | 1,416 | `(1,1,2)` | 2,870 |

`Arima(order=None, m=...)` da más error que la selección completa en 6 de los 9 casos, lo
mismo en 2 y menos en 1; mediana del cociente, 1,27. Los modelos son los seleccionados con
los datos anteriores al primer bloque. La medida de la rama del 2026-11-28 (5 de 8
datasets, mediana 1,35) contaba por dataset. El script no está versionado: repite los casos
de `cases.py` y `cases_d4.py` con `season` 4 o 12 y una sola serie.

## Comprobaciones del cambio (2026-12-10)

- `0.28.x` (`83b1b01a2`) con solo el cambio de `Arima`: `tests_arima`,
  `tests_forecaster_stats`, `test_backtesting_stats.py`, `test_grid_search_stats.py` y
  `test_random_search_stats.py`, 424 passed. Ningún test que ya existía tuvo que cambiar.
- Ninguna guía, skill, test ni script de `benchmarks/` de `0.28.x` usa una forma que ahora
  dé error: todas las selecciones automáticas son `order=None, seasonal_order=None`.
- `backtesting_stats` con `freeze_params=True`, `clone` y
  `set_params(order=..., seasonal_order=...)` (los dos a la vez) funcionan igual.
- Pasar de automático a manual con `set_params(order=(1,1,1))` solo da `ValueError`: hay
  que pasar también `seasonal_order`.
- La comprobación está en `__init__` y en `set_params`, no en `fit`: un forecaster guardado
  con una forma mezclada se carga y se ajusta como antes.
