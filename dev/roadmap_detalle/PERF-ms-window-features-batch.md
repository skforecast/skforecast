# PERF-ms-window-features-batch

Detalle de la fila PERF-ms-window-features-batch de [`dev/ROADMAP.md`](../ROADMAP.md)
(sección 5). La prioridad, lo que requiere y el orden están en la fila. Este fichero se
borra con la PR que cierre la fila.

## Estado vigente (2026-11-29)

- **Coste actual**: cada llamada crea una Series de pandas, un `rolling` por ventana, un
  `pd.concat` y un DataFrame.
- **Medido** (2026-11-28; pandas 3.1.1, `create_train_X_y`, Ridge, lags 1 a 14, 21 y 28, y
  `RollingFeatures` con 6 estadísticos, los de py61): con 5000 series de 300 días, 4,04 s,
  de los que 3,20 s (79 %) son `_create_window_features` (0,46 s sin window features); con
  500 series de 1000 días, 0,46 s, el 76 %.
- **Propuesta**: un método opcional de `RollingFeatures` (y de
  `RollingFeaturesClassification`) que reciba los valores de todas las series concatenados y
  los límites de cada una, y devuelva el bloque numpy completo, con `min_periods`, los NaN y
  `fillna` por serie (`'mean'` y `'median'` se calculan dentro de cada serie). Las window
  features propias siguen por el camino actual. Tests de equivalencia frente a
  `transform_batch` por serie.
- **Quién lo nota**: los paneles grandes (py61, M5, unas 30 000 series, usa estas window
  features) y las búsquedas y el backtesting con refit, que crean la matriz en cada ajuste.
- **Cota, no prototipo**: un `rolling` sobre el DataFrame ancho calcula las 6 window
  features de las 5000 series en 0,84 s, sin series de distinta longitud ni `fillna` por
  serie.
- **Relación**: para `RollingFeatures`, hace innecesario el punto (2) de
  PERF-ms-train-pandas3 (cadena C7).
- **Documentos que citaba la fila**: `dev/train_matrices_review/`
  (`window_features_share.py`, `ms_fit_breakdown.py`).

## Registro literal

Texto que tenía la fila el 2026-11-29, sin cambios, partido en párrafos. Es un registro
acumulado: lo posterior corrige a lo anterior y, si difiere de "Estado vigente", vale
"Estado vigente".

### Qué

Window features de `ForecasterRecursiveMultiSeries` calculadas para todas las series a la
vez. Hoy `_assemble_train_X_y` llama a `transform_batch` serie a serie, y cada llamada crea
una Series de pandas, un `rolling` por ventana, un `pd.concat` y un DataFrame: un coste fijo
de unos 0,6 ms por serie que domina con muchas series cortas. Medido el 2026-11-28 (pandas
3.1.1, `create_train_X_y`, Ridge, lags 1 a 14, 21 y 28, y `RollingFeatures` con 6
estadísticos, los de py61): con 5000 series de 300 días, 4,04 s, de los que 3,20 s (79 %)
son `_create_window_features` (0,46 s sin window features); con 500 series de 1000 días,
0,46 s, el 76 %.

Propuesta: un método opcional de `RollingFeatures` (y de `RollingFeaturesClassification`)
que reciba los valores de todas las series concatenados y los límites de cada una, y
devuelva el bloque numpy completo, con `min_periods`, los NaN y `fillna` por serie (`'mean'`
y `'median'` se calculan dentro de cada serie). Las window features propias siguen por el
camino actual. Tests de equivalencia frente a `transform_batch` por serie. Lo notan sobre
todo los paneles grandes (py61, M5, unas 30 000 series, usa estas window features) y las
búsquedas y el backtesting con refit, que crean la matriz en cada ajuste

### Estado

Medido; sin prototipo (solo una cota: un `rolling` sobre el DataFrame ancho calcula las 6
window features de las 5000 series en 0,84 s, sin series de distinta longitud ni `fillna`
por serie). Para `RollingFeatures`, hace innecesario el punto (2) de PERF-ms-train-pandas3
(C7)

### Detalle

`dev/train_matrices_review/` (`window_features_share.py`, `ms_fit_breakdown.py`)
