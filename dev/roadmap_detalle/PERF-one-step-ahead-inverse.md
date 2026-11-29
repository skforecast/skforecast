# PERF-one-step-ahead-inverse

Detalle de la fila PERF-one-step-ahead-inverse de [`dev/ROADMAP.md`](../ROADMAP.md) (sección
5). La prioridad, lo que requiere y el orden están en la fila. Este fichero se borra con la
PR que cierre la fila.

## Estado vigente (2026-11-29)

- **Dónde**: `_predict_and_calculate_metrics_one_step_ahead_multiseries` llama a
  `transformer.inverse_transform(predictions_level[["y_true"]])` y a la de `y_pred`.
- **Motivo 1, rendimiento**: el camino rápido de `StandardScaler` (#1519) evita la
  validación de scikit-learn con un DataFrame.
- **Motivo 2, protección**: hoy no modifica el `y_test` que comparten los candidatos solo
  porque `pd.DataFrame(dict)` y el `groupby` copian. Sin esas copias, con pandas 3 y un
  escalador con `copy=False` lo modificaría (la selección `[["y_true"]]` es una vista CoW y
  scikit-learn la hace escribible), y ningún test lo detecta.
- **Medido** (2026-11-23; Linux, Python 3.12.3, numpy 2.5.5, scikit-learn 1.9.1): una
  llamada con `StandardScaler`, de 1003 a 15 µs con pandas 3 y de 572 a 6 µs con pandas 2.
  `grid_search_forecaster_multiseries` con `OneStepAheadFold`, 200 series de 1000 filas,
  Ridge y 5 candidatos: de 3,7-3,9 a 1,4-1,6 s con pandas 3 y de 2,8-3,2 a 1,4-1,6 s con
  pandas 2, con las mismas métricas. Arrays idénticos bit a bit con `StandardScaler()`,
  `StandardScaler(copy=False)` y un `FunctionTransformer` in situ.
- **Prioridad**: subida de P4 a P3 el 2026-11-23 tras esas medidas. Se había aplazado en
  #1520 porque `transformer_series` es `None` por defecto.
- **Falta**: lo que pide PREP (T4) (`MinMaxScaler`, `Pipeline`, avisos, dtype float32 de
  `y_pred`) y añadir un test con un transformador in situ en esa rama del código.
- **Orden**: antes de PERF-ms-osa-metrics, que quita el `groupby`.
- **Documentos que citaba la fila**: PREP (T4); revisión de #1504 del 2026-11-23 (scripts no
  versionados).

## Registro literal

Texto que tenía la fila el 2026-11-29, sin cambios, partido en párrafos. Es un registro
acumulado: lo posterior corrige a lo anterior y, si difiere de "Estado vigente", vale
"Estado vigente".

### Qué

Inversa del escalador con `transform_numpy` en la validación one-step-ahead multiserie: la
rama de `ForecasterRecursiveMultiSeries` de
`_predict_and_calculate_metrics_one_step_ahead_multiseries` llama a
`transformer.inverse_transform(predictions_level[["y_true"]])` (y a la de `y_pred`) en lugar
de `transform_numpy`, como ya hace la rama de `ForecasterDirectMultiVariate` desde #1504.
Dos motivos: (1) rendimiento, porque el camino rápido de `StandardScaler` (#1519) evita la
validación de scikit-learn con un DataFrame; (2) protección: hoy no modifica el `y_test` que
comparten los candidatos solo porque `pd.DataFrame(dict)` y el `groupby` copian.

Sin esas copias, con pandas 3 y un escalador con `copy=False` lo modificaría (la selección
`[["y_true"]]` es una vista CoW y scikit-learn la hace escribible), y ningún test lo detecta

### Estado

Sin empezar. Subida de P4 (aplazada en #1520 porque `transformer_series` es `None` por
defecto) el 2026-11-23, tras medir (Linux, Python 3.12.3, numpy 2.5.5, scikit-learn 1.9.1):
una llamada con `StandardScaler`, de 1003 a 15 µs con pandas 3 y de 572 a 6 µs con pandas 2;
`grid_search_forecaster_multiseries` con `OneStepAheadFold`, 200 series de 1000 filas, Ridge
y 5 candidatos, de 3,7-3,9 a 1,4-1,6 s con pandas 3 y de 2,8-3,2 a 1,4-1,6 s con pandas 2,
con las mismas métricas; arrays idénticos bit a bit con `StandardScaler()`,
`StandardScaler(copy=False)` y un `FunctionTransformer` in situ.

Sin las copias de aguas arriba, `y_test` cambia con pandas 3 y `StandardScaler(copy=False)`.
Falta lo que pide PREP (T4) (`MinMaxScaler`, `Pipeline`, avisos, dtype float32 de `y_pred`)
y añadir un test con un transformador in situ en esta rama. Antes de PERF-ms-osa-metrics,
que quita el `groupby`

### Detalle

PREP (T4); revisión de #1504 del 2026-11-23 (scripts no versionados)
