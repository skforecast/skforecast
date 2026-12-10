# BUG-bayes-osa-categorical-param

Detalle de la fila BUG-bayes-osa-categorical-param de [`dev/ROADMAP.md`](../ROADMAP.md)
(sección 5). La prioridad, lo que requiere y el orden están en la fila. Este fichero se
borra con la PR que cierre la fila.

## Estado vigente (2026-11-29)

- **Mecanismo**: la división se cachea por lags junto con los parámetros categóricos del
  estimador (`feature_types` y `enable_categorical` de XGBoost, `categorical_features` de
  HistGradientBoosting), y en cada trial se restauran después de
  `set_params(sample_params)`.
- **Efecto esperado**: todos los trials con los mismos lags se ajustarían con el valor del
  primero, mientras la tabla de resultados muestra el valor muestreado.
- **Dónde**: `_search.py`, con `_get_estimator_categorical_set_params` y
  `_restore_estimator_categorical_set_params`, en las dos búsquedas bayesianas. #1548 no lo
  cambia.
- **Documentos que citaba la fila**: Sesión del 2026-11-26.

## Registro literal

Texto que tenía la fila el 2026-11-29, sin cambios, partido en párrafos. Es un registro
acumulado: lo posterior corrige a lo anterior y, si difiere de "Estado vigente", vale
"Estado vigente".

### Qué

En la búsqueda bayesiana con `OneStepAheadFold`, la división se cachea por lags junto con
los parámetros categóricos del estimador (`feature_types` y `enable_categorical` de XGBoost,
`categorical_features` de HistGradientBoosting), y en cada trial se restauran después de
`set_params(sample_params)`. Si el `search_space` incluye uno de esos parámetros, el valor
del trial se pisa con el cacheado: todos los trials con los mismos lags se ajustarían con el
valor del primero, mientras la tabla de resultados muestra el valor muestreado

### Estado

Deducido del código el 2026-11-26 (`_search.py`, con `_get_estimator_categorical_set_params`
y `_restore_estimator_categorical_set_params`, en las dos búsquedas bayesianas), sin
ejecutar: reproducirlo antes de arreglarlo. Ya está en `origin/0.28.x`; la PR 1 de
BUG-ms-fit-dataframe-categorical no lo cambia. Caso raro: buscar un parámetro categórico del
estimador

### Detalle

Sesión del 2026-11-26
