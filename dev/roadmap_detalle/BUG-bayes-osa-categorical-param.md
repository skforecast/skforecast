# BUG-bayes-osa-categorical-param

Detalle de la fila BUG-bayes-osa-categorical-param de [`dev/ROADMAP.md`](../ROADMAP.md)
(sección 5). La prioridad, lo que requiere y el orden están en la fila. Este fichero se
borra con la PR que cierre la fila.

## Estado vigente (2026-12-16)

- **Mecanismo**: la división one-step-ahead se cachea por lags junto con los parámetros
  categóricos del estimador que hay en ese momento (`feature_types` y `enable_categorical`
  de XGBoost, `categorical_features` de HistGradientBoosting), es decir, los del primer
  trial de esos lags. Cada trial aplica sus parámetros con `set_params` y después
  restaura los cacheados (`_restore_estimator_categorical_set_params`), siempre.
- **Cuándo da un resultado erróneo**: con un forecaster con `categorical_features=None`
  (la división no configura nada) y un `search_space` que incluye uno de esos parámetros.
  Todos los trials de unos mismos lags se evalúan con el valor del primero, sin aviso,
  mientras la tabla de resultados muestra el valor de cada trial. Con el valor por
  defecto (`categorical_features='auto'`) no pasa: el forecaster pone él mismo esos
  parámetros, también en el `fit` final.
- **Reproducido el 2026-12-16** en `0.28.x` (Python 3.13.18, pandas 3.1.1, scikit-learn
  1.9.1), con los datos de los tests de #1614 (`y_cat_effect` y la columna de
  `exog_cat_effect` como códigos float), HistGradientBoosting y 8 trials que eligen
  `categorical_features` entre `None` y la columna de la exog. MAE de un paso obtenido /
  correcto (el de `backtesting_forecaster` con `steps=1` y `refit=False`), para `None` y
  para la columna:

  | Forecaster | Obtenido | Correcto |
  |---|---|---|
  | `ForecasterRecursive` | 0,8022 / 0,8022 | 0,8022 / 1,8827 |
  | `ForecasterDirect` | 0,8022 / 0,8022 | 0,8022 / 1,8827 |
  | `ForecasterDirectMultiVariate` | 2,1040 / 2,1040 | 2,1040 / 1,7525 |

  Con `ForecasterDirectMultiVariate`, la mejor opción (la columna como categórica) no
  puede ganar. Sin comprobar: XGBoost (`feature_types`), `ForecasterRecursiveMultiSeries`
  y pandas 2.3. Script no versionado.
- **Arreglo propuesto**: el mismo que #1614 hizo en los bucles de rejilla: restaurar solo
  cuando el forecaster tiene `categorical_features` distinto de `None`, en las funciones
  objetivo de `bayesian_search_forecaster` y `bayesian_search_forecaster_multiseries`
  (`_search.py`, busca `_restore_estimator_categorical_set_params`), con un test por
  búsqueda como los de #1614 (`..._categorical_params_of_estimator_in_param_grid`). Al
  probar con un estimador propio hay que usar la clase original: con una subclase
  definida en un script, `_get_estimator_categorical_set_params` no la reconoce y no
  restaura nada.
- **Prioridad**: P2 propuesta, por valorar (resultado erróneo sin aviso en una
  configuración poco habitual); antes era P4 por no estar reproducido.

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
