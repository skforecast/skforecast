# BUG-categorical-config-spurious-warning

Detalle de la fila BUG-categorical-config-spurious-warning de [`dev/ROADMAP.md`](../ROADMAP.md)
(sección 5). La prioridad, lo que requiere y el orden están en la fila. Este fichero se
borra con la PR que cierre la fila.

## Estado vigente (2026-12-16)

- **Qué pasa**: con XGBoost o HistGradientBoosting y una exog categórica,
  `configure_estimator_categorical_features` (`skforecast/utils/utils.py`) pone la
  configuración categórica del estimador con `set_params` y, si el estimador ya tenía
  una, emite un `IgnoredArgumentWarning` con los valores anteriores, por ejemplo: "The
  estimator's `feature_types` and `enable_categorical` parameters have been set to
  handle categorical features. Previous values: feature_types=['q', 'q', 'c'],
  enable_categorical=True." El aviso está pensado para cuando el usuario fijó esos
  parámetros, pero también sale cuando los puso skforecast en un ajuste anterior del
  mismo forecaster: el usuario recibe un aviso sobre valores que nunca escribió.
- **Las métricas y las predicciones no cambian**: solo es un aviso que confunde.
- **Medido el 2026-12-16** en `0.28.x` con #1614 fusionada (Python 3.13.18, pandas 3.1.1,
  scikit-learn 1.9.1, xgboost 3.4.1), con los datos de los tests de #1614 (`y_cat_effect`,
  `exog_cat_effect`, `lags=3`, `initial_train_size=40`). Número de
  `IgnoredArgumentWarning` (iguales con HGB y con XGBoost):

  | Llamada | `ForecasterRecursive` | `ForecasterDirect` |
  |---|---|---|
  | Dos `fit` seguidos del mismo forecaster | 3 | 2 |
  | `backtesting_forecaster` con `refit=True` (20 folds) | 19 | 0 |
  | Rejilla con `OneStepAheadFold` y un valor de lags | 0 | 0 |
  | Rejilla con `OneStepAheadFold` y dos valores de lags | 1 | 1 |
  | Rejilla con `TimeSeriesFold` y dos valores de lags | 0 | 0 |
  | Bayesiana con `OneStepAheadFold` y dos valores de lags | 1 | 0 |

  En `ForecasterDirect`, el de la rejilla con varios lags es nuevo con #1614 (la
  configuración restaurada sigue en el estimador cuando la división del siguiente valor
  de lags la vuelve a poner); en `ForecasterRecursive` ya salía antes. Sin comprobar: por
  qué el backtesting con refit de `ForecasterDirect` y la rejilla con `TimeSeriesFold` no
  avisan, los forecasters multiserie y pandas 2.3. Script no versionado.
- **Arreglo, por decidir**: distinguir los valores que puso skforecast de los del usuario.
  Una opción: guardar en el forecaster lo que configuró y avisar solo si el estimador
  tiene otro valor (lo cambió el usuario). Otra: tomar como referencia los parámetros del
  estimador al crear el forecaster. Ninguna está probada; hay que mantener el aviso
  cuando el usuario sí fijó esos parámetros (hay tests que lo comprueban).
- **De dónde sale**: hallazgo F2 de la revisión independiente de #1614 (2026-12-16).
