# BUG-ms-backtesting-inplace-pipeline

Detalle de la fila BUG-ms-backtesting-inplace-pipeline de [`dev/ROADMAP.md`](../ROADMAP.md)
(sección 5). La prioridad, lo que requiere y el orden están en la fila. Este fichero se
borra con la PR que cierre la fila.

## Estado vigente (2026-11-29)

- **Causa**: los bucles de predicción de `ForecasterRecursiveMultiSeries`
  (`_recursive_predict` y `_recursive_predict_bootstrapping`) crean la matriz una vez y
  escriben las columnas de la codificación de la serie solo antes del primer paso; el resto
  de columnas se reescribe en cada paso. Un transformador que escribe en su entrada vuelve a
  escalar esas columnas en cada paso.
- **Por qué solo en el backtesting sin intervalos**: con `fit` y `predict` directos, `fit`
  da el error de `_check_in_place_fit`. El backtesting sin intervalos pone
  `_probabilistic_mode=False` y esa comprobación se salta, porque la matriz de entrenamiento
  no se reutiliza. Misma familia que ISSUE-1506 (el estimador que modifica su entrada en
  `fit`, en los demás forecasters).
- **Arreglos posibles, por valorar**: reescribir las columnas de la codificación en cada
  paso (una asignación por paso), o comprobar tras la primera predicción que no han cambiado
  y dar el error de `_check_in_place_fit`.
- **Medido** (2026-11-28, pandas 2.3.3; 3 series, `lags=3`, `steps=4`, `refit=False`): con
  `LinearRegression` como estimador final, las predicciones difieren de las de `copy=True`
  hasta 21,1 con `encoding='ordinal'` y 39,0 con `'onehot'`, y nada con `None`; igual en la
  0.27.0 y en `0.28.x`. Con LightGBM, ninguna diferencia con esos datos.
- **Con CatBoost**: antes de #1551, `ValueError: assignment destination is read-only` en las
  tres codificaciones (también en la 0.27.0). Con #1551, diferencias de hasta 5,8 con
  `'ordinal'` (el MAE de las tres series pasa de 0,91, 0,60 y 1,09 a 0,91, 1,64 y 3,04) y
  ninguna con `'onehot'` y `None`.
- **Decidido** (Joaquín, 2026-11-29): P2, no bloquea la 0.28.0; se hace si hay una hora. El
  caso es muy raro: tienen que coincidir el backtesting multiserie sin intervalos, un
  `Pipeline`, un transformador que escriba en su entrada (los escaladores de scikit-learn
  copian por defecto) y la codificación `'ordinal'` u `'onehot'`.
- **Arreglo probable** (lectura de código del 2026-11-29, sin probar): mover dentro del bucle
  de pasos la asignación de `levels_encoded` a las columnas de la codificación, que hoy se
  hace una vez antes del bucle, y añadir un test. Medir que no encarece el bucle, que
  optimizó #1530.
- **Sin comprobar**: las búsquedas de hiperparámetros (mismo camino, deducido) y pandas 3.
- **Documentos que citaba la fila**:
  `dev/categorical_review/repro/ms_inplace_pipeline_backtesting.py`; `/code-review` de
  BUG-predict-readonly-wrapped-catboost (#1551, 2026-11-28).

## Registro literal

Texto que tenía la fila el 2026-11-29, sin cambios, partido en párrafos. Es un registro
acumulado: lo posterior corrige a lo anterior y, si difiere de "Estado vigente", vale
"Estado vigente".

### Qué

`backtesting_forecaster_multiseries` sin intervalos con un `Pipeline` cuyo transformador
escribe en su entrada (`StandardScaler(copy=False)`) da predicciones erróneas sin aviso. Los
bucles de predicción de `ForecasterRecursiveMultiSeries` (`_recursive_predict` y
`_recursive_predict_bootstrapping`) crean la matriz una vez y escriben las columnas de la
codificación de la serie solo antes del primer paso, así que el transformador las vuelve a
escalar en cada paso (el resto de columnas se reescribe en cada paso).

Con `fit` y `predict` directos no ocurre: `fit` da el error de `_check_in_place_fit`; el
backtesting sin intervalos pone `_probabilistic_mode=False` y esa comprobación se salta,
porque la matriz de entrenamiento no se reutiliza. Misma familia que ISSUE-1506 (el
estimador que modifica su entrada en `fit`, en los demás forecasters). Arreglos posibles,
por valorar: reescribir las columnas de la codificación en cada paso (una asignación por
paso), o comprobar tras la primera predicción que no han cambiado y dar el error de
`_check_in_place_fit`

### Estado

Sin empezar; en la selección de la 0.28.0 (2026-11-29). Medido el 2026-11-28 (pandas 2.3.3;
3 series, `lags=3`, `steps=4`, `refit=False`): con `LinearRegression` como estimador final,
las predicciones difieren de las de `copy=True` hasta 21,1 con `encoding='ordinal'` y 39,0
con `'onehot'`, y nada con `None`; igual en la 0.27.0 instalada y en `0.28.x`. Con LightGBM,
ninguna diferencia en los tres (con esos datos). Con CatBoost, la 0.27.0 y `0.28.x` dan
`ValueError: assignment destination is read-only` en los tres; con el arreglo de
BUG-predict-readonly-wrapped-catboost (#1551, sección 13), diferencias de hasta 5,8 con
`'ordinal'` (el MAE de las tres series pasa de 0,91, 0,60 y 1,09 a 0,91, 1,64 y 3,04) y
ninguna con `'onehot'` y `None`.

Decidido el 2026-11-29: antes de publicar la 0.28.0, porque ese arreglo extiende el fallo a
CatBoost. Sin comprobar: las búsquedas de hiperparámetros (mismo camino, deducido) y pandas
3

### Detalle

`dev/categorical_review/repro/ms_inplace_pipeline_backtesting.py`; `/code-review` de
BUG-predict-readonly-wrapped-catboost (#1551, 2026-11-28)
