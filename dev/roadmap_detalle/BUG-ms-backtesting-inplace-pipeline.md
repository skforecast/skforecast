# BUG-ms-backtesting-inplace-pipeline

Detalle de la fila BUG-ms-backtesting-inplace-pipeline de [`dev/ROADMAP.md`](../ROADMAP.md)
(sección 5). La prioridad, lo que requiere y el orden están en la fila. Este fichero se
borra con la PR que cierre la fila.

## Estado vigente (2026-11-30)

- **Causa**: los bucles de predicción de `ForecasterRecursiveMultiSeries`
  (`_recursive_predict` y `_recursive_predict_bootstrapping`) crean la matriz una vez y
  escriben las columnas de la codificación de la serie solo antes del primer paso; el resto
  de columnas se reescribe en cada paso. Un transformador que escribe en su entrada vuelve a
  escalar esas columnas en cada paso.
- **Alcance**: no es solo el backtesting sin intervalos.
  - En el backtesting sin intervalos, `_probabilistic_mode=False` salta la comprobación de
    `_check_in_place_fit`, porque la matriz de entrenamiento no se reutiliza.
  - Con `fit` y `predict` (o `predict_bootstrapping`) directos pasa también cuando la
    matriz de entrenamiento tiene tipos mezclados: una exógena entera o booleana, o
    `encoding='ordinal_category'`. scikit-learn copia ese DataFrame en `fit`, así que `fit`
    no modifica la matriz y no hay nada que detectar; es `predict`, que pasa una matriz
    float, la que el transformador modifica. Con una matriz de un único tipo, `fit` da el
    error de `_check_in_place_fit`.
- **Medido** (2026-11-30, `0.28.x` en `4e408d285`, pandas 2.3.3 y 3.1.1 con el mismo
  resultado; 3 series normales de 80 días, `lags=3`, 4 pasos, `LinearRegression` como
  estimador final; diferencia máxima frente a `copy=True`):
  - `fit` y `predict` directos, con una exógena de enteros de 0 a 4: 21,3 con
    `'ordinal'` y 39,5 con `'onehot'`. Sin exógena, 21,4 con `'ordinal_category'`. Una
    revisión independiente del mismo día (Claude, sin documento guardado) obtuvo los
    mismos valores en la 0.27.0 instalada y en `0.28.x`: no es una regresión.
  - Backtesting sin intervalos (`refit=False`), con el script de "Documentos": 21,1 con
    `'ordinal'`, 39,0 con `'onehot'` y nada con `None`. Con LightGBM, ninguna diferencia
    con esos datos. Con CatBoost, 5,8 con `'ordinal'` (antes de #1551,
    `ValueError: assignment destination is read-only`). Igual en la 0.27.0.
  - Búsquedas (la misma revisión, Ridge, `'ordinal'`):
    `grid_search_forecaster_multiseries` con `return_best=True` da el error de
    `_check_in_place_fit` en el ajuste final; con `return_best=False` devuelve un MAE de
    6,50 y 7,68 en lugar de 0,92.
- **Coste de reescribir la codificación en cada paso** (asignación aislada frente al
  producto de la matriz por los coeficientes, que es lo que hace una predicción lineal;
  mínimo de 7 repeticiones, numpy 2.5.5, este portátil): con `'onehot'`, 100 series y 250
  réplicas, 3,9 ms por paso frente a 0,26 ms; con `'onehot'` y 1000 series, 0,59 ms frente
  a 0,16 ms; con `'ordinal'`, de 0,5 a 3,5 µs. La revisión independiente midió sobre
  `predict` completos, sin repetir: +112 % en `predict_bootstrapping` (Ridge, 100 series,
  `'onehot'`, `n_boot=250`), de +21 % a +36 % en `predict` con 500 series y `'onehot'`, y
  dentro del ruido con `'ordinal'`.
- **Arreglo propuesto** (propuesta, por valorar): dejar la asignación antes del bucle,
  comparar una vez el bloque de la codificación tras el primer paso
  (`np.array_equal(..., equal_nan=True)`) y reescribirlo en cada paso solo si ha cambiado,
  en los dos bucles. Quien no usa un transformador que escriba en su entrada paga una
  comparación por llamada (8,2 ms en el caso de 3,9 ms por paso), no una asignación por
  paso. La revisión lo probó con un parche en memoria, que no se guardó: 36 casos con
  pandas 3.1.1, iguales a `copy=True`, con un coste de +6 % a +9 % en su peor caso.
- **Alternativa descartada** (propuesta, por valorar): dar un error al detectar el cambio.
  Convierte en error casos en los que la salida correcta es barata, y el mensaje de
  `_check_in_place_fit` habla de `fit` y de los residuos.
- **Tests, si se retoma**: en los de los bucles (`test_recursive_predict.py` y
  `test_recursive_predict_bootstrapping.py`), con `'ordinal_category'` y una exógena
  entera; un test solo de backtesting no cubre el caso de `fit` y `predict` directos.
- **Decidido** (Joaquín, 2026-11-30): P4 y fuera de la 0.28.0. El caso es muy raro: hace
  falta un transformador con `copy=False`, que no es el valor por defecto de ninguno de
  scikit-learn, y el arreglo simple empeora el rendimiento.
- **Relacionado, de ISSUE-1506**: el issue atribuye a `fit` las predicciones erróneas de
  `ForecasterDirect`, pero con su propio ejemplo vienen de `predict`. Al predecir sin
  exógenas ni calendario, `ForecasterDirect` y `ForecasterDirectMultiVariate` entregan la
  misma matriz a los estimadores de todos los pasos (`Xs = [X_autoreg] * len(Xs_steps)`).
  Con el ejemplo del issue (`Ridge`, 200 días, `steps=3`, `lags=3`; 2026-11-30):
  - `ForecasterDirect`: con `copy=False` en `fit` y `copy=True` en `predict`, las
    predicciones son las correctas (59,479, 59,412, 59,314); con `copy=True` en `fit` y
    `copy=False` en `predict`, las erróneas del issue (59,479, 3,921, -8,682).
  - `ForecasterDirectMultiVariate` (con una segunda serie, `0.5 * y + 3`): contribuyen los
    dos caminos (paso 2: 59,442 correcto, 58,486 con solo `fit` y 59,943 con solo
    `predict`).

  Propuesta, por valorar: que ISSUE-1506 cubra también `predict` de los dos Direct;
  arreglar solo `fit` no cambiaría el ejemplo del issue en `ForecasterDirect`.
- **Sin comprobar**: los porcentajes de la revisión independiente y su parche.
- **Documentos**: `dev/categorical_review/repro/ms_inplace_pipeline_backtesting.py` (el
  backtesting; su bloque final de `fit` y `predict` directos solo cubre el caso de un único
  tipo, que da el error); `/code-review` de BUG-predict-readonly-wrapped-catboost (#1551,
  2026-11-28).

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
