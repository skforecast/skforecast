# MAINT-ms-fit-numpy-estimator

Detalle de la fila MAINT-ms-fit-numpy-estimator de [`dev/ROADMAP.md`](../ROADMAP.md)
(sección 5). La prioridad, lo que requiere y el orden están en la fila. Este fichero se
borra con la PR que cierre la fila.

## Estado vigente (2026-12-01)

- **Para qué**: quita de raíz la diferencia entre lo que el estimador ve en `fit` y en
  `predict`, y arregla fallos visibles de `fit` que el arreglo con pandas (#1548) no toca:
  exog de dtype pyarrow con LightGBM; nombres de series (con `onehot`) o de exog con `[`,
  `]`, `<` en LightGBM y XGBoost; CatBoost con `None` y `ordinal_category`; y CatBoost
  dentro de un `TransformedTargetRegressor` o de un `Pipeline` con `ordinal_category`, que
  da un `CatBoostError` por el dtype `category` de `_level_skforecast`.
- **Caso de aceptación**: ese último. En la rejilla del 2026-11-25, con el prototipo con
  numpy, esos 48 casos (de 480) pasaban el `fit` y quedaban en el `read-only` que arregló
  #1551; no se ha repetido después. Si esta fila se descarta, ese caso necesita una fila
  propia, P4.
- **Regla de las dos puertas (propuesta, por confirmar)**: `categorical_features` del
  forecaster no se toca; con `None`, skforecast no interpreta ni completa la configuración
  del usuario. (1) No fusionar el nivel de `ordinal_category` con la configuración propia
  del usuario: sin ella, el forecaster configura solo el nivel; con ella, error que remite a
  `categorical_features=[...]`. (2) Traducir nombres a posiciones solo en `fit_kwargs`; lo
  que está en el objeto estimador va por posición. (3) Quitar los alias y formatos de texto
  de LightGBM en el constructor.
- **Estado del código**: implementado sin esas restricciones en la rama
  `fix/ms-fit-numpy-estimator` (2026-11-26), sin fusionar, con `verify` en verde el
  2026-11-27. No es fusionar esa rama: #1548 toca los mismos tres puntos (`fit`,
  `set_in_sample_residuals` y la división one-step-ahead) y las restricciones reescriben la
  configuración de categóricas (unas 280 de las 742 líneas añadidas y unos 66 casos de test,
  estimación de un revisor sobre el diff). Se reutilizan la conversión a numpy, la
  comprobación in situ con arrays, el paso de nombres en `model_selection` y los tests de
  comportamiento.
- **Qué hay en la rama** (en `origin`, cabeza `ed6b152ee`; el 2026-12-01 va 75 commits por
  detrás de `origin/0.28.x`). El código está en `082cf9c52` (22 ficheros de `skforecast/`):
  en `utils/utils.py`, `_train_matrix_to_numpy`, `_train_matrix_to_estimator_input` y
  `_resolve_user_categorical_config`, y `_copy_rows_to_check` y `_check_in_place_fit`
  aceptan arrays; en multiserie, `fit`, `set_in_sample_residuals`,
  `_train_test_split_one_step_ahead` (devuelve las matrices ya convertidas y los nombres) y
  `_get_fit_config` con el `DataTypeWarning`; en `model_selection/_utils.py` y `_search.py`,
  las métricas one-step-ahead de multiserie y el desempaquetado de la división. Tests nuevos:
  `test_resolve_user_categorical_config.py` y `test_train_matrix_to_estimator_input.py`. La
  nota de versión, la guía de categóricas, el skill `feature-engineering` y `llms-base.txt`
  están escritos para el camino numpy, sin los enlaces a la PR (5 entradas).
- **Verificación de la rama** (2026-11-27, antes de #1548): tests afectados (`tests_search` y
  `tests_utils` de `model_selection`, multiserie, `utils` y los `test_create_train_X_y.py` de
  cuatro forecasters), 3424 passed con pandas 2.3.3, y 3421 passed y 3 skipped con pandas
  3.1.1; contexto IA, `page_meta` y el `--check` del notebook de categóricas en verde. Sin
  suite completa.
- **A decidir y documentar**: (a) dejan de funcionar los parámetros del estimador que
  nombran columnas y no son categóricos (`monotonic_cst` de HistGradientBoosting,
  `monotone_constraints` e `interaction_constraints` de XGBoost), que hoy funcionan en
  multiserie y fallan en `ForecasterRecursive` (reproducido el 2026-11-27 con
  `repro/ms_byname_params.py`; no estaba en la nota de versión de la rama); (b) un boosting
  dentro de `TransformedTargetRegressor` o de un `Pipeline` con `ordinal_category` recibe el
  nivel como numérico, también con `'auto'`; (c) el estimador pierde `feature_names_in_` y
  sus nombres propios; (d) la comprobación de modificación in situ pasa a saltar con dtypes
  mezclados (`LinearRegression(copy_X=False)` con una exog entera); (e) con la restricción
  (2), `HistGradientBoostingRegressor(categorical_features=['col'])` por nombre con `None`,
  que hoy funciona, pasa a dar error.
- **Deducido del código, sin probar**: con (1) y (2) debería desaparecer el bloque que fija
  y restaura parámetros del estimador alrededor de `fit`.
- **Sin comprobar por nadie**: versiones mínimas de XGBoost, LightGBM y CatBoost, Linux y
  macOS, GPU, la suite completa, las búsquedas en paralelo con el bloque que fija y
  restaura, y los forecasters guardados con una versión anterior.
- **Fuera de esta fila**: construir toda la matriz en el bloque float
  (PERF-ms-xgboost-mixed-copy).
- **Diseño anterior con numpy**: D-NP2 = (a'), sus ocho puntos, el prototipo del 2026-11-20,
  la rejilla de 480 casos del 2026-11-25 y las notas de las revisiones estaban en la fila
  BUG-ms-fit-dataframe-categorical, retirada al fusionar #1548. Se lee con `git show
  c5340253d:dev/ROADMAP.md`.
- **Documentos que citaba la fila**: `dev/handoff_ms_fit_categorical.md` (borrado; se lee
  con `git show 409a263f4:dev/handoff_ms_fit_categorical.md`: su sección 2 explica por qué
  se separó el arreglo con pandas, y sus secciones 3 y 5, la rama y su verificación);
  `dev/categorical_review/ms_fit_numpy/`;
  `dev/categorical_review/repro/ms_byname_params.py`.

## Registro literal

Texto que tenía la fila el 2026-11-29, sin cambios, partido en párrafos. Es un registro
acumulado: lo posterior corrige a lo anterior y, si difiere de "Estado vigente", vale
"Estado vigente".

### Qué

Que el estimador de `ForecasterRecursiveMultiSeries` reciba en `fit` un array numpy float64
con los mismos valores que en `predict`, como en los demás forecasters, en lugar de un
DataFrame. Es la segunda parte de BUG-ms-fit-dataframe-categorical (separada el 2026-11-27;
la primera, el arreglo con pandas, está hecha: #1548, sección 13): quita de raíz la
diferencia entre lo que el estimador ve en `fit` y en `predict`, y arregla fallos visibles
de `fit` que el arreglo con pandas no toca (exog de dtype pyarrow con LightGBM; nombres de
series, con `onehot`, o de exog con `[`, `]`, `<` en LightGBM y XGBoost; CatBoost con `None`
y `ordinal_category`; y CatBoost dentro de un `TransformedTargetRegressor` o de un
`Pipeline` con `ordinal_category`, que da un `CatBoostError` por el dtype `category` de
`_level_skforecast`: en la rejilla del 2026-11-25, con el prototipo con numpy esos 48 casos,
de 480, pasaban el `fit` y quedaban en el `read-only` que arregló #1551, sin repetir
después; es un caso de aceptación, y si esta fila se descarta necesita una propia, P4).

**Con la gestión de categóricas restringida (regla de las dos puertas, propuesta por
confirmar):** `categorical_features` del forecaster no se toca; con `None`, skforecast no
interpreta ni completa la configuración del usuario: (1) no fusionar el nivel de
`ordinal_category` con la configuración propia del usuario (sin ella, el forecaster
configura solo el nivel; con ella, error que remite a `categorical_features=[...]`); (2)
traducir nombres a posiciones solo en `fit_kwargs`, y lo que está en el objeto estimador va
por posición; (3) quitar los alias y formatos de texto de LightGBM en el constructor

### Estado

Implementado sin las restricciones en la rama `fix/ms-fit-numpy-estimator` (2026-11-26), sin
fusionar, con `verify` en verde el 2026-11-27. No es fusionar esa rama: el arreglo con
pandas toca los mismos tres puntos (`fit`, `set_in_sample_residuals`, la división
one-step-ahead) y las restricciones reescriben la configuración de categóricas (unas 280 de
las 742 líneas añadidas y unos 66 casos de test, estimación de un revisor sobre el diff); se
reutilizan la conversión a numpy, la comprobación in situ con arrays, el paso de nombres en
`model_selection` y los tests de comportamiento.

**A decidir y documentar:** (a) dejan de funcionar los parámetros del estimador que nombran
columnas y no son categóricos (`monotonic_cst` de HistGradientBoosting,
`monotone_constraints` e `interaction_constraints` de XGBoost), que hoy funcionan en
multiserie y fallan en `ForecasterRecursive` (reproducido el 2026-11-27 con
`repro/ms_byname_params.py`; no estaba en la nota de versión de la rama); (b) un boosting
dentro de `TransformedTargetRegressor` o de un `Pipeline` con `ordinal_category` recibe el
nivel como numérico, también con `'auto'`; (c) el estimador pierde `feature_names_in_` y sus
nombres propios; (d) la comprobación de modificación in situ pasa a saltar con dtypes
mezclados (`LinearRegression(copy_X=False)` con una exog entera); (e) con la restricción
(2), `HistGradientBoostingRegressor(categorical_features=['col'])` por nombre con `None`,
que hoy funciona, pasa a dar error.

Con (1) y (2) debería desaparecer el bloque que fija y restaura parámetros del estimador
alrededor de `fit` (deducido del código, sin probar). Fuera de esta fila: construir toda la
matriz en el bloque float (PERF-ms-xgboost-mixed-copy). Sin comprobar por nadie: versiones
mínimas de XGBoost, LightGBM y CatBoost, Linux y macOS, GPU, la suite completa, las
búsquedas en paralelo con el bloque que fija y restaura, y los forecasters guardados con una
versión anterior.

El diseño anterior con numpy (D-NP2 = (a'), sus ocho puntos, el prototipo del 2026-11-20, la
rejilla de 480 casos del 2026-11-25 y las notas de las revisiones) estaba en la fila
BUG-ms-fit-dataframe-categorical, retirada al fusionar #1548: se lee en el historial (`git
show c5340253d:dev/ROADMAP.md`)

### Detalle

`dev/handoff_ms_fit_categorical.md`; `dev/categorical_review/ms_fit_numpy/`;
`dev/categorical_review/repro/ms_byname_params.py`
