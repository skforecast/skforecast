# Roadmap de skforecast

Roadmap único y vivo: todo lo pendiente, con la prioridad de cada elemento y el orden de
trabajo (sección 11). Creado el 2026-11-19 a partir del inventario de `dev/` sobre
`origin/0.28.x` (`3c0711b8a`): el estado de cada elemento se comprobó entonces con `gh`,
`git log` y el código, y los bugs marcados como "reproducido" se ejecutaron contra ese
commit.

## Cómo se usa

- **Una fila por elemento**, con un ID estable. El detalle largo vive en la carpeta o el
  documento que enlaza la columna "Detalle"; aquí va lo necesario para priorizar y empezar.
- **Una fila es una entrada de índice**: las celdas "Qué" y "Estado" suman como mucho 400
  caracteres (qué es, cómo está y qué falta). Lo demás (medidas, variantes probadas, casos,
  lo que está sin comprobar, notas de una sesión) va a `dev/roadmap_detalle/<ID>.md`, que la
  columna "Detalle" enlaza. Ese fichero empieza por "Estado vigente", una lista corta con lo
  que vale hoy, y sigue con el registro de lo anterior.
- **Se escribe en presente**, en la fila y en "Estado vigente": cuando cambia una medida, la
  prioridad o el alcance, se reescribe la frase, no se añade otra detrás, y la parte ya
  hecha de un elemento sale de su fila. El historial está en git
  (`git log -p -- dev/ROADMAP.md`); las fechas se conservan solo en lo que caduca (una
  medida, una comprobación, una propuesta sin valorar).
- **Lo revisa una persona**: el roadmap y sus detalles los escriben sobre todo agentes, pero
  tiene que poder leerlos y comprobarlos alguien que no estuvo en la sesión. Frases
  completas y términos definidos aquí o en el detalle; cada tanda de cambios, legible en un
  diff; mover un texto y resumirlo son pasos distintos, y se dice cuál se ha hecho; y un
  cambio de prioridad, de alcance o un descarte es una propuesta ("propuesta, por valorar")
  hasta que una persona lo acepta.
- **Sin versión objetivo**: cada versión sale con lo que esté hecho al publicarla. Lo que sí
  depende de una publicación (código final, publicar, deprecaciones anunciadas) está en la
  sección 1, con su momento en lugar de nivel.
- **Prioridad**, por el efecto en los usuarios y en sus resultados:
  - `P1`: resultados erróneos sin aviso con una configuración habitual o documentada, y
    regresiones frente a la última versión publicada (estas bloquean la publicación).
  - `P2`: errores visibles en usos plausibles, resultados erróneos en configuraciones poco
    habituales, documentación incorrecta que los usuarios siguen, y ganancias de
    rendimiento grandes, medidas y baratas.
  - `P3`: funcionalidades nuevas, mejoras de rendimiento medianas o sin medir, y
    mantenimiento.
  - `P4`: solo si aparece demanda (nicho, poco valor medido o probable descarte).

  Un requisito hereda el nivel más alto de lo que desbloquea y lo dice: `P1 (por X)`. Lo
  bloqueado por algo externo conserva su nivel y lo dice en "Estado" (`Bloqueado: ...`).
  Subir o bajar algo es cambiar esta celda, no mover texto; dentro de cada tabla, las filas
  van por nivel.
- **Requiere**: los elementos o decisiones (sección 10) sin los que no se puede hacer bien.
  Solo requisitos de verdad: los cambios que conviene hacer seguidos, que comparten tests o
  que no deben ir en paralelo están en las cadenas de la sección 11.
- **Al terminar un elemento**: su fila pasa a "Hecho desde la última versión publicada" con
  el número de la PR. Al publicar una versión, esa sección se vacía (lo publicado queda en
  `docs/releases/releases.md`).
- **Una carpeta de `dev/` existe solo mientras tenga alguna fila abierta aquí.** La PR que
  cierra la última fila borra también la carpeta, y si hace falta citarla después se cita por
  commit.
- Las líneas de código citadas en los documentos de detalle son de su fecha: buscar el
  código por nombre de clase o función.
- Esfuerzo: XS (menos de una hora), S (horas a 1 día, con tests y docs), M (2 a 5 días), L
  (más de una semana).

### Abreviaturas de la columna "Detalle"

Los documentos borrados se leen con `git show <commit>:<ruta>`.

| Abreviatura | Documento |
|---|---|
| R27 §N | `402be62d6:dev/roadmap_0.27.0/roadmap.md`, sección N (borrado) |
| R27-repro/X, R27-verify/X | `402be62d6:dev/roadmap_0.27.0/repro/X`, `402be62d6:dev/roadmap_0.27.0/work/verify/X` (borrados) |
| TRANSP §N | `d24e5b852:dev/roadmap_0.27.0/BUG-search-short-series-transparency.md`, sección N (borrado) |
| SHORT | `d24e5b852:dev/roadmap_0.27.0/BUG-search-short-series.md` (borrado) |
| UTILS §N | `35a8d976d:dev/handoff_utils_pendiente.md`, sección N (borrado); revisión completa en `2377adb24:dev/informe_utils_review.md` |
| R28 | `bdc9ae521:dev/roadmap_0.28.0/roadmap.md` (borrado) |
| P3 §N | `409a263f4:dev/pandas3_migration/INFORME.md`, sección N (borrado); en el mismo commit, el informe final de la migración (`INFORME_0.28_pandas3.md`, DOC-pandas3-report) y el arnés de medida (`harness/`) |
| FAR | `dev/foundation_adapters_review/` |
| NJOBS | `dev/n_jobs_benchmark/REPORT.md` |
| PREP | `dev/preprocessing_speedups/PLAN.md` |
| MSPERF | `30195692f:dev/multiseries_predict_perf/` (borrado; `SEGUIMIENTO.md`, `PLAN.md`, `MEDIDAS.md` con el informe final en §17, y `scripts/`) |
| BTSPEED §N | `dev/backtesting_multiseries_speedups/PLAN.md`, sección N |
| NPREV §N | `dev/pandas_numpy_review/REVISION.md`, sección N (revisión independiente, con dos rondas, de `INFORME.md`, en la misma carpeta; donde difieran vale la revisión) |
| REV28 §N | `dev/review_028/INFORME.md`, sección N (revisión de la 0.28.x frente a la 0.27.x, 2026-11-21); los scripts, en `dev/review_028/repro/` |
| HOL §N | `dev/calendar_holidays/PLAN.md`, sección N (plan de FE-06, 2026-11-24); el prototipo y las comprobaciones del paquete `holidays`, en `dev/calendar_holidays/scripts/` |
| FINDER §N | `1446a64:dev/forecaster_finder/PLAN.md`, sección N (plan completo de desarrollo del selector de forecaster de la documentación: estudio de referencia, correcciones de la skill `choosing-a-forecaster`, diseño y fases; commit de la PR #1550). El `dev/forecaster_finder/PLAN.md` actual solo conserva lo que sigue vivo, con otra numeración; scripts y resultados, en `benchmarks/forecaster_finder/` |
| FINDER-REV HN | `58e09f9:dev/forecaster_finder/REVISION.md` (borrado; commit de la PR #1550), hallazgo HN (revisión independiente del plan y del estudio, 2026-11-27; donde difiera de la versión 1 de `PLAN.md`, vale la revisión) |

### Carpetas de `dev/`

| Carpeta o fichero | Qué es | Se borra cuando |
|---|---|---|
| `ROADMAP.md` | Este documento | Nunca |
| `00_template.ipynb` | Plantilla de notebook de trabajo | Nunca |
| `roadmap_detalle/` | Un fichero `<ID>.md` por cada fila cuyo detalle no cabe en ella (regla "Una fila es una entrada de índice") | Cada fichero, con la PR que cierra su fila |
| `foundation_adapters_review/` | Planes 02 a 10 de alineación de los adaptadores foundation, su evidencia y el triaje del 2026-12-09 (`TRIAJE.md`), que dice qué sigue valiendo de cada plan | Se cierren FOUND-plan-04 a FOUND-plan-10 |
| `n_jobs_benchmark/` | Informe y scripts de medida de `n_jobs` (#1503) | Se cierre PERF-n_jobs-next |
| `preprocessing_speedups/` | Plan y kit de validación de los atajos de preprocesado (en curso) | Se cierren PERF-categorical-codes, STUDY-fit-insample-binning y PERF-one-step-ahead-inverse |
| `backtesting_multiseries_speedups/` | Plan de PERF-backtesting-folds-positions y de la segunda parte de PERF-03, con las medidas y los prototipos de la revisión del 2026-11-19 | Se cierren PERF-backtesting-folds-positions y PERF-03 |
| `pandas_numpy_review/` | Estudio del uso de pandas frente a numpy dentro de los forecasters (`INFORME.md`), su revisión independiente (`REVISION.md`), y los prototipos, scripts y medidas de los dos (2026-11-19); la sección 11 de la revisión prueba la opción (a') de D-NP2 con un parche (2026-11-20) | Se cierren MAINT-ms-fit-numpy-estimator (la parte con numpy de BUG-ms-fit-dataframe-categorical, cuyo arreglo con pandas está hecho: #1548, sección 13) y MAINT-ms-predict-core, y se decida PERF-backtesting-ms-fast-path (el prototipo y su batería son su especificación) |
| `review_028/` | Informe de la revisión de la 0.28.x frente a la 0.27.x (2026-11-21), los scripts mínimos de sus hallazgos y el resumen de los cambios para el equipo (`CAMBIOS_028.md`) | Se cierren BUG-skops-tz-dst, BUG-rnn-old-pickle, BUG-wide-to-long-inferred-freq, BUG-utc-midnight-anchored-freq, BUG-splitter-positional-cuts y BUG-splitter-pandas2-dst-union |
| `calendar_holidays/` | Plan de los festivos en `CalendarFeatures` con el paquete `holidays` (FE-06), con el prototipo de las funciones internas y las comprobaciones del paquete (2026-11-24) | Se implemente o se descarte FE-06 |
| `forecaster_finder/` | Selector de forecaster de la documentación: `PLAN.md`, recortado a lo que sigue vivo (alcance, decisiones, qué queda al publicar y las fases 3 y 4). El plan completo y la revisión independiente (`REVISION.md`) se citan por commit (FINDER y FINDER-REV). Lo construido vive en `tools/docs/forecaster_finder/`, `benchmarks/forecaster_finder/` y `docs/quick-start/choose-a-forecaster.md` (2026-11-28) | Se cierren FEAT-forecaster-finder (fase 3) y FEAT-finder-probabilistic |
| `categorical_review/` | Scripts mínimos (`repro/`) de los hallazgos de la revisión de las categóricas nativas hecha con CAT-T3 (#1544, 2026-11-25), y la medida con datos reales de BUG-catboost-refit-categorical (hecho en #1546; `repro/catboost_refit_real/`, 2026-11-25); y las dos revisiones independientes de BUG-ms-fit-dataframe-categorical (hecho en #1548), los prototipos del arreglo con pandas y sus scripts (`ms_fit_numpy/`, 2026-11-27); y los scripts de BUG-ms-backtesting-inplace-pipeline y BUG-ms-xgb-gblinear-predict (`repro/`, 2026-11-28) | Se cierren MAINT-catboost-refit-workaround, BUG-catboost-cat-features-list, CAT-subclass-detection, MAINT-ms-fit-numpy-estimator, BUG-ms-backtesting-inplace-pipeline y BUG-ms-xgb-gblinear-predict |
| `train_matrices_review/` | Scripts de la revisión de la creación de las matrices de entrenamiento (2026-11-28): la reproducción de BUG-rnn-short-exog, las medidas de PERF-ms-window-features-batch y de la línea del backlog sobre las máscaras de NaN de Direct, y el prototipo de PERF-ms-binner-batch, con sus resultados en `README.md` | Se cierren BUG-rnn-short-exog, PERF-ms-window-features-batch y PERF-ms-binner-batch |
| `ets_freeze_params/` | Scripts de la batería de Ets del 2026-12-01 (`0.28.x` frente al arreglo de Javier, `5f020a070`) y cómo repetirla; los resultados, en el detalle de BUG-ets-freeze-params | Se cierre BUG-ets-freeze-params |
| `html_repr_review/` | Scripts de la revisión de la vista HTML de los forecasters frente a la de scikit-learn (2026-12-10): los HTML comparados, el prototipo con el diagrama de scikit-learn y las capturas; cómo repetirla, en su `README.md` | Se cierre FE-html-repr |
| `release_upgrade_test/` | Scripts de la prueba a mano del 2026-12-17: forecasters guardados con la 0.27.0 y cargados con la 0.28.0.dev7 de TestPyPI, cómo repetirla y su resultado, en su `README.md`; punto de partida de TEST-release-upgrade-load | Se cierre TEST-release-upgrade-load |

---

## 1. Ligado a una publicación

Lo que no se ordena por prioridad porque depende de una publicación concreta: se hace con
el código final, al publicar, o lo promete un aviso de deprecación. Además, antes de
publicar una versión tienen que estar cerradas sus regresiones frente a la última versión
publicada (P1.1 de la sección 11) y hay que pasar `/release-note consolidate`.

| ID | Qué | Cuándo | Esfuerzo | Estado | Detalle |
|---|---|---|---|---|---|
| MAINT-bench-pandas3 | Pasar `benchmarks/` a pandas 3 con una medición puente (pandas 2.3.3, y pandas 3 sin y con `pyarrow`) y volver a ejecutar `docs/faq/skforecast-benchmark.ipynb` antes de publicar la documentación | Con el código final de la 0.28.0 | S | Pendiente: con todo el código de la 0.28.0 fusionado. Estudios previos (2026-11-20 y 2026-11-29): el código no empeora frente a la 0.27.0; con pandas 3 y `pyarrow`, los costes ya conocidos (hasta 1,29) | [detalle](roadmap_detalle/MAINT-bench-pandas3.md) |
| REL-conda-forge-028 | Feedstock de conda-forge al publicar: Python >=3.11, numpy >=2.0, pandas >=2.3,<4.0, scipy >=1.13, numba >=0.60, statsmodels >=0.14.6, matplotlib >=3.8.4 | Al publicar la 0.28.0 | XS | Pendiente: al publicar | R28 "DEP-python310" y "DEP-numpy2-pandas23" |
| REL-skforecast-ai-python311 | Abrir un issue en `skforecast/skforecast-ai` para subir su mínimo a Python 3.11 y, después, actualizar `docs/skforecast-ai/skforecast-ai.md` (líneas 3 y 30 dicen 3.10) | Al publicar la 0.28.0 | XS | Pendiente | R28 "DEP-python310" |
| REL-probabl-hotlink-notice | Abrir una issue en `probabl-ai/forecasting`: su tutorial incrusta `latest/img/diagram-direct-multi-step-forecasting.png`, que ya no usa ninguna página, y ofrecerles las animaciones nuevas | Al publicar la 0.28.0 | XS | Pendiente: la envía Javier, con el borrador del detalle; las URL de las animaciones no existen hasta publicar. El PNG se conserva solo por este uso | [detalle](roadmap_detalle/REL-probabl-hotlink-notice.md) |
| MAINT-sklearn110-tests | Quitar `C` de `LogisticRegression` en los tests: scikit-learn 1.10 lo deprecó (se quita en la 1.14) y da `FutureWarning` en dos búsquedas de `ForecasterRecursiveClassifier` (`test_grid_search_forecaster.py` y `test_bayesian_search_forecaster.py`) | No bloquea la 0.28.0: solo es un aviso | XS | Comprobado el 2026-12-17 con scikit-learn 1.10.0. Propuesta: `max_iter` en lugar de `C`. Lo de `penalty` está hecho en #1611 | Esta fila |
| DEP-029-removals | Quitar las deprecaciones de la 0.27.0: DEP-cv-differentiation (#1423) y DEP-datasets-version (#1440) | En la 0.29.0 (lo anuncian los avisos de deprecación) | S | | #1423, #1440 |

## 2. Dependencias y mantenimiento

| ID | Qué | Prioridad | Requiere | Esfuerzo | Estado | Detalle |
|---|---|---|---|---|---|---|
| MAINT-tensorflow | Adaptar skforecast a que TensorFlow solo reciba correcciones desde la 2.22, mientras Keras lo sigue usando por defecto: (1) el `ImportError` sin backend recomienda torch; (2) documentación y contexto de IA del backend; (3) quitar `tensorflow` del extra `all`; (4) prueba de humo de `ForecasterRnn` por backend | P2 (propuesta, por valorar) | D-TF (parte 3) | S a M | Sin empezar. Partes 1 y 2 en una PR (P2); 3 y 4 después (P3) | [detalle](roadmap_detalle/MAINT-tensorflow.md) |
| MAINT-docs-deps | Subir `mkdocs-material`, `mkdocstrings`, `mkdocstrings-python` y `pymdown-extensions` (`black` ya se subió en `a1a837b4a`); no subir `mkdocs-jupyter` 0.27.0 (carga MathJax desde un CDN, choca con KaTeX y con el plugin `privacy`). Añadir `pymdown-extensions` al `ignore` de `.github/dependabot.yml` (#1517 está abierta contra `main`) | P3 | | S | Opcional: medido, sin efecto visible | R28 "MAINT-docs-deps" |
| MAINT-zensical | `mkdocs-material` llega a fin de vida el 2027-05-05; sucesor: Zensical (https://zensical.org/docs/compatibility/mkdocs/migration/) | P3 | | M a L | Sin analizar | R28 "MAINT-docs-deps" |
| DEP-statsmodels-016 | statsmodels 0.15 avisa (`FutureWarning`) de que `kpss` y `adfuller` devolverán un objeto de resultado desde la 0.16. skforecast los llama en `stats/seasonal/_differencing.py` y `stats/arima/_auto_arima.py`, silencia el aviso y lee el resultado por posición. Al subir el límite `<0.16`: comprobar que el objeto nuevo admite `[0]` y `[1]` y, cuando el mínimo lo permita, pasar `result_object` de forma explícita | P3 | | XS | Bloqueado: hasta subir el límite `<0.16`. Sin efecto hoy: el aviso está silenciado y el límite `<0.16` lo cubre. Visto el 2026-11-20 (informe externo, statsmodels 0.15.0), sin comprobar aquí; según el informe, `result_object` no existe en el mínimo (0.14.6) | Esta fila |
| TEST-unused-imports | 15 imports sin usar en 6 ficheros de tests (`ruff --select F401,F811`): multiserie `test_recursive_predict_bootstrapping.py`, stats `test_predict_interval.py`, clasificador `test_create_predict_X.py`, `test_align_series_and_exog_multiseries.py`, `test_initialize_transformer_series.py` | P3 | | XS | Comprobado el 2026-11-19 | UTILS §4 (T9, N-08) |
| TEST-inplace-transformer-fast-path | Seis tests de #1504 que dicen comprobar que un transformador que escribe en su entrada no la modifica no pasan por la copia de `transform_numpy`: usan `StandardScaler(copy=False)` con `fit=False`, que toma el camino rápido (`_transform_numpy_fast_path` calcula en un array nuevo) y sale antes de copiar. Son `test_set_out_sample_residuals_does_not_modify_y_true_y_pred_with_in_place_transformer` de Recursive, Direct, MultiSeries y DMV, el caso `StandardScaler(copy=False)` de `test_predict_and_calculate_metrics_one_step_ahead_multiseries_ForecasterDirectMultiVariate_with_in_place_transformer` y `test_revert_differentiation_one_step_ahead_with_in_place_transformer`. Añadirles un caso con un `FunctionTransformer` in situ (como en `test_transform_numpy`), con valores esperados fijos | P3 | | XS | Sin empezar. Comprobado el 2026-11-23: sin las tres copias de #1504, esos seis pasan con pandas 2 y 3 (el de `ForecasterRnn` sí falla). La copia la siguen vigilando los tests de las funciones auxiliares y los de `predict`, backtesting y `_calculate_metrics_one_step_ahead` | Revisión de #1504 del 2026-11-23 (scripts no versionados) |
| MAINT-numpy-timedelta-warning | `DeprecationWarning` de numpy (unidad `generic` de timedelta) con pandas 2, de `pd.Timedelta(days=n)` en `_get_future_timestamps` de TabICL y TabPFN (series con `RangeIndex`) | P3 | | XS | Comprobado el 2026-12-02: sale con pandas 2.3.3 y numpy 2.5.5, no con pandas 3.1.1. Se puede hacer ya, sin esperar a FOUND-plan-07, que también lo incluye | P3 §10 (línea 2234 aprox.); coincide con FOUND-plan-07 |
| MAINT-drop-pandas2 | Retirar pandas 2: módulo de compatibilidad, tests condicionados (`PANDAS_GE_3`), celda `pandas<3` de CI, pin y documentación | P3 | | M | Bloqueado: `gluonts` (backends de `MoiraiAdapter` y `TabPFNAdapter`) exige pandas 2. La lista de cambios, con dos errores conocidos, está en el detalle | [detalle](roadmap_detalle/MAINT-drop-pandas2.md) |
| MAINT-pandas3-final-crossenv | A/B acotado de las búsquedas de hiperparámetros con pandas 2 y pandas 3 (con y sin `pyarrow`), para confirmar o no la pérdida del 10 al 20 % que vio un informe externo | P3 (propuesta, por valorar) | | S | Aplazado (Joaquín, 2026-12-01): no se mide para la 0.28.0 ni bloquea ninguna versión. Confirmado en parte con la validación de los artículos (2026-12-04, py42 +14 %, con `pyarrow`); falta sin `pyarrow` y el perfilado | [detalle](roadmap_detalle/MAINT-pandas3-final-crossenv.md) |
| MAINT-latest-deps-pandas4 | Actualizar el filtro de `unit-tests-latest-deps.yml` cuando salga pandas 4 | P3 | | XS | Bloqueado: hasta que salga pandas 4. Anotado en un comentario del workflow | #1501 |
| MAINT-catboost-refit-workaround | El arreglo de BUG-catboost-refit-categorical (#1546, sección 13; `_is_fitted_catboost` y el `clone` en el `fit` de los tres forecasters recursivos) rodea un fallo de CatBoost ya corregido en su repositorio (catboost#2905, commit `41c548ad` del 2026-08-17) pero sin publicar. Cuando salga la versión de CatBoost que lo incluya: (1) ejecutar con ella `catboost_refit_same_object.py` (el mismo objeto ajustado dos veces, que catboost#2905 no menciona) y `catboost_copy_refit_hang.py`; (2) si el mismo objeto sigue dando otro modelo, abrir el issue en CatBoost con ese script (título y campos de su plantilla, en el docstring); (3) escribir en el docstring de `_is_fitted_catboost` la versión que lo corrige. El arreglo no se puede quitar mientras se soporte CatBoost 1.2.10 o anterior (el mínimo de los tests es 1.2.8, y CatBoost no es una dependencia declarada, así que no hay un mínimo que subir para los usuarios); al quitarlo, los tests de `fit` y de backtesting con refit que comparan con un forecaster nuevo tienen que pasar sin él | P3 | | XS | Bloqueado: hasta que CatBoost publique una versión posterior a la 1.2.10. Abierta el 2026-11-26. Con CatBoost 1.2.10, el script da una diferencia máxima de 6,68 (MAE 3,53 frente a 0,47 de un objeto nuevo) | `dev/categorical_review/repro/catboost_refit_same_object.py` |
| MAINT-codecov-pandas2 | codecov mide con pandas 3: las ramas de pandas 2 de `skforecast/utils/_pandas_compat.py` saldrán sin cubrir | P3 | | XS | Sin comprobar | P3 §10 "PR 6" |
| TEST-release-upgrade-load | Job nuevo en `publish-pypi.yml`, antes de `publish`: guardar forecasters con la última versión de PyPI y cargarlos con la wheel nueva. Falla si uno no carga o no predice; las diferencias de predicción, como aviso en el resumen del run | P3 (propuesta, por valorar) | | S | Sin empezar: después de publicar la 0.28.0 (no repetir su ensayo en TestPyPI). Prueba a mano del 2026-12-17 (0.27.0 frente a 0.28.0.dev7): sin diferencias | [detalle](roadmap_detalle/TEST-release-upgrade-load.md) |
| TEST-datasets-weekly | Ejecutar cada semana, y a mano, en un workflow el test de regresión de los datasets (`SKFORECAST_TEST_DATASETS=1`, unos 175 MB), que hoy se lanza a mano antes de publicar; la condición de `/release-publish` pasa a ser que el último run esté en verde | P3 (propuesta, por valorar) | | XS | Sin empezar: después de publicar la 0.28.0. Pasado a mano el 2026-12-17 sobre `92ef518e9` (30 tests) | [detalle](roadmap_detalle/TEST-datasets-weekly.md) |
| TEST-catboost-default-iterations | Dos tests de backtesting usan `CatBoostRegressor` con sus 1.000 iteraciones por defecto y categóricas, y son los más lentos de `model_selection/tests/tests_validation`: `test_output_backtesting_forecaster_refit_ForecasterRecursive_categorical_features_auto_with_mocked` (`test_backtesting_forecaster_refit.py`; 138 s con pandas 2.3.3 y 86 s con 3.1.1) y `test_output_backtesting_forecaster_multiseries_ForecasterDirectMultiVariate_no_refit_categorical_features_auto_with_mocked` (`test_backtesting_forecaster_multiseries.py`; 135 s y 88 s). Bajar las iteraciones (los tests de BUG-catboost-refit-categorical usan 30) y regenerar los valores fijados. El primero deja `n_jobs='auto'`, así que sus folds van en serie o en paralelo según lo rápida que sea la máquina | P3 | | XS | Medido el 2026-11-25 (Windows, con las carpetas de tests afectadas por BUG-catboost-refit-categorical en ejecución, sobre su rama). #1520 modifica `test_backtesting_forecaster_refit.py`: después de esa PR. Al regenerar los valores, tener en cuenta la nota de `test_predict_proba.py` del clasificador: los resultados de CatBoost con categóricas cambian entre plataformas | |
| DOC-gif-shap-dayofweek | `tools/docs/figures/gif_shap_values.ipynb` usa `index.dayofweek` | P4 | | XS | | P3 §10 |
| TEST-subprocess-text-encoding | `test_importing_forecasters_does_not_import_numba` (`preprocessing/tests/tests_preprocessing/test_lazy_njit.py`) lee la salida de su subproceso con `text=True`, que en Windows la decodifica con la codificación local. Si el hijo escribe en UTF-8 un carácter que esa codificación no tiene (un aviso de skforecast con panel, con `PYTHONIOENCODING=utf-8`), `result.stdout` queda en `None` y el test falla con un `AttributeError` que no dice la causa. Hoy su hijo no imprime nada así. Arreglo: `encoding="utf-8", errors="replace"`, como en los tests en subproceso de BUG-catboost-refit-categorical | P4 | | XS | Visto el 2026-11-25 en un test nuevo de multiserie con el mismo patrón (el hijo emitía un `InputTypeWarning`; `stdout` era `None` con código de salida 0). En `test_lazy_njit.py` no se ha reproducido | |
| TEST-readonly-flag-guards | Dos huecos en los tests del indicador `writeable` de la matriz de predicción: (1) `ForecasterRecursiveClassifier` no falla con `CatBoostClassifier` solo porque pasa una vista nueva en cada paso (`X.reshape(1, -1)`): `CatBoostClassifier.predict` y `predict_proba` también dejan de solo lectura el array que reciben (medido el 2026-11-28), y ningún test fija que la predicción de varios pasos funcione si la matriz se reutiliza. (2) `test_predict_bootstrapping_catboost_readonly_array_does_not_raise` (`8c66c403f`) solo comprueba la forma de la salida y que no tiene NaN | P4 (propuesta, por revisar) | | XS | Sin empezar | Revisión independiente de BUG-predict-readonly-wrapped-catboost (#1551, sección 13; 2026-11-28) |
| MAINT-numpy-int-args | Aceptar enteros de NumPy (`np.integer`, sin `bool`) en todos los argumentos enteros, de forma uniforme. Hoy `lags`, `steps` e `initial_train_size` de `TimeSeriesFold`, `steps` de los modelos de `stats`, `window_size`, `order` y `nlags` los aceptan, pero `steps` de `ForecasterDirect` y `n_jobs` (`_resolve_n_jobs`, todos los backtesting, búsquedas y forecasters Direct) dan `TypeError`, aunque joblib acepta `np.int64` | P4 | | S | No empezado. Antes, revisar qué otros argumentos enteros los rechazan. En `_resolve_n_jobs` basta aceptar `np.integer` (ya devuelve `int(n_jobs)`). Ya pasaba en 0.27; nadie lo ha reportado. Otro caso (2026-11-24): `offset` de `ForecasterEquivalentDate` (`np.int64(7)` da `TypeError`; ver BUG-equivalent-date-offset-validation) | Revisión de #1513 (2026-11-23) |
| MAINT-public-api-all | Declarar la API pública de cada paquete con `__all__`. Hoy 11 `__init__.py` reexportan con `from .x import *` y ningún módulo define `__all__`, así que se exporta todo nombre sin `_`, también los importados: `skforecast.utils` expone 89 nombres, entre ellos `np`, `pd`, `warnings`, `joblib`, `Pipeline`, `clone` y `StandardScaler` (este último desde #1519). Además ruff da avisos permanentes `F403` y `F401` (26 en `utils/__init__.py` y `recursive/__init__.py`) | P4 | | M | No empezado (revisión de #1519, 2026-11-24). Hacerlo de una vez en todos los paquetes, no a trozos en otras PR, con un test que compare `__all__` con las funciones y clases públicas de cada módulo, para que una nueva no deje de exportarse. Riesgo pequeño: romper a quien importe un nombre filtrado (no es API). Ya pasaba en 0.27 | |

## 3. Foundation

| ID | Qué | Prioridad | Requiere | Esfuerzo | Estado | Detalle |
|---|---|---|---|---|---|---|
| FOUND-finetune-small | Cargar un LoRA de Chronos-2 con `Chronos2Pipeline.from_pretrained` (Chronos-3 no admite ajuste fino); comprobar que existe el `model_path` de `tabicl_config` y de `tabpfn_model_config` (el de `model` ya se comprueba, #1606) | P3 | | S | No empezado | Anexo A |
| FOUND-gc-before-load | Llamar a `gc.collect()` antes de cargar pesos, en un único punto de carga de los adaptadores, para liberar las copias que un ciclo de referencias del backend retiene (TimesFM 2.5) al crear forecasters en bucle o al terminar una búsqueda | P3 | | S | No empezado. BUG-04 (#1601) unificó el atributo (`_model`), pero no creó un punto de carga común: siguen 13 cargadores. Unos 100 ms por carga; sin medir en GPU | [FOUND-gc-before-load](roadmap_detalle/FOUND-gc-before-load.md) |
| FOUND-context-length-reload | Comprobar si TabICL y TabPFN-TS recargan pesos al cambiar `context_length` (hoy descartan el modelo) y, si es caro, no recargarlos, como FOUND-timesfm25-recompile (#1597, sección 13) | P3 | | S | No empezado. Sin medir. Prioridad propuesta, por valorar | |
| FOUND-timesfm25-user-compile | TimesFM 2.5 con un modelo que el usuario pasa ya compilado: recompilar cuando su `forecast_config` no coincide con `context_length` y `forecast_config_kwargs`. Hoy un adaptador nuevo (un clon, o `set_model` tras cargar) usa la compilación del usuario si cubre `steps` | P3 (propuesta, por valorar) | | S | No empezado. Propuesta, por valorar: Joaquín lo dejó fuera de #1612 (2026-12-15). Hoy está documentado y fijado por un test | [detalle](roadmap_detalle/FOUND-timesfm25-user-compile.md) |
| FOUND-plan-04 | TimesFM 2.5 y 3: helper de import, `timesfm>=3.0`, quitar `_TimesFMCompat`, "media" por "mediana", `padding_mode`, kwargs reservados | P3 | | S a M | No empezado. #1598 corrigió "media" por "mediana" salvo un comentario (T25-P2), y los dos adaptadores devuelven el punto junto a los cuantiles. Los kwargs reservados (T25-P4) solapan con FOUND-adapter-helpers | FAR `04_timesfm.md`; `TRIAJE.md` §4 |
| FOUND-plan-05 | Chronos-2: mínimo `>=2.2`, contrato `cross_learning`, `pd.Categorical` numérica, `device_map` | P3 | | S a M | No empezado. Falta decidir el mínimo (D12). El mensaje del `ImportError` (CHR-P2) está hecho en #1613. Los kwargs reservados (CHR-P8) solapan con FOUND-adapter-helpers. Al exigir `chronos-forecasting>=3.0.1`, quitar de `Chronos3Adapter` la carga en CPU en Apple Silicon (hay un `TODO`) | FAR `05_chronos.md`; `TRIAJE.md` §5 |
| FOUND-model-family-check | `FoundationModel` acepta en `model`, sin avisar, un objeto o una carpeta local de otra familia del mismo backend (Chronos-3 con `model_id` de Chronos-2 y al revés) y predice con la etiqueta y el `context_length` de `model_id`. `_check_model_repo` solo mira repositorios del Hub | P3 (propuesta, por valorar) | | S | No empezado. Propuesta, por valorar: Joaquín lo dejó fuera de FOUND-chronos3 (2026-12-15) | |
| FOUND-representative-model-id | Renombrar `default_model_id` a `representative_model_id` (atributo de los adaptadores, campo de `FoundationModelInfo` y columna de `list_adapters`): el nombre sugiere que `FoundationModel` carga ese modelo por defecto, y `model_id` siempre es obligatorio | P3 (propuesta, por valorar) | | S | No empezado. Nombre decidido por Joaquín (2026-12-16); falta decidir si el nombre viejo queda como alias deprecado | [detalle](roadmap_detalle/FOUND-representative-model-id.md) |
| FOUND-plan-06 | Moirai-2: `uni2ts>=2.0`, guarda de cuantiles, `stacklevel` de MPS | P3 | | S a M | No empezado. La documentación de instalación se hizo en #1500, y la parte de `context_length` de MOI-P2 en #1601; `device` sigue descartando el módulo, que puede estar compartido. El `stacklevel` solapa con MAINT-warnings-stacklevel | FAR `06_moirai.md`; `TRIAJE.md` §6 |
| FOUND-plan-07 | TabICL: helpers comunes (reemitir avisos ocultos por `redirect_stderr`, timestamps sin `Timedelta(days=n)`), mínimo de versión, cuantiles, docs | P3 | | S a M | No empezado. Va antes que 08. Parte de BUG-06 (#1598): `predict` devuelve `target` con los cuantiles y el fake lo hace seguir a `point_estimate`. Solapa con MAINT-numpy-timedelta-warning | FAR `07_tabicl.md`; `TRIAJE.md` §7 |
| FOUND-tabicl-workers | TabICL y TabPFN-TS sin GPU de NVIDIA arrancan hasta 8 procesos, uno por serie, cada uno con una copia del modelo (TabICL: de 5 a 7,5 GB un solo proceso): con 4 series pasan de 12 GB en un Mac de 16 GB. Los adaptadores no permiten cambiarlo | P3 | | S | Propuesta, por valorar (2026-12-11), también su prioridad: nota en las referencias, argumento en los adaptadores o pedirlo en los paquetes | [detalle](roadmap_detalle/FOUND-tabicl-workers.md) |
| FOUND-plan-08 | TabPFN-TS: helpers de 07, `pipeline_kwargs` (D17), categóricas (D18), mínimo `>=1.4` (D19) | P3 | FOUND-plan-07 | S a M | No empezado (TPF-P4 hecho en #1480). Hay que volver a probarlo con `tabpfn` 10.3.0. Parte de BUG-06 (#1598), igual que 07. Solapa con MAINT-numpy-timedelta-warning | FAR `08_tabpfn.md`; `TRIAJE.md` §8 |
| FOUND-plan-09 | Nori: conservar las filas de contexto con covariables NaN (D23), `synthefy-nori>=0.22`, quitar workarounds, docs de Nori-1-5 | P3 | | S a M | No empezado. El mínimo hay que replantearlo: Nori-1-5 exige `synthefy-nori` 0.24.0 desde el 2026-11-24. BUG-06 (#1598) no cambió `NoriAdapter.predict` (el punto sale de otra llamada) | FAR `09_nori.md`; `TRIAJE.md` §9 |
| FOUND-plan-10-ci | Caché de los pesos de TabPFN en `foundation-backends.yml` (3.5), entrada `nori15` (3.6), README de `tools/foundation_compat` (3.7) | P3 | | S | No empezado. La issue #1578 ("no result" en el run programado) se cerró a mano el 2026-12-11; su causa probable sigue (el run programado toma la matriz de `main` y el código de `0.28.x`). La caché de TabPFN necesita antes decidir si su licencia lo permite | FAR `10_docs_ci.md`; `TRIAJE.md` §10 |
| FOUND-plan-10-rerun | Repetir las comprobaciones 3.2 y 3.3 del plan 10 y reejecutar la guía de foundation cuando se fusionen los planes 04 a 09 (la reejecución de #1480 solo incluía el 01) | P3 | FOUND-plan-04 a 09 | S | Después de 04 a 09. La guía es hoy un compuesto de cuatro ejecuciones: el plan hay que replantearlo para 14 adaptadores. Al reejecutar, el repr guardado de las dos guías de foundation mostrará la línea `Past-only exogenous` (#1591) | FAR `10_docs_ci.md`; `TRIAJE.md` §10 |
| DOC-foundation-custom-model | Explicar en una guía de usuario cómo usar pesos propios en `FoundationModel(model_id, model=...)`: un objeto ya cargado (#1601) o su ubicación (#1606) | P3 | | S | Propuesta, por revisar (Joaquín): párrafo con ejemplo en "Other foundation models" de la guía de foundation (#1618), con enlace al ejemplo de ajuste del catálogo. Si basta, cerrar; si no, sección o guía propia | |
| GAP-foundation-backtesting-interval | `interval` en `backtesting_foundation` (hoy solo `quantiles`) | P3 | | S | No empezado, sin bloqueo desde BUG-06 (#1598). Llamaría a `predict_interval` y devolvería `pred, lower_bound, upper_bound`, como en ML. Falta decidir si excluye `quantiles`. Un float como `0.8` da el nivel `0.09999999999999998` | R27 §6 |
| PERF-01 | `backtesting_foundation` llama al modelo una vez por fold aunque es zero-shot (3,4 veces más rápido con una serie, nada con 50) | P3 | | M | No empezado | R27 §4; R27-repro/PERF-01.py |
| FOUND-adapter-helpers | Unificar código repetido y nombres internos en los adaptadores, sin cambiar la API pública: el aviso de covariables constantes (Timestral y TimeH2O), `_validate_predict_kwargs` (cinco copias), las ramas para un exog `pd.Series`, que nunca llega, y los nombres de los helpers de covariables | P3 (propuesta, por valorar) | | S | No empezado. Propuesta, por valorar (2026-12-01). Solapa con FOUND-plan-04 y 05 (C4) | [detalle](roadmap_detalle/FOUND-adapter-helpers.md) |
| FOUND-ci-ideas | XC-7 (invariantes genéricas en el smoke), XC-12 (carril de CI con la versión mínima de cada backend), matriz del workflow generada desde `adapters.toml` | P4 | | S a M | Ideas sin plan propio | FAR `evidence/cross_cutting.md`; `10_docs_ci.md` §8 |
| FOUND-t0-options | Opciones de `tfc-t0` que #1478 dejó en el valor por defecto: `symmetric_averaging`, `clip_nonnegative`, `snap_integers`, covariables HISTORICAL, `drop_constant_covariates` (T0-P8, D5) | P4 | | S | Pospuesto en #1478 | `91a8d2f13:dev/foundation_adapters_review/01_t0.md`; `evidence/t0/options_060.log` |
| FOUND-suppress-warnings | `suppress_warnings` en `ForecasterFoundation.predict*` (hueco de consistencia con ML) | P4 | | S | No empezado | R27 §5 |
| FOUND-skops | Guardar `ForecasterFoundation` con skops | P4 | | S | Puede empezar: QW-05 está hecho (#1612) y el estado ya no lleva ningún backend. Sin comprobar si skops serializa el resto del estado | R27 §5 |

## 4. Backtesting, búsquedas, métricas y paralelización

| ID | Qué | Prioridad | Requiere | Esfuerzo | Estado | Detalle |
|---|---|---|---|---|---|---|
| BUG-02 | Con `fold_stride < steps` las métricas solo miden los primeros horizontes y las búsquedas eligen por el error a 1 paso | P2 | D-BUG02 | S | Decisión pendiente D-BUG02 | R27 §4; R27-repro/BUG-02.py |
| BUG-01 | `backtesting` con `initial_train_size=None` sobre un forecaster ajustado evalúa in-sample sin aviso (métricas 2,5 veces optimistas) | P2 | | S | Reproducido. Solo aviso silenciable (uso documentado) | R27 §4; R27-repro/BUG-01.py |
| BUG-11 | `backtesting_forecaster` con `ForecasterEquivalentDate` e `interval` da `AttributeError` (`predict_quantiles`) con el método por defecto | P2 | | S | Reproducido | R27 §4; R27-repro/BUG-11.py |
| BUG-backtesting-refit-skipfolds | Backtesting multiserie con refit intermitente y `skip_folds`: `_extract_data_folds_multiseries` vuelve a extraer el entrenamiento cuando cambian sus límites aunque ese fold no se ajuste, y una serie puede predecirse con un modelo que no la vio (`UnknownLevelWarning`) | P2 | D-SKIPFOLDS | S | Visto el 2026-11-19 en un caso (`refit=3`, `skip_folds=2`). Falta la reproducción mínima y decidir si es intencionado | NPREV §9.1 |
| PERF-expand-index-utc | `_is_utc_anchored_index` se ejecuta en cada `expand_index` (0,4 ms con índice diario con zona horaria): −70 % en el backtesting de una serie sin refit con ese índice (Ridge, 50 folds: de 52 a 65 ms a 15 a 20 ms). Hacerlo con la formulación exacta (aritmética entera, sin `normalize` ni `unique`); una caché por serie cambia resultados, porque el valor depende de la ventana | P2 | | S | Medido el 2026-11-19. La formulación exacta coincide con la actual en todas las ventanas probadas; su tiempo no está medido | NPREV §4 (P6) y §9.5 |
| BUG-ms-weighted-average-nan | La agregación `weighted_average` de las métricas multiserie sale NaN en cuanto un nivel tiene la métrica NaN, mientras `average` (`mean(skipna=True)`) y `pooling` (deja fuera los puntos sin escala) dan un valor. Pasa con `mean_absolute_scaled_error` y `root_mean_squared_scaled_error` cuando una serie es constante (por ejemplo, sin ventas) antes de todos sus orígenes de predicción: su escala es cero y su métrica, NaN. `_calculate_metrics_backtesting_multiseries` y `_calculate_metrics_one_step_ahead_multiseries` (el mismo código) solo dejan fuera los niveles con `n_evaluated == 0`, y `np.average` propaga el NaN. Es la primera agregación por defecto de las búsquedas multiserie (`aggregate_metric=None`), así que una sola serie así hace fallar todos los trials de `bayesian_search_forecaster_multiseries` (BUG-search-all-trials-nan). Arreglo propuesto: dejar fuera de `weighted_average` los niveles con la métrica NaN, como `average`, y decir cuáles (el `RuntimeWarning` de la escala ya los nombra: ver si basta). Decidir también el peso de las métricas escaladas: hoy es `n_evaluated`, que cuenta los puntos sin escala (el nivel constante de la reproducción tiene `n_evaluated` 20 y la métrica NaN) | P2 | | XS a S | Reproducido el 2026-11-27 en la rama `fix/ms-category-exog-values` (0.28.0, pandas 2.3.3), con tres series de 120 días, una de ellas a cero, `steps=5`, `initial_train_size=100` y Ridge: RMSSE por nivel 0,852 / 1,060 / NaN, `average` 0,956, `weighted_average` NaN, `pooling` 0,961. Informe externo del mismo día (M5, tienda CA_1, 3.049 series): dos series sin ventas en el entrenamiento bastaron, con `weighted_average`, para que fallaran los 20 trials. Sin comprobar: las búsquedas de rejilla con todos los candidatos en NaN (se ordenan y `return_best` toma la primera fila) | Informe externo del 2026-11-27; reproducción descrita en "Estado" (script no versionado) |
| BUG-search-all-trials-nan | Las búsquedas bayesianas (`bayesian_search_forecaster`, `bayesian_search_forecaster_multiseries` y `bayesian_search_foundation`) devuelven un DataFrame vacío, sin error, cuando ningún trial termina. Si el objetivo devuelve NaN, optuna marca el trial como fallido ("The value nan is not acceptable"); no pasa por `_skip_trial`, así que no aparece en el aviso de candidatos descartados, y lo único que se ve es el log de optuna (que `_FailedTrialsLogFilter` deja pasar). Además, `pd.concat([results, results['params'].apply(pd.Series)], axis=1)` sobre el resultado vacío añade una segunda columna `params`, y `to_json(orient='records')` falla después con `ValueError: DataFrame columns must be unique`. Arreglo propuesto: (1) tratar un objetivo NaN como un trial descartado (`_skip_trial` con un error que diga qué métrica salió NaN), para que entre en el aviso; (2) error claro cuando ningún trial termina, con la causa del primero, si se acuerda (hoy un resultado vacío es lo previsto, también cuando todos los trials se descartan por una excepción: es la misma decisión que BUG-05 para rejilla y aleatoria); (3) no duplicar `params` en el resultado vacío (XS, independiente) | P2 | | S | Reproducido el 2026-11-27 con el caso de BUG-ms-weighted-average-nan: 3 de 3 trials fallan con NaN, 0 filas, columnas `[..., 'params', ..., 'params']` y `to_json` falla. El informe externo (20 trials, 22 minutos con `suppress_warnings=True`) solo lo vio al guardar los resultados. Las tres funciones montan el resultado igual (buscar `TrialState.COMPLETE`) | Informe externo del 2026-11-27; reproducción en la fila anterior |
| QW-shared-cv-refit-warnings | No hay un `TimeSeriesFold` que se pueda compartir entre las tres familias sin avisos: con `refit=False`, `backtesting_stats` avisa de que lo cambia a `True` (todo lo que no es `Sarimax`); con `refit=True`, `backtesting_foundation` avisa de que lo ignora. La documentación recomienda comparar familias con el mismo `cv`. Propuesta: que `backtesting_foundation` no avise de `refit` (su comportamiento equivale a reentrenar: usa todo lo anterior a cada bloque), o un valor de `refit` que signifique "lo natural de cada familia" | P3 | | S | Encontrado el 2026-11-27 al quitar los avisos de los fragmentos del selector, que hoy usan `suppress_warnings=True` en la llamada de Chronos-2 | FINDER-REV H21 |
| QW-arima-partial-auto | En `Arima`, si solo uno de `order` y `seasonal_order` es `None`, la tupla del otro no se respeta: sus órdenes AR y MA se buscan igualmente, y `Arima(order=None, m=12)` busca términos estacionales con `D=0` fijo | P3 | | S | Hecho en la rama `docs/forecaster-finder` (#1550): fuera de las dos formas de la selección automática, `ValueError`. Evaluado el 2026-12-10; falta que lo revise Joaquín | [detalle](roadmap_detalle/QW-arima-partial-auto.md) |
| QW-arima-seasonal-m1 | En `Arima` con `order` dado, un `seasonal_order` distinto de `(0, 0, 0)` con `m=1` (el valor por defecto) se ajusta sin aviso: un término estacional de periodo 1 repite el no estacional, y con `p` y `P` los dos AR no están identificados | P3 | | XS | Hecho en la rama `fix/arima-seasonal-order-m1` (#1605): `ValueError` en `__init__` y `set_params`, como statsmodels. Falta revisar y fusionar la PR | Descripción de la PR #1605 |
| FE-05 | Comparar varios forecasters de cualquier familia en un solo backtesting, sobre los mismos puntos y con la misma escala | P3 | D-FE05 | M | Diseño analizado y prototipado; decisión pendiente D-FE05. El punto 3 del diseño ya se cumple: foundation da `pred` y los límites coherentes con `predict()` (BUG-06, #1598) | R27 §3 ("FE-05: análisis de diseño"); R27-repro/FE-05-prototype.py |
| PERF-03 | Métricas pedidas por nombre en numpy (búsqueda `OneStepAheadFold` con 1000 series: 2,6 veces más rápida con Ridge); incluir RMSE. Segunda parte (M1): en el backtesting multiserie, pasar a las métricas cortes de arrays por nivel en lugar de un grupo de pandas (1000 series y MAE: el bucle por nivel baja de unos 715 a 203 ms con la misma función de scikit-learn, y a 7 ms con la primera parte) | P3 | D-PERF03 | S | No empezado (`_get_metric`). M1: plan escrito y prototipado en memoria, idéntico con las nueve métricas de regresión. M1 medido otra vez el 2026-11-19 (600 series, 50 folds): de 480 a 680 ms a 36 a 40 ms por backtesting, y por cada candidato de una búsqueda. La primera parte vale por sí sola (búsquedas one-step-ahead) y va antes del camino rápido; M1 sola es un 5 % de la llamada y su peso aparece con PERF-backtesting-ms-fast-path (las métricas pasan a ser del 30 al 40 % de lo que queda): va dentro de su paso 2. La fórmula directa no siempre es idéntica bit a bit (4e-16 en un caso) Con LightGBM y datos reales (búsqueda de py59), las métricas son parte de un 3 % de la búsqueda: el 2,6 veces es con Ridge (NPREV §10.6). | R27 §4; R27-repro/PERF-03.py; BTSPEED §2; NPREV §9.3 |
| FE-04 | `ForecasterEquivalentDate` en `backtesting_forecaster_multiseries`, con los mismos folds que el modelo global | P3 | | M | No empezado | R27 §3; R27-verify/FE-04-risk.md, FE-04-value.md |
| BUG-refit-directmultivariate-short | Búsquedas de `ForecasterDirectMultiVariate` con series cortas y refit | P3 | | S a M | No empezado, no reproducido | R27 §4; TRANSP §14.1 |
| BUG-09b | Resto de BUG-09 en `backtesting_stats` (Sarimax, `refit=False`, `fold_stride`); la parte a se hizo en #1419 | P3 | | S | Reproducido. Nicho | R27 §4; R27-repro/BUG-09.py |
| PERF-backtesting-grouped-warnings | Un solo aviso "(in 6 of 7 folds)" en lugar del mismo aviso por fold con `refit=True`, con cualquier `n_jobs`, como ya hacen las búsquedas | P3 | | M | No empezado. Cambia lo que se ve con `n_jobs=1`. Decidir el orden con PERF-backtesting-ms-fast-path: ese camino tiene los avisos de cada fold en máscaras, así que agruparlos allí es trivial | TRANSP §15.5 (alternativa E) |
| PERF-backtesting-folds-positions | Extracción de folds del backtesting multiserie por posición: última ventana montada desde los valores de las series y series de entrenamiento con un solo `iloc` (500 series y LightGBM, 10 folds: −0,5 s de 4,2 s sin refit y −1,3 s de 25,6 s con refit, con un prototipo que incluye la exog por posición) | P3 | | M | Plan escrito y prototipado en memoria, sin implementar. PERF-multiseries-names-pyarrow, que toca la misma función, ya está fusionada (#1530). Con PERF-backtesting-ms-fast-path, F1 (ventana) y F3 (exog de test) quedan absorbidas en el backtesting multiserie: solo hacerlas antes si ese camino se retrasa (siguen sirviendo al backtesting foundation y a la validación one-step-ahead). F2 (series de entrenamiento) mantiene su valor: con refit en cada fold son 3,2 a 3,5 s de 20 a 25 s (600 series, Ridge). 2026-11-19: con el camino rápido aplazado (NPREV §10), F1 y F3 recuperan su valor: mejoran el camino actual sin un segundo camino | BTSPEED §3; NPREV §9.1 |
| PERF-residuals-numpy | Binning de los residuos out-of-sample en numpy (ordenación estable y claves `int` ascendentes: el `rng` se consume en ese orden); búsqueda en array de los factores conformal en lugar de `np.vectorize` (sin caché: no hay punto de invalidación); en los intervalos por bootstrapping, reutilizar las entradas y la predicción puntual. No cambiar `DataFrame.quantile` por `np.quantile`: no es idéntico en pandas 2.3 | P3 | | S | Corrección comprobada con prototipos en los tres entornos; las ganancias del estudio, sin verificar | NPREV §4 (P10, P11, P12) |
| PERF-create-predict-X-astype | `create_predict_X` (Recursive, Classifier, Direct y DMV) restaura los dtypes de la exog con `compat.astype` sin `changed_only`, así que convierte todas las columnas aunque no cambie ninguna (el 90 % de cada llamada, con 10 exog float); el backtesting con `return_predictors=True` la llama una vez por fold. (1) `changed_only=True` en esas llamadas. (2) Que `changed_only` asigne solo las columnas que cambian sobre una copia superficial: hoy filtra el diccionario, pero `astype` con un diccionario recorre todas las columnas del DataFrame y lo reconstruye con `concat`, un bloque por columna. 200 folds sin refit, mejor de 3: LinearRegression con 10 exog float, (1) baja de 0,60 a 0,17 s (p2) y de 0,73 a 0,20 s (p3); con 8 float, una `int` y una `category`, (1) ahorra del 0 al 10 % y (1)+(2) el 36 %; LightGBM con 10 exog float, del 33 % (p2) al 48 % (p3). Con refit, dentro del ruido. Comprobar que (2) no escribe en la entrada con pandas 2, mantener el atajo de columnas duplicadas y revisar `create_train_X_y` y `reshape_exog_long_to_dict`, que ya usan `changed_only` | P3 | | S | Medido con un prototipo el 2026-11-21 (máquina compartida); predictores iguales con `assert_frame_equal` en p2 y p3. Ningún cambio en el paquete | REV28 (fuera de la revisión); `repro/predict_x_astype.py` |
| STUDY-fit-insample-binning | Predicción sobre `X_train` en `fit` para los residuos in-sample: tope de filas para los bordes de los bins (10.000 filas una serie, 1.000 por serie en multiserie) | P3 | | S a M | Estudio hecho. Decisión de Joaquín sobre el tope. Dato de py59 (NPREV §10.6): en el ajuste final de la búsqueda (`return_best`), la predicción in-sample cuesta de 7 a 9 s (2,5 a 4,6 % de la búsqueda). | PREP (T3) |
| SEARCH-initial-trials | `initial_trials` en las búsquedas bayesianas | P3 | | S | En curso: #1492 abierta | #1492 |
| PERF-n_jobs-next | Siguientes pasos de `n_jobs` tras #1503: (1) arrays grandes sin copia (pickle 5 con `buffer_callback`; KNN, SVR y GP son 2 a 3 veces más lentos con `n_jobs` entero y sin refit); (2) no contar el arranque con los workers vivos; (3) umbral de 12 s de Windows con más máquinas; (4) XGBoost con refit y 4 CPU; (5) caché del forecaster por worker (LightGBM con 2000 folds: 14 de 15 s deserializando); (6) ¿sobra `mmap_mode='c'` en `backtesting_stats`?; (7) reinicio de loky por el tope de folds; (8) backend de hilos y clases de `__main__`; (9) avisos perdidos cuando falla un fold (`return_as="generator"`); (10) umbral en macOS sin medir; (11) propuesta 3 completa (más estimadores que HGB y CatBoost, multiserie sin refit); (12) XGBoost con un hilo al predecir pocas filas (`extra/bench_xgb_predict_threads.py`); (13) umbral de 6 s de Linux, que con pocas CPU parece alto | P3 | | M a L (por partes) | No empezados. (1) y (5) confirmados el 2026-11-21: 200 deserializaciones y una copia privada de un array de 16 MB en 200 folds, frente a 56 y un memmap compartido en 0.27. Dato para (3), de #1538 (Windows, 22 CPU, primera llamada de un proceso nuevo): 365 folds de 24 pasos con HGB, 6 a 8 s de trabajo real (bajo el umbral de 12 s), tardan 6,0 a 6,5 s en paralelo y 6,8 a 7,1 s en un proceso; el umbral parece conservador en esa máquina. Dato para (13), de la revisión de #1538 (Linux, 4 CPU, pandas 3.1.1, primera llamada de un proceso nuevo): el mismo caso, unos 5 s de trabajo estimados con acierto (363 folds por 11 a 15 ms), tarda 4,1 s en paralelo y 5,2 s en un proceso; con 16 CPU, 4 s de CatBoost iban más lentos en paralelo (#1503). El equilibrio parece estar entre 4 y 6 s según la máquina | NJOBS "Siguientes pasos", "Límites", propuestas 3 y 6; REV28 §8 |
| PERF-njobs-auto-first-fit | Con refit, `n_jobs='auto'` estima la carga con el tiempo del `fit` inicial, y el primer `fit` de un proceso también paga costes de arranque (compilar las funciones de numba de las window features): la estimación sale inflada y un backtesting pequeño puede arrancar los workers sin que compense. Medir antes el efecto en tiempo real; si lo hay, estimar con un `fit` caliente o descontar el arranque | P3 | | S | Sin empezar. Medido el 2026-11-23 en Windows, solo el `fit`: con `RollingFeatures(stats='ewm')`, 683 ms el primero frente a 89 ms los siguientes; sin window features, 123 frente a 83 ms. Sin comprobar: el efecto en tiempo real y si pasa igual en la 0.27 (es de esperar: el umbral por carga con refit es de #1475) | Hallazgo al medir #1538, sin script guardado; PERF-njobs-auto-first-fold (sección 13) |
| PERF-hgb-sklearn110 | scikit-learn 1.10 hace que HGB elija sus hilos en `fit` según los datos y predice más rápido con categóricas: volver a medir la excepción de HGB sin refit de `select_n_jobs_backtesting` y si compensa el backtesting en paralelo con refit | P3 (propuesta, por valorar) | | S | Sin empezar. Medido el 2026-12-17 (Linux, 4 CPU): `_HGB_MAX_ROWS_ONE_THREAD` sigue compensando (un hilo tarda de 0,78 a 0,93 veces con 1 a 10 filas) | Notas de scikit-learn 1.10 (#34935 y #34486 de scikit-learn) |
| NJOBS-cpu-count | `n_jobs=-1` usa `cpu_count() - 1`: mantenerlo y documentar el margen, o pasar a `cpu_count()` | P3 | D-NJOBS | XS | Decisión pendiente D-NJOBS | NJOBS propuesta 4 |
| PERF-predict-numpy | Bloque B: que el backtesting valide solo el primer fold cuando los datos lo garantizan (`y` y `exog` sin NaN, mismo índice, sin zona horaria con frecuencia diaria o mayor), limitado a `ForecasterRecursive` y `ForecasterDirect`, con test de equivalencia. El resto de la propuesta (multiserie) está en PERF-backtesting-ms-fast-path | P4 | | M a L | Bloque A hecho (#1516). Bloque B pendiente. Medido sobre el backtesting completo el 2026-11-19 (50 folds, Ridge, exog float): −19 a −21 % sin validar por fold y −25 a −33 % con el índice por posición, es decir, 5 a 7 ms por backtesting; lo que pesa es el índice diario con zona horaria (PERF-expand-index-utc). La condición "cuando los datos lo garantizan" no hace falta: los avisos por fold se reproducen desde máscaras calculadas una vez. La parte de multiserie pasa a PERF-backtesting-ms-fast-path. D-PREDICT-PUBLIC cerrada el 2026-11-20: `check_inputs` sigue siendo de uso interno, como dice su docstring; no se documenta ni se recomienda, y los caminos rápidos del backtesting son internos | Anexo B; P3 §11; R28 fila del mismo ID; NPREV §2.2 y §9.5 |
| PERF-backtesting-ms-fast-path | Backtesting y búsquedas de `ForecasterRecursiveMultiSeries` sin refit que validan y preparan una vez (matriz de series, exog codificada solo en las filas de test, máscaras para los avisos) y recorren los folds en numpy, sobre el núcleo de MAINT-ms-predict-core, con la preparación reutilizable entre los candidatos de una búsqueda. Datos sintéticos (600 series, exog mixta, 50 folds), llamada completa: Ridge de 10 a 12 s a 1,7 a 2,0 s (1,3 s con PERF-03); LightGBM de 12 a 14 s a 3,7 a 4,2 s; búsqueda de 20 candidatos con Ridge de 66 a 77 s a 22 a 24 s. **Casos reales (tres artículos de cienciadedatos.net): x1,0 a x1,8 con sus 9 a 31 folds, porque el `fit` domina; x2,8 a x3,3 con 61 folds (1578 edificios, `steps=1`)**; con refit en cada fold, 1,05 a 1,2 veces | P4 | D-NP4, MAINT-ms-predict-core, PERF-03 (primera parte) | L | Prototipado en memoria (`proto_bt_once.py`, `proto_bt_blocks.py`): 24 de 25 casos idénticos y uno con el mismo error, con y sin refit, y salidas idénticas en todos los casos reales con LightGBM en un hilo, en pandas 2.3 y pandas 3 sin y con `pyarrow`. **Aplazado (2026-11-19, casos reales):** es una mejora para evaluaciones de muchos folds con modelos baratos o medios, no para los flujos de la documentación, y empeora la calidad del código (un segundo camino que reproduce los avisos de `predict`). Hacerlo cuando haya ese perfil de uso o demanda, después de MAINT-ms-predict-core y de la primera parte de PERF-03, con M1 dentro. Decisión D-NP4. Condiciones: un solo núcleo numpy, vuelta al camino actual en todo lo que D-NP4 deja fuera, y la batería de `proto_bt_once_cases.py` y los casos reales convertidos en tests. Aceptación por tiempo de la llamada completa | NPREV §2, §6, §9 y §10 |
| PERF-search-shared-train-matrices | Búsquedas sobre los parámetros del estimador: reutilizar las matrices de entrenamiento entre los candidatos que comparten `lags` y datos. Con Ridge, `_create_train_X_y` es del 62 al 74 % de cada `fit` (600 series) y, tras PERF-backtesting-ms-fast-path y PERF-03, los `fit` son el 75 % de la búsqueda | P4 | | por estimar | Estimado a partir de las piezas (la búsqueda de 20 candidatos bajaría de 22 a 24 s a unos 10 s), sin prototipo Con `OneStepAheadFold` ya existe: la búsqueda cachea la división por `lags` (2 llamadas para 10 trials en py59, NPREV §10.6). Queda para búsquedas con backtesting y modelos baratos: con LightGBM, el resto del `fit` final de py59 es 3,7 s frente a 52 s del estimador. | NPREV §9.2 |
| PERF-ms-osa-metrics | Validación one-step-ahead multiserie por candidato sin `groupby` por nivel: cortes por nivel calculados una vez y arrays. No es "como el DMV": hay que conservar la inversa por nivel, los niveles ausentes y las Series que reciben las métricas propias | P4 | PERF-one-step-ahead-inverse | S a M | Lectura de código; la ganancia del estudio (21 a 29 ms de 75 a 100 por candidato con 100 series), sin verificar. Junto con PERF-one-step-ahead-inverse Medido el 2026-11-19 con la búsqueda de py59 (NPREV §10.6): agrupar por nivel, deshacer la transformación y métricas son 0,9 s por trial con 1578 series, el 3 % de la búsqueda con LightGBM. Solo vale con modelos baratos. | NPREV §4 (P13) |
| PERF-ms-osa-split-passes | División one-step-ahead de multiserie (`_train_test_split_one_step_ahead`) con menos pasadas por serie: hoy cada serie se recorta y se procesa cuatro veces (`_extract_data_folds_multiseries`, `series_test` y `_create_train_X_y` de train y de test). Dos niveles: (1) recortes por posición, sin cambio de resultado; (2) una sola matriz para todo el tramo y separar las filas después, que exige ajustar los transformadores, el codificador de la exog categórica y `encoding_mapping_` solo con las filas de train (hoy `_create_train_X_y` ajusta y transforma en la misma pasada) y reproducir la selección de series de train y de test | P4 | PERF-backtesting-folds-positions (F1 y F3 cubren parte del nivel 1) | M | Medido el 2026-11-26 en la rama `fix/ms-fit-numpy-estimator` (pandas 3.1.1, numpy 2.5.5, scikit-learn 1.9.1, Python 3.13.18, un núcleo), 600 series de 500 días, 20 exog, `lags=7`, `initial_train_size=400`: la división tarda 635 ms (extracción de folds 164, matriz de train 170, matriz de test 136, conversión a numpy 13, resto 151). Una sola llamada a `_create_train_X_y` con todo el tramo, más la conversión y la separación de filas, 212 ms, con matrices idénticas a las de la división cuando no hay transformadores. Con `StandardScaler` ajustado sobre todo el tramo las matrices difieren (fuga de datos del test): el nivel 2 no vale sin separar ajuste y transformación. Con 2000 días, 962 frente a 473 ms: el ahorro crece con el número de series, no con las filas. La división se hace una vez por valor de `lags`: es el 34 % de una búsqueda de 3 candidatos con Ridge y el 12 % con LightGBM de 50 árboles, y menos con más candidatos. Sin prototipo de ninguno de los dos niveles. El coste ya existía antes de la rama | Sesión del 2026-11-26 |
| MAINT-crps-quantiles-exact | `crps_from_quantiles` integra con la regla del trapecio en 1000 puntos fijos y el integrando salta en el valor real: el resultado tiene un error del orden del paso de la malla (0,15 % en el ejemplo de la FAQ de CRPS). Calcular la integral exacta, que tiene fórmula cerrada por tramos | P3 | | XS | Propuesta del 2026-12-09, por valorar. Error medido; sin prototipo en el paquete | [detalle](roadmap_detalle/MAINT-crps-quantiles-exact.md) |
| DOC-njobs-faq | FAQ de paralelización: LightGBM con `n_jobs=1` y folds en paralelo a partir de 8 núcleos; HGB predice a 7 ms por paso | P4 | | XS | La FAQ ya recomienda un solo nivel de paralelismo; quizá baste | NJOBS propuesta 5 |
| BUG-05 | grid/random con todas las combinaciones fallidas devuelven un DataFrame vacío y el forecaster sin ajustar (con `return_best=True`), sin error; los candidatos descartados salen en el aviso de la búsqueda. Desde #1456 (0.27.0) las bayesianas hacen lo mismo: descartan los trials que fallan y devuelven un resultado vacío cuando fallan todos (ya no hay un `ValueError` como referencia). Pulido barato: `ValueError(...) from first_exc` cuando no termina ningún candidato, igual en las búsquedas de rejilla, aleatorias y bayesianas (decisión compartida con BUG-search-all-trials-nan) | P4 | | S | Comportamiento deliberado y testeado desde la 0.21 (rejilla y aleatoria) y desde #1456 (bayesianas); requiere acuerdo de mantenedores. Corregido el 2026-11-27: la fila decía que `bayesian_search` ya lanzaba ese error; el código actual devuelve el resultado vacío (comprobado por lectura del código, sin ejecutar) | R27 §5; R27-repro/BUG-05.py |
| SEARCH-validate-cv-once | Validar el cv una vez antes del bucle de grid | P4 | | S | Junto con BUG-05 | R27 §5 |
| FE-01 | Función pública de métricas de backtesting por fold, paso, serie y grupos | P4 | BUG-02 | M | Veredicto partido; decidir según demanda (#720). Requiere BUG-02 | R27 §5; R27-verify/FE-01-*.md |
| METRIC-wape | WAPE como métrica (de QW-08) | P4 | | S | sMAPE ya cubre las series con ceros | R27 §5 |
| SEARCH-equivalent-date-ms | `grid_search_equivalent_date` multiserie | P4 | FE-04 | S | Después de FE-04 | R27 §5 |
| ISSUE-995 | Pruning de Optuna en la búsqueda bayesiana | P4 | | M | Sin verificar; pregunta abierta desde 2025-07 | [#995](https://github.com/skforecast/skforecast/issues/995) |
| SHORT-c2-cold-start | Predecir series con menos historia que la ventana (cold start), solo como argumento explícito del usuario | P4 | | M | Aparcada | SHORT |
| PERF-njobs-small-forecaster-bytes | Backtesting en paralelo: enviar el forecaster serializado como `bytes` cuando es pequeño y como array (fichero compartido de joblib) cuando es grande, con un umbral propio. De paso, los forecasters pequeños de más de 1 MB dejarían de depender de la carpeta temporal de joblib (BUG-njobs-temp-folder) | P4 | | S | Propuesta sin validar (2026-11-23). Tres medidas en Windows, 20 folds sin refit, con fichero frente a sin él: 2,7 MB, 0,26 frente a 0,20 s; 54 MB, 0,71 frente a 1,11 s; 180 MB, 2,5 frente a 5,0 s. Antes de hacer nada, validar: dónde está el cruce, Linux (joblib escribe en `/dev/shm`), cuánto pesa en una búsqueda real sin refit, y que no anula `joblib.parallel_config(max_nbytes=...)`. Ganancia esperable pequeña (0,06 s por llamada con 2,7 MB) | Relacionado con PERF-n_jobs-next (1) y (5); medidas de la sesión de BUG-njobs-temp-folder, sin documento |
| FE-njobs-temp-folder-retry | Backtesting en paralelo: si joblib no puede escribir en su carpeta temporal, repetir la llamada con `max_nbytes=None` y un aviso, en lugar de fallar con el error explicado | P4 | | S | Probable descarte: al hacer BUG-njobs-temp-folder se eligió el mensaje claro sin reintento (2026-11-23). Propuesta sin validar: los fallos que la descartaron salen de una sola revisión y no están todos reproducidos (con `ForecasterDirect` los workers se reinician dos veces por candidato; la barra de progreso queda en rojo en notebooks; un `PicklingError` dentro de un fold con `n_jobs=1` o hilos repetiría todos los folds; los datos grandes pasan a copiarse en cada worker; necesita estado en el proceso). Medido: fallar y reintentar cuesta 2,84 s por llamada, frente a 0,15 s de fallar. Validar esos fallos antes de retomarla, y solo si hay demanda | BUG-njobs-temp-folder (#1535, sección 13); ninguna otra librería revisada reintenta (scikit-learn, pandas, optuna, sktime) |
| PERF-bayes-trials-parallel | Las búsquedas bayesianas ignoran el `n_jobs` de `kwargs_study_optimize` con un aviso y evalúan los trials de uno en uno (#1553). Una copia del forecaster por trial permitiría trials en paralelo; toca las cinco funciones objetivo | P4 | | M | Propuesta del 2026-11-30, por valorar. Medido: con LightGBM `n_jobs=1`, 4 hilos de trials eran 3,4 veces más rápidos que uno; copiar cuesta menos del 1 % de un trial | #1553 |
| PERF-backtesting-foundation-last-window | `backtesting_foundation` da al `TimeSeriesFold` el `window_size` del forecaster (la longitud del contexto, hasta 32.768), así que cada fold construye una última ventana de ese tamaño que no se usa; con `window_size=1` se evita, con los mismos folds | P4 (propuesta, por valorar) | | XS | No empezado. Medido: solo ahorra con series en `dict`, unos 0,08 ms por serie y fold; con un DataFrame ancho, nada. Candidato a descarte | [detalle](roadmap_detalle/PERF-backtesting-foundation-last-window.md) |
| BUG-search-warnings-threading-folds | `_SearchWarnings` guarda el candidato por hilo: con los folds en hilos (`backend='threading'` de joblib), el aviso de una búsqueda sale sin «in N of M trials» | P4 | | XS | Propuesta del 2026-11-30, por valorar. Ya ocurría antes de #1553. Arreglo comprobado: un objeto normal en lugar de `threading.local` (desde #1553 nada se evalúa en hilos) y cambiar `test_SearchWarnings_candidate_per_thread` | #1553 |

## 5. Forecasters y multiserie

| ID | Qué | Prioridad | Requiere | Esfuerzo | Estado | Detalle |
|---|---|---|---|---|---|---|
| MAINT-ms-fit-numpy-estimator | Que el estimador de `ForecasterRecursiveMultiSeries` reciba en `fit` un array numpy float64 con los mismos valores que en `predict`, como en los demás forecasters. Segunda parte de BUG-ms-fit-dataframe-categorical (la primera, #1548) | P2 (propuesta, por valorar) | | M | Implementado sin las restricciones en la rama `fix/ms-fit-numpy-estimator`, sin fusionar; no es fusionar esa rama. Cinco cambios de comportamiento por decidir | [detalle](roadmap_detalle/MAINT-ms-fit-numpy-estimator.md) |
| CAT-T2 (antes HANDOFF-T2) | Las categóricas nativas no llegan al estimador dentro de `TransformedTargetRegressor` (los helpers de categóricas no lo desenvuelven): la exog categórica llega como numérica, sin error ni aviso | P4 | | S | Reproducido en las 4 familias y en los 4 forecasters de regresión. Diseñado y prototipado, sin implementar. P4 porque `transformer_y` cubre el caso de uso | [detalle](roadmap_detalle/CAT-T2.md) |
| CAT-calibrated-native | `ForecasterRecursiveClassifier` con `CalibratedClassifierCV` alrededor de un boosting dice `use_native_categoricals=True`, pero los lags y la exog categórica llegan al modelo interno como numéricos. Sin error ni resultados erróneos | P3 (propuesta, por revisar) | D-CALIBRATED | S | Reproducido en las 4 familias. Pendiente de D-CALIBRATED; su salida (a) necesita guardas ya medidas. Afecta a un ejemplo de la guía de clasificación | [detalle](roadmap_detalle/CAT-calibrated-native.md) |
| BUG-catboost-cat-features-list | Un CatBoost con `cat_features` como lista en el constructor (`CatBoostRegressor(cat_features=[0])`) no se puede pasar a ningún forecaster: `__init__` clona el estimador y scikit-learn lanza `RuntimeError: Cannot clone object`. El fallo está en CatBoost | P3 (propuesta, por revisar) | | XS | Reproducido el 2026-11-25. Opciones: capturar el error en `__init__` y explicar las dos salidas, o una frase en la guía | [detalle](roadmap_detalle/BUG-catboost-cat-features-list.md) |
| CAT-subclass-detection | La familia del estimador se reconoce por `type(estimator).__module__`: una subclase definida en el código del usuario (`class MiLGBM(LGBMRegressor)`) no se reconoce y las categóricas nativas no se configuran, sin error ni aviso | P4 (propuesta, por revisar) | | S | Reproducido el 2026-11-25 con LightGBM y CatBoost. Opciones: reconocer por `type(estimator).__mro__` en un único sitio, o un aviso | [detalle](roadmap_detalle/CAT-subclass-detection.md) |
| BUG-ms-fit-exog-rangeindex | `ForecasterRecursiveMultiSeries` con series de `RangeIndex`: en `fit`, la exog se alinea con cada serie por etiqueta, así que una exog con el índice reseteado y más filas que la serie entrena con los valores de otras posiciones, sin aviso | P2 | | S | Reproducido el 2026-11-24 con pandas 2.3.3 y 3.1.1. Sin diseñar: decidir si cabe alguna guarda o solo una nota en la documentación | [detalle](roadmap_detalle/BUG-ms-fit-exog-rangeindex.md) |
| QW-01 | Aviso cuando `predict()` con `levels=None` deja fuera series que no llegan a la última fecha | P2 | | S | Reproducido (una serie excluida sin aviso) | R27 §2; R27-verify/QW-01-qw.md |
| QW-06 | Alinear `exog` por índice en `predict` de Recursive y Direct | P2 | | S | Reproducido (`ValueError`). Junto con QW-14 (mismo camino) | R27 §2; R27-verify/QW-06-qw.md |
| BUG-07 | El formato largo con MultiIndex solo funciona si sale de `reshape_series_wide_to_long` (de paso, la errata "If it a") | P2 | | S | Reproducido, también en `ForecasterFoundation.fit` (2026-12-15): `ValueError` de frecuencia con series diarias completas. La guía de foundation da el formato por válido. Por evaluar: corregir el código o aclarar la documentación | R27 §4; R27-repro/BUG-07.py |
| BUG-rollingfeatures-nan | `RollingFeatures.transform` ignora los NaN y `min_periods` en predicción; `transform_batch` los respeta. Hacerlo coherente mejora un 2 % en el experimento 5 | P2 | | S | No empezado | TRANSP §7 (experimento 5) |
| ISSUE-1506 | Con un estimador que modifica su entrada en `fit` (`StandardScaler(copy=False)`), `ForecasterDirect` y `ForecasterDirectMultiVariate` predicen mal y `ForecasterRecursive` da residuos in-sample erróneos, sin aviso. MultiSeries ya lo detecta (`_check_in_place_fit`) | P2 | | S a M | Abierto. Propuesta, por valorar: cubrir también `predict` de los Direct (detalle de BUG-ms-backtesting-inplace-pipeline) | [#1506](https://github.com/skforecast/skforecast/issues/1506) |
| ISSUE-1508 | `transformer_exog` que devuelve numpy con una columna de texto: todas las exógenas pasan a `object` y `categorical_features='auto'` codifica también las numéricas, sin aviso | P2 | | S | Abierto. Dato para D-CAT-LIST (2026-11-25): hoy una lista limita qué columnas se codifican; con la opción (a) dejaría de proteger de este bug, así que iría antes de CAT-list-union | [#1508](https://github.com/skforecast/skforecast/issues/1508) |
| BUG-ms-exog-none-bool | Multiserie: si una serie no tiene exog, las columnas `int` pasan a `float64` y una `bool` a `object`; con `categorical_features='auto'` la `bool` se codifica entonces como categórica, y con `None` LightGBM falla en `fit` | P2 | | S | Reproducido el 2026-11-19. Relacionado con ISSUE-1509. Mismo patrón en `predict` con pandas 2, y tiene un caso de aceptación en `predict` | [detalle](roadmap_detalle/BUG-ms-exog-none-bool.md) |
| BUG-ms-predict-empty-levels-window | `ForecasterRecursiveMultiSeries.predict` con `levels=[]`, `last_window` y `exog` lanza el `ValueError: No objects to concatenate` de pandas en lugar del error propio, que sí sale sin `last_window`. Comprobar `levels=[]` antes de usar la ventana | P4 | | XS | Reproducido el 2026-11-24 en 0.27.0 y 0.28.x. Un test de `test_predict.py` fija el comportamiento actual: cambiarlo al arreglarlo | [detalle](roadmap_detalle/BUG-ms-predict-empty-levels-window.md) |
| CAT-T4 (antes HANDOFF-T4) | `categorical_features='auto'` sin categóricas resetea la configuración del usuario y da un aviso falso en cada refit; la guía `categorical-features.ipynb` dice "will have no effect" | P2 | | S | Reproducido. Decidido (D-T4 = (a)): avisar una vez en `__init__`, quitar los avisos de `fit` y corregir la guía. Aplazado en la selección de la 0.28.0 | [detalle](roadmap_detalle/CAT-T4.md) |
| CAT-list-incomplete | En los forecasters de una serie, lo que queda de BUG-ms-fit-dataframe-categorical (#1548): el aviso de una `category` que `categorical_features` no gestiona y el error claro para una `category` de texto fuera de la lista | P2 | D-CAT-LIST | S | Sin empezar; depende de D-CAT-LIST: con (a), solo el aviso; con (b), el error; con (c), los dos. Reutiliza los textos de #1548 | [detalle](roadmap_detalle/CAT-list-incomplete.md) |
| CAT-list-union | Que una lista en `categorical_features` signifique "las columnas que detecta `'auto'` más las de la lista": sirve para forzar la inclusión, no para excluir. Hoy la lista es exacta y una columna no numérica fuera de ella llega sin codificar | P2 (propuesta, por revisar en la valoración) | D-CAT-LIST | S | Propuesto por Joaquín el 2026-11-24, sin valorar: hay que valorarlo de nuevo con los casos reproducidos. Si sale (a), con ISSUE-1508 antes | [detalle](roadmap_detalle/CAT-list-union.md) |
| CAT-high-cardinality-warning | Aviso cuando una columna que el forecaster codifica como categórica tiene tantas categorías que casi seguro no lo es: un `float` continuo en la lista o una exog de fechas con `'auto'`. En `predict` casi todo son categorías no vistas, sin aviso | P3 (propuesta, por valorar) | | S | Propuesto el 2026-11-26, sin valorar. Por decidir: el umbral, si aplica a los cinco forecasters y si las fechas merecen un error | [detalle](roadmap_detalle/CAT-high-cardinality-warning.md) |
| BUG-hgb-categorical-array | `HistGradientBoostingRegressor(categorical_features=np.array([...]))` con más de un elemento y `categorical_features='auto'` en el forecaster: `fit` falla con un `ValueError` de numpy ("truth value of an array...") que no nombra el parámetro | P3 | | XS | Reproducido el 2026-11-26 en `ForecasterRecursiveMultiSeries` y `ForecasterRecursive`. Junto con CAT-T4 (misma función) | [detalle](roadmap_detalle/BUG-hgb-categorical-array.md) |
| BUG-bayes-osa-categorical-param | Búsquedas bayesianas con `OneStepAheadFold` y `categorical_features=None`: si el `search_space` incluye el parámetro categórico del estimador (de HGB o XGBoost), los trials de unos mismos lags se evalúan con el valor del primero, sin aviso | P2 (propuesta, por valorar) | | XS a S | Reproducido el 2026-12-16. Arreglo propuesto: la condición que #1614 puso en los bucles de rejilla, con tests | [detalle](roadmap_detalle/BUG-bayes-osa-categorical-param.md) |
| BUG-categorical-config-spurious-warning | `configure_estimator_categorical_features` avisa (`IgnoredArgumentWarning`) de que sobrescribe la configuración categórica de XGBoost o HGB aunque la pusiera skforecast en un ajuste anterior y no el usuario: segundo `fit` del mismo forecaster, backtesting con refit y búsquedas `OneStepAheadFold` con varios lags | P3 (propuesta, por valorar) | | S | Medido el 2026-12-16; las métricas no cambian. Sin arreglo comprobado | [detalle](roadmap_detalle/BUG-categorical-config-spurious-warning.md) |
| FE-tree-native-categorical | Categóricas nativas de scikit-learn 1.10 (`categorical_features`) en `RandomForestRegressor` y `DecisionTreeRegressor` desde `configure_estimator_categorical_features`; hoy reciben los códigos ordinales como numéricos | P3 (propuesta, por valorar) | | M | Medido el 2026-12-17 con un parche en `bike_sharing`: MAE −3,6 % con RandomForest y +2,8 % con ExtraTrees. Falta medir más datos y multiserie, y decidir si va por defecto | [detalle](roadmap_detalle/FE-tree-native-categorical.md) |
| API-public-matrices-none-category | Con `categorical_features=None`, `create_train_X_y` y `create_predict_X` de los forecasters de una serie devuelven la exog `category` con su dtype, pero el estimador recibe sus valores: `estimator.predict(X_train)` o SHAP no reproducen al forecaster | P3 (propuesta, por valorar) | | S | Propuesto el 2026-11-27, sin valorar. Hecho en multiserie (#1548); faltan Recursive, Classifier, Direct y DMV, a la vez. Cambia la salida pública | [detalle](roadmap_detalle/API-public-matrices-none-category.md) |
| QW-check-exog-dtypes-column-names | El `TypeError` de `check_exog_dtypes` ("Categorical dtypes in exog must contain only integer values"), que salta con `categorical_features=None` y una `category` de texto o de decimales, no dice qué columnas son. Que las nombre, en todos los forecasters | P3 (propuesta, por valorar) | | XS | Propuesto el 2026-11-27, sin valorar. Función compartida: sus tests comprueban el mensaje literal en las carpetas de cinco forecasters | [detalle](roadmap_detalle/QW-check-exog-dtypes-column-names.md) |
| QW-exog-text-not-managed-warning | Una exog de texto numérico (`object` o `string` con "10", "20"...) que `categorical_features` no gestiona se convierte a número: con `None` sale el `DataTypeWarning` genérico y con una lista que la omite, ninguno. Propuesta: el mismo aviso con una lista | P3 (propuesta, por valorar) | | XS | Propuesto el 2026-11-27, sin valorar. Medido ese día con LightGBM y Ridge, `fit` más `predict`, pandas 3.1.1 | [detalle](roadmap_detalle/QW-exog-text-not-managed-warning.md) |
| PERF-ms-xgboost-mixed-copy | Con MAINT-ms-fit-numpy-estimator, el `fit` de multiserie convierte la matriz a float64 antes de darla al estimador; si alguna columna no es float64, `to_numpy(dtype=float)` copia la matriz entera, y XGBoost usa una copia más | P4 (propuesta, por valorar) | MAINT-ms-fit-numpy-estimator | S | Medido el 2026-11-27: +77 MB de pico con XGBoost y columnas mezcladas; LightGBM y el tiempo no cambian. Quitarla es viable según un prototipo | [detalle](roadmap_detalle/PERF-ms-xgboost-mixed-copy.md) |
| QW-ms-category-warning-per-fold | El `DataTypeWarning` de #1548 (una `category` que `categorical_features` no gestiona llega al estimador como numérica) sale en cada `fit`, así que un backtesting con refit lo repite una vez por fold. Emitirlo una sola vez por llamada, como QW-14 | P4 (propuesta, por valorar) | | XS | Medido el 2026-11-27: backtesting de 8 folds con refit, `None` y una exog `category`, 0 avisos antes de #1548 y 8 después | [detalle](roadmap_detalle/QW-ms-category-warning-per-fold.md) |
| API-categorical-list-all-category | Que una lista en `categorical_features` tenga que incluir todas las columnas no numéricas de la exog (o al menos las de dtype `category`), y que una columna no numérica fuera de ella sea un error claro. En todos los forecasters a la vez | P4 (propuesta, por valorar) | | S | Planteado por Joaquín el 2026-11-27 y descartado para #1548: no la simplifica y rompe configuraciones que hoy son correctas. Sin valorar como cambio propio | [detalle](roadmap_detalle/API-categorical-list-all-category.md) |
| QW-14 | Un solo aviso de `exog` con NaN en `predict` de Recursive y Direct (hoy dos, uno habla de "Fitting") | P3 | | S | Reproducido | R27 §2; script en `d24e5b852:dev/roadmap_0.27.0/repro/PR-2c_joblib_warnings.py` |
| QW-15 | Avisos del `fit` en paralelo de Direct y DMV (no usan `_reemit_worker_warnings`) | P3 | | S | Sin medir | R27 §2; TRANSP §15.7 |
| BUG-classifier-nan-last-window | Clasificador sin soporte de NaN y NaN en la última ventana: error genérico de scikit-learn | P3 | | S | Reproducido. Prioridad baja | R27 §4 |
| BUG-create-predict-X-nan-cast | `create_predict_X` convierte los predictores al dtype de entrenamiento y enseña valores que el modelo no recibió cuando la exog de `predict` tiene un ausente en una columna entrenada como `bool` (sale `True`) o `int` (`IntCastingNaNError`) | P3 | | S | Reproducido el 2026-11-24 en Recursive y Direct. Antes de arreglarlo, decidir qué dtype se devuelve (float o nullable cuando hay NaN) | [detalle](roadmap_detalle/BUG-create-predict-X-nan-cast.md) |
| BUG-create-X-int-overflow | Enteros mayores que 2^53 en una exog que se convierte a float: `create_train_X_y` y `create_predict_X` los devuelven redondeados y, si salen del rango del dtype, desbordados sin error (`int64`, `uint64`) o con `TypeError` (`Int64`, `UInt64`) | P3 | | S | Aparece con #1542; reproducido el 2026-11-24. Por decidir: un error claro para el desbordamiento, o no volver al dtype entero por encima de 2^53 | [detalle](roadmap_detalle/BUG-create-X-int-overflow.md) |
| PERF-reshape-long-to-dict | Usar `_split_long_format` (#1512) en la rama MultiIndex de `reshape_series_long_to_dict` y `reshape_exog_long_to_dict` | P3 | | S | Candidata: medir antes con pandas 2, pandas 3 sin y con `pyarrow` | R28 fila del mismo ID |
| PERF-dmv-last-window | `ForecasterDirectMultiVariate.predict`: ventana con un único `to_numpy` tras seleccionar las columnas y con copia explícita (en pandas 3 sale una vista de solo lectura del `last_window` del usuario); no llamar a `drop(columns=[])` en cada fold (solo lo alcanza el DMV) | P3 | | S | Valores idénticos comprobados; la ganancia del estudio (40 % del `predict`), sin verificar | NPREV §4 (P16, P17) |
| PERF-ms-fit-small | `fit` multiserie: `training_range_` con `v[np.array([0, -1])]` (de 40 a 55 µs a 8 a 10 µs por serie, índice idéntico); exog ancha cortada una vez (solo acierta si todas las series tienen el índice de la exog); dtypes de la exog en diccionario comparados por columna, sin construir un DataFrame | P3 | | S | La primera, medida; las otras dos, comprobadas en corrección | NPREV §4 (P7, P8, P9) |
| PERF-ms-train-pandas3 | Tres costes de `_create_train_X_y` de multiserie que pandas 3 con `pyarrow` encarece: la copia profunda de la exog de cada serie, la asignación de nombres de columna en `transform_batch` y las conversiones de texto Arrow del `OrdinalEncoder` | P3 | | S | Propuesta externa del 2026-11-20, revisada solo por lectura de código, sin medir aquí. Por valor: (1), (3) y (2) solo de paso. Junto con PERF-ms-fit-small | [detalle](roadmap_detalle/PERF-ms-train-pandas3.md) |
| PERF-ms-window-features-batch | Window features de `ForecasterRecursiveMultiSeries` calculadas para todas las series a la vez. Hoy `_assemble_train_X_y` llama a `transform_batch` serie a serie, con un coste fijo de unos 0,6 ms por serie que domina con muchas series cortas | P3 | | M | Medido el 2026-11-28: el 79 % de `create_train_X_y` con 5000 series de 300 días. Sin prototipo, solo una cota. Orden en la cadena C7 | [detalle](roadmap_detalle/PERF-ms-window-features-batch.md) |
| PERF-ms-binner-batch | Binners de los residuos in-sample de `ForecasterRecursiveMultiSeries` ajustados para todas las series a la vez, en `fit` y en `set_in_sample_residuals`. Hoy se crea y ajusta un `QuantileBinner` por serie, aunque no se pidan intervalos | P3 | | S a M | Prototipo con resultados idénticos (de x1,5 a x4,9). Falta la implementación con tests de equivalencia y el texto del aviso agregado. Orden en la cadena C7 | [detalle](roadmap_detalle/PERF-ms-binner-batch.md) |
| BUG-equivalent-date-nan | `ForecasterEquivalentDate` con NaN en `y`: con `offset` entero el NaN se propaga; con `DateOffset` depende de la función (`np.mean` y `np.max` lo saltan, `np.median` no, una función propia da otro valor), y los residuos in-sample y `predict` del mismo forecaster no coinciden. Decidir antes de vectorizar; `agg_func(axis=...)` solo es idéntico hasta 7 offsets | P3 | D-NP6 | S a M | Reproducido el 2026-11-19 | NPREV §4 (P14) y §5 (I3) |
| BUG-equivalent-date-offset-validation | `ForecasterEquivalentDate` no valida el valor de `offset`: `offset=0` da `ZeroDivisionError` en `predict`, `offset=-7` un `ValueError` confuso en `fit` y `offset=True` se acepta. Validar en `__init__` (entero mayor que 0, sin `bool`) con un error que lo diga | P3 | | XS | Reproducido el 2026-11-24, igual en 0.27.0. Si se toca la validación, hacer a la vez MAINT-numpy-int-args. Mirar también `n_offsets` | [detalle](roadmap_detalle/BUG-equivalent-date-offset-validation.md) |
| QW-equivalent-date-dst-hint | `ForecasterEquivalentDate` con `offset=pd.offsets.Day(n)` y datos horarios con zona horaria: con pandas 3, cerca de un cambio de hora sale un `ValueError` de pandas que no dice qué hacer. Relanzarlo con la pista `offset=24 * n` | P3 | | S | No empezado. No es un relanzamiento de una línea: el error sale de tres sitios y la pista depende de los datos. Las notas y la FAQ ya lo documentan | [detalle](roadmap_detalle/QW-equivalent-date-dst-hint.md) |
| MAINT-ms-predict-core | Partir el `predict` de `ForecasterRecursiveMultiSeries` en validar, preparar y un núcleo numpy, sin cambio de comportamiento. Por calidad, no por tiempo: `_create_predict_inputs` tiene unas 420 líneas y la usan cuatro métodos | P3 | | M | Lectura de código, sin prototipo. Esbozar antes las firmas de las tres etapas para comprobar que simplifica. Red de seguridad: las baterías de identidad de MSPERF | [detalle](roadmap_detalle/MAINT-ms-predict-core.md) |
| BUG-ms-missing-categorical-exog (antes N-03) | Multiserie: si falta una columna categórica en la exog de `predict` (ancha o dict), `TypeError: ufunc 'isnan' not supported` del `OrdinalEncoder`; con una numérica el error es claro | P3 | | S | Reproducido el 2026-11-19 (N-03) | Revisión de utils §5.5 (`2377adb24`) |
| BUG-xgbclassifier-lag-only-class | `XGBClassifier` falla en `fit` si una clase solo está en los lags y no es el último código (#1514 arregló el resto del caso) | P3 | | M | Sin issue. Arreglo: renumerar el objetivo | NJOBS "Fallos previos", punto 2 |
| DOC-classifier-predict-vs-proba | `ForecasterRecursiveClassifier`: `predict` usa `estimator.predict` en la recursión y `predict_proba` el `argmax` de las probabilidades; con `SVC(probability=True)` las clases divergen. Nota en los docstrings de `predict`, `predict_proba` y el backtesting | P4 | | XS | Reproducido el 2026-11-24 (igual en 0.27 y 0.28). Con LR, árboles, boosting y `CalibratedClassifierCV` coinciden | [detalle](roadmap_detalle/DOC-classifier-predict-vs-proba.md) |
| BUG-pandas2-shared-memory | Tres bugs previos. Solo con pandas 2: alias entre `X_train` e `y_train` (y entre los `y_train` de cada paso de `ForecasterDirect`), y `X_train` comparte memoria con la salida de una window feature propia. Con pandas 2 y 3: `filter_train_X_y_for_step` (Direct y DMV) sin exógenas ni calendario cambia el índice del `X_train` del usuario | P3 |  | S | Sin issue. El tercero, reproducido con pandas 3.1.2 | [detalle](roadmap_detalle/BUG-pandas2-shared-memory.md); P3 §10 "PR 3a", Pendiente, punto 4 |
| MAINT-exog-shallow-copy-note | Los 9 comentarios de la copia superficial de `exog` antes de codificar las categóricas (`exog.copy(deep=False)`, de #1502) no avisan de que la garantía depende de la forma `exog[cols] = ...`: con `exog.loc[:, cols] = ...`, pandas 2 escribe en los arrays del usuario | P3 | | XS | Sin empezar. Solo comentarios, sin efecto hoy. Va en la próxima PR que toque esos ficheros | [detalle](roadmap_detalle/MAINT-exog-shallow-copy-note.md) |
| MAINT-train-exog-helper | La preparación de la exog de entrenamiento está copiada casi igual, unas 90 líneas, en el `_create_train_X_y` de Recursive, Classifier, Direct y DMV, y las copias ya divergen. Sacar un helper para la exog y otro para las window features | P3 | | M | Lectura de código del 2026-11-28; la divergencia (1) está sin reproducir. Convierte un caso de Direct y DMV en error. Orden en la cadena C13 | [detalle](roadmap_detalle/MAINT-train-exog-helper.md) |
| REVIEW-dmv-categorical | Revisar `ForecasterDirectMultiVariate` (lags dict, intervalos, NaN al inicio, `differentiation`) y las exógenas categóricas, que el análisis de la 0.27.0 no cubrió | P3 | | M | | R27 §0 "Huecos del análisis", §7 "Cobertura" |
| STUDY-direct-residuals-by-step | `ForecasterDirect` mezcla los residuos de todos los pasos, así que sus intervalos no se ensanchan con el horizonte. Estudiar residuos por paso (y `ForecasterDirectMultiVariate`, que los agrupa igual) | P3 (propuesta, por valorar) |  | M | Medido el 2026-12-15 en una serie simulada: con un 90 % nominal, la cobertura baja del 93,5 % (paso 1) al 73,5 % (paso 24) | [detalle](roadmap_detalle/STUDY-direct-residuals-by-step.md) |
| QW-binner-kwargs-partial | Un `binner_kwargs` parcial (`{'method': 'hazen'}`) sustituye a los valores por defecto en lugar de completarlos: `TypeError` por falta de `n_bins`, al crear Recursive y Direct y en el `fit` de multiserie y DMV | P3 (propuesta, por valorar) |  | XS | Reproducido el 2026-12-15. `ForecasterEquivalentDate` y `ForecasterRnn` tienen el mismo código (sin ejecutar) |  |
| PERF-one-step-ahead-inverse | Inversa del escalador con `transform_numpy` en la validación one-step-ahead multiserie: la rama de `ForecasterRecursiveMultiSeries` llama a `transformer.inverse_transform` con un DataFrame, y no a `transform_numpy` como la de DMV desde #1504 | P3 | | S | Sin empezar. Medido el 2026-11-23: una búsqueda con `StandardScaler` pasa de 3,7-3,9 a 1,4-1,6 s con pandas 3. Falta lo de PREP (T4) y un test in situ | [detalle](roadmap_detalle/PERF-one-step-ahead-inverse.md) |
| FE-html-repr | Llevar a la vista HTML (`_repr_html_`) de los forecasters lo que ha añadido scikit-learn de la 1.7 a la 1.10: el estimador con su diagrama (parámetros cambiados resaltados, atributos ajustados), las features de entrenamiento, el estado ajustado como texto y valores largos resumidos, con un renderizador común | P3 (propuesta, por valorar) | | M | Revisado y prototipado (2026-12-10) con `ForecasterRecursive`; sin implementar | [detalle](roadmap_detalle/FE-html-repr.md); `dev/html_repr_review/` |
| PERF-classifier-fast-predict | `ForecasterRecursiveClassifier`: `predict_proba` del estimador en cada paso sin camino rápido, y `predict` sin `check_inputs`. Cada rama de clasificador es código nuevo. Unificar `(a == b).all()` a `.equals` cambia un caso en pandas 2.3 (`datetime64[s]` frente a `[ns]`) | P4 | | M | Lectura de código; ganancia sin medir | NPREV §4 (P15) y §5 (I4, I5) |
| PERF-categorical-codes | Codificar las exógenas `category` por sus códigos en lugar de `OrdinalEncoder` (x1,8 a x1,9 con pandas 3 y `pyarrow`) | P4 | | M | No empezado. Revisado el 2026-11-19: no es un cambio idéntico cuando `fit` vio un valor faltante. Pierde valor con PERF-backtesting-ms-fast-path | [detalle](roadmap_detalle/PERF-categorical-codes.md) |
| PERF-scalers-extension | Atajo de `transform_numpy` para `MinMaxScaler` y `RobustScaler` (V3) | P4 | | S | Ampliación de #1519. Pierde valor en el backtesting multiserie con PERF-backtesting-ms-fast-path (el escalador se aplica una vez por serie, no por fold) | PREP (T1, V3) |
| PERF-transformer-copy-allowlist | Desde #1504, `transform_numpy`, `transform_series` y `transform_dataframe` copian siempre su entrada cuando hay transformador. Con los escaladores habituales es redundante. Idea: no copiar con una lista de tipos exactos de scikit-learn | P4 | | S | Sin empezar. Medido el 2026-11-23: de 0 a 5 % en flujos reales. Baja prioridad: valorar en detalle si merece la pena antes de hacerla | [detalle](roadmap_detalle/PERF-transformer-copy-allowlist.md) |
| TODO-multivariate-gap | Formato largo con varios niveles y `gap>0` en multivariante (`_validation.py`, buscar el TODO) | P4 | | S | Sin verificar: comprobar antes si es un caso real | R27 §5 |
| BUG-direct-fit-temp-folder | `ForecasterDirect.fit` y `ForecasterDirectMultiVariate.fit` con `n_jobs > 1` y matrices de más de 1 MB: si joblib no puede escribir en su carpeta temporal, fallan con un `PicklingError` sin explicar. El backtesting ya lo explica, pero solo en sus folds | P4 | | XS a S | Propuesta sin validar (2026-11-23), deducida del código: reproducirlo antes y ver si el caso es real. Ya pasaba en la 0.27 | [detalle](roadmap_detalle/BUG-direct-fit-temp-folder.md) |
| BUG-direct-n_jobs-resolved-at-init | `ForecasterDirect` y `ForecasterDirectMultiVariate` guardan en `self.n_jobs` el número ya resuelto en `__init__`: guardado con `n_jobs=-1` en una máquina de 32 CPU, en otra de 4 ajusta con 32 procesos (más lento, no falla) | P4 | | S | Ya pasaba en 0.27; #1513 solo lo documenta. Sin medir. Opciones: guardar lo pedido y resolverlo en `fit`, o volver a resolverlo al cargar | [detalle](roadmap_detalle/BUG-direct-n_jobs-resolved-at-init.md) |
| BUG-ms-exog-negative-step | `ForecasterRecursiveMultiSeries` con series de `RangeIndex` de paso negativo y exog: con pandas 2.3.3, `fit` da un `TypeError`; con pandas 3.1.1 entrena sin la exog y `predict(exog=...)` falla después. Decidir si el paso negativo se admite | P4 | | S | Reproducido el 2026-11-24 con los dos pandas. Uso improbable; nadie lo ha reportado. Sin exog no se ha comprobado aquí | [detalle](roadmap_detalle/BUG-ms-exog-negative-step.md) |
| BUG-ms-backtesting-inplace-pipeline | `ForecasterRecursiveMultiSeries` con un `Pipeline` cuyo transformador escribe en su entrada (`StandardScaler(copy=False)`) predice mal sin aviso: la codificación de la serie se reescala en cada paso. Pasa en el backtesting sin intervalos y, con tipos mezclados en la matriz, también con `fit` y `predict` | P4 | | S | Sin empezar; fuera de la 0.28.0 (Joaquín, 2026-11-30). Arreglo propuesto y coste, en el detalle | [detalle](roadmap_detalle/BUG-ms-backtesting-inplace-pipeline.md) |
| BUG-ms-xgb-gblinear-predict | `ForecasterRecursiveMultiSeries` con `XGBRegressor(booster='gblinear')`: `predict` y los demás métodos de predicción dan `ValueError: data did not contain feature names...`; con `'ordinal_category'` falla antes, en `fit` | P4 (propuesta, por revisar) | | XS a S | Sin empezar. Reproducido el 2026-11-28 con XGBoost 3.4.1, igual en la 0.27.0: no es una regresión. Uso improbable; nadie lo ha reportado | [detalle](roadmap_detalle/BUG-ms-xgb-gblinear-predict.md) |
| QW-insample-residuals-replacement | Los residuos in-sample que pasan del tope (10.000) se muestrean con reemplazo (`rng.integers`) y los out-of-sample, sin él. Sin sesgo en el ancho del intervalo, solo más ruido. Cambiarlo altera los intervalos de las series largas | P4 (propuesta, por valorar) |  | XS | Medido el 2026-12-15. Sin empezar | [detalle](roadmap_detalle/QW-insample-residuals-replacement.md) |

## 6. Preprocessing

| ID | Qué | Prioridad | Requiere | Esfuerzo | Estado | Detalle |
|---|---|---|---|---|---|---|
| ISSUE-1509 | `reshape_exog_long_to_dict` deja una columna booleana como `object` en unas series y `bool` en otras, y MultiSeries rechaza el diccionario | P2 | | S | Abierto | [#1509](https://github.com/skforecast/skforecast/issues/1509) |
| BUG-wide-to-long-inferred-freq | `reshape_series_wide_to_long` con un índice sin frecuencia pierde valores sin aviso cuando pandas infiere una frecuencia que no es la de los datos: con fechas horarias en dos tramos de 9 horas separados por un hueco, `infer_freq` devuelve `BusinessHour` en lugar de `None`, no salta el `ValueError` de fechas irregulares y quedan 2 de 36 valores (con y sin zona horaria, pandas 2.3.3 y 3.1.1). En 0.27 también quedaban 2, con la frecuencia diaria que asumía. `TimeSeriesSplitter` ya no depende de ello (BUG-splitter-long-phase) | P2 | | S | Reproducido el 2026-11-22. Posible arreglo: aceptar la frecuencia inferida solo si su rejilla contiene todas las fechas del índice | `review_028/repro/wide_to_long_inferred_freq.py` |
| BUG-wide-to-long-negative-freq | `reshape_series_wide_to_long` devuelve un DataFrame vacío, sin aviso, cuando el índice tiene frecuencia negativa: un DataFrame diario con frecuencia, invertido con `df.iloc[::-1]` (`freq=<-1 * Day>`), da 0 filas en lugar de 20. Con las mismas fechas descendentes y sin frecuencia en el índice salen las 20 (ese camino ordena las fechas antes de inferirla) | P2 | | XS a S | Reproducido el 2026-11-24: igual en 0.27.0 (pandas 2.3.3) y en la rama `docs/028-review` con pandas 2.3.3 y 3.1.1. Causa probable, sin confirmar: `_asfreq_from_index` recibe la frecuencia negativa del índice. Posible arreglo: ordenar las fechas, o usar la frecuencia en positivo, también cuando el índice trae frecuencia. Mirar si `reshape_series_long_to_dict` y `reshape_exog_long_to_dict` tienen el mismo caso (sin comprobar). Junto con BUG-wide-to-long-inferred-freq (misma función) | Revisión del diff de DOC-028-review del 2026-11-23 (scripts no versionados) |
| QW-11 | `hour_of_week` y días de fin de semana del mes en `CalendarFeatures`, aviso con features anuales y menos de un año de datos, guía de codificación | P3 | D-QW11 | S | Medido (`hour_of_week`: -24 % de MAE con Ridge en horarias). Decisión pendiente D-QW11 | R27 §2 ("QW-11: análisis"); R27-repro/QW-11-calendar-analysis.py |
| FE-06 | Festivos en `CalendarFeatures` y `create_calendar_features`: feature `'holiday'` (0 o 1) a partir del índice, con el calendario de un país del paquete `holidays` (dependencia opcional) o con fechas propias. Los forecasters la generan solos al entrenar y al predecir, sin exógena | P3 | D-FE06 | M | Plan escrito el 2026-11-24, sin implementar. Criterio fijado ese día: se valora como forma cómoda, automática y robusta de añadir festivos, no por la mejora medida (no se amplía la medición de R27 §2). La versión 1 es solo el indicador; distancia, puentes y festivos por periodo, en la versión 2 (HOL §9). Comprobado con `holidays` 0.109: fuera de los años que cubre un país devuelve cero festivos sin aviso (España empieza en 2008) y el calendario de un mismo país cambia entre versiones, así que el plan lleva un aviso para cada caso. Pendientes las decisiones de diseño (D-FE06). Toca la misma lista `features` que QW-11 (cadena C12) | HOL; R27 §2 y §3 |
| API-calendar-week-period | Propuesta, por valorar: periodo por defecto de `week` 52 en lugar de 53 en `CalendarFeatures` (cíclica y spline). El año dura unas 52,18 semanas; con 53, la fase se desplaza en los años de 52 semanas (el 82 %) | P3 | | S | Medido el 2026-12-05: error de fase medio de 2,30 días con 52 y 2,62 con 53; MAPE del artículo py66 0,0740 con 52 y 0,0848 con 53. Falta un benchmark con varios datasets y semillas | [detalle](roadmap_detalle/API-calendar-week-period.md) |
| BUG-wide-to-long-reserved-names | `reshape_series_wide_to_long` falla si una serie (columna) se llama `value` (`ValueError: value_name (value) cannot match an element in the DataFrame columns`, de `pd.melt`) o `datetime` (`ValueError: cannot insert datetime, already exists`, de `reset_index`): errores de pandas que no dicen que el problema es el nombre de la serie. Con `series_id` funciona | P3 | | XS | Reproducido el 2026-11-24: igual en 0.27.0 (pandas 2.3.3) y en la rama `docs/028-review` con pandas 2.3.3 y 3.1.1. Posible arreglo: nombres internos que no choquen con los de las series, o un error claro que nombre la columna | Revisión del diff de DOC-028-review del 2026-11-23 (scripts no versionados) |
| FE-03 | Ventanas estacionales en `RollingFeatures` (`season_length`) | P4 | | M | Mejora el MAE un 2 % y solo con árboles | R27 §3; R27-verify/FE-03-*.md |
| DISC-1153 | Asimetría en `RollingFeatures` y errores difíciles de diagnosticar en window features propias | P4 | | S a M | Sin verificar. FE-03 reduce parte de la necesidad | [Discusión 1153](https://github.com/skforecast/skforecast/discussions/1153) |
| TODO-rolling-classification | TODO de `RollingFeaturesClassification` en `skforecast/preprocessing/_preprocessing.py` | P4 | | XS | Menor | R27 `work/phase1_product_context.md` (`402be62d6`) |

## 7. Stats

| ID | Qué | Prioridad | Requiere | Esfuerzo | Estado | Detalle |
|---|---|---|---|---|---|---|
| BUG-ets-freeze-params | Con error o estacionalidad multiplicativos, `Ets` acepta niveles y predicciones no positivos: `backtesting_stats` con un `Ets` automático y `freeze_params=True` (por defecto) puede predecir -1e10. Desde la 0.27.0 | P1 | | S | El arreglo escrito en #1550 (`5f020a070`) empeora o rechaza 9 ajustes válidos: retirado de esa PR (2026-12-10). Propuesta en dos fases, por valorar. Remedio: `freeze_params=False` | [detalle](roadmap_detalle/BUG-ets-freeze-params.md); scripts en `dev/ets_freeze_params/` |
| BUG-stats-last-window (antes HANDOFF-STATS-LW) | `ForecasterStats.fit(store_last_window=False)` y después `predict(last_window=...)`: `AttributeError: 'NoneType' object has no attribute 'name'` (el `rename` que añadió T6). Pasa con Arima y Sarimax | P2 | | S | Reproducido el 2026-11-19 | UTILS §5; R27 §5 (HANDOFF-STATS-LW) |
| QW-ets-m-over-24-silent | `Ets(m=52)` (cualquier `m > 24`) ajusta sin avisar un modelo sin estacionalidad: en una serie semanal con estacionalidad anual selecciona `Ets(AAdN)` | P2 | | XS | Sin hacer. Escrito en `5f020a070` (`IgnoredArgumentWarning` en la selección automática, no con `seasonal=False`; docstring y skill) y retirado de #1550 el 2026-12-10 con BUG-ets-freeze-params, del mismo commit: va con él | Hallazgo H4 de la revisión del selector (`58e09f9:dev/forecaster_finder/REVISION.md`); ningún notebook de `docs/` usa `m > 24` (2026-12-01) |
| QW-ets-seasonal-m1 | `Ets` con un modelo estacional (`'AAA'`, `'ANA'`...) y `m=1` (por defecto) ajusta sin avisar un modelo sin estacionalidad: el nombre dice `Ets(AAA)`, pero no hay estados estacionales y `'ANA'` predice igual que `'ANN'`. Es el caso de `Arima` que corrige #1605 | P2 | | XS | Visto el 2026-12-15 en una serie mensual. Falta ver la selección automática y elegir entre `ValueError` y aviso (propuesta, por valorar) | Reproducir: `Ets(model='ANA')` frente a `Ets(model='ANN')` con el `m` por defecto; conviene hacerlo con QW-ets-m-over-24-silent |
| PERF-02 | Ajuste de Ets y Sarimax de 3 a 70 veces más lento con carga en la máquina | P3 | | S | Volver a medir: BUG-08 (#1425) cambió el escenario | R27 §4; R27-repro/PERF-02.py |
| DEP-arima-dictstyle | `FutureWarning` sin versión desde la 0.22 (`_arima_base.py`) | P3 | D-ARIMA | S | Decisión pendiente D-ARIMA | R27 §6 |
| PERF-arima-seasonal-kalman | Kalman de Arima estacional más rápido (14 ms por evaluación, 729 evaluaciones con n=5000 y m=24) | P4 | | L | | R27 §5; `402be62d6:dev/roadmap_0.27.0/work/lens_stats.md` |
| MAINT-arima-unused-constants | Dos constantes de `_arima_base.py` que no usa nadie: las funciones `@njit` escriben el valor a mano. `_JACOBIAN_STEP_SIZE` (`h = 1e-3` en `compute_arima_transform_gradient`, con una raya larga en el comentario) y `_DIFFUSE_INNOVATION_VARIANCE_THRESHOLD` (`F < 1e4`, dos veces en `_arima_kalman_core`). Cambiar la constante no cambia nada. Usarlas en las funciones o borrarlas | P4 | | XS | Encontrado el 2026-11-23 (revisión de BUG-njobs-temp-folder). Sin efecto en los resultados. Si se usan en las funciones, comprobar que los resultados no cambian (numba toma las constantes del módulo al compilar, con `cache=True`) | Buscar los dos nombres en `skforecast/stats/arima/_arima_base.py` |

## 8. Utilidades, documentación, experimental y deep learning

| ID | Qué | Prioridad | Requiere | Esfuerzo | Estado | Detalle |
|---|---|---|---|---|---|---|
| BUG-utc-midnight-anchored-freq | Un índice con zona horaria, frecuencia anclada (`W`, `MS`) y fechas a una hora local que es medianoche UTC (las 19:00 de `America/New_York` en invierno, las 20:00 en verano), sin cambio de hora dentro, se toma por un índice en pasos UTC (`_is_utc_anchored_index`) y `_date_range_from_index` genera las fechas en UTC con una frecuencia cuyo ancla es del calendario local (los domingos locales son lunes en UTC). `reshape_series_wide_to_long` y `reshape_series_long_to_dict` conservan 0 de 6 valores, y las predicciones de `ForecasterRecursive` salen con otras fechas (sábados en lugar de domingos, último día del mes en lugar del primero), sin aviso. Las salidas largas de `TimeSeriesSplitter` ya no dependen de ello (BUG-splitter-long-phase) | P2 | | S | Reproducido el 2026-11-23: igual en 0.27.0 y 0.28.x, pandas 2.3.3 y 3.1.1. Con `D` y con `MS` a las 19:00 en verano sale bien. Variante diaria, comprobada el 2026-12-01 con pandas 2.3.3 y 3.1.1: datos diarios en calendario local a la hora que en invierno es medianoche UTC (las 01:00 en `Europe/Madrid`), con una ventana sin cambio de hora, se toman por pasos UTC, y las fechas predichas tras el cambio salen desplazadas una hora (02:00 en lugar de 01:00; 3 de 350 en un backtesting de 35 folds de 10 pasos). El backtesting las deja fuera de las métricas con un aviso (#1556), y quitar la zona horaria lo evita. Posible arreglo: usar los pasos UTC solo si la fecha inicial en UTC cumple la frecuencia (`freq.is_on_offset`). Código compartido: ejecutar los tests de los llamadores | `review_028/repro/utc_midnight_anchored_freq.py` |
| BUG-daily-utc-steps-ambiguous | Índice con zona horaria en pasos UTC a una hora que no es medianoche UTC (datos diarios a las 12:00 UTC en `Europe/Madrid`) cuya ventana (`last_window`) no contiene un cambio de hora: `_is_utc_anchored_index` no lo puede distinguir de uno en pasos locales y elige los locales, así que las fechas predichas que cruzan el cambio salen desplazadas una hora (13:00 en lugar de 14:00), sin aviso, con pandas 2 y 3. Con pandas 3, `predict` con el `exog` real lanza `ValueError`. Con pandas 2, que admite `freq='D'` en ese índice, `predict` acepta el `exog` (el atajo de `_check_exog_alignment` ve la misma frecuencia) y el backtesting deja fuera de las métricas las fechas desplazadas, con un `MissingValuesWarning` (#1556): basta un fold cuyo horizonte cruce el cambio sin que su ventana lo contenga. Con `freq='24h'` sale bien en las dos versiones. Es la ambigüedad de la regla de reserva de `_is_utc_anchored_index` (solo reconoce pasos UTC a medianoche UTC); BUG-utc-midnight-anchored-freq es el caso contrario | P2 | | S a M | Reproducido el 2026-11-23: igual en 0.27.0 y 0.28.x; no afecta a `calculate_distance_from_holiday` (los festivos son fechas del índice). Posible arreglo: decidir la convención en `fit` con el índice de entrenamiento, que suele contener un cambio de hora, y guardarla, en lugar de deducirla de cada ventana; como mínimo, documentar `'24h'` para datos en pasos UTC. Junto con BUG-utc-midnight-anchored-freq (misma función). Añadido el 2026-11-24 (revisión de DOC-028-review): la misma regla de reserva falla también a medianoche UTC en las zonas donde esa hora es medianoche local en invierno, porque solo toma por pasos UTC los que están a medianoche UTC y no a medianoche local. Datos diarios a las 00:00 UTC en `Europe/London`, `Europe/Lisbon` o `Europe/Dublin`, `freq='D'` con pandas 2, entrenamiento hasta el 2021-03-21 y 14 pasos: 7 fechas predichas desplazadas una hora (00:00+01:00 en lugar de 01:00+01:00), igual en 0.27.0; con `'24h'`, bien con pandas 2 y 3. En `Europe/Madrid` y `America/New_York` a medianoche UTC, bien. Las notas y la FAQ de la 0.28.0 ya dicen la excepción | Revisión de #1505 del 2026-11-23 (scripts no versionados) |
| BUG-splitter-positional-cuts | `TimeSeriesSplitter` corta todas las series de un grupo por las posiciones de la primera: con un diccionario de series con tramos distintos, `split_by_date(end_train='2023-01-07')` deja en train fechas hasta el 11 de enero de una serie que empieza el día 5, y `split_by_size(train_size=7)` con series de 10 y 14 valores deja 4 valores de la larga fuera de todos los splits, sin aviso. El docstring pide "identical indexes" en un diccionario, pero nada lo comprueba | P2 | | S | Reproducido el 2026-11-23: igual en 0.27.0 y 0.28.x, pandas 2.3.3 y 3.1.1. Las mismas series en un DataFrame largo con MultiIndex se rechazan (`ValueError`, sin frecuencia). Decidir: error si los índices no son idénticos, o cortar cada serie por fecha. Del mismo módulo, errores visibles e iguales en 0.27.0: las salidas largas con `RangeIndex` y `split_by_date` con un split vacío dan `TypeError` (`data index must be a pandas DatetimeIndex`), y `split_by_size` con un split vacío devuelve un `'long_multi_index'` con solo el nivel `series_id` | `review_028/repro/splitter_positional_cuts.py` |
| BUG-splitter-pandas2-dst-union | Con pandas 2, las salidas `'wide'`, `'long'` y `'long_multi_index'` de `TimeSeriesSplitter` dan un `AssertionError` sin mensaje con un diccionario de series diarias con zona horaria y tramos distintos, cuando un split une dos series solapadas y la primera acaba el día de un cambio de hora. Viene de `DatetimeIndex.union` (lo llama `pd.DataFrame.from_dict`): en pandas 2 `'D'` es un paso fijo de 24 horas y las fechas de `date_range` con zona horaria son días de calendario. `'dict'` está bien | P2 | | XS | Reproducido el 2026-11-23: igual en 0.27.0 y 0.28.x con pandas 2.3.3; con pandas 3.1.1 no falla. `ForecasterRecursiveMultiSeries` (`fit`, `predict` y backtesting) con el mismo diccionario funciona. Solo con tramos distintos: si BUG-splitter-positional-cuts exige índices idénticos, desaparece. Si no, construir la unión de fechas sin `union` (`append`, `unique` y `sort_values`) o esperar a MAINT-drop-pandas2 | `review_028/repro/splitter_pandas2_dst_union.py` |
| DOC-choosing-forecaster-evidence | Corregir `skills/choosing-a-forecaster/SKILL.md`, `skills/statistical-models/SKILL.md` (líneas 15 y 24), `skills/baseline-forecasting/SKILL.md`, el consejo 6 de `llms-base.txt` (línea 724) y la frase de *Comparing forecasting models* que dice que nada se reentrena (AutoARIMA y AutoETS sí) con el estudio de protocolo justo (ML reentrenado en cada bloque; 26 datasets, un voto por dataset): Chronos-2 tuvo menos error que LightGBM en 14 de 16 datasets con una serie y nada conocido a futuro, en 5 de 7 con variables conocidas a futuro y en 8 de 10 con varias series, y no quedó peor que el naive en ninguno; LightGBM sin ajustar quedó peor que el naive en 7 de 16 datasets de una serie sin variables; en mensual y trimestral, ARIMA y ETS superan a ese LightGBM en 6 de 8 datasets y no aportan en diario; con 20 pruebas de búsqueda en validación, LightGBM supera a Chronos-2 en 7 de 33 pares de dataset y tipo de datos y el ajuste lo empeora en 11. Sustituir "machine learning-first" y los "START HERE" por la regla de los dos candidatos con papeles distintos (texto propuesto en FINDER §6.9, pendiente de D9). Más los errores verificados en el código (matriz de capacidades, también las importancias del clasificador; `Arima(order=None)` sin `m`; `interval_method` inexistente en Stats; licencias de los fundacionales; baseline multiserie y de clasificación). Incluye llevar el estudio a `benchmarks/forecaster_finder/` | P2 | | M | **Hecho el 2026-11-28, PR #1550**: estudio en `benchmarks/forecaster_finder/`, correcciones de las skills y de `llms-base.txt` y bloque de reglas de la skill generado desde la fuente del selector | FINDER §4.6, §4.7, §5, §6.9, §7.3 (fase 0); FINDER-REV H1, H11, §7, §8 |
| BUG-skops-tz-dst | skops guarda pero no carga un forecaster con índice diario (`freq='D'`) de UTC a una zona local cuya `last_window_` cruza un cambio de hora: `ValueError ... does not conform to passed frequency D` en `_compose_index`. Reconstruir el índice sin validar la frecuencia, o documentarlo | P2 | | S | Reproducido el 2026-11-21: previo (igual en 0.27.x) y también de pandas 2 a pandas 2. Con `'24h'` carga en las dos direcciones. Visto también con `'MS'` de UTC a `America/New_York` al cargar con pandas 3. Mirar a la vez (2026-11-23, revisión de BUG-load-pytz; medido con `_decompose_index` y `_compose_index`, sin reproducir con ficheros): un forecaster guardado con pandas 2 y cargado en pandas 3 con zona de `pytz` `'Etc/UTC'` o `pytz.FixedOffset` da `ValueError` ("cannot be rebuilt from its name") al guardarlo con skops; con la misma versión de pandas al guardar y al cargar, `'Etc/UTC'` funciona | REV28 §2; `repro/skops_tz_dst.py` |
| BUG-rnn-old-pickle | `ForecasterRnn` guardado con 0.27: `fit`, `set_params` y el backtesting con `initial_train_size` dan un `AttributeError` (`warm_start`, `_initial_compile_config`, `_initial_weights`). Las notas lo documentan; falta un `ValueError` que diga que hay que crearlo de nuevo. Además, el `fit` fallido deja el forecaster como no ajustado (`predict` da `NotFittedError` hasta volver a cargarlo), porque `fit` pone `is_fitted = False` antes del reinicio: el `ValueError` tiene que saltar antes de tocar `is_fitted` | P2 | | XS | Reproducido el 2026-11-21 (keras 3.15.1, torch 2.15). No se toca en la 0.28.0 (Joaquín, 2026-11-29): el error es visible y las notas lo documentan | REV28 §5; `repro/rnn_old_pickle.py` |
| BUG-rnn-short-exog | `ForecasterRnn` con una `exog` que empieza después de las primeras `window_size` observaciones (`len(exog) == len(series) - window_size`), longitud que `_create_train_X_y` acepta y que su mensaje de error presenta como válida: `_create_lags(exog)` trata la exog como si tuviera la longitud de `series`, así que `exog_train` sale con `window_size` filas menos que `X_train` y desplazada `window_size` posiciones, y `fit` falla con un error de keras poco claro (`ValueError: Data cardinality is ambiguous`). Arreglo: con la exog corta, tomar las ventanas de los pasos desde su primera fila; test con las dos longitudes que compruebe los valores de `exog_train`. Comprobar si `predict` y `create_predict_X` tienen el mismo problema (sin mirar) | P2 | | XS a S | Reproducido el 2026-11-28 sobre `0.28.x` (`f85edb77f`; 30 días, `lags=3`, `steps=2`: `X_train` de 26 filas y `exog_train` de 23; keras 3.15.1 con torch) | `dev/train_matrices_review/rnn_short_exog.py` |
| DOC-intro-forecasting-review | Seguimiento de la revisión de la página de introducción y de la guía de backtesting: comparar impresiones y vistas a los tres meses de publicarse | P3 | | S | Lo demás está hecho en la rama `docs/intro-forecasting-review`; las imágenes de lags y estrategias y los tres diagramas PNG de backtesting, en DOC-forecasting-animations. Prioridad propuesta, por valorar | [detalle](roadmap_detalle/DOC-intro-forecasting-review.md) |
| QW-07 | Mensajes de error accionables en cuatro puntos | P3 | | S | (a) y (b) reproducidos con los mensajes antiguos. El prototipo no se guardó | R27 §2; R27-verify/QW-07-qw.md |
| DOC-foundation-install-notes | Quitar las notas "tirex-2 requires Python >= 3.11", redundantes desde que la 0.28 exige Python 3.11: los docstrings y el mensaje del `ImportError` de `TiRex2Adapter`, su test, los skills de foundation, `tools/ai/llms-base.txt` y una celda de la guía de foundation | P3 | | XS | No empezado. Sin bloqueo: #1532, que cambiaba las mismas líneas, está fusionada (#1582) | [detalle](roadmap_detalle/DOC-foundation-install-notes.md) |
| DOC-feature-engineering-skill-size | Adelgazar `skills/feature-engineering/SKILL.md` (6.244 tokens de un límite de 6.500): mover el detalle de "Rolling Features" (1.918 tokens) a `references/rolling-stats-reference.md`, que ya existe. Su próxima edición puede hacer fallar `--check` en una PR ajena | P3 | | XS a S | No empezado. En una PR propia; los límites entran con #1586. Fila, prioridad y alcance propuestos, por valorar (Javier, 2026-12-09) | [detalle](roadmap_detalle/DOC-feature-engineering-skill-size.md) |
| DOC-lightgbm-reproducibility | Con `n_jobs=None` (su valor por defecto), LightGBM 4.7 entrena con todos los núcleos físicos, ignora `OMP_NUM_THREADS` y sus resultados cambian de una ejecución a otra: dos backtestings idénticos del código actual difieren; con 600 árboles y submuestreo el MAE de algunas series cambia hasta 0,4 entre dos ejecuciones, y hasta un 8 % frente a los valores publicados en el artículo. Nota en la documentación (FAQ de reproducibilidad o guías con LightGBM): fijar `n_jobs` (comprobado con `n_jobs=1`) o `deterministic=True` (documentado por LightGBM, sin comprobar aquí). En los tests, 211 creaciones de `LGBMRegressor` no fijan `n_jobs`; con sus datos pequeños no se han visto fallos, pero es lo primero que mirar ante uno intermitente | P3 | | XS | Visto el 2026-11-19 con el artículo py59. Visto otra vez el 2026-11-20 (informe externo, Linux, 7 ejecuciones de la búsqueda de py59 con `OneStepAheadFold`, igual en la 0.27.0 y en `0.28.x`): el mejor trial y el tercero no cambian, pero los puestos 5, 6 y 10 cambian en el primer o segundo decimal, así que el orden de una búsqueda con trials igualados puede cambiar. Al escribir la nota: LightGBM recomienda `force_row_wise=True` o `force_col_wise=True` junto a `deterministic=True` (sin comprobar aquí) | NPREV §10.2 |
| DOC-analytics-review | Sesión de revisión, con Fable (modelo de Claude), de los datos de Google Analytics y Search Console de skforecast.org, para ver qué conclusiones se sacan para la documentación: qué páginas y consultas traen el tráfico y qué conviene proteger o mejorar | P3 | | S | Pendiente, pedida por Javier el 2026-12-04; prioridad propuesta, por valorar. El detalle tiene un primer análisis (2026-12-05) y los datos que faltan | [detalle](roadmap_detalle/DOC-analytics-review.md) |
| DOC-old-versions-followup | Lo que queda tras DOC-old-versions-canonical (#1575) y el `_redirects` de Netlify: comparar Search Console el 2027-01-03 y el 2027-01-31 con la exportación previa; valorar con Analytics reglas para la documentación sin versión de la raíz (`/api/`, `/guides/`) y más entradas en `RENAMED`; el banner de las versiones antiguas dice "unstable development version" | P3 | | S | Propuesta del 2026-12-06, por valorar | [#1575](https://github.com/skforecast/skforecast/pull/1575); [#1576](https://github.com/skforecast/skforecast/pull/1576) |
| DOC-notebook-img-redo | Rehacer las imágenes que DOC-notebook-img-alt dejó anotadas: los dos diagramas de bootstrapping (3,4 y 3,2 MB, y una fórmula sin el acento circunflejo), el GIF de backtesting de la guía de foundation y la leyenda del GIF de CRPS | P3 | | S | Propuesta del 2026-12-09, por valorar (Javier pidió apuntarla). Sin empezar. La gráfica de longitud de contexto ya está rehecha (#1618) | [detalle](roadmap_detalle/DOC-notebook-img-redo.md) |
| DOC-foundation-benchmark-data | Ampliar los datos del benchmark de modelos foundation: más dominios y frecuencias en las series posteriores a los pesos (hoy tres fuentes, diarias y horarias) y más casos con variables conocidas de antemano (hoy 10 de 31) | P3 | | M | Propuesta, por valorar (2026-12-11), también su prioridad. No entra en la 0.28.0; encaja al repetir el benchmark en una versión menor | [detalle](roadmap_detalle/DOC-foundation-benchmark-data.md) |
| DOC-foundation-benchmark-sizes | Tabla plegada en "Details" del benchmark de modelos foundation con todos los tamaños de los modelos que tienen varios (Chronos-3, Chronos-2, Timestral y TimeH2O): si compensa uno mayor | P3 | | S | Propuesta, por valorar (2026-12-16), también su prioridad. No entra en la 0.28.0. Faltan por medir tres de Timestral, uno de TimeH2O y `chronos-3-large` | [detalle](roadmap_detalle/DOC-foundation-benchmark-sizes.md) |
| ISSUE-1131 | Exógenas as-of. FOUND-past-only-exog (#1591) cubre la parte foundation; #1476 (guía de exógenas pronosticadas, Refs #1131) está abierta | P3 | D-1131 | L | Decisión pendiente D-1131 (alcance del resto) | [#1131](https://github.com/skforecast/skforecast/issues/1131); #1476 |
| FE-splitter-export | Exportar `TimeSeriesSplitter` en `skforecast.experimental`: hoy `skforecast/experimental/__init__.py` está vacío y la clase solo se importa del módulo privado (`from skforecast.experimental._splitter import TimeSeriesSplitter`), que es lo que muestran el ejemplo de su docstring (desde DOC-028-review) y `docs/api/experimental.md` | P3 | | XS | Propuesta, por decidir: exportarla la hace API pública con bugs abiertos (BUG-splitter-positional-cuts, BUG-splitter-pandas2-dst-union); mejor después de ellos. Al hacerlo: el import en `tools/ai/llms-base.txt` (`--check` lo compara con el `__init__.py`), el ejemplo del docstring, `docs/api/experimental.md` y la nota de versión | REV28 §7 (punto 18); plan de DOC-028-review |
| MAINT-save-versions | Guardar en `save_forecaster` las versiones de pandas, numpy, scikit-learn y Python y avisar en `load_forecaster` solo si cambia una versión mayor | P3 | | S | Propuesta. Sin atributos nuevos obligatorios | P3 §12 |
| FEAT-forecaster-finder | Selector "Build your first comparison" (gancho "Not sure which one to use?" en la portada); ubicación propuesta: pestaña *Quick start*, segunda entrada, enlazado desde la portada, el notebook *Quick start* y *Choosing a model* (D10, FINDER §6.5): 4 filas de opciones en inglés en una pantalla (qué predices, cuántas series, un valor por..., qué sabrás a futuro) y un resultado con un titular ("Start with Chronos-2, then try to beat it with LightGBM", más ARIMA como referencia en mensual y trimestral), una frase sin cifras comprobada contra el estudio, el código, copiar prompt y enlace compartible; las cifras, en una sección "How we chose these rules". En 3 pasos: fuente única y página estática generada (útil por sí sola), bloque interactivo encima, medición a las 8 semanas. El fragmento es la configuración medida, se ejecuta sin avisos y con una historia mínima razonable | P3 | DOC-choosing-forecaster-evidence | L | **Fases 1 y 2 hechas el 2026-11-28, PR #1550**: página en *Quick start* (`docs/quick-start/choose-a-forecaster.md`), fuente única y generador en `tools/docs/forecaster_finder/`, CI propio, ganchos en la portada, la introducción, el notebook *Quick start*, el README y las guías. Pendiente: revisar y fusionar la PR, prueba manual de Colab y la fase 3 (medición a las 8 semanas) | FINDER §6, §7.3 (fases 1 a 3); FINDER-REV §6.3, §7, §8 |
| MAINT-warnings-stacklevel | Los avisos señalan la línea interna que los lanza (`Location : skforecast/utils/utils.py:NNNN` en los paneles), no el código del usuario: 149 de las 190 llamadas a `warnings.warn` del paquete no pasan `stacklevel`. Usar en todas `_find_stack_level`, que ya usan las búsquedas | P3 | | M | Propuesta del 2026-12-06, por valorar. Cambia el `Location` y el filtrado por módulo. Foundation: aquí, en un PR propio | [detalle](roadmap_detalle/MAINT-warnings-stacklevel.md) |
| UTILS-save-path (antes HANDOFF-SAVE-PATH) | `save_forecaster` devuelve la ruta final del fichero (hoy `None`) | P4 | | XS | Propuesta | UTILS §5; revisión de utils §5.3 |
| FE-load-pytz-zoneinfo | Cargar sin `pytz` un forecaster guardado con una zona horaria de `pytz`, reconstruyéndola como `zoneinfo`, o una utilidad que convierta un forecaster ya cargado. Hoy el remedio es `pip install pytz` (nota de BUG-load-pytz): volver a guardar con joblib, pickle o cloudpickle en pandas 3 conserva la dependencia, y `ForecasterStats`, `ForecasterRnn` y `ForecasterFoundation` no tienen la salida de skops | P4 | | S a M | Solo con demanda: con `pytz` instalado el fichero carga y predice igual. Prototipo del 2026-11-23, sin guardar: un `pickle.Unpickler` que convierte `pytz._p` en `zoneinfo.ZoneInfo` carga 5 forecasters (`.pkl`) con las mismas predicciones. Costes: joblib necesita su `NumpyUnpickler` privado o un módulo falso global en `sys.modules`; hay que cubrir también `pytz._UTC` y `pytz.FixedOffset`; la clase de la zona cambia sin avisar, y un `datetime` localizado por `pytz` en la hora repetida de un cambio de hora cambia de instante (medido por el revisor) | Descripción de [#1536](https://github.com/skforecast/skforecast/pull/1536) (BUG-load-pytz) |
| UTILS-equivalent-date-last-window | `ForecasterEquivalentDate` guarda la serie entera en `last_window_` (offset mayor que los datos) | P4 | | S | Dudoso: probablemente descartar | Revisión de utils §5.8 (`2377adb24`) |
| BR-synthetic-data | Generador sintético de paneles (rama `feature_synthetic_data_generator` en origin, muy por detrás): rebase y decidir si va en `experimental` o `datasets` | P4 | | M | Sin verificar | R27 §5 |
| ISSUE-974 | skforecast como motor de reducción de sktime | P4 | | L | Sin verificar; estratégico, sin actividad | [#974](https://github.com/skforecast/skforecast/issues/974) |
| FEAT-finder-probabilistic | Quinta fila opcional del selector, "Do you also need the uncertainty?" (no, un rango, varios percentiles, totales o la probabilidad de un suceso), que añade al código el método que corresponde a cada candidato por capacidad. Los residuos out-of-sample, el nivel y los bins van fijos en el código: son configuración. Necesita antes un estudio con el protocolo justo: cobertura, anchura, WIS, cobertura por paso y tiempo de conformal, bootstrapping, cuantiles nativos y paramétricos, con el criterio de decisión fijado antes de medir | P4 | FEAT-forecaster-finder (fase 3 con decisión de mantener) | M | Reducida el 2026-11-27 de una extensión con 3 o 4 preguntas a una fila; reglas por capacidad verificadas en el código, sin medir | FINDER §8; FINDER-REV H18 |
| DOC-ms-xgb-ordinal-category | Con XGBoost anterior a 3.3 (con Python 3.11 no hay otro), `ForecasterRecursiveMultiSeries` con `encoding='ordinal_category'` y `categorical_features=None` da en `fit` el error de XGBoost si el estimador no lleva `enable_categorical=True`. Igual en la 0.27.0. Documentarlo | P4 | | XS | Propuesta del 2026-11-29, por valorar. Visto en #1552; con `categorical_features='auto'` (el valor por defecto) no falla | #1552 |

## 9. Backlog sin fila (P4; aplazados en el triaje de la 0.27.0)

Una línea cada uno; retomar si aparece demanda. Detalle en R27 §7.

- Agregar los avisos por serie en paneles grandes (M; junto a QW-14 y CAT-T4).
- Columna de tiempo por combinación en grid y random (valor bajo: `bayesian_search` ya lo da en `study.trials_dataframe()["duration"]`).
- Calibración conformal de los cuantiles nativos de foundation (M; medir antes la cobertura con `coverage`).
- `search_space="auto"` (M; rangos opinables y mantenimiento continuo).
- `static_features` en modelos globales (M a L; existe la alternativa de exog en dict).
- Pesos de decaimiento temporal para `weight_func` (nicho; la alternativa son 3 líneas).
- Compilación numba de Arima en el primer uso (11,5 s, se paga una vez por entorno).
- Filas con NaN de cada paso de Direct y DMV con `dropna_from_series=True` calculadas una vez (máscaras de filas de los lags y de la exog, combinadas con el desplazamiento de cada paso) en lugar de `pd.isna` sobre la matriz de cada paso (S; no viene de R27). Medido el 2026-11-28 (pandas 3.1.1, `ForecasterDirect`, 20 000 filas, 24 pasos, 24 lags, 10 exógenas, Ridge, `n_jobs=1`): `_filter_nan_X_y_step` es el 5 % del `fit` (0,010 de 0,21 s), y nada con un modelo caro. Script: `dev/train_matrices_review/window_features_share.py`.
- Orden estable de las series en los avisos que imprimen un `set` (XS; no viene de R27): por ejemplo, el `MissingExogWarning` de `check_predict_input` ("`exog` does not contain keys for levels {'l2', 'l1'}") cambia de texto entre procesos según la semilla de hash, y `sorted()` lo fija. Visto el 2026-11-24 en la batería de equivalencia de BUG-ms-exog-rangeindex: 12 diferencias falsas, que desaparecen con `PYTHONHASHSEED=0`.

## 10. Decisiones pendientes

Las de producto, con la propuesta que se hizo. Cerrar antes de implementar el elemento.
Cerradas el 2026-11-20, cada una en la fila de su elemento: D-NP2 = (a') (BUG-ms-fit-dataframe-categorical), D-NP3 = todo a float, NA a NaN (PERF-exog-float-matrix, hecho en #1542, sección 13), D-T3 = (a) (CAT-T3, hecho en #1544, sección 13), D-T4 = (a) (CAT-T4) y D-PREDICT-PUBLIC = no (PERF-predict-numpy). Cerrada el 2026-12-01: D-TIMEH2O (las quince decisiones de la especificación de FOUND-timeh2o, hecho en #1563, cada una en su campo `Decisión:`, sección 6 de `d5cbf5601:dev/timeh2o_adapter/research_timeh2o_adapter.md`).

| ID | Elemento | Pregunta y propuesta |
|---|---|---|
| D-BUG02 | BUG-02 | Quedarse con la última predicción de cada fecha es deliberado. Propuesta: parámetro nuevo en `TimeSeriesFold` con el comportamiento actual por defecto y aviso cuando `fold_stride < steps`; cambiar el defecto, solo anunciado y en otra versión |
| D-FE05 | FE-05 | Nombre (propuesta: `compare_forecasters` en `model_selection`); métricas sobre los puntos comunes por defecto (propuesta: sí, con aviso y `common_points=False`); alcance de la v1 (propuesta: una serie con todas las familias, y multiserie con modelos globales y foundation; modelos locales por serie en la v2). Entrada como dict `{nombre: forecaster}` |
| D-QW11 | QW-11 | Qué features entran. Las nuevas no entran en la lista por defecto (`features=None`). Los indicadores `month_start`, `month_end`, etc., solo por paridad con feature-engine y mlforecast: medido, no aportan en las 8 series diarias |
| D-FE06 | FE-06 | Decisiones de diseño D1 a D8 de HOL §3, cada una con su propuesta: cómo se activa (`'holiday'` en `features` más el parámetro `holidays`), forma de los parámetros (`holidays` y `holidays_kwargs`), extra `holidays` y versión mínima (`>=0.63`), avisos de años sin cobertura, de versión distinta del paquete y de frecuencias más gruesas que la diaria, nombre de la columna y categoría de los avisos. La pregunta anterior (si se hace con solo 2 series medidas) quedó sustituida el 2026-11-24 por el criterio de la fila de FE-06 |
| D-ARIMA | DEP-arima-dictstyle | Retirar el `FutureWarning` o fijar la versión en que se cumple |
| D-1131 | ISSUE-1131 | Alcance de lo que no cubren #1591 (FOUND-past-only-exog) y #1476 |
| D-NJOBS | NJOBS-cpu-count | `cpu_count()` frente a `cpu_count() - 1` |
| D-FINDER | FEAT-forecaster-finder | **Cerrada el 2026-11-28**: la barra de anuncios no se usa para el selector; gancho añadido en las páginas de ejemplos (FINDER §7.5). Aceptadas D9 y D10: D9, cómo se presentan LightGBM y Chronos-2 (aceptado: "Compare two forecasters: LightGBM and Chronos-2", cada uno con su papel, y el script en el orden baseline, LightGBM, Chronos-2; FINDER §6.9); D10, dónde va la página (aceptado: pestaña *Quick start*, segunda entrada, con el gancho en la portada; FINDER §6.5). Cerradas el 2026-11-28: D1 a D8 de FINDER §7.1 decididas (selector de una pantalla sin nada elegido al llegar; titular único "Start with Chronos-2, then try to beat it with LightGBM"; sin pregunta de prioridad; estudio ampliado a 26 datasets; arreglo de `Ets` en la rama `docs/forecaster-finder` (retirado de ella el 2026-12-10: BUG-ets-freeze-params); ARIMA como referencia; Colab con un único notebook de pegar). Lo que queda por comprobar antes de publicar, en FINDER §7.4 |
| D-FAR | FOUND-plan-04 a 09 | 21 decisiones abiertas de la sección 4 de `foundation_adapters_review/README.md`. Las 13 de los planes 02 y 03 (D11, D29 a D37, D-REG, D-Q y D-VER) se tomaron el 2026-12-09 y están en esa tabla y en la sección 6 de cada plan; D1 a D3, en #1478 (opción a). De las 21, según el triaje del 2026-12-09 (columna "Triaje" de esa tabla), 15 se pueden tomar ya, 3 hay que replantearlas (D12, D15 y D24) y 3 esperan a repetir la evidencia con la versión nueva del backend (D18, D23 y D25). Quedan además 3 decisiones sin id |
| D-NP4 | PERF-backtesting-ms-fast-path | Alcance de la primera versión. Propuesta: sin refit, `interval=None`, sin `return_predictors`, `n_jobs=1`, y `transformer_exog=None` o una lista blanca de transformadores fila a fila; el resto, por el camino actual |
| D-NP6 | BUG-equivalent-date-nan | NaN en `y`: propagarlo en los dos caminos (`offset` entero y `DateOffset`) o saltarlo en los dos |
| D-SKIPFOLDS | BUG-backtesting-refit-skipfolds | Qué significa saltar un fold con refit intermitente y `skip_folds`: si es intencionado que el entrenamiento se vuelva a extraer aunque ese fold no se ajuste, y que una serie se prediga con un modelo que no la vio |
| D-PERF03 | PERF-03 | Si las métricas en numpy pueden diferir en el último bit de las de scikit-learn (4e-16 en un caso) |
| D-CAT-LIST | CAT-list-union | Qué significa una lista en `categorical_features`: (a) lo que detecta `'auto'` más lo listado; (b) la lista exacta, con un error claro en `fit` si una columna no numérica queda fuera; (c) como está, con los puntos (2) y (7) de BUG-ms-fit-dataframe-categorical (aviso para la `category` de enteros y error claro para el texto). Propuesta de Joaquín (2026-11-24): (a), pendiente de la valoración que pide la fila. Desde el 2026-11-25 no bloquea la PR 1 de BUG-ms-fit-dataframe-categorical: solo condiciona CAT-list-incomplete y CAT-list-union. Para la valoración: con (a), una lista deja de limitar qué columnas se codifican y ya no protege del bug de ISSUE-1508 (un `transformer_exog` que devuelve numpy con una columna de texto: `'auto'` detecta todas las columnas como categóricas), así que ISSUE-1508 tendría que ir antes; deducido de la definición de (a) y del issue, sin ejecutar. Si sale (a), CAT-list-union no entra en la 0.28.0 (cambia modelos sin aviso en los forecasters de una serie) y la 0.28.0 lleva solo el aviso |
| D-CALIBRATED | CAT-calibrated-native | Qué hace el clasificador con un boosting dentro de `CalibratedClassifierCV`: (a) configurar las categóricas nativas en el modelo interno, que es lo que el forecaster pretendía (calibrar deja de cambiar cómo se tratan los lags); cambia los modelos de quien hoy calibra, necesita las guardas de la fila y reejecutar la celda de la guía de clasificación; (b) que `use_native_categoricals` sea `False` con el envoltorio, como con un `Pipeline` (CAT-T3): casi gratis, pero `features_encoding='categorical'` pasaría a dar `ValueError`, y está sin verificar que no cambie ningún modelo. Sin propuesta todavía |
| D-TF | MAINT-tensorflow (parte 3) | Qué hacer con `tensorflow` en el extra `all`. (a) Quitarlo, con nota de versión: quien instale `[all]` sin fijar `KERAS_BACKEND` verá el `ImportError` de la parte 1 en lugar de usar TensorFlow sin saberlo. (b) Mantenerlo una versión más: subir el límite a `<2.23`, quitar el marcador `python_version < "3.14"` (la 2.22 admite Python 3.14), quitar los `skipif` de Python 3.14 de los tests de TensorFlow y anunciar la retirada. Propuesta: (a), después de la parte 1 o en su misma PR |
| D-ORDEN | Todo | Nivel de cada fila, columna "Requiere" y orden y cadenas de la sección 11 (propuesta del 2026-11-21, por revisar) |

## 11. Orden de trabajo

Cómo se elige lo siguiente:

1. **Lo que está en curso no adelanta a lo de un nivel superior**: espera su turno por nivel.
   SEARCH-initial-trials (#1492) y la guía de #1476 (ISSUE-1131) son P3 y van después de
   P1 y P2.
2. **Las decisiones (sección 10) se abren en cuanto se sabe que hacen falta**: cuestan días de
   calendario, no esfuerzo. Primero las que bloquean un P1 o un P2: D-BUG02 y
   D-SKIPFOLDS. D-FAR ya no bloquea ningún P2: las decisiones de FOUND-plan-02 y 03 están
   tomadas y las que quedan son de planes P3. D-CAT-LIST no bloquea ningún P1: solo
   condiciona CAT-list-incomplete y CAT-list-union (P2).
3. **Por nivel, de P1 a P4**, con el nivel heredado de los requisitos. Dentro de un nivel:
   primero los resultados erróneos sin aviso, después los errores visibles, la documentación
   y el rendimiento; a igualdad, lo más barato y de menos riesgo, lo medido antes que lo
   estimado, y machine learning y foundation antes que stats y deep learning.
4. **Las cadenas mandan sobre el orden dentro del nivel**: los cambios de una cadena van
   seguidos y en su orden, y dos cadenas que tocan el mismo código no van en paralelo.
5. **Antes de publicar**: cerradas las regresiones de P1.1 y lo ligado a la publicación
   (sección 1).

### Selección de la 0.28.0 (2026-11-29)

Sale de la revisión general del roadmap del 2026-11-29, aceptada por Joaquín ese día.
Sustituye a la selección del 2026-11-25 (`git show 1aec69087:dev/ROADMAP.md`), cuyos
puntos 1 a 4 están hechos (#1546, #1548 y #1551, sección 13). El criterio es el de la
regla 5: bloquean las regresiones frente a la 0.27.0, lo ligado a la publicación (sección 1)
y lo que haría fallar la PR de la versión a `main`. Entre los P2 abiertos, solo
BUG-rnn-old-pickle es nuevo de la 0.28, y no se toca en esta versión (error visible que las
notas documentan; Joaquín, 2026-11-29); el resto son previos (sus filas lo dicen o vienen
de la revisión de la 0.27), así que no bloquean. Mientras dure la 0.28.0, esta selección manda
sobre el orden de las cadenas.

**Debe entrar (bloquea la publicación):**

1. REL-ci-full-028: hecho el 2026-12-01 sobre el código final (sección 13).
2. El resto de la sección 1: MAINT-bench-pandas3 con el código final,
   `/release-note consolidate`, REL-conda-forge-028 y REL-skforecast-ai-python311.
   DOC-028-changes-part6 y MAINT-docs-pandas3 están hechos (sección 13).

**Recomendado antes de publicar (barato, o sale con la versión):** hecho todo, en la
sección 13: BUG-backtesting-ytrue-missing-date (#1556), DOC-warning-panel-paths y
DOC-skills-percentiles-stale (#1555), y MAINT-test-deps e ISSUE-1507 (#1554).

**PR abiertas contra la 0.28.x:** entran las dos PR externas que añaden un adaptador de
foundation (decisión de Joaquín, 2026-12-08, que cambia la del 2026-12-01). Las dos
están hechas (sección 13): #1561 (ChakraTS, FOUND-chakrats) y #1532 (ci-proto,
FOUND-ciproto), esta con la condición cumplida de que el valor por defecto de
`context_length` sea un entero y no `None`.
Para las demás PR abiertas sigue la decisión del 2026-12-01: no entran en esta versión.

**Añadido el 2026-12-10 (Joaquín):** FOUND-past-only-exog entra en esta versión, como
segunda tarea de foundation: después del helper de versión de FOUND-plan-02 (sección 3.4
de su plan) y de FOUND-plan-03, y antes de la sección 3.1 de ese plan y de
BUG-found-bool-exog-nan (cadena C14). Si su prototipo descubre un problema de diseño, pasa
a la versión siguiente. MAINT-bench-pandas3 se mide después de fusionarla. Que el helper de
versión y FOUND-plan-03 entren también en la 0.28.0 se deduce de ese orden: no se ha
decidido de forma expresa. Hecho el 2026-12-11: el helper de versión (#1588),
FOUND-plan-03 (#1589) y FOUND-past-only-exog (#1591), en la sección 13.
MAINT-bench-pandas3 ya no espera por ellos.

**Añadido el 2026-12-11 (Javier):** DOC-foundation-guides y DOC-foundation-api-split entran
en esta versión, en una sola PR (#1618, sección 13).

**Añadido el 2026-12-15 (Joaquín):** FOUND-chronos3 entra en esta versión y está hecho
(#1613); la página de API, el catálogo y el benchmark del adaptador van en #1618. Que del resto de lo pendiente de
foundation no entre nada más en la 0.28.0 es una propuesta, por valorar.

**Aplazado el 2026-12-01 (Joaquín):** MAINT-pandas3-final-crossenv, el A/B de las
búsquedas, no se mide para la 0.28.0 (sección 2).

**Orden:** MAINT-bench-pandas3; `/release-note consolidate`; publicar, y después
REL-conda-forge-028 y REL-skforecast-ai-python311.

Sin comprobar: en la revisión no se ejecutó ningún script; que cada P2 sea previo sale de lo
que dice su fila.

### P1, en este orden

1. **Regresiones y fallos nuevos de la 0.28.x frente a la 0.27.0** (bloquean la publicación):
   ninguno abierto. Los de la revisión de la 0.28.x están cerrados (sección 13), y
   BUG-ms-backtesting-inplace-pipeline, que con CatBoost pasó de un error a predicciones
   erróneas con #1551, es P4 por lo raro del caso (Joaquín, 2026-11-30).
2. BUG-ets-freeze-params (S; sección 7): previo (desde la 0.27.0), así que no bloquea.
   Su arreglo se retiró de #1550 (2026-12-10); queda por decidir con Javier entre ese
   arreglo y la propuesta en dos fases.

### P2, por grupos

- **Resultados erróneos sin aviso en configuraciones poco habituales:**
  BUG-bayes-osa-categorical-param (XS a S; nivel propuesto, por valorar; C11),
  BUG-wide-to-long-inferred-freq y BUG-wide-to-long-negative-freq (misma función),
  BUG-utc-midnight-anchored-freq, BUG-splitter-positional-cuts, BUG-ms-fit-exog-rangeindex, BUG-rollingfeatures-nan, ISSUE-1506,
  ISSUE-1508, BUG-01
  (solo un aviso), QW-01, BUG-ms-exog-none-bool (C2),
  BUG-backtesting-refit-skipfolds (tras D-SKIPFOLDS), BUG-02 (tras
  D-BUG02, C6), QW-ets-m-over-24-silent (XS; escrito en el commit de BUG-ets-freeze-params,
  va con él) y QW-ets-seasonal-m1 (XS; nivel propuesto, por revisar).
- **Errores visibles:** BUG-stats-last-window, BUG-11, BUG-07, ISSUE-1509 (C2), QW-06 (C1),
  BUG-skops-tz-dst (C10), BUG-rnn-old-pickle (XS), BUG-rnn-short-exog (XS a S),
  MAINT-tensorflow (partes 1 y 2, en una PR; nivel propuesto, por revisar),
  BUG-splitter-pandas2-dst-union (XS,
  tras decidir BUG-splitter-positional-cuts),
  CAT-list-incomplete y CAT-list-union (tras D-CAT-LIST, C2), CAT-T4 (C2),
  BUG-ms-weighted-average-nan (XS a S) y BUG-search-all-trials-nan (C11).
- **Rendimiento:** PERF-expand-index-utc.

### P3 y P4

Sin orden fijo: se eligen por las cadenas, el esfuerzo y la demanda. El rendimiento, en el
orden de la subsección "Rendimiento y numpy interno".

### Cadenas

- **C1. Exog de `predict`:** QW-06 y QW-14 (comparten camino en Recursive y Direct). QW-06
  hereda la regla de BUG-ms-exog-rangeindex (#1540, sección 13): alinear solo con
  `DatetimeIndex`. Ese arreglo quedó solo en `check_predict_input`: no toca el
  `_create_predict_inputs` de multiserie que dejó #1530, así que C1 no choca con C2.
  BUG-ms-fit-exog-rangeindex es el mismo problema en `fit` (otra función) y va después.
- **C2. Dtypes y categóricas de la exog multiserie:** BUG-ms-exog-none-bool (reutiliza la
  matriz de tests de dtypes, `bool`, nullable y `pyarrow`, que escribió
  PERF-exog-float-matrix, #1542; ISSUE-1509 es el mismo problema en
  `reshape_exog_long_to_dict`: mirarlo a la vez; repetir su caso de `None` sobre #1548,
  que puede haberlo cambiado); CAT-list-incomplete (tras D-CAT-LIST); CAT-list-union (solo
  si D-CAT-LIST sale (a), y con ISSUE-1508 antes: con (a) una lista deja de limitar qué se
  codifica y ya no protege de ese bug); CAT-T4, MAINT-ms-predict-core y, cuando haya
  demanda, PERF-backtesting-ms-fast-path. MAINT-ms-fit-numpy-estimator parte de
  `0.28.x` con #1548 fusionada y rehace sus mismos tres puntos (`fit`,
  `set_in_sample_residuals` y la división one-step-ahead). Interferencia: el tope de filas
  de STUDY-fit-insample-binning, si se hace, cambia la predicción in-sample de `fit`, así
  que va antes o después de MAINT-ms-fit-numpy-estimator, que toca ese `fit`, no a la vez
  (la parte ya fusionada, #1520, solo cambia `_validation.py` y no interfiere).
- **C3. Foundation afinados:** BUG-04 (#1601), QW-05 (#1603 y #1612) y
  FOUND-adapter-arg (#1606) están hechos. Quedan FOUND-skops, que ya puede empezar, y
  FOUND-finetune-small.
- **C4. Planes de foundation:** FOUND-plan-02 (#1588, #1595 y #1600) y FOUND-plan-03
  (#1589) están hechos. Quedan, cada uno tras sus decisiones de D-FAR, 04, 05, 06 y 09
  en cualquier orden, y 07 antes de 08 (MAINT-numpy-timedelta-warning
  puede ir antes, por separado, y 07 lo da por hecho); al final, FOUND-plan-10-rerun. FOUND-plan-10-ci es independiente.
  FOUND-chronos3 está hecho (#1613) y se llevó de FOUND-plan-05 el mensaje del
  `ImportError` y la llamada al helper de versión (parte de CHR-P2).
  Cada adaptador tiene su módulo en `foundation/_adapters/` (FOUND-adapters-split, #1585),
  así que cada plan toca solo el suyo. Tres scripts de
  `dev/foundation_adapters_review/evidence/` sustituyen un nombre en
  `skforecast.foundation._adapters` y tienen que hacerlo en el módulo del adaptador antes de
  reutilizarse en FOUND-plan-07, 08, 09 y 10-rerun: `tabicl/proto_fixes.py` y
  `tabicl/verification/verify_tabicl.py` (`adapters.contextlib`, en `_adapters._tabicl`), que
  no fallan pero dejan de tener efecto, y `nori/verification/verify_nori.py` (`mod.np`,
  en `_adapters._nori`), que falla con `AttributeError`.
  Solapes de los planes con otras filas (triaje del 2026-12-09, sección 11 de
  `dev/foundation_adapters_review/TRIAJE.md`): BUG-06 (#1598, hecho) cambió el mismo
  `predict` y los mismos backends falsos de TabICL, TabPFN-TS y Nori que FOUND-plan-07, 08
  y 09, que parten de ese código (lo que les deja, en sus filas del triaje).
  FOUND-adapter-helpers unifica las copias de `_validate_predict_kwargs`, y FOUND-plan-04 y
  05 añaden una validación gemela cada uno:
  si la fila va antes, los planes usan el helper común. La parte de `context_length` de
  MOI-P2 (FOUND-plan-06) se hizo en #1601. El `stacklevel` de los avisos de foundation
  (sección 3.5 del plan de FOUND-plan-02, y el de FOUND-plan-06) se hace en
  MAINT-warnings-stacklevel, en un PR propio.
  El test de orden de cuantiles del smoke (FOUND-plan-04 y 10-ci) es una de las
  invariantes de FOUND-ci-ideas.
- **C5. Backtesting foundation:** BUG-06 está hecho (#1598), así que
  GAP-foundation-backtesting-interval y FE-05 ya no lo esperan. PERF-01 toca también
  `backtesting_foundation`.
- **C6. Métricas del backtesting:** D-BUG02, BUG-02 y después FE-01; BUG-02 va antes de M1 (la
  segunda parte de PERF-03). La primera parte de PERF-03 (tras D-PERF03) va antes de
  PERF-backtesting-ms-fast-path, que lleva M1 dentro. PERF-backtesting-grouped-warnings:
  decidir su orden con PERF-backtesting-ms-fast-path (ese camino tiene los avisos de cada
  fold en máscaras y agruparlos allí es trivial).
- **C7. `fit` multiserie:** PERF-ms-fit-small y PERF-ms-train-pandas3 (misma función),
  seguidas; el punto (3) de la segunda se solapa con la validación V1 de
  PERF-categorical-codes. PERF-ms-window-features-batch va después de
  BUG-rollingfeatures-nan (misma clase: fija antes el comportamiento con NaN y
  `min_periods`); si va antes que PERF-ms-train-pandas3, el punto (2) de esta solo queda
  para las window features propias. PERF-ms-binner-batch va después de
  STUDY-fit-insample-binning (el tope de filas por serie): el tope cambia las
  filas con las que se ajustan los binners, y conviene vectorizar sobre el comportamiento
  ya fijado. Las dos ganancias se suman: el tope reduce las filas, y la vectorización, el
  coste fijo por serie, que ya domina con unas 300 filas.
- **C8. `n_jobs` (#1503):** PERF-n_jobs-next (sus medidas, con #1535 y #1538 ya
  fusionados), PERF-njobs-auto-first-fit (el mismo bloque de `_validation.py` que
  #1538) y PERF-hgb-sklearn110 (la misma excepción de HGB en `select_n_jobs_backtesting`
  que la parte (11) de PERF-n_jobs-next).
- **C9. Notas, mensajes y contexto IA:** QW-07 (b), con los docstrings de `interval` que
  dicen que los percentiles se retiraron en la 0.23.0 (fue en la 0.25.0; los skills se
  corrigieron en #1555); DOC-foundation-install-notes. El contexto IA
  se regenera una vez por PR, al final.
- **C10. Guardar y cargar:** BUG-skops-tz-dst (después de #1536, que toca la misma FAQ y
  `save-load-forecaster.ipynb`). MAINT-save-versions, UTILS-save-path y
  FE-load-pytz-zoneinfo, sobre el mismo código, si se hacen.
- **C11. Búsquedas:** BUG-05 con SEARCH-validate-cv-once; FE-04 antes de
  SEARCH-equivalent-date-ms. BUG-bayes-osa-categorical-param toca las funciones objetivo
  de las dos búsquedas bayesianas, que BUG-search-all-trials-nan también cambia: no en
  paralelo. MAINT-ms-fit-numpy-estimator también toca `model_selection`: su prototipo cambia
  `_predict_and_calculate_metrics_one_step_ahead_multiseries` (`_utils.py`) y el
  forecaster multiserie, sin chocar con los bucles de `_evaluate_grid_hyperparameters`
  que tocan BUG-05 y SEARCH-validate-cv-once (comprobado el 2026-11-25), y su
  rama cambia además el desempaquetado de la división en `_search.py` (sin comprobar
  frente a BUG-05). BUG-search-all-trials-nan va con BUG-05: la decisión de lanzar un
  error cuando no termina ningún candidato es la misma para las búsquedas de rejilla,
  aleatorias y bayesianas. Hacer antes BUG-ms-weighted-average-nan, que quita la causa
  más probable de los NaN.
- **C12. Features de calendario:** QW-11 y FE-06 amplían la misma lista `features` de
  `CalendarFeatures` y sus tests: seguidas, no en paralelo. API-calendar-week-period
  toca los mismos tests (los valores por defecto de `max_values`): tampoco en paralelo.
- **C13. Exog de entrenamiento de los forecasters de una serie:** MAINT-train-exog-helper
  después de ISSUE-1508 y CAT-list-incomplete (C2), que cambian el comportamiento del mismo
  bloque en Recursive, Classifier, Direct y DMV; no en paralelo con ellos.
  MAINT-exog-shallow-copy-note puede ir dentro.
- **C14. Exog de `FoundationModel.predict`:** terminada. FOUND-past-only-exog (#1591), la
  sección 3.1 del plan de FOUND-plan-02 (#1595) y BUG-found-bool-exog-nan con
  BUG-found-exog-dtype-mismatch (#1596). El `__sklearn_clone__` de `FoundationModel`
  (#1591) es el mecanismo con el que BUG-04 (#1601) pasa al clon el modelo del
  usuario.

### Rendimiento y numpy interno

Resultado de `dev/pandas_numpy_review/` (2026-11-19). La ganancia grande
no viene de "usar numpy por dentro" en general (la recursión de `predict` y las matrices de
entrenamiento ya son numpy), sino de dejar de repetir trabajo de pandas en cada fold y en
cada serie. Con datos sintéticos (600 series, 50 folds) la llamada completa ganaba de 3 a 9
veces; con los backtestings reales de tres artículos de cienciadedatos.net (de 9 a 31 folds)
gana de x1,0 a x1,8, porque el `fit` domina, y x3 solo con muchos folds (61). Pequeña o nula
con refit, con modelos caros y en los forecasters de una serie, y en la búsqueda con
`OneStepAheadFold` del artículo el 91 al 98 % del tiempo es LightGBM (NPREV §10). La mayor ganancia
de calidad no es el camino rápido, sino una sola conversión de la exog a numpy en `fit` y en
`predict` (los arreglos del paso 1) y partir `predict` en etapas (MAINT-ms-predict-core). El
mismo orden, con el impacto y las condiciones de cada elemento, está en NPREV §8.

Criterios: corrección antes que velocidad; las decisiones se abren pronto (cuestan días de
calendario, no esfuerzo); un experimento barato que puede cambiar un plan caro va antes que
ese plan; dos cambios sobre el mismo código, seguidos y primero el que fija el comportamiento;
impacto = ganancia por cuántos usuarios la notan, y medido antes que estimado; y un segundo
camino de código es un coste permanente, así que entra con condiciones.

- **P2:** PERF-expand-index-utc (−70 % en el backtesting de una serie con índice diario y
  zona horaria: la única ganancia grande para los forecasters de una serie).
- **P3, por este orden:** PERF-backtesting-folds-positions completa (F1, F2 y F3: mejoran el
  camino actual sin un segundo camino; F2 es la que ayuda con refit), PERF-ms-fit-small y
  PERF-ms-train-pandas3 (C7; medir antes la segunda: sus cifras son de un informe externo),
  PERF-ms-window-features-batch (C7; medida: el 79 % de `create_train_X_y` con 5000 series
  cortas y `RollingFeatures`), PERF-ms-binner-batch (C7; prototipo con resultados
  idénticos: el binning es el 21 % del `fit` con 2000 series intermitentes),
  PERF-residuals-numpy, PERF-create-predict-X-astype (S; solo con `return_predictors=True` y sin
  refit), PERF-dmv-last-window (medir antes: su ganancia no está verificada),
  DOC-lightgbm-reproducibility y la primera parte de PERF-03. MAINT-ms-predict-core (calidad,
  no tiempo) va en C2.
- **P4, solo con muchos folds o modelos baratos, cuando haya demanda:**
  PERF-backtesting-ms-fast-path (L, con M1 dentro y después de MAINT-ms-predict-core; si
  D-BUG02 está decidida, BUG-02 antes de M1), PERF-search-shared-train-matrices (búsquedas con
  backtesting) y PERF-ms-osa-metrics. Con LightGBM y pocos folds, que es el uso de los
  artículos, todo esto junto es menos del 10 % (NPREV §10.6).
- **P4, poco valor:** PERF-categorical-codes, PERF-scalers-extension, el bloque B de
  PERF-predict-numpy (5 a 7 ms por backtesting; con datos reales, de 3 a 9 % en una serie),
  PERF-classifier-fast-predict y la vectorización de BUG-equivalent-date-nan (ganancia
  pequeña o sin verificar).

## 12. Descartado (para no repetir trabajo)

- **Aviso de infracobertura** en backtesting: con la columna `coverage` no aporta; el umbral
  es arbitrario (2026-10-18).
- **DEP-stats-alpha**: `alpha` se mantiene como alias de `interval` en `ForecasterStats` y
  `backtesting_stats`; pasar los dos da `ValueError` (2026-10-19).
- **Comprobar el dominio de las métricas** sobre `y` antes de entrenar: el error de
  scikit-learn ya es claro y no sirve para `y_pred` ni para métricas propias (2026-10-22).
- **`finetuned_checkpoint` aparte** y detectar la familia del modelo por sus ficheros: los
  sustituye FOUND-adapter-arg (2026-11-11).
- **Fine-tuning desde skforecast** y TimesFM 2.5 afinado con transformers: fuera de alcance
  (2026-11-11).
- **Adaptador TinyTimeMixer** (IBM Granite TTM, antes PLAN-TTM): descartado el 2026-11-19.
  El plan y el código candidato eran de la 0.24.0, anteriores a `_AdapterBase`, y se
  borraron; si se retoma, empezar de cero. Tres lecciones de aquel código: el `forward`
  devuelve los cuantiles en layout (B, Q, T, C); los cuantiles nativos solo existen con
  `multi_quantile_head` en la configuración del checkpoint; y los parámetros de tipo lista
  se guardan por referencia en `__init__` (sin `list()` ni `sorted()`) para que `clone`
  los reconozca.
- **Camino rápido numérico de `predict`** (PERF-predict-numpy): pierde un `TypeError`
  (2026-11-17).
- **De `dev/pandas_numpy_review/`** (2026-11-19, NPREV): predecir todos los folds de un
  backtesting sin refit en una sola pasada recursiva (medido: más lento con Ridge, igual con
  LightGBM); bloques numpy separados por dtype (con la exog codificada a float no hacen
  falta); una caché de `_is_utc_anchored_index` (cambia resultados); `np.quantile` en lugar
  de `DataFrame.quantile` como cambio idéntico (no lo es en pandas 2.3); `RollingFeatures` en
  numba (no es idéntico bit a bit); y, para D-NP2, tanto la opción (a) presentada como
  arreglo sin cambio de modelo como "pasar solo el índice" de la columna, y la opción (c)
  (códigos de pandas en `fit` y en `predict` solo para LightGBM, XGBoost y CatBoost): su
  única ventaja era conservar el modelo de quien hoy acierta con `None`, y ese modelo es
  idéntico al de `'auto'` (NPREV §11.2).
- **Prefijo del paso para las categóricas nativas dentro de un `Pipeline`** (opción (b) de
  D-T3): con `StandardScaler` delante de LightGBM, MAE 5,60 frente a 0,12 y sin aviso; con
  `ColumnTransformer` los índices apuntan a otra columna (UTILS §4 T3; 2026-11-20).
- **`check_inputs=False` como parámetro público** de `predict` (D-PREDICT-PUBLIC): la
  ganancia importa dentro del backtesting, y ahí se resuelve por dentro (2026-11-20).
- **DOC-rnn-exog-example** (hacer robusto el ejemplo con exógenas de
  `forecasting-with-deep-learning-rnn-lstm.ipynb`): descartado por Joaquín el 2026-12-06. La
  fila lo atribuía a las versiones de keras y torch; según #1558, los resultados dependen
  del dispositivo (CPU o CUDA) y la 0.27.0 y la 0.28 dan lo mismo en el mismo dispositivo.
  Las salidas publicadas son de CUDA (2026-12-01) y la guía ya avisa de diferencias entre
  hardware y versiones. La fila retirada se lee en el historial
  (`git show d0ff90de8:dev/ROADMAP.md`).
- Otros descartes de la 0.27.0 (TODOs internos, modelos locales de stats en multiserie,
  `cudf.pandas`, deep learning, categorías nuevas en `predict`, fricciones de foundation,
  ensembles, reconciliación jerárquica, diferenciación estacional, ventanas expanding): R27 §7.

## 13. Hecho desde la última versión publicada (0.27.0)

Se vacía al publicar la 0.28.0. Todo fusionado en `0.28.x`.

- Migración a pandas 3: #1495, #1496 (Python 3.10 retirado), #1497, #1498, #1499, #1500
  (numpy 2.0 y pandas 2.3 como mínimos), #1501 (`pandas<4.0`), #1502, #1504, #1505, #1510.
  Revisiones independientes y CI completa sobre `12898d190` (R28 "MAINT-review-pandas3").
- DOC-pandas3-report: informe de la migración para revisarla sin leer las PRs, con un anexo
  por PR (`409a263f4:dev/pandas3_migration/INFORME_0.28_pandas3.md`, 2026-11-20; carpeta
  borrada).
- PERF-long-to-dict: #1512.
- BUG-splitter-long-phase: #1534 (las salidas largas de `TimeSeriesSplitter` conservan las
  series desfasadas, cada una con sus fechas; regresión de la 0.28.x). Hallazgos previos,
  iguales en 0.27.0, en BUG-wide-to-long-inferred-freq, BUG-utc-midnight-anchored-freq,
  BUG-splitter-positional-cuts y BUG-splitter-pandas2-dst-union.
- BUG-njobs-temp-folder: #1535 (si joblib no puede escribir en su carpeta temporal, el
  `PicklingError` del backtesting en paralelo explica la causa y tres remedios:
  `JOBLIB_TEMP_FOLDER`, `joblib.parallel_config(max_nbytes=None)` o `n_jobs=1`; sin
  reintento, y en las búsquedas el aviso de candidatos saltados lleva la explicación).
  Comprobado en Windows con Python 3.13 y 3.14 y joblib 1.3.0 y 1.6.0; Linux y macOS, sin
  comprobar. Lo que queda, sin validar, en PERF-njobs-small-forecaster-bytes,
  FE-njobs-temp-folder-retry y BUG-direct-fit-temp-folder.
- BUG-load-pytz: #1536 (un forecaster guardado con pandas 2 con joblib, pickle o
  cloudpickle y una zona horaria de `pytz` no carga en pandas 3 sin `pytz`: el
  `ModuleNotFoundError` lleva una nota que dice instalarlo, y la FAQ, la guía y el skill
  ya no dicen que carga con cualquier backend). Con `pytz` carga y predice igual; volver a
  guardar con skops queda en la FAQ como opción a comprobar. Comprobado ocultando `pytz`,
  con joblib 1.3.0 y 1.6.0; un entorno sin `pytz`, `ForecasterRnn`, `ForecasterFoundation`,
  Linux y macOS, sin comprobar. Lo que queda, en FE-load-pytz-zoneinfo y en la fila
  BUG-skops-tz-dst.
- PERF-njobs-auto-first-fold: #1538 (con `n_jobs='auto'`, sin refit y 4 folds o más,
  `backtesting_forecaster` predice los dos primeros folds en el proceso principal y estima
  la carga con el más rápido; el fold 0 la inflaba por sí solo: 45 ms de crear el
  `ThreadpoolController` en Windows, 1,2 s con window features de numba y unos 5 ms con
  CatBoost). Primera llamada de un proceso nuevo en Windows (22 CPU; pandas 2.3.3 y 3.1.1
  con y sin `pyarrow`, sin diferencias): 1000 folds de 1 paso, de 5,0 a 5,3 s a 1,0 a
  1,1 s (1,1 s en la 0.27); 300 folds de 6 pasos, de 5,3 a 5,4 s a 2,0 a 2,2 s. Batería de
  968 casos idéntica entre base y rama con pandas 2 y 3. Costes aceptados: con 3 folds ya
  no se paraleliza, y con pocos folds muy caros un fold más se predice en el proceso
  principal. Linux y macOS, sin comprobar. Script en REV28
  `repro/njobs_auto_first_fold.py`. De paso, las notas de la 0.27.0 y la 0.28.0 pierden
  los detalles de las medidas (hardware, tamaños, tiempos absolutos) y el skill
  `release-note` recoge ese criterio.
- DOC-028-review: #1539 (correcciones de REV28 §7 y §9: "Before upgrading" y entradas de
  Changed y Fixed de las notas de la 0.28.0, FAQ de pandas 2 y 3, skills,
  `llms-base.txt`, docstrings y una celda de markdown en dos guías, sin reejecutar). El
  `ValueError` de `reshape_series_wide_to_long` sugiere también `asfreq('B')` y, con zona
  horaria, `asfreq('24h')`; batería de 56 casos entre base y rama con pandas 2 y 3: solo
  cambia el texto de ese error. No se hacen el punto 8 de REV28 §7 ni el 9
  (`/release-note consolidate`, al publicar). Lo que quedó fuera está en
  DOC-foundation-install-notes, QW-equivalent-date-dst-hint y FE-splitter-export, y los
  fallos previos que encontró su revisión, en BUG-wide-to-long-negative-freq,
  BUG-wide-to-long-reserved-names, BUG-equivalent-date-offset-validation y
  BUG-daily-utc-steps-ambiguous.
- BUG-ms-exog-rangeindex: #1540 (en `ForecasterRecursiveMultiSeries` con series de
  `RangeIndex`, una exog de `predict` que empieza antes del primer paso predicho da
  `ValueError` en `check_predict_input`: reseteada o con el histórico incluido, que por el
  índice no se distinguen; la que empieza en el primer paso o después, `DatetimeIndex`, el
  resto de forecasters y el backtesting, sin cambios). Deja de funcionar pasar el histórico
  completo con `RangeIndex`, y una exog común a series que acaban en posiciones distintas
  hay que recortarla ("Before upgrading"). Batería de 5001 casos entre base y rama con
  pandas 2 y 3: 3817 idénticos y 1184 pasan al `ValueError` esperado (536 devolvían
  predicciones sin aviso). `predict`, sin cambio medible salvo del 2 al 4 % con 1000 exog
  distintas. No detecta etiquetas erróneas que empiezan en el primer paso o después. Sin
  comprobar: suite completa, pandas 3 sin pyarrow y notebooks. Lo que queda, en
  BUG-ms-fit-exog-rangeindex, BUG-ms-exog-negative-step y la línea del orden de un `set`
  en los avisos (sección 9); QW-06 y QW-14 siguen aparte.
- PERF-exog-float-matrix: #1542 (una función común, `_exog_to_numpy`, decide solo con los
  dtypes y sustituye a `exog.to_numpy()` en Recursive, Classifier, Direct, DMV y el
  `predict` de multiserie: convierte a float64, con los ausentes como NaN, las tablas con
  columnas `bool`, nullable, numéricas de pyarrow o `category` de enteros que daban un
  array `object`; el `fit` de multiserie sigue con su DataFrame). Con pandas 3.1.1,
  100.000 filas, 3 float y 1 `bool`: `fit` de Recursive con Ridge x4,4 a x4,5, de Direct
  x3,9 y con LightGBM x1,15 a x1,18; pico de `_create_train_X_y` de 31 a 12 MB; `predict`
  x1,13 con esos dtypes y los casos normales dentro del ruido. Dejan de fallar `predict`
  con HistGradientBoosting, categórica y `bool` (los forecasters guardados hay que
  reajustarlos) y `pd.NA` en columnas nullable (pasa al `ValueError` de NaN si el
  estimador no acepta NaN). Batería de unos 2200 casos entre base y rama con pandas 2.3.3
  y 3.1.1 con y sin pyarrow: nada que funcionaba cambia, salvo una `category` de enteros
  sin gestionar con NaN junto a columnas `int`, que llegaba al estimador como el mínimo
  de `int64` y pasa a NaN. D-NP3: los enteros mayores que 2^53 se redondean (docstring).
  Sin comprobar: suite completa, búsquedas, versiones mínimas, notebooks, Linux y macOS.
  Lo que queda, en BUG-create-predict-X-nan-cast, BUG-create-X-int-overflow, el caso de
  aceptación de BUG-ms-exog-none-bool y CAT-list-union (D-CAT-LIST).
- CAT-T3: #1544 (con un `Pipeline` no se configuran las categóricas nativas y las columnas
  pasan con su codificación ordinal, sin aviso, como con cualquier otro estimador; tampoco
  se resetea la configuración propia del último paso; D-T3 = (a)). Dejan de fallar en `fit`
  los `Pipeline` con LightGBM o CatBoost y categóricas, y `Pipeline(escalador, XGBoost)`.
  Cambian los modelos de los `Pipeline` con HGB, y con XGBoost sin escalador, que pierden
  la configuración nativa (notas en Changed y en "Before upgrading"). En el clasificador,
  `use_native_categoricals=False` con un `Pipeline` y `features_encoding='categorical'` da
  `ValueError`. Batería de 1360 casos entre base y rama en los cinco forecasters, con
  pandas 2.3.3 y 3.1.1: los 1094 sin un boosting dentro de un `Pipeline`, idénticos; de los
  266 con él y categóricas, 159 pasan de error a funcionar, 72 cambian de valores, 35
  quedan igual y ninguno pasa a fallar. Forecasters guardados con una versión anterior: el
  último paso de su `Pipeline` conserva la configuración que puso esa versión; predicen y
  se reajustan igual con las mismas columnas, y fallan si se reajustan sin la columna
  categórica. Con `ordinal_category` y un `Pipeline` que conserva el DataFrame, el nivel
  sigue llegando con dtype `category` y LightGBM (fijado por un test), XGBoost y HGB lo
  tratan como categórico. Sin comprobar: suite completa, versiones mínimas, Linux y macOS;
  las dos guías no se reejecutaron (solo texto). Lo que queda, en
  BUG-predict-readonly-wrapped-catboost (el límite conocido: `Pipeline` con CatBoost sin
  ningún paso que copie la matriz, en multiserie; hecho en #1551),
  BUG-search-osa-direct-categorical (hecho en #1614),
  BUG-catboost-refit-categorical (hecho en #1546), DOC-lightgbm-categorical-few-rows
  (hecho en #1548),
  CAT-calibrated-native (D-CALIBRATED) y la nota de CAT-T4.
- BUG-catboost-refit-categorical: #1546 (con CatBoost y categóricas, un segundo `fit` de un
  estimador ya ajustado no daba el modelo de un objeto nuevo: el backtesting con refit
  cambiaba de modelo sin aviso con un trabajo y, con más de uno, que es lo que elige
  `n_jobs='auto'`, no terminaba o daba otro modelo; lo mismo al cargar un forecaster y
  reajustarlo). Arreglo: `_is_fitted_catboost` en `utils` y, en el `fit` de los tres
  forecasters recursivos, `self.estimator = clone(self.estimator)` tras reiniciar los
  atributos cuando el estimador (o el último paso de un `Pipeline`) es un CatBoost ya
  ajustado. Cambian las métricas de esos backtestings, y `forecaster.estimator` es un
  objeto nuevo tras cada reajuste con cualquier CatBoost (notas en Fixed y en "Before
  upgrading"). Es un fallo de CatBoost: la forma de la copia (`pickle`, `deepcopy`) está
  reportada (catboost#2905, uso de memoria ya liberada) y corregida en su repositorio
  después de la 1.2.10, sin publicar; la del mismo objeto ajustado dos veces no se
  encuentra reportada (MAINT-catboost-refit-workaround). Medida previa con datos reales
  (10 casos, 2026-11-25): con `n_jobs=1`, predicciones distintas en 10 de 10 y MAE de
  0,948 a 1,115 veces el de referencia; con `n_jobs=2`, 9 bloqueados y un
  `TerminatedWorkerError`. No era una regresión: la 0.27.0 hacía lo mismo. Comprobado en
  Windows (CatBoost 1.2.10, pandas 2.3.3 y 3.1.1): tests de las carpetas afectadas, 3.792
  y 3.789 sin fallos; batería de la base frente a la rama, sin CatBoost 24 de 24
  idénticos y con el mismo objeto estimador, CatBoost en los casos que no deben cambiar
  15 de 15, y con categóricas y reajuste la rama es idéntica a un forecaster nuevo en 20
  de 20 (los tres forecasters; el mismo objeto, una copia con `pickle`, guardar y
  cargar, y backtesting con 1 y con 2 procesos). En Linux (2026-11-26, CatBoost 1.2.10 y
  1.2.8): el fallo existe, los tests de la rama pasan y el backtesting con refit y 2
  trabajos coincide con un forecaster nuevo por fold. Los tests de comportamiento no
  fijan valores, porque los resultados de CatBoost con categóricas cambian entre
  plataformas: comparan con un forecaster nuevo en un subproceso con límite de tiempo.
  La nota de `categorical-features.ipynb` no se añadió (el usuario no tiene que hacer
  nada). Límites: no se detecta una subclase de CatBoost definida fuera de su paquete
  (CAT-subclass-detection) ni un `Pipeline` dentro de otro. Sin comprobar: si el fallo
  existe en macOS (TEST-catboost-refit-platforms, más abajo), GPU y `text_features`. Los
  scripts y la medida con datos reales siguen en `dev/categorical_review/repro/`
  (`catboost_refit_real/RESULTADOS.txt`). Lo que queda, en
  MAINT-catboost-refit-workaround, BUG-catboost-cat-features-list, CAT-subclass-detection,
  TEST-catboost-default-iterations y TEST-subprocess-text-encoding.
- TEST-catboost-refit-platforms: cerrada el 2026-11-30 sin PR propia (Joaquín). Los 5
  ficheros de tests de #1546 pasan en Windows, en Linux (2026-11-26, también con las
  versiones mínimas; allí el fallo existe y bloquea más que en Windows) y en la CI completa
  sobre `3e6d45121`, con las 4 celdas de macOS. No se comprobó si el fallo existe en
  macOS: hace falta un Mac, y el arreglo (ajustar un clon sin ajustar) no depende de la
  plataforma. Las medidas se leen en el historial
  (`git show 34d938935:dev/roadmap_detalle/TEST-catboost-refit-platforms.md`).
- BUG-ms-fit-dataframe-categorical, con DOC-lightgbm-categorical-few-rows y
  DOC-categorical-index-value-range: #1548 (`ForecasterRecursiveMultiSeries` da al
  estimador un DataFrame en `fit` y un array float en `predict`; una exog `category` que
  `categorical_features` no gestiona, con `None` o con una lista sin ella, llegaba con
  sus códigos en `fit` y con sus valores en `predict`: predicciones erróneas sin aviso
  con LightGBM, XGBoost y CatBoost cuando los valores no son los códigos, que la
  validación one-step-ahead no veía, MAE 3,9 frente a 31,1 de un backtesting
  equivalente). Arreglo con pandas, sin cambiar lo que recibe el estimador:
  `_category_columns_to_values` en `utils` sustituye esas columnas por sus valores como
  float en `fit`, `set_in_sample_residuals` y la división one-step-ahead (train y test),
  con un `DataTypeWarning` de texto neutro en `fit` y en la división y un `TypeError`
  que nombra la columna si sus categorías no son números (solo se alcanza con una
  lista: con `None` salta antes el de `check_exog_dtypes`). En la misma PR:
  `create_train_X_y` y `create_predict_X` de multiserie devuelven la matriz que recibe
  el estimador (la columna como float, también con un valor que no era una categoría
  del entrenamiento, que antes salía NaN); y `cast_catboost_categorical_columns_dataframe`
  acepta `cat_features` por nombre, usa el del constructor si `fit_kwargs` no lo trae y
  lanza un `TypeError` con una columna float de valores no enteros, que antes truncaba.
  +164 / -15 líneas en 3 ficheros. Decidido con medidas (Joaquín, 2026-11-27): convertir
  siempre, no solo cuando los códigos difieren de los valores; una `category` de
  decimales fuera de la lista se convierte, sin error; descartado exigir que la lista
  incluya todas las `category` (API-categorical-list-all-category). Cambia el modelo,
  para "Before upgrading": con `None`, LightGBM, XGBoost e HistGradientBoosting dejan de
  tratar la columna como categórica por su dtype, también cuando las predicciones eran
  correctas; `'auto'` la mantiene categórica. Matriz de 48 escenarios (6 estimadores, 4
  tipos de categoría, `None` y lista; one-step-ahead frente a un backtesting
  equivalente), igual con pandas 2.3.3 y 3.1.1: base, 20 coherentes, 13 incoherentes y
  15 errores de `fit`; con el arreglo, 42, 0 y 6 (`None` con decimales, el `TypeError`
  de `check_exog_dtypes`). `create_predict_X` con valores no vistos: 15 de 45 casos
  diferían, 0 con el arreglo. Tests: 61 casos nuevos; con el código de la base fallan
  43, los 7 de la función nueva no se importan y 11 pasan (fijan lo que el paso a numpy
  puede romper: `monotonic_cst`, `monotone_constraints` e `interaction_constraints` por
  nombre, y el nivel categórico en un LightGBM envuelto con `ordinal_category`).
  Carpetas afectadas (multiserie, `utils`, `model_selection` y `feature_selection`), en
  Windows: 3.562 sin fallos con pandas 2.3.3; con pandas 3.1.1, 3.558, 3 omitidos y el
  fallo intermitente del test de avisos de la búsqueda bayesiana con trials en hilos,
  que ya tiene fila (solo, 5 de 5). Coste: de 0,1 a 0,7 ms sin nada que convertir; con
  dos columnas `category`, del 0,3 al 0,4 % de un `fit` con LightGBM y del 1,2 al 1,4 %
  con Ridge. Las dos notas DOC, en `categorical-features.ipynb` (celdas de texto, sin
  reejecutar), el skill `feature-engineering` y `llms-base.txt`: con LightGBM y pocas
  filas por categoría la categórica nativa puede ser peor que la numérica
  (`min_data_per_group`), y las columnas que el usuario configura como categóricas en el
  estimador deben tener enteros pequeños y no negativos; sus medidas, en
  `dev/categorical_review/repro/lgbm_few_rows.py` y NPREV §9.4. QW-ms-category-warning,
  la red por si el arreglo se retrasaba, se retiró sin implementar. Sin comprobar: la
  suite completa, las versiones mínimas, Linux y macOS; backtesting con
  `return_predictors` devuelve esa columna como float (deducido del código). Límites
  conocidos: con `None`, el `TypeError` de `check_exog_dtypes` no nombra la columna
  (QW-check-exog-dtypes-column-names); si los decimales de una columna de `cat_features`
  llegan solo en la exog de `predict`, se siguen truncando; LightGBM con `'name:col'` en
  el constructor y `None` pasa de resultado erróneo en silencio a `LightGBMError`; con
  CatBoost y categóricas gestionadas, las dos matrices públicas no sirven para
  `estimator.predict` (ya en la base). Propuesta sin valorar que estaba en la fila de
  DOC-categorical-index-value-range: un aviso en todos los forecasters cuando una
  columna que el usuario configura como categórica tiene valores negativos o muy
  grandes (exige elegir un umbral). Las filas retiradas, con el diseño anterior con
  numpy y todas las medidas, se leen en el historial (`git show
  c5340253d:dev/ROADMAP.md`). Lo que queda, en MAINT-ms-fit-numpy-estimator,
  CAT-list-incomplete, API-public-matrices-none-category (los demás forecasters),
  API-categorical-list-all-category, QW-check-exog-dtypes-column-names,
  QW-exog-text-not-managed-warning, QW-ms-category-warning-per-fold y
  PERF-ms-xgboost-mixed-copy; el estado, en `409a263f4:dev/handoff_ms_fit_categorical.md`
  (borrado).
- BUG-predict-readonly-wrapped-catboost: #1551 (con un `CatBoostRegressor` dentro de un
  envoltorio que le pasa la matriz sin copiarla, `predict` y los métodos de bootstrapping
  de `ForecasterRecursiveMultiSeries`, y los de bootstrapping de `ForecasterRecursive`,
  daban `ValueError: assignment destination is read-only`; envoltorios:
  `TransformedTargetRegressor`, un `Pipeline` sin ningún paso que copie, `VotingRegressor`,
  `StackingRegressor` y `GridSearchCV`). Causa: CatBoost toma prestado el array F-contiguo
  y lo deja de solo lectura, y esos bucles rellenan la misma matriz en cada paso. Arreglo:
  el camino genérico de `_build_predict_function` restaura el indicador `writeable` solo
  si cambió durante `predict`. Mira el efecto y no el estimador, porque un CatBoost
  envuelto no pasa por el camino de `CatBoostRegressor`, que ya lo restauraba, y
  detectarlo dentro de cada envoltorio quedaba incompleto; un array que llega de solo
  lectura no se toca. Era una regresión de la 0.24.0 frente a la 0.23.0 (`8c66c403f`), no
  frente a la 0.27.0: ejecutado con las fuentes de las dos etiquetas. Comprobado en
  Windows (CatBoost 1.2.10, pandas 2.3.3 y 3.1.1): 38 tests nuevos, de los que 35 fallan
  sin el arreglo; tests de las carpetas afectadas (`utils`, los dos recursivos y los dos
  Direct), 3.684 sin fallos y 3.680 con 4 omitidos; batería de la base frente a la rama,
  igual con los dos pandas: camino genérico sin CatBoost, 336 de 360 idénticos y 24 con
  el mismo error en las dos (BUG-ms-xgb-gblinear-predict); caminos no tocados, 360 de 360
  idénticos; CatBoost envuelto, 150 de 200 pasan del error a una salida y 50
  quedan igual. El script de la fila pasa de 42 errores a 0. Coste: 77 ns
  por llamada, frente a 60 µs o más del camino genérico. Efecto lateral: con un `Pipeline`
  cuyo transformador escribe en la matriz (`StandardScaler(copy=False)`) antes de
  CatBoost, el backtesting de multiserie sin intervalos pasa del `read-only` a
  predicciones erróneas sin aviso con `encoding='ordinal'`, como ya ocurría con otros
  estimadores finales (BUG-ms-backtesting-inplace-pipeline). Límite conocido: con
  `encoding='ordinal_category'` el envoltorio falla antes, en `fit` (`CatBoostError` por
  el dtype `category` de `_level_skforecast`), sin fila propia: lo recoge
  MAINT-ms-fit-numpy-estimator. Sin comprobar: los tests
  de `model_selection`, la suite completa, Linux, macOS y otras versiones de CatBoost. El
  script sigue en `dev/categorical_review/repro/readonly.py`, y la fila retirada se lee en
  el historial (`git show 7308d8cde:dev/ROADMAP.md`). Lo que queda, en
  BUG-ms-backtesting-inplace-pipeline, BUG-ms-xgb-gblinear-predict y
  TEST-readonly-flag-guards.
- TEST-min-deps-pipeline-tests: #1552 (con las versiones mínimas fallaban 8 tests que
  dependen de la versión de XGBoost o de LightGBM, uno de ellos también en las celdas de
  Python 3.11 de `unit-tests.yml`; ninguno era un fallo de skforecast). Cambios:
  `xgboost>=3.1` en el extra `test` (XGBoost 2.1.0 a 2.1.3 no funciona con scikit-learn
  1.6 dentro de un `Pipeline`); el test del clasificador calibrado compara con el mismo
  estimador ajustado con la exog ya codificada y comprueba sus valores fijados solo con
  LightGBM 4.7 o posterior; y `enable_categorical=True` en un caso de XGBoost con
  `encoding='ordinal_category'` (XGBoost lo trae por defecto desde la 3.3, que exige
  Python 3.12). Comprobado el 2026-11-29 sobre `65f6880b3`: `unit-tests-min-deps.yml`
  (8.890 passed, con XGBoost 3.1.0) y las 13 celdas de `unit-tests.yml`, tres de ellas al
  repetirlas, porque en la primera ejecución falló un test inestable en cada una:
  TEST-flaky-bayesian-threads, TEST-flaky-backtesting-threading-warnings y
  `test_bayesian_search_forecaster_multiseries_warnings_of_trials_once_with_count[n_jobs: 2]`,
  sin fila. Sin comprobar: `unit-tests-latest-deps.yml`. Las causas y las medidas están en
  la descripción de la PR, y la fila retirada se lee en el historial
  (`git show 524f7f4ce:dev/ROADMAP.md`). Lo que queda, en DOC-ms-xgb-ordinal-category.
- TEST-flaky-bayesian-threads y TEST-flaky-backtesting-threading-warnings: #1553 (los tres
  tests que fallaron por azar en la CI de #1552; el test multiserie no tenía fila). Tres
  causas. Primera: con `n_jobs` distinto de 1, `study.optimize` cambia la semilla del
  sampler, así que `random_state` no fija los valores de los trials y, en cerca de 1 de
  cada 130 búsquedas, todos caían en el mismo lado de la comprobación `0 < n < 8` de los
  dos tests de búsqueda bayesiana con trials en hilos; esos tests ya no usan hilos.
  Segunda: con hilos, los avisos de dos folds se intercalan; el test de backtesting
  compara ya solo su contenido, no su orden. Tercera, un fallo del paquete que existe al
  menos desde la 0.25.0: los trials de las búsquedas bayesianas comparten un forecaster y,
  con trials en hilos (`n_jobs` en `kwargs_study_optimize`), un trial podía evaluarse con
  los parámetros de otro y recibir su métrica (5 de 1.000 búsquedas multiserie con 2 hilos
  en Windows). Las tres búsquedas bayesianas ignoran ahora ese `n_jobs` con un
  `IgnoredArgumentWarning`, que sale antes del primer trial, y evalúan los trials de uno
  en uno en el hilo que las llama; sin ese argumento no cambia nada. La primera versión
  usaba un candado y se descartó: daba las mismas métricas, pero `random_state` no fijaba
  los resultados y una búsqueda con `timeout` se pasaba hasta `n_jobs` trials. Coste
  medido: con LightGBM `n_jobs=1`, la búsqueda con 4 hilos de trials tardaba 3,4 veces
  menos que con uno; el estimador sigue usando sus hilos dentro de cada trial. Comprobado
  el 2026-11-30 sobre `3e6d45121`: `unit-tests-min-deps.yml` (8.900 passed), las 3 celdas
  de `unit-tests-latest-deps.yml` y las 13 de `unit-tests.yml` (la de macOS con Python
  3.12, al quinto intento: GitHub la canceló varias veces por falta de máquinas). Las
  medidas están en la descripción de la PR, y las filas retiradas se leen en el historial
  (`git show 6167adab1:dev/ROADMAP.md`). Lo que queda, en
  PERF-bayes-trials-parallel y BUG-search-warnings-threading-folds.
- ISSUE-1507 y MAINT-test-deps: #1554. `calculate_distance_from_holiday` toma la unidad
  del offset de la frecuencia, no de su cadena: días con cualquier frecuencia de un día o
  más (`SME`, `SMS`, `BQE`, `BQS`, `BYE`, `BYS`, `WOM`, `LWOM`, `RE`, `REQ`, `Easter` y
  `'-1D'` daban horas), su unidad con las de menos de un día, horas laborables incluidas, y
  con un `pd.DateOffset` genérico, la más fina de sus argumentos. La regla de la fila (días
  salvo un `Tick` distinto de `Day`) se descartó: pasaba a días las horas laborables y
  `pd.DateOffset(hours=3)`. Sigue igual, por pandas: un índice semimensual sin frecuencia no
  se infiere y da horas con aviso. El extra `test` lleva `pandas[parquet]>=2.3, <4.0`, como
  el core. Comprobado el 2026-11-30 en Windows con pandas 2.3.3 y 3.1.1 (`tests_calendar`,
  190 passed); Linux, macOS y la suite completa, en la CI de REL-ci-full-028 (2026-12-01). Las
  filas retiradas se leen en el historial (`git show ad450f5c5:dev/ROADMAP.md`).
- DOC-warning-panel-paths y DOC-skills-percentiles-stale: #1555. Los notebooks de la
  documentación ya no publican rutas de la máquina que los ejecutó:
  `tools/docs/execute_notebooks/local_paths.py` acorta las de los paneles de avisos, las de
  los avisos de stderr y las de los metadatos de papermill (59 notebooks, limpiados sin
  reejecutarlos), el ejecutor lo aplica tras cada ejecución y su `--check` marca las que
  queden. Fuera de alcance: las rutas del entorno, sin nombre de usuario, en la salida de
  pyinstrument de `faq/profiling-skforecast.ipynb`. Los skills dicen ya que los percentiles
  dan `ValueError` desde la 0.25.0, que `ForecasterEquivalentDate` tiene `set_params` y el
  `interval` por defecto de Foundation y Stats, y la matriz de métodos incluye
  `ForecasterFoundation`. Lo que queda (los docstrings y el `TypeError` de `interval=95`, que
  habla de `alpha`), en QW-07 (b). Las filas retiradas se leen en el historial
  (`git show 296cae2c9:dev/ROADMAP.md`).
- BUG-backtesting-ytrue-missing-date: #1556. Los cuatro backtesting
  (`backtesting_forecaster`, `backtesting_stats`, `backtesting_forecaster_multiseries` y
  `backtesting_foundation`) dejan fuera de las métricas, con un `MissingValuesWarning`, las
  fechas predichas que no están en la serie, con `y_true` y `step` en NaN. Antes, los dos
  primeros tomaban la última observación como valor real, sin aviso, y en los cuatro `step`
  salía negativo. El aviso da el remedio de cada convención (`index.freq = '24h'` para
  pasos UTC, porque `asfreq('24h')` deja `'D'` con pandas 2; quitar la zona horaria para el
  calendario local), y la FAQ de pandas y el skill `troubleshooting-common-errors` dicen lo
  mismo. Coste aceptado: si falta alguna fecha, `step` pasa a decimal, y `y_true` también
  con clases enteras o booleanas de `ForecasterRecursiveClassifier`. La causa de esas
  fechas sigue abierta, en BUG-utc-midnight-anchored-freq y BUG-daily-utc-steps-ambiguous.
  Comprobado el 2026-12-01 en Windows con pandas 2.3.3 y 3.1.1 (`model_selection/tests`);
  Linux, macOS y la suite completa, en la CI de REL-ci-full-028 (2026-12-01). La fila retirada
  se lee en el historial (`git show c6b0296b7:dev/ROADMAP.md`).
- REL-ci-full-028: sin PR. Las tres CI completas pasaron el 2026-12-01 sobre la 0.28.x en
  `d6134346a`, el código final de la 0.28.0: `unit-tests.yml` (Ubuntu, macOS y Windows con
  Python 3.11 a 3.14, y Ubuntu 3.12 con `pandas<3`; run 46642341754),
  `unit-tests-min-deps.yml` (8935 passed, 27 skipped; run 46642347663) y
  `unit-tests-latest-deps.yml` (Python 3.12 a 3.14; run 46642353632). Si entra más código
  antes de publicar, hay que repetirlas. La fila retirada se lee en el historial
  (`git show d6134346a:dev/ROADMAP.md`).
- DOC-028-changes-part6: sin PR (solo `dev/`). `dev/review_028/CAMBIOS_028.md` añade la
  parte 6 y llega al código final de la 0.28.0 (`d6134346a`): #1546, #1548, #1551, #1553 y
  #1556 en la sección 2.9 (apartados g a k), #1554 y #1547 en la 2.10, y #1549, #1552,
  #1555 y #1557 en una línea; nueve filas en la sección 3. La sección 5 sigue ahora la
  selección de la 0.28.0: los puntos de BUG-backtesting-ytrue-missing-date, ISSUE-1507 y
  BUG-predict-readonly-wrapped-catboost pasan a arreglados, y "Fuera del alcance" pasa a
  "Decisiones del roadmap". Cada PR se comparó con su base y con la 0.27.0 en Linux, con
  pandas 2.3.3 y 3.1.2, y los tests de los ficheros tocados pasan en los dos: sin fallos
  nuevos. La fila retirada se lee en el historial (`git show ddf17d238:dev/ROADMAP.md`).
- MAINT-docs-pandas3: #1558. Los notebooks de `docs/` se reejecutan con pandas 3.1.1 y el
  código final de la 0.28.0 (Windows; los de deep learning en GPU). Los textos se ajustan a
  los resultados que cambian, y se corrigen los errores de texto y código de la revisión y
  los enlaces y anclas que no funcionaban en el sitio construido. Siguen con sus salidas
  anteriores, sin ejecutar: `foundation-forecasting-models` (sin `uni2ts`),
  `skforecast-in-GPU` (cuML solo en Linux), `migrate-from-prophet` (sin `prophet`) y
  `faq/skforecast-benchmark` (va con MAINT-bench-pandas3). La fila retirada se lee en el
  historial (`git show 9f2db1d72:dev/ROADMAP.md`).
- FOUND-timeh2o: #1563. `TimeH2OAdapter` para H2O.ai TimeH2O (`h2oai/timeh2o-v1` y
  `h2oai/timeh2o-v1-tiny`; `h2ofm>=0.43`, Python >= 3.12): covariables conocidas numéricas y
  categóricas, todas las series en una llamada y cualquier cuantil. Pesos gated y licencia no
  comercial y no productiva (`LicenseWarning`). Una covariable conocida constante en el contexto
  que cambia en el horizonte da un `FeatureOutOfRangeWarning`, con la misma regla que Timestral.
  La guía de modelos solo se ejecutó en sus celdas nuevas (sin `uni2ts`, `tabpfn-time-series` ni
  `tirex-2` en el entorno con `h2ofm`). Sin probar: MPS, una GPU de más de 8 GB y un token sin
  las condiciones aceptadas. La especificación y sus experimentos se leen en `d5cbf5601:dev/timeh2o_adapter/research_timeh2o_adapter.md`;
  lo que queda, en FOUND-adapter-helpers. La fila retirada se lee en el historial
  (`git show d5cbf5601:dev/ROADMAP.md`).
- FOUND-chakrats: #1561 (PR externa) y #1581, que la incluye con los cambios de la
  revisión; issue #1560. `ChakraTSAdapter` para YHat Labs ChakraTS
  (`yhatlabs/ChakraTS-OS-10M`; `yhatmodels>=0.1.3`): covariables pasadas, conocidas y
  categóricas, cada serie con su longitud y sus covariables en una sola llamada, 21
  cuantiles y sin límite de horizonte. Licencia no comercial (`LicenseWarning`), que
  `yhatmodels` pide aceptar una vez con una cuenta de yhatlabs.com; skforecast no la acepta
  por el usuario. Con `device='auto'` el dispositivo lo elige `yhatmodels`. Comprobado el
  2026-12-08 con los pesos publicados (revisión `1338bcf`) y pandas 2.3.3 y 3.1.1: el
  backtesting de la guía da un MAE de 114,0190 en CPU, el de las salidas de #1561, y de
  114,15 en CUDA; la guía no se reejecutó. El job `chakrats` de
  `foundation-backends.yml` pasa en `0.28.x` (ejecución 48146113424, contrato y humo):
  no guarda los pesos en caché y usa el secreto `YHAT_MODELS_TOKEN`. Sin probar: MPS.
  Lo que queda, en FOUND-adapter-helpers.
  No tuvo fila propia.
- FOUND-ciproto: #1532 (PR externa) y #1582, que la incluye con los cambios de la
  revisión. `CIprotoAdapter` para Continuous Intelligence ci-proto
  (`ContinuousIntelligence/ci-proto`; `continuousintelligence>=0.3.0`): covariables
  pasadas, conocidas y categóricas, los nueve deciles y sin límite de horizonte. No cambia
  la API compartida: `context_length` es un entero, 16384 por defecto (el contexto del
  checkpoint estándar; con un valor mayor, las series de más de 16.384 observaciones usan
  el checkpoint de contexto largo, que son otros pesos). Una llamada al backend por serie
  (`max_series_per_call = 1`), porque con varias series en una llamada el backend las
  predice juntas. En CPU el adaptador carga el modelo en precisión simple: la media
  precisión (`bfloat16`) publicada con los pesos es unas diez veces más lenta allí.
  Licencia propia basada en Apache 2.0, con uso comercial permitido (sin
  `LicenseWarning`) y condiciones para quien distribuye (su sección 10). Comprobado el
  2026-12-09 con los pesos publicados, el backend 0.3.0 y pandas 2.3.3 y 3.1.1, en CUDA y
  en CPU; las celdas de ci-proto de la guía se ejecutaron en CUDA. Medido ese día y
  descartado: enviar todas las series en una llamada con la inferencia conjunta
  desactivada (`tta_overrides`) no es más rápido (igual en CPU, igual o un 10 % más lento
  en CUDA), agota una GPU de 8 GB con 100 series de 512 observaciones o 4 de 16.384, y
  cambia la predicción de una serie cuando las longitudes difieren (del 0,06 al 0,3 % de
  media). El job `ciproto` de `foundation-backends.yml` pasa en `0.28.x` (ejecución
  48291613601, contrato y humo, 66 s en total con `continuousintelligence` 0.3.0 y
  torch 2.15.0 de CPU): no guarda los pesos en caché (1,3 GB por ejecución). Sin
  comprobar: MPS y CUDA en Linux (allí el backend instala `tilelang` para usar sus
  propios kernels).
  Lo que queda, en FOUND-adapter-helpers. No tuvo fila propia.
- FOUND-adapters-split: #1585. `foundation/_adapters.py` (8.654 líneas, 14 adaptadores) pasa
  a ser el paquete `foundation/_adapters/`, con un módulo por adaptador (los dos de TimesFM
  comparten `_timesfm.py`) y el registro en su `__init__.py`. `_resolve_torch_device` pasa a
  `foundation/_utils.py` y `_adapter_base.py` no se mueve. Es solo movimiento: los bloques
  movidos, unidos en su orden original, reproducen byte a byte el archivo anterior. La ruta
  `skforecast.foundation._adapters.<Clase>` se conserva y un test la fija: cargan los 45
  archivos guardados con el código anterior (los 14 adaptadores con joblib, pickle y
  cloudpickle, y Chronos-2 tras `predict`). Un forecaster guardado después no carga en una
  versión anterior a la 0.28.0.
  `docs/api/FoundationModel.md` no cambia y genera las mismas anclas. El tiempo propio de
  importar los adaptadores pasa de 1,4 a 7,2 ms, sobre unos 1.720 ms de
  `import skforecast.foundation` (Windows, Python 3.13). Con los backends reales: los 14
  jobs de `foundation-backends.yml` pasan sobre la rama (ejecución 48336834732,
  2026-12-09), y la guía de modelos foundation se ejecutó ese día en CUDA con 10 de los 14
  modelos, con el mismo error de backtesting que el guardado (diferencias de hasta el
  0,17 %); sin ejecutar allí Moirai, TabPFN-TS y TiRex-2 (backends no instalados) ni T0
  (`tfc-t0` 0.3.2, anterior al mínimo). Los backends simulados de los tests se reparten
  igual: cada adaptador tiene su `fixtures_<adaptador>.py`, y `fixtures_adapters.py` (antes
  1.254 líneas) conserva lo que comparten varios. La fila retirada y su detalle se leen en
  el historial (`git show d473c73b7:dev/roadmap_detalle/FOUND-adapters-split.md`).
- PERF-predict-numpy, bloque A: #1516.
- PERF-multiseries-names-pyarrow: #1530 (`predict` y backtesting de multiserie, del 21 al 86 %,
  mismos resultados; informe en MSPERF `MEDIDAS.md` §17). Hallazgos previos sin tocar, en MSPERF
  `SEGUIMIENTO.md`: `levels=[]` con ventana y exog lanza un error de pandas, `predict` con exog
  float y nullable con NA lanza `TypeError` (corregido en #1542) y errores sin
  analizar de la batería de recortes.
- `n_jobs` (serialización única, no más workers que folds, umbral por carga): #1503; arreglos
  #1511, #1513, #1514; BUG-rnn-set-params y refit de `ForecasterRnn`: #1515.
- Atajo de `StandardScaler` en `transform_numpy` (PERF-transform-numpy-scalers): #1518 (plan),
  #1519.
- REVIEW-post-1516: revisión de todo el diff de la 0.27.x a la 0.28.x (2026-11-21, cuatro
  revisores por área): sin regresiones en los resultados frente a la 0.27 ni entre pandas 2.3 y 3;
  sus hallazgos están en las secciones 4 y 8 (REV28).
- STUDY-osa-search-cost: #1524. La búsqueda de py59 con `OneStepAheadFold` es del 91 al 98 %
  LightGBM; lo que no es modelo daría como mucho x1,10 (NPREV §10.6).
- MAINT-utils-save-load-module: #1573. El código de guardar y cargar forecasters pasa de
  `skforecast/utils/utils.py` a `skforecast/utils/_save_load.py`, sin cambios de
  comportamiento. Se importa de `skforecast.utils`; la ruta
  `skforecast.utils.utils.save_forecaster` deja de existir (la fila pedía conservarla), y
  `skforecast/utils/__init__.py` exporta una lista explícita con `__all__` en lugar de
  `from .utils import *`. La fila retirada y su detalle se leen en el historial
  (`git show 458c67832:dev/ROADMAP.md`).
- DOC-old-versions-canonical: #1575. Las páginas de la 0.12.0 a la 0.20.1 declaran como
  canónica su equivalente en `/latest/` (`gh-pages` `d1036ba`, 1.000 ficheros); de la 0.21.0
  a la 0.27.0, 65 canónicos pasan a minúsculas o a su propia URL (`895c686`), y se actualiza
  `robots.txt` (`c67d2df`). Las páginas sin equivalente declaran su propia URL. El script
  `tools/docs/canonical_old_versions.py` se vuelve a pasar tras cada despliegue (README de
  `tools/docs/site_root/`). Lo que queda, en DOC-old-versions-followup. La fila retirada y su
  detalle se leen en el historial (`git show 34056cfb0:dev/ROADMAP.md`).
- DOC-crps-guide-arviz: sin PR, resuelto fuera del repositorio. `arviz-plots` 1.2.0 deja de
  usar `matplotlib.style.core` con matplotlib 3.11 (comprobado el 2026-12-06 con matplotlib
  3.11.2: la 1.3.2 importa y la 1.0.0 da el `AttributeError`), y `pymc-marketing` 1.5.0 exige
  `arviz-plots>=1.2.0`. La guía `faq/probabilistic-forecasting-crps-score` se reejecutó sin
  errores en #1558. Sin comprobar: el cuaderno entero con matplotlib 3.11. La fila retirada
  se lee en el historial (`git show d0ff90de8:dev/ROADMAP.md`).
- DOC-forecasting-animations: #1584 (cuatro animaciones, `training-matrix`,
  `recursive-forecasting`, `direct-forecasting` y `exogenous-variables`, con el módulo común
  `docs/animations/skf-lags.js`, sustituyen a las imágenes de lags, entrenamiento y
  estrategias en la introducción, la página de parámetros y las guías recursiva, directa y
  de exógenas; la introducción pierde "Single-step forecasting", deja backtesting en dos
  estrategias y acaba cada sección con un enlace "User guide:"; 17 páginas de la API
  enlazan a su guía; la portada enlaza a la introducción; se borran 11 imágenes de
  `docs/img/`). Comprobado con `mkdocs build` sin avisos y en Chrome, en claro y en oscuro;
  un teléfono real, sin comprobar. Lo que queda, en REL-probabl-hotlink-notice; lo de
  DOC-search-landing-links y DOC-notebook-img-alt está hecho (#1590). Los guiones, las
  decisiones y las propuestas sin valorar (otra escala para `temp`, el tamaño del texto en un teléfono, que
  exige cambiar el motor) estaban en el detalle de la fila, que se quitó del historial del
  repositorio el 2026-12-09 junto con las cifras de analítica que contenía.
- DOC-foundation-skill-split y MAINT-skill-token-limits (sin fila previa; pedido por Javier
  el 2026-12-09): #1586. El skill `foundation-forecasting` tiene un fichero de referencia
  por adaptador, `references/adapter-<nombre>.md` (el nombre de la clase sin `Adapter`, en
  minúsculas), y uno común, `adapters-common.md`; sustituyen a `adapter-parameters.md`, con
  el texto trasladado sin cambios. skforecast-ai depende de esos nombres (contrato en
  `tools/ai/README.md`, "Foundation adapter references"). Lo que es de un solo adaptador
  sale del `SKILL.md`, que baja de 6.324 a 5.276 tokens (caracteres // 4); lo que lee un
  agente para un adaptador baja de 18.122 a entre 8.417 y 9.513. `--check` comprueba que
  cada adaptador de `_ADAPTER_REGISTRY` tenga su fichero y falla por encima de 6.500 tokens
  en un `SKILL.md` y de 5.500 en una referencia; `--tokens` muestra la tabla.
- PERF-backtesting-skip-fit-binning (la parte sin cambio de resultados de
  STUDY-fit-insample-binning): #1520 (el backtesting con intervalos y
  `use_in_sample_residuals=False` no predice sobre `X_train` en cada ajuste, salvo con
  `ForecasterRnn`; mismos resultados). Antes de fusionarla se le fusionó `0.28.x` y, el
  2026-12-10, se comprobó la identidad de resultados en 452 escenarios y que la excepción
  de `ForecasterRnn` sigue haciendo falta tras #1515. La predicción que se omite es del 0
  al 8 % del `fit` con una serie y del 5 al 13 % con 100 series en un Apple M5 de 10
  núcleos (del 9 al 19 % en el contenedor Linux de 4 núcleos del primer benchmark); el
  backtesting completo no se pudo medir allí por la carga de la máquina. Lo que queda, el
  tope de filas, en STUDY-fit-insample-binning.
- FOUND-plan-02 (la sección 3.4 de su plan): #1588 (helper `_check_backend_version` en
  `foundation/_utils.py`, que lee el mínimo de `backend_package` y sustituye las tres copias
  de T0, ChakraTS y ci-proto; TimeH2O comprueba ahora `h2ofm>=0.43`; TabICL y el skill
  entrecomillan `pip install "tabicl[forecast]"`). Lo que quedaba, 3.2, 3.3 y 3.6, en
  #1600 (abajo).
- MAINT-far-freeze-files: sin PR, commit directo a `0.28.x`. `make_env.sh` de
  `foundation_adapters_review/evidence/common/` escribe `pip-freeze.log`, que git ignora, en
  lugar de `requirements-freeze.txt`, que GitHub lee como manifiesto de dependencias y que
  abría alertas de Dependabot (los de la revisión se borraron en `a1a837b4a`). Los planes y
  `evidence/README.md` dicen dónde leer los borrados.
- DOC-search-landing-links: #1590 (13 enlaces hacia las guías relacionadas en 7 de las diez
  páginas de `latest` a las que más se llega desde el buscador: backtesting, ETS, FAQ de
  CRPS, foundation, ARIMA, drift y FAQ de variables cíclicas; la introducción, la guía
  directa y la de asistentes de IA no necesitaban ninguno). En la misma PR, dos
  explicaciones corregidas: la FAQ de CRPS describe la puntuación como su fórmula (integral
  del cuadrado de la diferencia) y explica la diferencia con `properscoring`, y la nota de
  backtesting de las guías de ETS, ARIMA, ARAR y modelos estadísticos dice que
  `backtesting_stats` fuerza `refit=True` salvo con `Sarimax`. Sin entrada en las notas de
  versión (decisión de Javier, 2026-12-10). La tabla de enlaces, los tres propuestos y no
  aplicados y lo comprobado, en
  `git show 9dd8bd062:dev/roadmap_detalle/DOC-search-landing-links.md`. Lo que queda, en
  MAINT-crps-quantiles-exact y en el seguimiento de DOC-analytics-review.
- DOC-notebook-img-alt: #1590 (las 20 imágenes insertadas a mano en 12 cuadernos van en
  `<figure class="skf-figure">` con `alt` descriptivo, `width` y `height` reales y
  `loading="lazy"`; solo cambian celdas de texto, sin ejecutar ningún cuaderno). Las
  gráficas generadas por celdas de código siguen fuera. Detalle en
  `git show 9dd8bd062:dev/roadmap_detalle/DOC-notebook-img-alt.md`. Lo que queda, en
  DOC-notebook-img-redo.
- FOUND-plan-03: #1589 (TS-ICL exige `tsicl>=0.3.0`, que corrige en el backend la exog,
  los cuantiles y el rollout; checkpoint `tsicl-v2.ckpt` por defecto; float32 fuera de
  CUDA, que con `device="cpu"` en una máquina con CUDA corría en bfloat16 unas 5 veces más
  lento; `tta` del backend documentado; `device="auto"` sin MPS; `set_params(device=...)`
  descarta el modelo cargado). Con `tsicl-v1.ckpt` en CUDA los pronósticos empeoran en
  bfloat16: documentado, D35 sin cambiar. Lo que queda de la revisión FAR, en
  FOUND-plan-02 y 04 a 10.
- FOUND-past-only-exog: #1591 (argumento `past_only_exog` de `FoundationModel` para
  declarar las exógenas sin valores futuros: `predict` las retira de la exog futura, así
  que `backtesting_foundation` y `bayesian_search_foundation` ya no dan al modelo su
  futuro; una columna del histórico sin futuro y sin declarar da `MissingExogWarning` con
  todos los adaptadores, en lugar del `IgnoredArgumentWarning` de cinco; un nombre que no
  está en ninguna serie da `ValueError`; `__sklearn_clone__` en `FoundationModel`). Coste:
  nulo sin declaración; con ella, de 0,17 a 0,27 ms por serie en cada `predict` (del 4 al
  6 % de la inferencia de Chronos-2 small en GPU con 1000 series). Diseño en
  `git show 83adf1555:dev/roadmap_detalle/FOUND-past-only-exog.md`. Lo que queda: el
  repr guardado de las guías de foundation (FOUND-plan-10-rerun).
- DOC-page-weight (sin fila previa; pedido por Javier el 2026-12-11): #1593. Googlebot solo
  lee los primeros 2 MB del HTML de una página. El hook `tools/docs/hooks/page_weight.py`
  escribe las figuras de los cuadernos (195, en 44 páginas) como ficheros en
  `assets/notebook-images/` del sitio construido, en lugar de en base64 dentro del HTML, y
  avisa en el build de las páginas de más de 1,8 MB y de las que conserven una imagen
  dentro del HTML. Las páginas de más de 2 MB pasan de 4 a 1 (`faq/skforecast-benchmark`,
  7,21 MB por los datos de seis figuras de Plotly, excluida del aviso porque la usan sobre
  todo los mantenedores). Los 16 enlaces a `www.cienciadedatos.net` de nueve guías pierden
  el `www`, que respondía con un 301. Comprobado con dos `mkdocs build` y en Chrome, también
  con la navegación instantánea del tema; sin comprobar: el despliegue con `mike` y la
  impresión. Descartada la redirección de `faq/profiling-skforecast`, borrada en #1557: nada
  la enlaza. La división de `api/FoundationModel`, que quedaba, va en #1618.
- DOC-faq-mase-rmsse (sin fila previa; pedido por Javier el 2026-12-11): #1594. Página nueva
  de la FAQ, `faq/mase-rmsse-scaled-error-metrics`, sobre las dos métricas escaladas:
  fórmulas, cálculo paso a paso con una figura, lectura de sus valores en backtesting frente
  a un baseline y cuándo usar cada una. Está en los menús de la FAQ y de las guías de
  usuario, y la enlazan la guía de métricas y la página de la API de métricas. La misma PR
  añade a la página de Examples la tarjeta del artículo de CatBoost (inglés y español) y la
  versión en español de la de detección de drift, y una frase en la guía de ARIMA que enlaza
  a su artículo de cienciadedatos.net. Criterio seguido, a partir de una duda de Javier (2026-12-11): una guía enlaza
  a su artículo solo cuando el artículo añade contenido; no se añade enlace donde el texto
  es el mismo (CRPS, detección de drift, modelos estadísticos, GPU). Comprobado con
  `mkdocs build`, en Chrome a dos anchos y con una lectura independiente de la página; sin
  comprobar: el despliegue con `mike`. Lo que queda fuera: el enlace de la guía de
  foundation a su artículo, que va en la rama que reestructura esas guías.
- FOUND-plan-02 (la sección 3.1 de su plan): #1595. Las series cuyo contexto no tiene
  ningún valor observado (las últimas `context_length` observaciones, todas NaN) ya no se
  envían al backend: sus filas se devuelven con NaN y un `MissingValuesWarning` (las 5
  primeras series y el número de las restantes), y si no queda ninguna serie se lanza
  `ValueError`. Se aplica después del filtro de `levels` y en los tres caminos de entrada.
  Lo que quedaba, 3.2, 3.3 y 3.6, en #1600 (abajo).
- BUG-found-bool-exog-nan y BUG-found-exog-dtype-mismatch: #1596. `align_exog_dtypes` en
  `foundation/_utils.py`, llamada una vez en `FoundationModel.predict`: las columnas
  `object` con solo booleanos y ausentes pasan a float64 en la historia y en el futuro de
  la serie (TimesFM 3.0, TS-ICL, TiRex-2, T0 y Nori fallaban, también en
  `backtesting_foundation` cuando una serie terminaba dentro de una ventana de test), y con
  `check_inputs=True` una columna numérica en una sola de las dos partes da `ValueError`.
  La comprobación va en esa función y no en `_check_exog_columns`, para leer `dtypes` una
  sola vez. Comprobado con pesos reales en 11 backends (sin TS-ICL ni Moirai-2). Coste: de
  38 a 39 µs por serie con exógenas numéricas. Diseño en
  `git show c9766e6df:dev/roadmap_detalle/BUG-found-bool-exog-nan.md` y
  `git show c9766e6df:dev/roadmap_detalle/BUG-found-exog-dtype-mismatch.md`. Lo que queda:
  la rama de `TimeH2OAdapter._bool_to_float` para columnas `object` solo se usa ya con una
  columna sin ningún valor en el histórico ni en el futuro (FOUND-adapter-helpers).
- FOUND-timesfm25-recompile: #1597. `TimesFM25Adapter.set_params` ya no descarta el modelo
  al cambiar `context_length`, `max_horizon` o `forecast_config_kwargs`: marca el modelo
  cargado, o el pasado con `model`, y lo recompila en el siguiente `predict`; solo
  `model_id` recarga los pesos. Una búsqueda de 10 trials sobre `context_length` pasa de
  10 cargas y 25,5 s a 1 carga y 16,0 s, con los mismos resultados (CPU; sin comprobar en
  GPU). Lo que queda: FOUND-gc-before-load (los forecasters creados en un bucle siguen
  dependiendo del recolector de basura) y FOUND-context-length-reload.
- BUG-06: #1598. `predict_interval()['pred']` de `ForecasterFoundation` es el punto de
  `predict()`, y `backtesting_foundation` con `quantiles` devuelve `pred` antes de las
  columnas `q_*` y calcula con ella las métricas, iguales con y sin cuantiles; ya no añade
  el 0.5. Antes, TabICL y Nori (media por defecto) y TabPFN-TS con `'mean'` o `'mode'`
  daban dos puntos distintos. Nuevo atributo de los adaptadores, `point_forecast_source`
  (`"median_quantile"`, `"same_call"` o `"extra_call"`, solo Nori, que llama dos veces al
  backend). Comprobado con pesos reales en los 14 adaptadores, y el smoke de
  compatibilidad comprueba ahora esa igualdad (una de las invariantes de XC-7,
  FOUND-ci-ideas). Propuesta, por valorar, para FOUND-plan-09: Nori en una sola pasada
  con `output_type="full"` (su media difiere de la de `'mean'` en 2,5e-8 a 9e-8).
- FOUND-plan-02 (las secciones 3.2, 3.3 y 3.6 de su plan, lo que quedaba): #1600. Los ids
  de Hugging Face que empiezan por el prefijo de un adaptador pero cuyos pesos este no
  puede cargar (`Synthefy/Nori-Causal`, las exportaciones ONNX de T0 y las de Flax y
  Transformers de TimesFM 2.5) dan `ValueError` con el motivo al crear el modelo, en
  lugar de un 404 en `predict`: tabla `_UNSUPPORTED_MODEL_IDS`, sin distinguir
  mayúsculas, que consulta `_check_model_id_supported`, que FOUND-adapter-arg puede reutilizar.
  Los niveles de cuantil llegan al adaptador como `float` de Python, y los escalares de
  numpy por su valor decimal: TabICL y TabPFN-TS aceptan ya `[0, 0.5, 1]` y niveles
  `float32`, y los nombres de las columnas no cambian. Los textos sobre agrupar las series
  por sus columnas de exog dicen qué se garantiza (una serie nunca recibe la exog de otra)
  y qué no (ruido numérico del lote; Chronos-2 con `cross_learning=True`); TiRex-2 en CPU
  cambia unos 1e-05 en lote, no 1e-07 como decía la guía. Comprobado con pesos reales en
  11 backends (sin TabPFN-TS, Moirai-2 ni TS-ICL). Propuestas, por valorar: subir a 1e-6
  la tolerancia de `_validate_supported_quantiles` y de la búsqueda de cuantiles de
  Moirai-2, para aceptar un `float` con valor de `float32` (`array.tolist()`), que hoy
  rechazan los adaptadores de niveles fijos (medido en 5 backends); y, en FOUND-plan-04,
  corregir `adapter-timesfm3.md` y el docstring de `TimesFM3Adapter`, que dicen que pedir
  unos niveles da lo mismo que filtrar la salida completa (difieren en 1,6e-07).
- BUG-04: #1601. El modelo cargado por el usuario (por ejemplo, uno afinado) se pasa en
  `model` con los 14 adaptadores (`pipeline` de Chronos-2 y `module` de Moirai-2 quedan
  deprecados hasta la 0.30.0), un argumento de `FoundationModel` fuera de `get_params`.
  `ForecasterFoundation`, `deepcopy_forecaster` y las búsquedas lo comparten, sin copiar
  los pesos, en lugar de cargar los de `model_id`; `set_params` avisa cuando lo descarta y
  `predict` lo pone en modo evaluación. TimesFM 2.5 compila una copia propia del modelo,
  que comparte los pesos, así que dos estimadores que lo comparten ya no se pisan la
  compilación. Incluye FOUND-moirai-context-length (Moirai-2 conserva el módulo al cambiar
  `context_length`) y retira QW-foundation-preloaded-clone, porque el modelo ya no se
  descarta sin aviso. Con Chronos-2 small afinado, el forecaster predice con el modelo
  afinado (diferencia 0,0) y una búsqueda de 3 trials no carga pesos; el workflow de
  backends pasa con los 14 (2026-12-14). Lo que queda: FOUND-gc-before-load,
  FOUND-context-length-reload (TabICL y TabPFN-TS descartan el modelo del usuario al
  cambiar `context_length`, con aviso) y DOC-foundation-custom-model.
- FOUND-adapter-arg: #1606. Con otro diseño que el del anexo A: sin argumento `adapter`,
  `model` acepta también la ubicación de los pesos (carpeta o fichero local, o un
  repositorio `'owner/name'`) y `model_id` sigue siendo el modelo base (adaptador,
  licencia, `get_model_info` e ids no soportados de #1600). Cada adaptador declara qué
  ubicaciones acepta su backend; una ruta local que no existe da `FileNotFoundError` antes
  de llamar al backend (TabICL y TS-ICL reciben `allow_auto_download=False`), así que
  nunca se cargan en silencio los pesos base. La ubicación pasa a los clones y se guarda
  con el forecaster, no los pesos. Incluye dos puntos de FOUND-finetune-small (comprobar
  la ruta en TabICL y TS-ICL, y exponer `model_path` de TS-ICL). Smoke test nuevo con los
  pesos de la caché local; el workflow de backends pasa con los 14 (2026-12-15). Lo que
  queda: DOC-foundation-custom-model y FOUND-finetune-small.
- BUG-dmv-lags-none-window-features: #1608. `ForecasterDirectMultiVariate` predice con `None`
  para una serie en el dict de `lags` y `window_features`, también si esa serie es `level`;
  antes daba `TypeError` y las búsquedas descartaban el candidato. Las predicciones de las
  demás configuraciones de `lags` no cambian. Previo (ya estaba en la 0.27.0).
- BUG-boot-window-grows y DOC-custom-window-feature-examples: #1609. En el bootstrapping de
  `ForecasterRecursive` y `ForecasterRecursiveMultiSeries`, `transform` de las window
  features recibe siempre `window_size` filas (antes, una más en cada paso): con residuos a
  cero, el bootstrapping da lo mismo que `predict` también con una clase propia que no
  recorta la ventana. `RollingFeatures` no cambia. El ejemplo de la skill
  `feature-engineering` y `RollingSkewness`, de la guía, funcionan ya con bootstrapping, y los
  dos textos explican las entradas 1D y 2D de `transform`.
- BUG-set-lags-stale-fit: #1610. `set_lags` y `set_window_features` dejan el forecaster como
  no entrenado, igual que `set_params`, en los cinco forecasters que los tienen (también
  `ForecasterRecursiveClassifier`): `predict` da `NotFittedError` hasta volver a entrenar, en
  lugar de usar sin aviso los coeficientes de los lags o window features anteriores. Una
  llamada con argumentos no válidos no cambia el estado.
- TEST-sklearn-110: #1611. Los 22 tests que fallaban con scikit-learn 1.10 pasan con la 1.6, la
  1.9 y la 1.10, y con pandas 2 y 3; el código no cambia. Los de modificación in situ usan
  estimadores propios que escriben en `X`, porque con pandas 3 `copy=False` ya no modifica un
  DataFrame. `_check_in_place_fit` sigue haciendo falta: con pandas 2, con arrays de numpy y
  con estimadores de terceros. Con la 1.10, las métricas de scikit-learn se calculan con el
  dtype de las predicciones (float32 con XGBoost; diferencia medida, 1,4e-7). Windows y
  Python 3.13, sin comprobar.
- QW-05: #1603 y #1612. Un `ForecasterFoundation` guardado (`save_forecaster`, `pickle`,
  `joblib`) no lleva ningún backend: ni los pesos que carga el adaptador (#1603), que se
  vuelven a cargar en el primer `predict`, ni el modelo que el usuario pasa en `model`
  (#1612). En ese caso avisa al guardar y al cargar, `predict` y
  `bayesian_search_foundation` dan `ValueError`, y el modelo se vuelve a pasar con el
  método nuevo `set_model`, sin volver a hacer `fit`. `copy.deepcopy` y `copy.copy`
  comparten el modelo del usuario con la copia, como el clon. Con Chronos-2 small, el
  fichero pasa de 111,8 MB a 0,005 MB y `copy.deepcopy`, de 0,036 s a 0,0003 s; T0 ya se
  puede guardar y copiar. `save_forecaster` escribe en un fichero temporal, así que un
  fallo no deja un fichero a medias ni borra el anterior (#1603). Un pickle de la 0.27
  con un modelo propio en `pipeline` o `module` se trata como cargado por el adaptador:
  al volver a guardarlo pierde el modelo sin aviso. El workflow de backends pasa con los
  14 adaptadores sobre la rama de #1612, con el smoke test nuevo (2026-12-15). Lo que
  queda: FOUND-skops, FOUND-timesfm25-user-compile y DOC-foundation-custom-model.
- FOUND-chronos3: #1613. `Chronos3Adapter`, subclase de `ChronosAdapter` registrada para
  `amazon/chronos-3` (los cinco tamaños y el alias `amazon/chronos-3`, que es `-base`),
  exige `chronos-forecasting>=3.0` (con la 2.x, el primer `predict` da un `ImportError` que
  pide actualizar), usa `context_length=32768` y `cross_learning=False` por defecto y no
  cambia ningún valor por defecto del backend: los posprocesos de Chronos-3
  (`snap_integers`, `clip_nonnegative`, `symmetric_averaging`, `context_upsampling`) se
  documentan y se desactivan con `predict_kwargs`. `ChronosAdapter` llama al helper de
  versión y su `ImportError` entrecomilla el comando (parte de CHR-P2); Chronos-2 sigue sin
  mínimo y predice igual, bit a bit en CPU. La predicción coincide con la llamada directa al
  backend (diferencia 0,0 con `tiny`, `mini`, `small` y el alias), y en CUDA, sin
  `torch_dtype`, la mayoría de los pesos quedan en float16 (en torno a 5e-5 relativo frente
  a CPU). El workflow de backends pasa con las 15 entradas sobre la rama de #1613
  (2026-12-16). Sin comprobar: `large` y Chronos-2 con `chronos-forecasting` 2.2.x. En
  Apple Silicon se carga en CPU hasta `chronos-forecasting` 3.0.1; ese cambio, la página de
  API, el catálogo y el benchmark del adaptador van en #1618.
  Quedan FOUND-model-family-check y FOUND-representative-model-id.
- BUG-search-osa-direct-categorical: #1614. `grid_search_forecaster`,
  `random_search_forecaster` y sus versiones multiserie con `OneStepAheadFold` evaluaban
  los candidatos de `ForecasterDirect` y `ForecasterDirectMultiVariate` con XGBoost o
  HistGradientBoosting con la exog categórica como numérica, sin aviso: el `set_params` de
  cada candidato sustituye `estimators_` por clones sin la configuración que pone la
  división. Los dos bucles de rejilla la guardan tras la división y la restauran tras cada
  `set_params`, como ya hacían las bayesianas, solo cuando el forecaster tiene
  `categorical_features` distinto de `None` (sin esa condición pisaban el parámetro
  categórico que fija el candidato en `param_grid`; lo encontró la revisión independiente).
  Las métricas coinciden con las de `backtesting_forecaster` con `steps=1` y
  `refit=False`; cambian las de esas búsquedas y puede cambiar el candidato elegido
  ("Before upgrading"). Tests de `model_selection` con pandas 3.1.1: 1656 pasan. Sin
  comprobar: suite completa, pandas 2.3 y versiones mínimas. Lo que queda, en
  BUG-bayes-osa-categorical-param y BUG-categorical-config-spurious-warning.
- DOC-foundation-guides (decisiones D-FDOC) y DOC-foundation-api-split: #1618. La guía de
  foundation usa un solo modelo de ejemplo, Chronos-3 en lugar de Chronos-2, como el resto
  de la documentación, la portada, el README y los skills. Dos páginas nuevas, generadas por
  hooks: el catálogo (`foundation-models-catalog`, desde `list_adapters()` y las referencias
  del skill) y el benchmark (`foundation-models-benchmark`, datos en
  `benchmarks/foundation_models/`). La guía de series heterogéneas se reescribe por situación
  de la serie. Cada adaptador tiene su página en `api/adapters/`, y `api/FoundationModel`
  conserva su URL y baja de 1.862 a 344 KB. En el paquete, `Chronos3Adapter` se carga en CPU
  en Apple Silicon hasta `chronos-forecasting` 3.0.1. Sin comprobar: suite completa, pandas
  2.3, versiones mínimas y `chronos-3-large`. Los planes (borrados) se leen con
  `git show d5d1f06e2:dev/foundation_docs/PLAN.md` y `PLAN_chronos3.md`. Quedan
  DOC-foundation-custom-model, DOC-foundation-benchmark-data, DOC-foundation-benchmark-sizes
  y, de FOUND-plan-05, quitar esa carga en CPU.

---

## Anexo A: modelos afinados

Copiado de la sección 3.1 de R28 (2026-11-11); la parte de BUG-04, resumida el
2026-12-14 al cerrarlo, y la propuesta de FOUND-adapter-arg, el 2026-12-15.

**BUG-04 está hecho** (#1601, sección 13), con otro diseño que el de la rama descartada del
2026-11-11: un solo argumento, `model`, en todos los adaptadores y en `FoundationModel`, sin
atributos nuevos en el contrato. Cubre los dos puntos que la revisión de esa rama dejó
pendientes (el modo evaluación antes de predecir y `context_length` en Moirai-2). El diseño
de la rama y esa revisión se leen con `git show 48a8d782a:dev/ROADMAP.md` (anexo A).

**FOUND-adapter-arg está hecho** (#1606, sección 13), con otro diseño que el de la
propuesta de abajo: sin argumento `adapter`, `model` acepta la ubicación de los pesos y
`model_id` sigue eligiendo el adaptador. La revisión de los backends y la lista "En
skforecast" describen el estado anterior a #1606; lo que sigue vale para
FOUND-finetune-small.

**Revisión de los backends (2026-11-11).** Fuentes: código de chronos-forecasting 2.3.2,
timesfm 3.0.1, uni2ts 2.0.0, tabicl 2.2.0, tabpfn-time-series 1.4.0 con tabpfn 9.2.0, tfc-t0
0.6.1, synthefy-nori 0.23.0, tsicl 0.2.1, timestral git a534bdb, tirex-2 0.5.0, y un
fine-tuning real de Chronos-2 small.

| Backend | Afinar | Ruta local o repositorio propio con la carga actual del adaptador | Checkpoint que dice su familia |
|---|---|---|---|
| Chronos-2 | Oficial: `pipeline.fit(...)`, completo o LoRA | Sí, el completo (`save_pretrained`, probado). LoRA no: con la carpeta de un LoRA, `BaseChronosPipeline.from_pretrained` da `ValueError` (no tiene la rama de LoRA) y `Chronos2Pipeline.from_pretrained` la carga (probado el 2026-12-15 con `peft` 0.22.0 y `chronos-forecasting` 3.0.0) | Sí (`architectures`, `chronos_pipeline_class`) |
| TimesFM 2.5 | Ejemplo oficial con LoRA sobre el port de transformers | Sí, pero el resultado del ejemplo tiene otro formato (4 de 232 tensores coinciden): no se carga | No |
| TimesFM 3 | No (solo inferencia) | Sí (directorio o `.safetensors`/`.pth`) | No |
| Moirai-2 | No (uni2ts solo afina Moirai 1.x) | Sí | No |
| TabICL | Oficial, pero sobre tablas (`FinetunedTabICLRegressor`) | No por `model_id` (repositorio fijo); sí con `tabicl_config={"model_path": ...}` | En parte |
| TabPFN-TS | Solo el de `tabpfn`, sobre tablas | No por `model_id`; sí con `model_path` en su configuración, solo en modo local | En parte |
| T0 | Lo escribe el usuario (`forward`) | Sí (`PyTorchModelHubMixin`) | No |
| Nori | No aplica (aprendizaje en contexto) | No por `model_id`; sí con `nori_config={"model_path": ...}` | En parte |
| TS-ICL | No aplica (aprendizaje en contexto) | No: el backend tiene `model_path`, skforecast no lo expone | No |
| Timestral | No | Sí (directorio) | No |
| TiRex-2 | Solo en la versión de pago | Sí (directorio) | No |

**En skforecast:**

- `_resolve_adapter` elige el adaptador por el prefijo de `model_id`: una ruta local o un
  repositorio propio (`./chronos2-ft`, `miorg/chronos2-ft`) da `ValueError: No adapter
  found`, aunque el backend sepa cargarlo. El único camino hoy es pasar el objeto ya cargado en
  `model` (#1601), con `model_id` como etiqueta que elige el adaptador.
- `_warn_if_non_commercial` también va por el prefijo de `model_id`: con una ruta local se
  perdería el aviso de licencia (copias de TimesFM 3, Moirai-2 o TS-ICL, cuya licencia cubre
  también las versiones afinadas).
- TabICL y TS-ICL descargan en silencio los pesos preentrenados en `model_path` si no existe:
  una ruta mal escrita da el modelo base sin aviso.
- skforecast no afina: el `fit` de los adaptadores solo guarda el contexto.

**Qué necesitan los usuarios:** (1) usar en memoria un modelo recién afinado (hecho en
#1601); (2) cargar un checkpoint desde disco o desde su propio repositorio
(producción, reproducibilidad, entornos sin internet, copias locales de los pesos base), que
hoy solo bloquea el prefijo de `model_id`.

**Propuesta:**

- FOUND-adapter-arg: hecho en #1606, con el diseño descrito arriba. La propuesta original
  (argumento `adapter`) se lee con `git show 7d19b8d84:dev/ROADMAP.md` (anexo A).
- FOUND-finetune-small: Chronos-2 con `Chronos2Pipeline.from_pretrained` para aceptar LoRA
  (solo Chronos-2: ese cargador no despacha a `Chronos3Pipeline`, y Chronos-3 no admite
  ajuste fino en `chronos-forecasting` 3.0); comprobar que existe el `model_path` de la
  configuración de TabICL y TabPFN-TS (el de `model` se comprueba desde #1606).
- Descartados y fuera de alcance: sección 12.

## Anexo B: PERF-predict-numpy, lo que queda

Resumen de la fila de R28 (2026-11-17). El detalle y las medidas están en P3 §11 y en la
fila de R28.

- **Bloque A hecho** (#1516): recortes que no cambian qué se valida, idénticos bit a bit.
  Ganancia en el bucle de `predict` con exog: 30 % en `ForecasterRecursive`, 25 % en
  `ForecasterDirect`, 12 a 16 % en el clasificador, 4 a 9 % en DMV y MultiSeries.
- **Bloque B** (PR aparte): que el backtesting valide solo el primer fold cuando los datos lo
  garantizan ("unos 60 a 95 ms más por 1000 folds", según R28), limitado a `ForecasterRecursive` y
  `ForecasterDirect`, con un test de equivalencia frente a validar todos los folds. Ojo: P3
  §11.3 dice que el backtesting no valida en cada fold, y es falso (`check_inputs=True`).
- **Hallazgos sin tocar:** `exog.to_numpy()[:steps]` convierte toda la exog antes de cortar;
  `_is_utc_anchored_index` se ejecuta en cada `expand_index` (0,6 ms con índice diario con
  zona horaria); en los dos forecasters de varias series, con pandas 2 y un índice diario
  anclado a una hora UTC mostrado en una zona con cambio de hora, la validación y la
  predicción crean fechas distintas al cruzar un cambio de hora (2026-11-17: no se abre issue
  por ahora).
- **Resto de la propuesta: diseñado y prototipado para multiserie el 2026-11-19** (NPREV §2,
  §6 y §9; fila PERF-backtesting-ms-fast-path). Respuestas a las preguntas que quedaban:
  todo se valida una vez y los avisos de cada fold (también los NaN de `exog` en el `gap`) se
  emiten desde máscaras, con el mismo texto y en el mismo orden; `transformer_exog` y el
  codificador se aplican una vez a las filas de test (por tramo entre refits); el índice de
  las predicciones sale por posición del índice común; `n_jobs > 1`, los intervalos y
  `return_predictors` quedan fuera de la primera versión (D-NP4). Aceptación: salidas y
  avisos idénticos, y tiempo de la llamada completa.
