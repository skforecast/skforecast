# MAINT-drop-pandas2

Detalle de la fila MAINT-drop-pandas2 de [`dev/ROADMAP.md`](../ROADMAP.md) (sección 2). La
prioridad, lo que requiere y el orden están en la fila. Este fichero se borra con la PR que
cierre la fila.

## Estado vigente (2026-12-01)

- **Bloqueado**: los backends de `MoiraiAdapter` y `TabPFNAdapter` (`gluonts`) exigen
  pandas 2. Sin fecha.
- **Qué cambiar**: la lista de abajo ("Al retirar pandas 2: lista viva"), movida sin
  cambios desde la sección 10 de `dev/pandas3_migration/INFORME.md` (se lee con
  `git show 409a263f4:dev/pandas3_migration/INFORME.md`, abreviatura P3 del roadmap) al
  borrar esa carpeta. Los términos que usa (PR 3a, 3b, 7; D13, D14; "revisión
  independiente 5"; "sección 7") son de ese informe.
- **Errores conocidos de la lista**: `infer_freq` tiene 2 usos, no 3; el "orden por
  duración" de los offsets es `sorted(key=str)`. Los números de línea son de `252e3de15`:
  buscar por nombre.
- **Fuera de esta fila**: volver a ejecutar los notebooks (hecho en MAINT-docs-pandas3,
  #1558) y pasar `benchmarks/` a pandas 3 (hecho en MAINT-bench-pandas3, #1625).

## Registro literal

### Al retirar pandas 2: lista viva

Qué hay que cambiar el día que el mínimo pase a pandas 3 (versión futura, sin fecha).
Sustituye a la lista que estaba en "PR 4 sobre `0.28.x`" y al párrafo de la sección 7.
Actualizada el 2026-11-14 con las PR 1 a 6 y la 3a, y el 2026-11-15 con la revisión
independiente de la 3a. **Cada PR de la migración que quede
(3b, 7) añade aquí lo suyo.** Los números de línea son de `perf/pandas3-copies`
(`252e3de15`). Para localizarlo todo de nuevo: buscar `PANDAS_GE_3`, `_pandas_compat`,
`STR_DTYPE` y "pandas 2" en `skforecast/`, y `pandas` en `.github/workflows/`,
`pyproject.toml` y `tools/ai/`.

**Condiciones antes de decidirlo:**

- Los backends de `MoiraiAdapter` y `TabPFNAdapter` (`gluonts`) exigen pandas 2:
  instalarlos baja pandas a 2.3 (nota de versión de la 0.28.0). Mientras sea así, retirar
  pandas 2 deja esos dos adaptadores sin backend instalable.
- pandas 3 exige Python 3.11, que ya es el mínimo (DEP-python310).
- Persistencia: comprobar y documentar que los forecasters guardados con pandas 2 (joblib
  y skops) se cargan con pandas 3. La guía de persistencia entre versiones es de la PR 7.

**Paquete, lo que se simplifica:**

1. `skforecast/utils/_pandas_compat.py`:
   - `PANDAS_GE_3` desaparece.
   - `concat` pasa a ser `pd.concat` (2 usos, `_forecaster_recursive_multiseries.py:1336,
     1575`).
   - `astype` pierde la rama `copy=False` y se queda solo por `changed_only` (10 usos).
   - `infer_freq` se queda hasta que el mínimo sea pandas 4 (3 usos: `_calendar.py:864`,
     `utils.py:2374, 2376`). Su `except OptionError` cubre pandas menor que 3.1 y se quita
     si el mínimo es 3.1 o posterior.
   - El docstring del módulo ("the only module of the package that looks at the pandas
     version") se reescribe.
2. `_TZ_MISSING_FREQ_HINT` (`utils.py:85-93`) deja de ser condicional.
3. `_add_note_pandas_3_file` (`_save_load.py`) y los dos `try`/`except` de
   `load_forecaster` que la llaman se eliminan, con su test. El de la rama de skops ya
   sobra con el mínimo en pandas 2.3, que carga los skops de pandas 3, y su texto se
   contradice ahí (revisión independiente 5); se deja hasta entonces.
   `not isinstance(freq, pd.offsets.Day)` en `_is_utc_anchored_index` (`utils.py`) solo
   hace falta con pandas 2, donde `Day` es un `Tick`; lleva un comentario que lo dice.
4. Comentarios que citan pandas 2, solo texto: los de los cuatro constructores de la 3a
   ("pandas 2 does not copy it, pandas 3 does"), `utils.py:85` y `_validation.py:3105`.

**Paquete, lo que se queda (no es compatibilidad):**

- `copy=False` en los constructores de `DataFrame` y `Series`: los cuatro del
  `create_train_X_y` público (3a) y los de `_forecaster_recursive_multiseries.py:1236 a
  1331`. En pandas 3 es justo lo que evita la copia, y el keyword de los constructores no
  está deprecado. El párrafo de la sección 7 decía lo contrario hasta el 2026-11-14.
  La condición de los cuatro públicos (`if X_train.flags.writeable else None`, D13 (c))
  también se queda: en pandas 3 decide entre no copiar un array nuevo y copiar una vista
  de solo lectura. **Decisión para ese día:** con solo pandas 3, la matriz de solo lags
  se copia siempre (unos 8 ms y 33 MiB con 200k × 24); recuperar la vista sin copia que
  hoy tiene pandas 2 exige aceptar la matriz de solo lectura (D13 (a)).
- `exog.copy(deep=False)` antes de codificar las categóricas (9 sitios, 3a): protege el
  objeto del usuario, no sus arrays.
- `_infer_freq_from_index` y `_is_utc_anchored_index` (el comportamiento de `tz_convert`
  es el de pandas 3), la comparación de dtypes de texto de las exógenas (`utils.py:4776`;
  `str` y `object` conviven en pandas 3), el orden de offsets por duración (`_split.py:394`,
  `utils.py:4594`), `sorted(..., key=str)` y `pd.Series(dtype=str)`.
- Desaparecen solos, porque solo ocurren en pandas 2: el alias `X_train`/`y_train`, la
  matriz de solo lectura con solo lags (D13) y la memoria compartida de `X_train` con la
  salida de una window feature propia ("Revisión independiente de la 3a").

**Tests:**

- `PANDAS_GE_3` (8 ficheros):
  - Los casos `'D'` de los cuatro tests parametrizados por frecuencia se eliminan y queda
    `'24h'`: `skipif` en `tests_forecaster_direct/test_predict.py:1038`,
    `tests_split/test_basefold.py:377`,
    `tests_utils/test_predict_and_calculate_metrics_one_step_ahead_multiseries.py:1166` y
    `tests_utils/test_date_to_index_position.py:10`.
  - Los tres `assert ... == (tz is not None and PANDAS_GE_3)` pasan a `tz is not None`:
    `test_basefold.py:512`, `test_check_extract_values_and_index.py:45` y
    `test_check_preprocess_series.py:156`.
  - `test_pandas_compat.py`: el test de la constante y el de `concat`.
  - `test_save_load_forecaster.py:1317 a 1331`: el test de la nota de `load_forecaster`.
- `TZ_NAME_IS_ZONEINFO` (`test_skops_decompose_compose.py:27`) es siempre `True`.
- Opcional, solo limpieza:
  - `STR_DTYPE = pd.Series(['a']).dtype` (6 ficheros) se puede sustituir por el dtype
    `str`.
  - Los cuatro `assert_index_equal(..., exact='equiv')` con el comentario "pandas 3 keeps
    a RangeIndex after dropping the NaN rows (pandas 2 an Index)"
    (`tests_forecaster_recursive/test_create_train_X_y.py:1383, 1449` y
    `tests_forecaster_recursive_classifier/test_create_train_X_y.py:1746, 1901`) pueden
    comparar con un `RangeIndex` exacto.
  - Las fixtures guardadas con pandas 2 (`fixtures_model_selection_multiseries.py:118`,
    `fixtures_forecaster_recursive_multiseries.py:141` y los resultados del detector de
    deriva) siguen valiendo: índice `datetime64[ns]` y texto `object`. Regenerarlas con
    pandas 3 permitiría quitar `unit='ns'` y los casts de los valores esperados.

**CI, empaquetado y documentación:**

- `pyproject.toml:55` (`pandas>=2.3, <4.0`) y `:122` (`pandas[parquet]>=2.3`).
- `unit-tests.yml:24 a 34 y 69`: la clave `pandas` de la matriz y la celda `pandas<3`.
- `unit-tests-min-deps.yml`: sin cambio, instala el mínimo que declare `pyproject.toml`.
- `unit-tests-latest-deps.yml:59 a 68`: el filtro de `Pandas4Warning` ya no tiene que
  evitar los trabajos con pandas 2; valorar llevarlo a `filterwarnings` de
  `pyproject.toml`.
- `tools/ai/ai_context_header.md:39` (línea de dependencias) y `:70 a 73` (la frase de
  pandas 2 de las sesiones cloud), y regenerar el contexto de IA.
- `docs/quick-start/how-to-install.md:33` y la nota de versión ("Before upgrading").
- La receta de conda-forge (mínimo de pandas).
- Entornos locales y arnés: el entorno de desarrollo es hoy pandas 2.3.3. Los gemelos p2
  y p3 y la comparación entre versiones del arnés dejan de hacer falta; el A/B de la base
  frente a la rama se queda. Los benchmarks de `benchmarks/` pasan a pandas 3 antes, con
  MAINT-bench-pandas3 del roadmap.

La 3b (D14 (b), 2026-11-15) no añade nada que retirar: la copia de la entrada de
`transform_numpy`, `transform_series` y `transform_dataframe` se queda, porque en pandas 3
también hace falta (scikit-learn vuelve escribible la vista de solo lectura de un
`DataFrame`, y los arrays numpy y el transformador identidad no dependen de pandas). Su
comentario cita "pandas >= 3" solo para explicar por qué no vale una copia superficial.

**Documentación de la PR 7** (2026-11-16):

- `docs/faq/pandas-2-and-pandas-3.md` se reescribe como página de pandas 3 (o se retira,
  dejando lo que siga valiendo, como `24h` con zonas horarias o la lista `trusted` por
  fichero, en las guías), y su entrada en `mkdocs.yml`, `toc_cards.yml` y `page_meta.yml`.
- Las notas que comparan versiones en `input-data`, `save-load-forecaster`,
  `categorical-features`, `forecasting-baseline` y `calendar-features`, y en las skills
  `troubleshooting-common-errors` (unidades mezcladas con pandas 2, joblib de pandas 3 a
  pandas 2), `forecasting-single-series`, `drift-detection` y `baseline-forecasting`.
- Reejecutar los notebooks cuyas salidas dependen de la versión (MAINT-docs-pandas3), si
  no se hizo antes.
