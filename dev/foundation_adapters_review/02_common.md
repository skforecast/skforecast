# 02. Cambios comunes en FoundationModel y el registro

> **Revisión a fondo del 2026-12-09.** Este plan sustituye al del 2026-11-06 (se lee con `git show 923fa3152:dev/foundation_adapters_review/02_common.md`). Está escrito contra `0.28.x` en `923fa3152`, con 14 adaptadores, y con la evidencia repetida ese día (`evidence/cross_cutting/*_2026-12-09.log`). Las seis propuestas siguen vigentes. Lo que cambia: 3.1 tiene medidas de 9 backends en lugar de 3; 3.2 incluye un repo ONNX nuevo y el listado de los 15 prefijos; 3.4 pasa de "helper sin tocar adaptadores" a "helper que sustituye tres comprobaciones copiadas"; 3.5 se propone sacarla a la fila MAINT-warnings-stacklevel; y la traducción de cuantiles de TS-ICL ya no depende de 3.3.

- **Ramas propuestas** (propuesta, por valorar; todas desde `origin/0.28.x` con `--no-track`):
  1. `fix/foundation-all-nan-context`: 3.1. Es la única propuesta de prioridad alta, no depende de las demás y solo espera a D11.
  2. `chore/foundation-backend-version-check`: 3.4. La necesitan 03 (TSI-P4) y los planes 04 a 09.
  3. `fix/foundation-common-guards`: 3.2, 3.3 y 3.6.
  4. 3.5 sale de este plan hacia la fila MAINT-warnings-stacklevel del roadmap (rama `chore/foundation-warning-stacklevel`).

  Si se prefiere un solo PR, 3.1 a 3.4 y 3.6 caben juntos en `fix/foundation-common-guards`: tocan funciones distintas.
- **Prioridad**: alta para 3.1 (predicciones absurdas o ceros sin aviso en seis backends y errores crípticos en dos); media para 3.2, 3.3 y 3.4; baja para 3.5 y 3.6.
- **Adaptadores afectados**: todos, a través del código común. 3.4 edita además `_t0.py`, `_chakrats.py`, `_ciproto.py` (sustituye su comprobación de versión por el helper) y `_tabicl.py` (comillas del mensaje de instalación).
- **Ficheros afectados**:
  - `skforecast/foundation/_foundation_model.py` (`FoundationModel.predict` y su docstring): 3.1, 3.3, 3.6.
  - `skforecast/foundation/_adapters/__init__.py` (`_resolve_adapter`, tabla nueva, `import re`): 3.2.
  - `skforecast/foundation/_utils.py` (helpers nuevos): 3.1, 3.4; `_warn_if_non_commercial` y `_resolve_torch_device`: 3.5.
  - `skforecast/model_selection/_validation.py` (solo un comentario): 3.1.
  - Tests de `skforecast/foundation/tests/tests_foundation_models/` y `tests_forecaster_foundation/test_predict.py`.
  - `docs/user_guides/foundation-forecasting-with-heterogeneous-series.ipynb` (solo celdas markdown), `skills/foundation-forecasting/SKILL.md`, `tools/ai/llms-base.txt`, `docs/releases/releases.md`.
- **Depende de**: nada.
- **Bloquea a**:
  - 03: TSI-P4 usa el helper de versión de 3.4 (si no está, copia la comprobación de T0 y se migra después). Ya no depende de 3.3.
  - 04 a 09: usan el helper de 3.4 para declarar y comprobar su mínimo.
  - 04 (T25-P3) y 09 (NORI-P1): sus ids no soportados quedan resueltos en 3.2.
  - 07: TAB-P2 queda resuelto en 3.3 si D-Q se resuelve con (a).
- **Solapes con otras filas del roadmap**: 3.2 con FOUND-adapter-arg (las dos cambian `_resolve_adapter`: seguidas, no en paralelo); 3.5 con MAINT-warnings-stacklevel (es su parte de foundation); X-5 con MAINT-numpy-timedelta-warning (ver 3.7).
- **Cierra issue**: ninguna de skforecast.

## 1. Estado en la revisión (2026-12-09)

**Base.** Commit `923fa3152` de `0.28.x` (skforecast 0.28.0 en desarrollo; Python >=3.11, numpy >=2.0, pandas >=2.3 y <4.0, `pyproject.toml:54-64`). Las líneas citadas son de ese commit, salvo las del skill `foundation-forecasting`, que son de `273f5e4ba`: la #1586, fusionada el mismo día después del commit base, sustituyó `references/adapter-parameters.md` por un fichero por adaptador (`adapter-<nombre>.md`) y uno común (`adapters-common.md`), y sacó del `SKILL.md` lo que es de un solo adaptador. Abreviaturas: `FM` = `skforecast/foundation/_foundation_model.py`, `FU` = `skforecast/foundation/_utils.py`, `AD/` = `skforecast/foundation/_adapters/`, `TFM/` = `skforecast/foundation/tests/tests_foundation_models/`.

**Entorno de las sondas** [probado]: Windows 11, entorno de desarrollo con Python 3.13.18, numpy 2.5.5, pandas 3.1.1 y torch 2.14.1+cu130, con los pesos reales de cada modelo. Backends instalados: chronos-forecasting 2.3.2, timesfm 3.0.2, tabicl 2.2.0, synthefy-nori 0.23.0, tsicl 0.2.1, timestral 1.0.0, h2ofm 0.43.1 y yhatmodels 0.1.3. En entornos aparte con Python 3.12.3: chronos-forecasting 3.0.0 y tsicl 0.3.0. Sin instalar, y por tanto sin medir: uni2ts (Moirai-2), tabpfn-time-series, tirex-2, continuousintelligence (ci-proto), tfc-t0, tabicl 2.2.1 y synthefy-nori 0.24.0.

**Código que ha cambiado desde noviembre** [verificado en código]:

- `_adapters.py` es el paquete `AD/`: registro y `_resolve_adapter` en `AD/__init__.py:33-79` (15 prefijos, 14 clases); `_resolve_torch_device` en `FU:821-866`.
- El helper de `stacklevel` ya existe: `skforecast/utils/_warnings.py:104` (`_find_stack_level`) y `:69` (`_first_frame_outside_skforecast`), exportados en `skforecast/utils/__init__.py:73-74`. Ningún módulo de `skforecast/foundation/` lo usa.
- Cinco adaptadores declaran un mínimo en `backend_package` (TabPFN `tabpfn-time-series>=1.3`, T0 `tfc-t0[torch]>=0.6`, TimeH2O `h2ofm>=0.43`, ChakraTS `yhatmodels>=0.1.3`, ci-proto `continuousintelligence>=0.3.0`) y cuatro comprueban la versión instalada con código propio (3.4).
- Todos los adaptadores declaran `supports_nan_in_series = True`, así que la comprobación de `FM:1309-1320` solo se alcanza hoy con un monkeypatch.
- `NoriAdapter` ya rechaza por su cuenta una serie sin filas de contexto utilizables (`AD/_nori.py:455-460`).

**Repos del Hub bajo los 15 prefijos** (2026-12-09, `evidence/cross_cutting/hub_listing_2026-12-09.log`) [probado]. Entran en la tabla de ids no soportados:

| Repo | sha | Última modificación | Motivo |
|:--|:--|:--|:--|
| `Synthefy/Nori-Causal` | afdc891 | 2026-10-25 | Modelo de descubrimiento causal (`noricausal_31m.pt`, sin `nori.pt`) |
| `theforecastingcompany/t0-alpha-onnx-fp16` | 0490724 | 2026-10-18 | `library_name` onnxruntime, otro esquema de `config.json` |
| `theforecastingcompany/t0-alpha-onnx-int8` | 95c0ad0 | 2026-10-18 | idem |
| `theforecastingcompany/t0-beta-onnx-fp16` | feac67c | 2026-10-18 | idem |
| `theforecastingcompany/t0-beta-onnx-int8` | e6ae677 | 2026-10-18 | idem |
| `theforecastingcompany/t0-gamma-onnx-fp16` | 04cbc65 | 2026-10-21 | idem. **Nuevo** respecto a noviembre |
| `google/timesfm-2.5-200m-flax` | b99e9f6 | 2025-09-02 | Checkpoint orbax sin `model.safetensors` |
| `google/timesfm-2.5-200m-transformers` | 5a9806b | 2026-04-10 | Formato transformers, con otros nombres de tensores |

Deben seguir resolviendo: `Synthefy/Nori` (1aca005), `Synthefy/Nori-1-5` (67cfc16, pesos nuevos desde el 2026-11-24), `Synthefy/Nori-30M` (63c9f7f), `Synthefy/Nori-100M` (467ae97), `theforecastingcompany/t0-alpha` (7419278), `t0-beta` (941e522), `t0-gamma` (fef67ab) y `google/timesfm-2.5-200m-pytorch` (1d95242).

Bajo los cinco prefijos nuevos no hay ningún repo que no sea un forecaster: `NX-AI/TiRex-2` y sus tres variantes (`-fevbench`, `-gifteval-pretrain`, `-gifteval-zs`), `mistralai/Timestral-5M`, `-28M`, `-123M` y `-209M`, `h2oai/timeh2o-v1` y `-v1-tiny`, `yhatlabs/ChakraTS-OS-10M` y `ContinuousIntelligence/ci-proto`. `yhatlabs/ChakraTS` y `yhatlabs/ChakraTS-Lab` son repos vacíos y quedan fuera del prefijo registrado (`yhatlabs/ChakraTS-OS`). Que `TiRex2Adapter` cargue las tres variantes de TiRex-2 no se ha probado. Bajo `soda-inria/tabicl` y `priorlabs/tabpfn` no hay repos: esos ids son etiquetas.

**Antes de empezar.** Repetir el listado del Hub (un repo nuevo que caiga en un prefijo y no cargue se añade a la tabla y a sus tests; un checkpoint nuevo que sí sea un forecaster y coincida con un patrón obliga a estrecharlo) y las sondas de la sección 4. Si `probe_shared.py` ya no reproduce `probe_shared_2026-12-09.log`, alguien ha arreglado algo: revisar qué partes del plan siguen vigentes.

## 2. Hallazgos

Los ids X-n son los del informe (`evidence/diagnosis_report.md`, sección 3.10); `evidence/cross_cutting.md` usa XC-n con otra numeración (X-1 = XC-1, X-2 = XC-5, X-3 = XC-3, X-4 = XC-2, X-5 = XC-9, X-6 = XC-8, X-7 = XC-4, X-8 = XC-6).

### Hallazgos propios de este plan

- **X-1** [probado] **Una ventana de contexto toda NaN llega al backend sin ningún aviso de skforecast.** `check_preprocess_series` solo rechaza las series enteramente NaN (`skforecast/utils/utils.py:4322-4323`), y `_check_preprocess_context` recorta después con `iloc[-self.context_length:]` (`FM:648-651`) sin comprobar que quede algún valor observado. Con `context_length=64` y las últimas 64 observaciones a NaN, lo que devuelve cada backend (`all_nan_context_backends_2026-12-09.log`; q0.1 y q0.9 son el rango de los 4 pasos):

  | Backend | Resultado para la serie sin observaciones | Avisos | Efecto en una serie sana de la misma llamada |
  |:--|:--|:--|:--|
  | Chronos-2 (chronos-forecasting 2.3.2 y 3.0.0) | q0.1 entre -8.1e4 y -5.7e4, q0.9 entre 5.8e4 y 7.9e4, mediana cerca de -0.3 | ninguno | ninguno |
  | ChakraTS (yhatmodels 0.1.3) | q0.1 entre -5839 y -3077, q0.9 entre 3077 y 5839, mediana 0 | `UserWarning` del backend ("1 series with no observed values (all NaN) ... their forecasts carry no information"), que apunta a `AD/_chakrats.py:453` | 2.5e-03 |
  | TimesFM 3.0 (timesfm 3.0.2) | ceros | ninguno | ninguno |
  | TabICL (tabicl 2.2.0) | valores de ±1e-3 | ninguno | ninguno |
  | Timestral (1.0.0) | valores de ±0.005, mediana 0 | ninguno | ninguno |
  | TimeH2O (h2ofm 0.43.1) | ceros (±1.7e-10) | ninguno | 3.8e-06 |
  | TimesFM 2.5 (timesfm 3.0.2, numpy 2.5.5) | `ValueError: The truth value of an empty array is ambiguous`, para toda la llamada | | la serie sana tampoco se predice |
  | TS-ICL (tsicl 0.2.1 y 0.3.0) | `ValueError: Input tensor of shape ... contains at least one sample full of NaNs, stop here`, para toda la llamada | | la serie sana tampoco se predice |
  | Nori (synthefy-nori 0.23.0) | `ValueError` del adaptador que nombra la serie | | la serie sana tampoco se predice |

  Sin medir el 2026-12-09: Moirai-2 (en noviembre, cuantiles en torno a 0 con uni2ts 2.0.0, que no ha cambiado), TabPFN-TS, TiRex-2, ci-proto y T0.

  El comentario de `skforecast/model_selection/_validation.py:3465-3467` afirma que "an all-NaN context is rejected on the user-facing path", lo cual es falso. `backtesting_foundation` sí salta esas series en cada fold (filtro de `:3480`; test `test_output_backtesting_foundation_series_skipped_when_context_window_all_nan`, `test_backtesting_foundation.py:1530`). La guía de series heterogéneas dice "A context window that is entirely NaN is rejected" (celda 2).
- **TV-2** [probado] En TimesFM 2.5 el fallo es el de la tabla. skforecast exige numpy >=2.0, así que la rama "numpy < 2.2 rellena con ceros" de noviembre solo afecta a numpy 2.0 y 2.1 (no repetida).
- **X-2** [probado] `FoundationModel.predict` solo comprueba el tipo de la lista y `0 <= q <= 1` (`FM:1201-1211`) y reenvía los niveles con su tipo (`FM:1377`): `[0, 0.5, 1]` llega al backend como `['int', 'float', 'int']` y `numpy.float32` como `float32` (`probe_shared_2026-12-09.log`, sección 2). De los 9 backends probados con sus pesos, **solo TabICL** (2.2.0) lo rechaza: `ValueError: Quantiles must be a list of floats` con `numpy.float32` y con `[0, 0.5, 1]`, mientras acepta `[0.0, 0.5, 1.0]` y `numpy.float64` (`quantile_types_backends_2026-12-09.log`). Los demás aceptan `float32`; los que tienen rejilla fija rechazan 0 y 1 por no estar en ella, no por el tipo. En todos, las columnas con `float32` se llaman `q_0.10000000149011612` y `q_0.8999999761581421`: el nombre lo produce el f-string de `FM:1401`.
- **X-3** [probado] Los prefijos del registro aceptan ids que no son forecasters cargables. `_resolve_adapter` devuelve el primer prefijo que coincide con `startswith` (`AD/__init__.py:72-74`). Por tanto resuelven a un adaptador los 8 repos de la tabla de la sección 1; la sonda lo comprueba para 5 de ellos (`probe_shared_2026-12-09.log`, sección 3). Consecuencias medidas en noviembre, con versiones de `tfc-t0`, `timesfm` y `synthefy-nori` que no se han vuelto a ejecutar para esto: `Synthefy/Nori-Causal` falla en `predict` con un 404 (no hay `nori.pt`); los repos ONNX de T0 dan un `OSError` que dice que la configuración "could not be downloaded" aunque se descarga; `-flax` da un 404 y `-transformers` no coincide con los tensores que espera el módulo. En el código actual no hay ningún rechazo de los repos ONNX (ninguna aparición de `onnx` en `skforecast/foundation/`). `_MODEL_LICENSES` se busca por prefijo más largo (`_get_model_license`, `FU:371-402`), así que una tabla de exclusiones no le afecta.
- **X-4** [probado / verificado en código] **Cuatro comprobaciones de versión copiadas y seis mensajes de instalación sin comillas.**
  - `T0Adapter` (`AD/_t0.py:429-446`), `ChakraTSAdapter` (`AD/_chakrats.py:624-641`) y `CIprotoAdapter` (`AD/_ciproto.py:681-698`) repiten el mismo código: leen `importlib.metadata.version`, comparan los primeros grupos de dígitos de la cadena con una tupla y lanzan `ImportError`; sin metadatos se saltan la comprobación; aceptan versiones preliminares del mínimo a propósito. `TimesFM3Adapter` (`AD/_timesfm.py:1128-1167`) tiene otra, distinta, que solo se ejecuta cuando falta `TimesFM3Forecaster`.
  - Comparar grupos de dígitos tiene dos rarezas (`version_check_semantics_2026-12-09.log`): ci-proto rechaza `0.3` (la tupla `(0, 3)` es menor que `(0, 3, 0)`) y ChakraTS acepta `0.1rc3` (toma el 3 del sufijo). No comprueban topes superiores.
  - TabPFN y TimeH2O declaran un mínimo y no lo comprueban.
  - No entrecomillan el paquete en el `ImportError` de "no instalado": Chronos (`AD/_chronos.py:391-394`, que además escribe ">=2.0" fijo), Moirai (`AD/_moirai.py:368-375`), TabICL (`AD/_tabicl.py:464-467`), Nori (`AD/_nori.py:508-511`), TS-ICL (`AD/_tsicl.py:397-400`) y TiRex-2 (`AD/_tirex2.py:573-577`). Hoy solo importa en TabICL: `pip install tabicl[forecast]` sin comillas falla en zsh, el shell por defecto de macOS, porque interpreta los corchetes [inferido, comportamiento conocido de zsh]. En cuanto un adaptador declare `>=`, sin comillas el shell redirige la salida a un fichero.
  - `packaging` ya se importa de forma incondicional en `skforecast/utils/utils.py:17`, y `FU:13` importa de `..utils`: cualquier import de `skforecast.foundation` ya lo carga. `pyproject.toml` no lo declara (llega con optuna).
  - `backend_package` alimenta el mensaje del `ImportError`, `get_model_info` y `list_adapters` (`_model_info.py:173`), y `tools/foundation_compat/adapters.toml` repite el valor (`test_adapters_toml_entries_match_the_adapter_classes`, `TFM/test_backends_compat_config.py:42`).
- **X-6** [probado] **Los avisos del código común de foundation apuntan a una línea interna.** `_warn_if_non_commercial` usa `stacklevel=3` fijo (`FU:465`) y se llama desde la carga perezosa: el `LicenseWarning` señala la línea de `self._load_model()` del adaptador (`AD/_timestral.py:432`, `AD/_tsicl.py:331`, `AD/_chakrats.py:430`), tanto por `FoundationModel.predict` como por `ForecasterFoundation.predict` (`warning_locations_2026-12-09.log`). Con el `stacklevel` que da `_find_stack_level()`, simulado sin editar el paquete, el mismo aviso señala la línea del usuario en los dos caminos (mismo log, bloques `dynamic_stacklevel=True`). Hay 19 `stacklevel` fijos en `skforecast/foundation/` (lista en 3.5), y ningún test de foundation comprueba el fichero de un `LicenseWarning` ni de un aviso de MPS.
- **X-8** [probado] La frase "la predicción de una serie no depende de las demás" promete más de lo que `FoundationModel` garantiza. Lo que garantiza la agrupación por firma (`group_series_by_exog_signature`, `FU:570`, llamada en `FM:1327-1331`) es que una serie no recibe columnas de exog de otras. Que la salida sea idéntica a predecirla sola depende del backend: ruido de float32 en TS-ICL (1.9e-06 a 7.6e-06 con tsicl 0.3.0) y TimeH2O (3.8e-06), 2.5e-03 en ChakraTS cuando otra serie de la llamada no tiene observaciones, y los casos de noviembre de T0, TimesFM 3.0 y Chronos-2 con `cross_learning=True`. La frase está en `FM:1173-1176`, `tools/ai/llms-base.txt:542` y `skills/foundation-forecasting/SKILL.md:140`. La celda 2 de la guía de series heterogéneas ya hace la distinción por backend.

### Hallazgos de otros planes que este plan resuelve o usa

- **CHR-F4** (05) y **MOI-F12** (06): contexto todo NaN; los resuelve 3.1.
- **TAB-F10** (07): niveles `int` y `float32` rechazados por tabicl; lo resuelve 3.3.
- **NORI-F5** (09), **T0-F7** (hecho en parte en #1478, sin el rechazo de ONNX) y **T25-F8** (04): ids que el prefijo acepta y no cargan; los resuelve 3.2.
- **MOI-V1** y **MOI-F13** (06): `stacklevel` fijo; es 3.5.
- **TSI-F24** (03): el error del backend de TS-ICL con el contexto todo NaN; lo sustituye 3.1.

### Descartado

- "Convertir a `float` arregla también los nombres de columna con `float32`": falso, `float()` conserva el valor binario [probado en noviembre y coherente con `quantile_types_backends_2026-12-09.log`].
- "Solo `TabPFNAdapter` declara un mínimo" y "el único patrón de comprobación es el de `TimesFM3Adapter`" (plan de noviembre): ya no es cierto (X-4).
- "En este PR no se modifica ningún adaptador" (3.4 de noviembre): un helper que conviva con tres copias no reduce nada; ahora las sustituye.
- Añadir a la tabla de ids no soportados `google/timesfm-3.0-flax` y `Salesforce/moirai-2.0-R-base` o `-large`: no existen en el Hub y el error del Hub ya es claro.
- Añadir a la tabla los sufijos de TabICL, TabPFN-TS y TS-ICL: el id es una etiqueta y los pesos los fija el backend (en TS-ICL, `checkpoint_version`).
- Traducir en `FoundationModel` los niveles a un tipo exacto para TS-ICL: `tsicl` 0.3.0 compara con tolerancia (plan 03).
- Quitar la comprobación propia de `NoriAdapter` (`AD/_nori.py:455-460`) al añadir la central: cubre además las filas con NaN en las covariables, que la central no mira.

## 3. Cambios a implementar

### 3.1 CHR-P1 / MOI-P5 / TV-2 (X-1): rechazar en FoundationModel las ventanas de contexto sin valores observados

- **Qué.** En `FoundationModel.predict`, entre el final del bloque de `levels` (`FM:1253`) y el comienzo del bloque de exog (`FM:1255`), comprobar que el contexto de cada serie que se va a predecir tiene al menos un valor observado. En ese punto los tres caminos ya han confluido (contexto guardado en `fit`, `context` del usuario y `check_inputs=False`), `context` es un `dict[str, pd.Series]` en todos y `series_names_in` ya está restringido por `levels`. Con la opción (a) de D11:

  ```python
  series_without_observations = [
      series_name
      for series_name in series_names_in
      if not context[series_name].notna().any()
  ]
  if series_without_observations:
      raise ValueError(
          f"The context of series {series_without_observations} has no "
          f"observed values: the observations used as context (the last "
          f"`context_length`={self.context_length} at most) are all NaN. Use a "
          f"larger `context_length`, impute the series or exclude them with "
          f"`levels`."
      )
  ```

  - Conviene extraerlo a un helper privado de `FU` (por ejemplo `_check_context_has_observations`) para probarlo aislado.
  - Con `check_inputs=False`, `predict` no recorta el contexto (`FM:1230-1233`): lo recorta el backtesting antes (`_validation.py:3472`). Por eso el mensaje dice "at most" y no afirma que la ventana mida `context_length`.
  - Tiene que ir antes de `FM:1309-1320` (`supports_nan_in_series`), para que gane el error nuevo; el test `test_predict_ValueError_when_context_has_nan_and_adapter_does_not_support_it` (`TFM/test_predict.py:674`) no se ve afectado, porque su serie tiene valores observados.
  - `fit` no cambia. En el backtesting la comprobación nunca salta: el filtro de `_validation.py:3480` descarta esas series antes.
  - Corregir el comentario de `_validation.py:3465-3467`: `FoundationModel.predict` rechaza esas series en todos los caminos, y el backtesting las filtra antes para saltarlas en el fold en lugar de fallar.
- **Por qué.** X-1, TV-2, CHR-F4, MOI-F12, TSI-F24. `.claude/rules/foundation.md` pide que el tratamiento genérico viva una vez en `FoundationModel`.
- **Riesgo.** Bajo. Solo afecta a entradas que hoy dan valores sin sentido, ceros o un error críptico. Con varias series, la opción (a) hace fallar toda la llamada, como ya ocurre en TimesFM 2.5, TS-ICL y Nori; en los otros seis backends probados, quien hoy recibe predicciones válidas para las demás series tendrá que usar `levels` o corregir los datos.
- **Rompe compatibilidad.** Sí, solo para esas entradas. Va en la nota de versión y en "Before upgrading".
- **Decisión.** D11. Con (b) el cambio es otro: excluir esas series de las llamadas al adaptador, rellenar sus filas con NaN y emitir un `MissingValuesWarning` que las nombre (es lo que hace el backtesting al saltarlas). Con (c) solo se corrigen el comentario y los textos.

### 3.2 NORI-P1 / T0-P5 / T25-P3 (X-3): tabla central de ids no soportados, consultada antes de los prefijos

- **Qué.** En `AD/__init__.py`, junto a `_ADAPTER_REGISTRY` (`:33`), una tabla `_UNSUPPORTED_MODEL_IDS` (patrón y motivo; el módulo no importa `re` hoy) que `_resolve_adapter` consulta antes de recorrer los prefijos:

  ```python
  _UNSUPPORTED_MODEL_IDS: dict[str, str] = {
      r"Synthefy/Nori-Causal": (
          "it is a causal discovery model, not a forecaster"
      ),
      r"theforecastingcompany/t0-[^/]*-onnx": (
          "ONNX exports are run with onnxruntime, not with tfc-t0; use the "
          "PyTorch checkpoint, e.g. 'theforecastingcompany/t0-beta'"
      ),
      r"google/timesfm-2\.5-200m-(flax|transformers)": (
          "only the PyTorch checkpoint 'google/timesfm-2.5-200m-pytorch' can "
          "be loaded by the timesfm package"
      ),
  }
  ```

  `_resolve_adapter` hace `re.match(pattern, model_id)` para cada entrada y lanza `ValueError(f"'{model_id}' is not supported: {reason}.")`. El patrón de T0 cubre los 5 repos ONNX, incluido el nuevo `t0-gamma-onnx-fp16`. Como `FoundationModel.__init__` (`FM:358`), `set_params(model_id=...)` (`FM:1469`) y `get_model_info` (`_model_info.py:218`) ya llaman a `_resolve_adapter`, los tres fallan al construir, sin descargas. `list_adapters` no cambia (recorre el registro, `_model_info.py:250`). No se toca `_MODEL_LICENSES` ni el prefijo de ningún adaptador.
- **Por qué.** X-3, NORI-F5, T0-F7, T25-F8.
- **Riesgo.** Bajo: solo afecta a ids que hoy fallan más tarde. Instanciar directamente una clase de adaptador sigue pasando `_validate_model_id_prefix` (`FU:38`); no es un camino documentado.
- **Rompe compatibilidad.** No: esos ids ya fallaban.
- **Decisión.** D-REG. Con D9 opción A (prefijo exacto para TimesFM 2.5, plan 04) la entrada de TimesFM sale de la tabla.
- **Coordinación con FOUND-adapter-arg.** Esa fila añade un argumento `adapter` a `FoundationModel` para cargar checkpoints propios. Si se implementa, la tabla solo debe consultarse cuando el adaptador se resuelve por prefijo: con `adapter` explícito el usuario ya ha dicho qué quiere cargar.

### 3.3 TAB-P2 (X-2): niveles de cuantil a `float` antes de llamar al adaptador

- **Qué.** En `FoundationModel.predict`, tras la validación de rango (`FM:1201-1211`), construir `quantiles_adapter = [float(q) for q in quantiles]` (o `None`) y pasarlo en la llamada al adaptador (`FM:1377`). Los nombres de columna se siguen construyendo con los niveles que pidió el usuario (`FM:1401`), para no cambiar `q_0` por `q_0.0`. La salida se asigna por posición (`FM:1408`), así que no hay que tocar ningún adaptador.
- **Por qué.** X-2, TAB-F10. Es tratamiento genérico de la entrada, así que va en `FoundationModel` aunque hoy solo lo necesite un backend.
- **Riesgo.** Mínimo: con `float(q)` las predicciones son idénticas a pedir niveles `float` [probado en noviembre con tabicl 2.2.0, `evidence/tabicl/proto_fixes.log`]. Con tabicl 2.2.1 no se ha repetido.
- **Rompe compatibilidad.** No.
- **Decisión.** D-Q. Con (b) el cambio se hace solo en `TabICLAdapter` y pasa a 07. Subdecisión que sigue abierta: mantener los nombres de columna pedidos (recomendado) o normalizar los de `float32` a su forma corta (`q_0.1`), que cambiaría columnas visibles.

### 3.4 X-4: comprobación común de la versión mínima del backend y comando de instalación entrecomillado

- **Qué.** Dos helpers privados en `FU`:

  ```python
  def _pip_install_command(backend_package: str, upgrade: bool = False) -> str:
      """`pip install` command for a backend, always quoted."""
      flag = "-U " if upgrade else ""
      return f'`pip install {flag}"{backend_package}"`'


  def _check_backend_version(adapter_cls: type) -> None:
      """Raise ImportError if the installed backend does not satisfy the
      version specifier declared in `adapter_cls.backend_package`."""
      import importlib.metadata

      requirement = Requirement(adapter_cls.backend_package)
      if not requirement.specifier:
          return
      try:
          installed = importlib.metadata.version(requirement.name)
          release = Version(installed).base_version
      except (importlib.metadata.PackageNotFoundError, InvalidVersion):
          # Without metadata, or with a version that cannot be parsed, the
          # check is skipped: the import of the backend already succeeded.
          return
      # `base_version` drops the pre-release, post-release, development and
      # local segments, so a pre-release of the minimum (`0.6.0rc1`) passes.
      if not requirement.specifier.contains(release, prereleases=True):
          raise ImportError(
              f"{adapter_cls.__name__} requires "
              f"`{requirement.name}{requirement.specifier}`, but "
              f"{requirement.name} {installed} is installed. Upgrade with "
              f"{_pip_install_command(adapter_cls.backend_package, upgrade=True)}."
          )
  ```

  Con `from packaging.requirements import Requirement` y `from packaging.version import InvalidVersion, Version` en la cabecera de `FU`.

  - El mínimo se declara una sola vez, en `backend_package`, y el helper lo deriva de ahí. Un `backend_package` sin especificador (`chronos-forecasting`) o con URL (`timestral @ git+https://...`) no comprueba nada.
  - `importlib.metadata.version` se llama a través del módulo, dentro de la función, para que sigan funcionando los tests actuales, que sustituyen `importlib.metadata.version` con `monkeypatch`.
  - El mensaje conserva el formato de las tres comprobaciones actuales.
  - Semántica comprobada con packaging 26.3 (`version_check_semantics_2026-12-09.log`): acepta y rechaza lo mismo que las comprobaciones actuales en todos los casos que cubren sus tests (`0.3.2`, `0.5.0`, `0.6.0`, `0.6.1`, `0.10.0rc1`, sin metadatos, `0.1.2`, `0.0.9`, `0.2.0`, `0.1.1`), acepta las versiones preliminares del mínimo y las versiones locales (`0.6.0+cpu`), y difiere en tres puntos, los tres correcciones: ci-proto pasa a aceptar `0.3`, ChakraTS pasa a rechazar `0.1rc3`, y los topes superiores (`<0.7`) se evalúan.
- **Alcance en este PR:**
  1. Los dos helpers y sus tests.
  2. Sustituir por `_check_backend_version(type(self))` las tres comprobaciones iguales: `AD/_t0.py:429-446`, `AD/_chakrats.py:624-641` y `AD/_ciproto.py:681-698`, en el mismo punto (después del `import` del backend y antes de `_warn_if_non_commercial` o de cargar pesos). Sus `import re` quedan sin uso si no se usan en otra parte del módulo: comprobarlo. Sus tests no deben necesitar cambios.
  3. Entrecomillar el mensaje de "no instalado" de `TabICLAdapter` (`AD/_tabicl.py:464-467`) con `_pip_install_command`: es el único que falla hoy en un shell habitual.
- **Fuera de este PR:** `TimesFM3Adapter` (su comprobación es distinta y va con el plan 04); declarar mínimos nuevos y adoptar el helper en Chronos, Moirai, TabICL, TabPFN-TS, Nori y TS-ICL (cada plan, con su decisión: D8, D12, D15, D19, D20, D24, D32); los mensajes sin comillas de Chronos, Moirai, Nori, TS-ICL y TiRex-2 (inofensivos mientras no declaren `>=` ni corchetes). `TimeH2OAdapter` declara `h2ofm>=0.43` y no lo comprueba: adoptar el helper es una línea y un test; no tiene plan propio, así que puede entrar aquí si se quiere (propuesta, por valorar).
- **Por qué.** X-4. Hay tres copias de la misma lógica, con dos rarezas, y los planes 03 a 09 añadirían una más cada uno.
- **Riesgo.** Bajo. Los tres adaptadores cambian de comportamiento solo en los casos límite citados. Quien llevó #1478 (T0) debería revisar el cambio de `_t0.py`.
- **Rompe compatibilidad.** No.
- **Decisión.** D-VER. Con (a) este apartado se reduce a `_pip_install_command`; con (c) desaparece. Subdecisiones: derivar el mínimo de `backend_package` (recomendado) o pasarlo como argumento; aceptar versiones preliminares del mínimo (recomendado, es lo que hacen hoy T0, ChakraTS y ci-proto) o seguir PEP 440 de forma estricta.

### 3.5 MOI-V1 (X-6): `stacklevel` dinámico en los avisos de foundation

- **Estado.** El paso 1 del plan de noviembre (trasladar el helper a `skforecast/utils`) está hecho: `_find_stack_level` (`skforecast/utils/_warnings.py:104`). Quedan los pasos 2 y 3 y los demás valores fijos.
- **Propuesta (por valorar): sacarla de este plan** y hacerla como la parte de foundation de la fila MAINT-warnings-stacklevel del roadmap, en un PR propio (`chore/foundation-warning-stacklevel`) que cambie los 19 valores fijos de una vez. Motivo: arreglar solo `_warn_if_non_commercial` y `_resolve_torch_device` deja los otros 17 igual de mal, y el cambio no tiene relación con las guardas de este plan.
- **Qué** (donde se haga):
  1. `_warn_if_non_commercial` (`FU:465`): `stacklevel=_find_stack_level()`, calculado dentro de la función.
  2. `_resolve_torch_device` (`FU:821-866`): `stacklevel: int | None = None` y, con `None`, `_find_stack_level()`. Quitar los valores explícitos de sus cuatro llamadas: Moirai 7 (`AD/_moirai.py:420`), Timestral 6 (`AD/_timestral.py:805`), TimeH2O 6 (`AD/_timeh2o.py:748`) y ci-proto 6 (`AD/_ciproto.py:707`).
  3. Los demás: `FU:671` (4); `FM:710` (2), `FM:823` (5), `FM:983` (4), `FM:1069` (3), `FM:1220` (3), `FM:1264` (3); `_forecaster_foundation.py:743` (2); `AD/_tabicl.py:400` (3), `AD/_tabpfn.py:439` (3), `AD/_nori.py:430` (3), `AD/_timestral.py:758` (5) y `AD/_timeh2o.py:698` (5).
  - `warnings.warn(skip_file_prefixes=...)` sigue sin servir: exige Python 3.12 y skforecast admite 3.11.
- **Por qué.** X-6, MOI-V1, MOI-F13, TSI-F25.
- **Riesgo.** Nulo para las predicciones; cambia el fichero y la línea que muestra el aviso. `test_MoiraiAdapter_ensure_forecast_obj_calls_to_with_resolved_device` comprueba `kwargs["stacklevel"] == 7` (`TFM/test_device_handling.py:339`) y hay que cambiarlo. Los dos tests que comprueban `filename == __file__` (`TFM/test_TimestralAdapter.py:848`, `TFM/test_TimeH2OAdapter.py:1065`) deben seguir pasando. Los filtros de avisos por módulo que tenga el usuario pueden dejar de coincidir.
- **Rompe compatibilidad.** No.
- **Decisión.** Ninguna de D-FAR. Dónde se hace es una decisión de organización del roadmap.

### 3.6 X-8: separar en los textos comunes "no recibe la exog de otras series" de "la salida es idéntica a predecirla sola"

- **Qué.** Solo texto, en los tres sitios comunes:
  - Docstring de `FoundationModel.predict`, Notes (`FM:1173-1176`): sustituir "so the prediction of a series never depends on the exog columns of the other series" por una frase como "so a series never receives the exog columns of other series. Whether its forecast is identical to forecasting it alone depends on the backend".
  - `tools/ai/llms-base.txt:542` y `skills/foundation-forecasting/SKILL.md:129`: el mismo matiz.
- **Por qué.** X-8.
- **Riesgo.** Nulo.
- **Rompe compatibilidad.** No.
- **Decisión.** Ninguna. Hay dos frases equivalentes propias de TimesFM 3.0 que no son de este plan: `skills/foundation-forecasting/references/adapter-timesfm3.md:20` y el docstring de `TimesFM3Adapter` (`AD/_timesfm.py:630-634`), las dos del plan 04. La de la guía de series heterogéneas sobre TS-ICL es del plan 03.

### 3.7 Reparto del resto de hallazgos transversales

| Id (cross_cutting.md) | Dónde se implementa | Nota del 2026-12-09 |
|:--|:--|:--|
| X-1, X-2, X-3, X-4, X-8 | **Este plan** (3.1 a 3.4 y 3.6) | |
| X-6 (XC-8) | Fila **MAINT-warnings-stacklevel** (3.5) | Propuesta, por valorar |
| X-5 (XC-9), `pd.Timedelta(days=n)` | Fila **MAINT-numpy-timedelta-warning** | Con pandas 3.1.1 y numpy 2.5.5 ya no avisa (`probe_shared_2026-12-09.log`, sección 5); avisaba con pandas 2.3.3. Sale de los planes 07 y 08 si la fila va antes |
| X-7 (XC-4), avisos ocultos por `redirect_stderr` | **07** (`AD/_tabicl.py:418-422`, `AD/_tabpfn.py:457-461`), adoptado por 08 | Sin cambios |
| Validación central contra `supported_quantiles` (XC-5) | Pospuesto (sección 8) | Hoy la llaman 7 adaptadores |
| XC-7 (tests y fakes) | Fakes en cada plan; invariantes del smoke en FOUND-ci-ideas | |
| XC-10 (dispositivo) | **03** (TSI-P5) y **05** (CHR-P6) | En 03 ha cambiado de sentido (ver su D37) |
| XC-11 (licencias) | Textos en 04, 06 y 08 | `_MODEL_LICENSES` es correcta para TS-ICL tras el checkpoint v2 |
| XC-12 (infraestructura de compat) | **10** | |

## 4. Tests

Ficheros bajo `TFM/` salvo que se indique otra ruta.

- **`test_predict.py`** (3.1 y 3.3), con `FakePipeline` de `fixtures_chronos.py:8`:
  - `test_predict_ValueError_when_context_window_has_no_observed_values`: contexto guardado en `fit` y `context` pasado en `predict`; serie única y multiserie (el mensaje nombra solo la serie afectada).
  - `test_predict_no_error_when_series_without_observations_is_excluded_by_levels`.
  - `test_predict_ValueError_when_context_window_has_no_observed_values_and_check_inputs_False`.
  - `test_predict_forwards_quantiles_as_float_to_adapter`: `[0, 0.5, 1]` y `[np.float32(0.1), np.float32(0.9)]`; los elementos de `FakePipeline.last_quantile_levels` son todos `float` y las columnas no cambian (`q_0`, `q_0.5`, `q_1`; `q_0.10000000149011612`, `q_0.8999999761581421`).
- **`skforecast/foundation/tests/tests_forecaster_foundation/test_predict.py`**: `ForecasterFoundation.predict` propaga el `ValueError` de 3.1.
- **`skforecast/model_selection/tests/tests_validation/test_backtesting_foundation.py`**: no se modifica; `test_output_backtesting_foundation_series_skipped_when_context_window_all_nan` (`:1530`) debe seguir pasando.
- **`test_resolve_adapter.py`** (3.2):
  - Quitar el parámetro `google/timesfm-2.5-200m-flax` de `test_resolve_adapter_returns_correct_class` (`:35`; es el único sitio del repositorio, fuera de `dev/`, que usa un id de la tabla).
  - `test_resolve_adapter_ValueError_when_model_id_is_unsupported`, parametrizado con los 8 ids de la sección 1; comprueba el motivo y que cada id empieza por un prefijo de `_ADAPTER_REGISTRY` (si no, la entrada sería código muerto).
  - `test_resolve_adapter_resolves_supported_ids_sharing_an_unsupported_prefix`: los 8 ids que deben seguir resolviendo.
- **`test_init.py`**, **`test_set_params.py`** y **`test_get_model_info.py`**: `FoundationModel("Synthefy/Nori-Causal")`, `set_params(model_id="google/timesfm-2.5-200m-flax")` y `get_model_info("theforecastingcompany/t0-gamma-onnx-fp16")` lanzan `ValueError` con el motivo.
- **`test_utils.py`** (3.1 y 3.4):
  - `_check_context_has_observations` (si se extrae): sin series afectadas no lanza nada; con una o varias, `ValueError` que las nombra.
  - `_check_backend_version`, con `monkeypatch` de `importlib.metadata.version` y una clase de prueba con `backend_package = "fakepkg[extra]>=2.0"`: `ImportError` con el comando entrecomillado para una versión menor; sin error con la misma, una mayor, `"2.0.0rc1"`, `"2.0.0+cpu"`, sin metadatos (`PackageNotFoundError`) y con una versión que no se puede analizar; con `"fakepkg>=0.6,<0.7"` y `"0.7.0"`, `ImportError`; con un `backend_package` sin especificador o con URL no se llama a `importlib.metadata.version`.
  - `_pip_install_command`: siempre con comillas dobles, con y sin `-U`.
- **Tests existentes de las tres comprobaciones** (deben pasar sin cambios): `test_T0Adapter.py:431` y `:492`, `test_ChakraTSAdapter.py:543`, `test_CIprotoAdapter.py:695`. Añadir los casos que cambian: `"0.3"` aceptado en ci-proto y `"0.1rc3"` rechazado en ChakraTS.
- **`test_TabICLAdapter.py`**: el `ImportError` de "no instalado" contiene `"tabicl[forecast]"` entre comillas.
- **3.5** (donde se haga): `test_warn_if_non_commercial_points_to_caller` (`record[0].filename == __file__`, como `test_ForecasterFoundation_Timestral_FeatureOutOfRangeWarning_points_to_user_call`, `test_TimestralAdapter.py:848`); `_resolve_torch_device` con MPS simulado apunta al llamador; cambiar la aserción de `test_device_handling.py:339`; un test directo de `_find_stack_level` en `skforecast/utils/tests/tests_warnings/`, que hoy no existe (solo lo cubren de forma indirecta los tests de `model_selection`).
- **Fakes**: no cambia ninguno. 07 hará que `FakeTabICLForecaster` (`fixtures_tabicl.py:8`) valide `isinstance(q, float)`.
- **`tools/foundation_compat/`**: sin cambios (ningún backend cambia de firma ni de mínimo en este plan).
- **Sondas de evidencia, antes y después** (desde la raíz del repositorio, con `PYTHONPATH=<raíz del repo>` si skforecast no está instalado en modo editable; un proceso por modelo):

  ```bash
  R=dev/foundation_adapters_review/evidence/cross_cutting
  python $R/probe_shared.py
  python $R/version_check_semantics.py
  python $R/all_nan_context_backends.py <model_id>
  python $R/quantile_types_backends.py <model_id>
  python $R/warning_locations.py <model_id> [--all-nan] [--dynamic]
  python dev/foundation_adapters_review/evidence/common/hub_info.py <autor> --prefix <prefijo>
  ```

  Los `model_id` usados el 2026-12-09: `autogluon/chronos-2-small`, `google/timesfm-2.5-200m-pytorch`, `google/timesfm-3.0-pytorch`, `soda-inria/tabicl`, `Synthefy/Nori`, `taharnbl/TS-ICL`, `mistralai/Timestral-5M`, `h2oai/timeh2o-v1-tiny` y `yhatlabs/ChakraTS-OS-10M`. Los resultados esperados están en la sección 7.
- **Backtest de la guía**: no hace falta. 3.1 solo afecta a ventanas sin ningún valor observado y 3.3 no cambia el valor de los niveles `float`.

## 5. Documentación y contexto de IA

- **Docstrings.**
  - `FoundationModel.predict`: en `quantiles`, que los niveles se pasan al backend como `float` de Python y que los nombres de columna conservan el valor pedido; en Notes (`FM:1169-1185`), que una serie cuyo contexto no tiene ningún valor observado lanza `ValueError` (3.1), y el matiz de X-8 (3.6).
  - `_resolve_adapter`: tabla de ids no soportados.
  - Helpers nuevos de `FU`: docstring NumPy completo.
- **`docs/user_guides/foundation-forecasting-with-heterogeneous-series.ipynb`** (solo markdown, sin reejecutar; 22 celdas, índices desde 0):
  - Celda 2 ("In short"), fila del NaN en el target: con D11 (a) la frase "A context window that is entirely NaN is rejected" pasa a ser cierta; añadir "with a `ValueError` naming the series". Con (b), reescribirla.
  - Celda 18 ("How it works"): tras "No backend can use a context window that is entirely NaN", añadir que `FoundationModel.predict` lo rechaza antes de llamar al backend.
  - Celda 20, paso 5 ("NaN in the context is checked"): añadir que, para cualquier backend, un contexto sin valores observados lanza un `ValueError` que nombra la serie.
  - Celda 21 ("Requirements common to every backend"), viñeta "A series cannot be **entirely NaN**": ampliarla a "nor can its last `context_length` observations".
  - Celda 14 ("Backtesting") y `tools/ai/llms-base.txt:548`: describen cómo el backtesting salta esas series; siguen siendo ciertas y no cambian.
- **`docs/user_guides/foundation-forecasting-models.ipynb`**: sin cambios en este plan.
- **`skills/foundation-forecasting/SKILL.md`**:
  - Sección "Multi-Series (Global Zero-Shot Model)" (título en `:104`, cuerpo `:106-125`): una frase sobre el contexto sin valores observados.
  - `:129`: matiz de X-8.
  - Tras "The adapter is resolved automatically from the `model_id` prefix" (`:179`): "A few ids that match a prefix are rejected because they are not loadable forecasters: `Synthefy/Nori-Causal`, the ONNX exports of TFC-T0 and `google/timesfm-2.5-200m-flax` / `-transformers`".
  - "Common Mistakes" (`:281`, puntos 1 a 11): un punto 12 sobre el `ValueError` cuando las últimas `context_length` observaciones de una serie son todas NaN.
- **`tools/ai/llms-base.txt`**: `:542` (X-8 y la frase del contexto sin valores observados) y, tras la tabla de adaptadores (`:493-508`), la frase de ids rechazados.
- **Regeneración**: skill `ai-context-sync`. No editar a mano `AGENTS.md`, `llms-full.txt` ni `docs/llms*.txt`.
- **Nota de versión** (`docs/releases/releases.md`, sección de la versión en desarrollo, hoy 0.28.0; skill `release-note`). En **Fixed**:

  ```markdown
  + <code>[FoundationModel]</code> and <code>[ForecasterFoundation]</code> passed to the backend, without any warning, a series whose last `context_length` observations were all NaN. Depending on the model, the forecast was meaningless (quantiles around ±1e5 with Chronos-2), all zeros (TimesFM 3.0, TabICL, Timestral, TimeH2O) or the whole call failed with an unclear error (TimesFM 2.5, TS-ICL). They now raise a `ValueError` naming those series. <code>[backtesting_foundation]</code> already skipped them in each fold and is unchanged. ([#PR](https://github.com/skforecast/skforecast/pull/PR))

  + Quantile levels given as integers (`quantiles=[0, 0.5, 1]`) or numpy `float32` are now passed to the backend as Python floats. TabICL rejected them with `Quantiles must be a list of floats`. The names of the prediction columns are unchanged. ([#PR](https://github.com/skforecast/skforecast/pull/PR))

  + <code>[FoundationModel]</code> now raises a `ValueError` when it is created with an id that matches a supported prefix but is not a loadable forecaster: `Synthefy/Nori-Causal` (a causal discovery model), the ONNX exports of TFC-T0 (`theforecastingcompany/t0-*-onnx-*`) and `google/timesfm-2.5-200m-flax` / `-transformers`. They were accepted and failed later with a 404 or a misleading error. ([#PR](https://github.com/skforecast/skforecast/pull/PR))

  + The message shown when `tabicl` is not installed quotes the package (`pip install "tabicl[forecast]"`), so the command also works in zsh. ([#PR](https://github.com/skforecast/skforecast/pull/PR))
  ```

  En el bloque "Before upgrading" (lista plana en la 0.28.0, `releases.md:37-61`):

  ```markdown
  + <code>[FoundationModel]</code> and <code>[ForecasterFoundation]</code> raise a `ValueError` in `predict` when the last `context_length` observations of a series are all NaN, instead of returning meaningless forecasts: use a larger `context_length`, impute the series or exclude it with `levels`.
  ```

  El resto de 3.4 no lleva nota propia (es interno). Si 3.5 se hace, en **Changed**: "The `LicenseWarning` of foundation models with non-commercial weights now points to the line of the user's code instead of an internal line of skforecast."

## 6. Decisiones pendientes

| Id | Decisión | Opciones | Recomendación | Impacto en el plan |
|:--|:--|:--|:--|:--|
| D11 | Contexto sin valores observados (X-1) | (a) `ValueError` que nombre las series; (b) aviso y predicción NaN para esas series, como hace el backtesting al saltarlas; (c) solo documentarlo | (a): coherente con el rechazo actual de las series enteramente NaN, y es lo que ya ocurre de hecho en TimesFM 2.5, TS-ICL y Nori. (b) es defendible para llamadas con muchas series | (a) es el código de 3.1; (b) cambia 3.1 (exclusión, relleno NaN y `MissingValuesWarning`), los tests, la nota de versión y la celda 2; (c) deja 3.1 en el comentario y los textos. **pendiente** |
| D-REG | Ids aceptados por prefijo que no cargan (X-3) | (a) tabla central con motivo en `_resolve_adapter`; (b) comprobaciones en cada adaptador; (c) prefijos exactos; (d) documentar | (a), y (c) solo para TimesFM 2.5 si se prefiere (D9, de 04) | (a) es 3.2; (b) mueve el trabajo a 04, 09 y T0 y contradice `.claude/rules/foundation.md`. Ordenar con FOUND-adapter-arg. **pendiente** |
| D-Q | Tipo de los niveles de cuantil (X-2) | (a) convertir a `float` en `FoundationModel`; (b) solo en `TabICLAdapter`. Subdecisión: mantener los nombres de columna pedidos o normalizar los de `float32` | (a), manteniendo los nombres. Hoy solo TabICL lo necesita, pero es tratamiento genérico de la entrada | (a) es 3.3; (b) mueve el cambio a 07. **pendiente** |
| D-VER | Política de versión mínima (X-4) | (a) mínimo solo en `backend_package`; (b) además un helper común de comprobación en ejecución, que sustituye las tres copias actuales; (c) dejar las copias. Subdecisiones: mínimo derivado de `backend_package` o argumento explícito; aceptar o no las versiones preliminares del mínimo | (b), con el mínimo derivado de `backend_package` y aceptando preliminares (lo que hoy hacen T0, ChakraTS y ci-proto) | (b) es 3.4. Los mínimos concretos (D8, D12, D15, D19, D20, D24, D32) se deciden en cada plan. Es la decisión que más planes desbloquea: 03 a 09. **pendiente** |

Relacionada, de otro plan: D9 (prefijo de TimesFM 2.5, plan 04) interactúa con D-REG.

## 7. Criterios de aceptación

- [ ] `pytest skforecast/foundation/tests/tests_foundation_models/test_predict.py -x -q` pasa, con los tests nuevos de 3.1 y 3.3.
- [ ] `pytest` de `test_resolve_adapter.py`, `test_utils.py`, `test_init.py`, `test_set_params.py`, `test_get_model_info.py`, `test_T0Adapter.py`, `test_ChakraTSAdapter.py`, `test_CIprotoAdapter.py`, `test_TabICLAdapter.py` y `test_backends_compat_config.py` (todos en `TFM/`) pasa.
- [ ] `pytest skforecast/foundation/tests/tests_forecaster_foundation/ -q` pasa.
- [ ] `pytest skforecast/model_selection/tests/tests_validation/test_backtesting_foundation.py -q` pasa sin cambios en el fichero.
- [ ] Una vez al final: `pytest skforecast/foundation/tests/tests_foundation_models/ -q`.
- [ ] `probe_shared.py`: la sección 1 muestra un `ValueError` con el nombre de la serie; la sección 2, tipos `['float', 'float', 'float']` y `['float', 'float']` con las mismas columnas que antes; la sección 3 da `ValueError` para `Synthefy/Nori-Causal`, los dos ids ONNX de T0 y los dos de TimesFM 2.5, y los otros cinco ids resuelven como antes. (El script captura hoy el resultado de cada sección: comprobar que también captura el `ValueError` nuevo de la sección 3.)
- [ ] `all_nan_context_backends.py`: para cada modelo, las líneas "gap alone" y "healthy + gap" muestran el `ValueError` de skforecast que nombra `gap`, en lugar de cuantiles de ±1e5, ceros o el error del backend.
- [ ] `quantile_types_backends.py soda-inria/tabicl`: las líneas `numpy.float32` e `int and float [0, 0.5, 1]` pasan a `OK`; el resto de modelos no cambia.
- [ ] `python -c "from skforecast.foundation import FoundationModel; FoundationModel('Synthefy/Nori-Causal')"` lanza `ValueError: 'Synthefy/Nori-Causal' is not supported: it is a causal discovery model, not a forecaster.` sin descargar nada.
- [ ] Con un backend por debajo del mínimo (por ejemplo `yhatmodels` 0.1.2), el `ImportError` es el mismo texto que antes del cambio.
- [ ] Si se hace 3.5: `warning_locations.py <model_id>` sin `--dynamic` muestra "this script (user code)" para el `LicenseWarning` en los dos caminos.
- [ ] `python tools/ai/generate_ai_context_files.py --check` sin diferencias tras regenerar.
- [ ] Skill `verify` en verde.
- [ ] Entradas en `docs/releases/releases.md` (Fixed y "Before upgrading").

## 8. Fuera de alcance

- Mínimos concretos de cada backend y adopción del helper de versión en los adaptadores que hoy no comprueban nada: planes 03 a 09.
- `TimesFM3Adapter`: su comprobación de versión, la retirada de `_TimesFMCompat` (`AD/_timesfm.py:465-470`) y `_import_timesfm`: plan 04.
- Declarar `packaging` en `pyproject.toml`: cambio aparte y trivial.
- Helpers de reemisión de avisos ocultos por `redirect_stderr` (X-7): plan 07. Timestamps sintéticos (X-5): fila MAINT-numpy-timedelta-warning.
- Validación central de los niveles contra `supported_quantiles` y retirada de `_validate_supported_quantiles` de los 7 adaptadores que la llaman (`AD/_timesfm.py:389` y `:919`, `_moirai.py:317`, `_timestral.py:426`, `_tirex2.py:381`, `_chakrats.py:424`, `_ciproto.py:426`): es el diseño que recomienda `.claude/rules/foundation.md`, pero hoy no corrige ningún defecto. Queda para después de 04 y 06, que tocan esas zonas.
- Textos de independencia propios de cada backend: planes 03, 04 y 05.
- El relleno con 0 de TabICL y TabPFN-TS cuando la ventana tiene un único valor observado: este plan solo rechaza las ventanas sin ninguno.
- Que `context_length` cuente filas con NaN incluidos (TAB-V1): su documentación va en 07.
- Los cinco adaptadores sin plan (Timestral, TiRex-2, TimeH2O, ChakraTS y ci-proto): aquí solo se ha medido en ellos lo que tocan los cambios comunes (contexto todo NaN, tipos de cuantil, avisos), y no en TiRex-2 ni ci-proto, que no están instalados.
- Una política común de `revision` y `model_kwargs`: pospuesta.
- Cualquier medida de velocidad o de precisión entre versiones, variantes o checkpoints.
