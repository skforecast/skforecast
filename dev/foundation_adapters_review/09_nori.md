# 09. Nori (synthefy-nori)

> **Reescrito el 2026-12-30** contra `0.29.x` (`a478ed06b`) y `synthefy-nori` 0.27.0. Sustituye al plan del 2026-11-06, que describía `0.27.x` y el backend 0.23.0. La tarea 1 (revisión crítica) está hecha y sus resultados son este documento. **Las tareas 2 (implementación y tests, sección 5) y 3 (documentación, sección 6) están hechas en la rama, sin confirmar. La tarea 4 (verificación, con la revisión independiente del diff) también está hecha; la tarea 5 espera el visto bueno.**

- **Fila del roadmap**: FOUND-plan-09.
- **Rama**: `fix/nori-adapter-alignment`, desde `origin/0.29.x` con `--no-track`.
- **Adaptador**: `NoriAdapter`, en `skforecast/foundation/_adapters/_nori.py`.
- **Ya hecho, fuera de este plan**: NORI-P1 (rechazo de `Synthefy/Nori-Causal`, #1600) y la nota de `'mode'` igual a `'median'` (#1598).
- **Fuera de alcance**: categóricas (FOUND-nori-categoricals), fechas preparadas por el paquete y modelo de referencia (FOUND-nori-package-features), entrada de CI de Nori-1-5 (FOUND-plan-10-ci) y reejecución de la guía.

## 1. Estado hoy

| Concepto | Valor (2026-12-30) |
|---|---|
| Última versión del backend | `synthefy-nori` 0.27.0 (2026-12-17): `torch>=2.8,<2.14`, `synthefy>=7,<11`, `numpy>=2.0`. Rueda de Python puro |
| `Synthefy/Nori` (6M) | sha `1aca005`, 5 868 069 parámetros. Sin cambios desde agosto |
| `Synthefy/Nori-1-5` | sha `91af734` (2026-12-15), 62 575 969 parámetros, `min_synthefy_nori_version` 0.26.0. Es la tercera subida de pesos con ese nombre |
| `Synthefy/Nori-30M`, `Synthefy/Nori-100M` | sha `63c9f7f` y `467ae97`, sin cambios |
| Instalación en Windows | Funciona con `uv` y Python 3.12, con torch de CUDA y de CPU, sin compilar nada |
| Entorno de desarrollo | `synthefy-nori` 0.23.0 con `synthefy` 8.0.0: con el mínimo de D24, Nori real dejará de cargar ahí hasta actualizarlo |

Entorno de la revisión: Python 3.12.3, `synthefy-nori` 0.27.0, `synthefy` 10.0.0, torch 2.13.0 (CUDA y CPU), numpy 2.5.5, pandas 3.1.2, scikit-learn 1.10.0, scipy 1.18.1, numba 0.68.1, huggingface-hub 1.33.0; Intel Core Ultra 9 185H y NVIDIA RTX 2000 Ada de 8 GB. skforecast 0.29.0 por `PYTHONPATH`. Los entornos eran temporales (`uv`, fuera del repositorio) y se han borrado.

## 2. Veredictos

Los scripts y logs de esta revisión se borraron el 2026-12-30, una vez pasados los resultados a este documento: los nombres de script que aparecen aquí (`s1_...` a `s7b_...`, `run_matrix.sh`) dicen cómo se obtuvo cada dato, pero ya no están en el repositorio.

| Propuesta | Veredicto | Comando | Salida decisiva |
|---|---|---|---|
| NORI-P2 (D23): descartar solo las filas sin valor de la serie | **Confirmada, como decisión de diseño** (ver sección 3) | `python s1_problem_exists.py Synthefy/Nori cuda` (y `Synthefy/Nori-1-5`) | Con un 30 % de NaN al azar en una covariable llegan a `fit` 188 de 256 filas; con el primer 70 % vacío, 77; con la columna entera, `ValueError: Series 's1' has no context rows without NaN in the target and the covariates`. El backend directo acepta NaN en `X` (contexto y horizonte, también una columna entera) y solo rechaza `y`: `ValueError: y must contain only finite target values` |
| NORI-P2: el cambio equivale a llamar al backend con los NaN | Confirmada | mismo script, sección D | `current adapter vs direct on the complete rows: 0.0`; variante que conserva las filas frente a `NoriRegressor` directo sobre la matriz con NaN: `0.0` |
| NORI-P2: el comportamiento anterior se puede recuperar | Confirmada (nueva) | `python s2b_old_behavior_recipe.py Synthefy/Nori cuda` (y `Synthefy/Nori-1-5`) | Poner la serie a NaN en las fechas sin covariable da el pronóstico de hoy: `recipe vs today: point max diff 0.000e+00, quantiles max diff 0.000e+00` en los cuatro patrones y los dos modelos |
| NORI-P3 (D24): `synthefy-nori>=0.26` con `_check_backend_version` | **Confirmada** | `bash run_matrix.sh 0.27.0 0.26.0 0.25.0 0.24.0 0.23.1` y `python s3b_compare_versions.py <dir> 0.27.0` | 0.27.0 y 0.26.0 cargan los cuatro checkpoints, directo y por `FoundationModel`. Con 0.25.0, 0.24.0 y 0.23.1, `Synthefy/Nori-1-5` falla: `ValueError: Checkpoint config enables options this release does not support: ['feature_group_circular']` (`loading.py:123`), también con el nombre de registro `nori-1-5`; 6M y 30M funcionan. Ningún fichero de 0.26.0 ni 0.27.0 lee `min_synthefy_nori_version` |
| NORI-P3: comando del `ImportError` entre comillas | Confirmada | lectura de `_nori.py:539-542` | `pip install {self.backend_package}` sin comillas; con `>=` el shell lo toma como redirección. Los demás adaptadores con mínimo lo entrecomillan |
| NORI-P5: quitar la ordenación de cuantiles y la conversión de torch | **Confirmada; es solo limpieza** | `python s1_problem_exists.py ...` (sección E) y matriz de versiones | Con 0.23.1 a 0.27.0, en todos los checkpoints que cargan con cada versión: `requested order kept True, duplicates kept True`, salida `ndarray float64` en CPU y en CUDA. `api.py` es idéntico en 0.26.0 y 0.27.0. No cambia ningún valor: quita un comentario falso, un método y un test |
| NORI-P4: documentar Nori-1-5 y corregir el texto de NaN | Confirmada, con más sitios (sección 6) | `python s1_problem_exists.py Synthefy/Nori-1-5 cuda` | Nori-1-5 funciona por la API pública con 0.26.0 y 0.27.0; el catálogo lo excluye por "not tested". Tres textos dicen que el backend rechaza los NaN, y es falso |
| NORI-P8: alinear `FakeNoriRegressor` | Confirmada (la parte de `'mode'` ya está hecha) | lectura de `fixtures_nori.py` y sección C del script | El fake acepta NaN en `y`, no guarda `X` y no valida los cuantiles. El backend real: `ValueError: quantiles must lie strictly in (0, 1).` |
| Pasada única, variante B (`same_call` con un `fit` y dos `predict`) | **Descartada** | `python s5_single_pass.py <modelo> <cuda o cpu> <contexto>` | 1,00x: el `fit` del backend solo guarda los datos (0,0002 s) y cada `predict` repite el modelo entero |
| Pasada única, variante C (`output_type="full"`) | **Descartada: no da el mismo pronóstico puntual** (sección 7) | mismo script y `python s7_validate_review.py <modelo> cuda` | 0,49x a 0,53x, con los cuantiles idénticos (0,0). Pero la media de `"full"` solo coincide con `"mean"` (1e-7) si la asimetría de la serie es menor que 10; por encima, `"mean"` hace una segunda pasada que `"full"` no hace: diferencia de 3,86 con 6M y 0,39 con Nori-1-5 en una serie de desviación 12,7. `'median'` tampoco es siempre el cuantil 0,5 (hasta 4e-2), con los dos modelos |

Tiempos de `predict_interval` por serie (24 pasos, dos cuantiles; mediana de 7 repeticiones, 2 en la última fila):

| Modelo y dispositivo | Contexto | Hoy (dos llamadas) | Una llamada con `"full"` |
|---|---|---|---|
| 6M, GPU | 512 | 1,52 s | 0,81 s |
| 6M, GPU | 4096 | 12,3 s | 6,1 s |
| 6M, CPU | 512 | 29,0 s | 14,4 s |
| Nori-1-5, GPU | 512 | 1,30 s | 0,64 s |
| Nori-1-5, GPU | 4096 | 7,6 s | 3,8 s |

Con Nori-1-5 en CPU y contexto 512, una llamada de media más una de cuantiles suman 21,9 s y una de `"full"` 9,4 s (una sola medida).

## 3. D23: decisión de diseño

Confirmada por Joaquín el 2026-12-30: **el adaptador se alinea con el resto**. Ningún otro adaptador descarta filas por NaN en las covariables: los pasan al backend, y cómo se comporta cada modelo con ellos depende del modelo. La decisión no se apoya en la precisión medida en ningún conjunto de datos, y esas medidas no van a la documentación ni a las docstrings.

Lo que sí sostiene la decisión:

- El filtro actual entró en `dc0ecc14c` (2026-09-09, 0.25.0) para arreglar `Input y contains NaN`, un error de la serie, y se extendió a las covariables con el comentario "NoriRegressor rejects NaN". El backend ya las aceptaba entonces.
- TabICL y TabPFN-TS, los otros dos adaptadores tabulares, descartan solo las fechas sin valor de la serie.
- Con las filas conservadas el usuario elige: quien prefiera el comportamiento anterior pone la serie a NaN en esas fechas y obtiene exactamente el mismo pronóstico. Con el filtro actual no hay forma de conservarlas. Dos límites de esa receta, encontrados por el revisor: solo cuentan las covariables con valores futuros (las demás las quita `FoundationModel` antes del adaptador, así que sus NaN no descartan nada hoy), y en el backtesting las fechas puestas a NaN dejan de entrar en la métrica.
- Desaparecen dos efectos que no son de precisión: el `ValueError` con una covariable vacía en todo el contexto, y el recorte silencioso del contexto cuando una covariable empieza más tarde que la serie (`FoundationModel` la reindexa con NaN: en la prueba llegaron a `fit` 100 de 256 filas, con el `MissingValuesWarning` genérico como único aviso).

No hace falta una regla común en `FoundationModel`: el cambio quita una excepción de un adaptador, no añade nada.

**Aviso al usuario**: no se añade ninguno en el adaptador. Los demás adaptadores no avisan, y `FoundationModel` ya emite `MissingValuesWarning` cuando es él quien introduce los NaN al alinear. Con una covariable vacía en todo el contexto, el backend deja pasar un `RuntimeWarning` de scikit-learn (`invalid value encountered in divide`, `sklearn/utils/extmath.py`) y el pronóstico es finito.

## 4. Hallazgos nuevos respecto al plan antiguo

- **El backend no protege de una versión antigua.** `min_synthefy_nori_version` está en el `config.json` del checkpoint, pero ningún código del paquete lo lee. El error con Nori-1-5 en 0.25.0 nombra la opción que falta, no la versión que hay que instalar.
- **Exigir 0.26 cambia los pronósticos de 6M, poco.** De 0.24.0 o 0.25.0 a 0.27.0 solo cambia el paquete `synthefy-nori` (desde 0.23.1 también `synthefy`, de 9.1.0 a 10.0.0). Entre 0.23.1 y 0.25.0 y entre 0.26.0 y 0.27.0 los pronósticos de 6M son idénticos (0,0); entre 0.25.0 y 0.26.0 cambian, según los datos, entre el 0,01 % y el 0,4 % de la desviación de la serie en tres series propias (`s7b_versions_6m.py`) y hasta el 3,2 % en la del revisor (96 filas, covariables de paseo aleatorio). El cambio es del paquete, no de skforecast, pero el mínimo obliga a darlo.
- **Con el mínimo de D24, los tests que inyectan el fake por `sys.modules` necesitan simular la versión**, como hacen los de TS-ICL (`fake_tsicl_module` en `fixtures_tsicl.py`): en un entorno con un `synthefy-nori` antiguo instalado, `_check_backend_version` leería esa versión.
- **`fit` del backend no hace trabajo.** Por eso la variante B de la pasada única no ahorra nada, y por eso el coste de `predict_interval` es exactamente el doble que el de `predict`.
- **Nori-1-5 es más rápido que 6M en GPU** (3,8 s frente a 6,1 s por llamada con contexto 4096), dato útil para D28.

## 5. Tarea 2: implementación y tests (hecha el 2026-12-30)

Los números de línea son los de antes del cambio.

En `skforecast/foundation/_adapters/_nori.py`:

1. **Filtro de NaN** (`predict`, líneas 482 a 493): `observed_rows = ~np.isnan(y_ctx)`. Comentario nuevo: el backend rechaza valores no finitos solo en el objetivo; los NaN de las features se le pasan. El `ValueError` del adaptador para una serie sin observaciones se elimina, con su test: por la API pública `FoundationModel` las detecta antes, ningún otro adaptador lo tiene y en una llamada directa al adaptador el backend ya da su propio error.
2. **Versión mínima**: `backend_package = "synthefy-nori>=0.26"` (línea 198); en `_load_model`, comando entre comillas (`pip install "{self.backend_package}"`) y `_check_backend_version(type(self))` después del `import`, como en `_tsicl.py:495-498` y `_t0.py:446-449`. Importar `_check_backend_version` de `.._utils`.
3. **Cuantiles** (líneas 444 a 449 y 503 a 511): quitar `query_levels`, `quantile_column_indices` y su comentario; pedir `quantiles=quantile_list` y devolver `np.asarray(q, dtype=float).reshape(len(quantile_list), steps).T`.
4. **`_to_numpy`** (líneas 559 a 582): eliminarlo; en la rama de punto, `np.asarray(y_hat, dtype=float).reshape(-1, 1)`. Quitar el `import` de `Any` si queda sin uso.
5. **Docstrings** (antes, leer `.github/instructions/docstrings.instructions.md`): `model_id` añade `"Synthefy/Nori-1-5"`; `supports_nan_in_series` (líneas 108 a 112) pasa a decir que el backend rechaza NaN solo en el objetivo, que el adaptador descarta esas fechas y que los NaN de las covariables se pasan al backend. Otros dos textos inexactos, señalados por el revisor: "the backend returns either the point forecast or the quantiles in one call" (líneas 60 y 124; `output_type="full"` devuelve los dos, aunque no el mismo punto: decir que el adaptador los pide en llamadas separadas) y "Nori conditions only on numeric covariates" (línea 688; la restricción es del adaptador, no del backend).

Con niveles de cuantil duplicados no cambia nada por la API pública: `FoundationModel.predict` devuelve una columna por nivel distinto, antes y después. Solo cambia lo que recibe el backend (los niveles tal como se piden).

En los tests (`skforecast/foundation/tests/tests_foundation_models/`):

- `fixtures_nori.py`: `FakeNoriRegressor.fit` lanza `ValueError("y must contain only finite target values")` con `y` no finito y guarda `X_`; `predict` lanza `ValueError("quantiles must lie strictly in (0, 1).")`. Su docstring dice "As in the real backend, the median is not the 0.5 quantile": depende de los datos (con series poco asimétricas son iguales). Nueva función `fake_nori_module(monkeypatch, version="0.26.0")`, con el patrón de `fake_tsicl_module`.
- `test_NoriAdapter.py`:
  - Nuevo: las filas con NaN en una covariable llegan a `fit` con sus NaN (`fake.X_`), y una covariable vacía en todo el contexto no lanza error.
  - `test_NoriAdapter_predict_drops_rows_with_nan_target_before_fit` (antes `..._drops_nan_rows_before_fit`): solo filas con el objetivo a NaN.
  - Eliminar `test_NoriAdapter_predict_ValueError_when_all_context_rows_are_nan`.
  - `test_NoriAdapter_predict_quantiles_shape_and_column_order`: el fake recibe los niveles en el orden pedido; caso nuevo con niveles duplicados.
  - Eliminar `test_NoriAdapter_predict_handles_device_tensor_output`.
  - `test_NoriAdapter_load_model_ImportError_when_backend_missing`: comando entre comillas con `>=0.26`.
  - Nuevo: `ImportError` con la versión 0.25.0 simulada, y carga correcta con 0.26.0. Los tres tests que usan `sys.modules` (carga con `model_id`, con `nori_config` y con la localización de los pesos) pasan a usar `fake_nori_module`.
- `test_get_model_info.py:224`: `("NoriAdapter", 4096, "synthefy-nori>=0.26", True, False, False)`.
- `tools/foundation_compat/adapters.toml`, `[nori]`: `backend_package = "synthefy-nori>=0.26"` (lo exige `test_backends_compat_config.py`).

## 6. Tarea 3: documentación y contexto de IA (hecha el 2026-12-30)

A la nota de versión le falta el enlace a la PR, que se añade al abrirla.

- `skforecast/foundation/_foundation_model.py:108-112`: añadir `'Synthefy/Nori-1-5'` a la lista de `model_id`.
- `skills/foundation-forecasting/references/adapter-nori.md`: línea 5 (lista de modelos, con Nori-1-5) y línea 7 (texto de NaN: hoy dice que el backend los rechaza y que los del horizonte "may be rejected"; las dos cosas son falsas).
- `skills/foundation-forecasting/references/adapters-common.md:76`: "Nori drops the NaN rows itself" pasa a decir que descarta las fechas sin valor de la serie.
- `skills/foundation-forecasting/SKILL.md:68`: `pip install "synthefy-nori>=0.26"`.
- `tools/docs/hooks/foundation_catalog.yml`: añadir `Synthefy/Nori-1-5` a `model_ids`, quitar su mención del comentario de la línea 27 y cambiar el enlace `Docs` a `https://docs.synthefy.com/nori/` (comprobado el 2026-12-30: esa página documenta `NoriRegressor`; la actual, `forecasting-api/overview`, documenta el envoltorio `NoriTSForecaster`).
- `tools/check_foundation_models_metadata.py:53`: añadir `"Synthefy/Nori-1-5"`.
- `tools/ai/llms-base.txt`: revisar la línea 482 (paquetes y versiones mínimas de los backends).
- Regenerar con el skill `ai-context-sync`.
- Nota de versión en la sección 0.29.0 de `docs/releases/releases.md`, con el skill `release-note`. La entrada de 0.25.0 no se edita. Sin cifras de precisión. Propuesta:
  - **Changed**: `[NoriAdapter]` conserva las filas del contexto con valores ausentes en las variables exógenas y las pasa al backend, como el resto de adaptadores; solo se descartan las fechas sin valor de la serie. Una variable exógena sin ningún valor en el contexto ya no lanza `ValueError`.
  - **Changed**: `[NoriAdapter]` requiere `synthefy-nori>=0.26`, la primera versión que carga los pesos actuales de `Synthefy/Nori-1-5`, que pasa a estar en la documentación. Con una versión anterior se lanza un `ImportError` con el comando de actualización.
  - **Before upgrading**: sin línea para Nori (decisión de Joaquín); basta con las dos entradas de **Changed**.
  - La receta para recuperar el comportamiento anterior (poner la serie a NaN en las fechas sin covariable) va en `adapter-nori.md`, con sus dos límites (sección 3), no en la nota de versión.

## 7. Pasada única: descartada

No entra en esta PR ni se propone aparte. La idea era obtener punto y cuantiles de una sola llamada con `output_type="full"` y declarar `point_forecast_source = "same_call"`.

- **A favor**: `predict_interval` y el backtesting con intervalos costarían la mitad, con los mismos cuantiles.
- **Por qué se descarta**: el punto no sería el mismo. `NoriRegressor` usa por defecto `augmentations=("yj",)` con `yj_skew_threshold=10.0`: si la asimetría de la serie supera 10, las salidas de punto (`"mean"`, `"median"`, `"mode"`) promedian una segunda pasada con la transformación de Yeo-Johnson, y `"full"` y `"quantiles"` no. `predict` y `predict_interval` darían entonces puntos distintos para esas series, que es lo que #1598 arregló. Además, el adaptador tendría que copiar la interpolación de cuantiles del backend.
- **Lo que queda**: el coste doble ya está documentado en la docstring de `point_estimate`. Si se quiere reducir, la vía es pedir al paquete una salida que devuelva el punto junto a los cuantiles.

El hallazgo es del revisor independiente; validado con datos propios (`s7_validate_review.py`).

## 8. Tareas 4 y 5

- **Verificación** (2026-12-30): el skill `verify` y el contrato y smoke de `tools/foundation_compat` para `nori` pasaron con el adaptador modificado y `synthefy-nori` 0.27.0. Prueba de Nori-1-5 por la API pública (0.27.0, CUDA, contexto 256, 12 pasos): sin NaN, con NaN en una covariable (al azar, al principio, al final, columna entera) y también en el horizonte, llegan a `fit` las 256 filas y el punto y los cuantiles son idénticos a los de `NoriRegressor` directo (0,0). La receta de `adapter-nori.md` da exactamente el pronóstico del adaptador anterior al cambio (0,0 en tres patrones). La revisión independiente del diff no encontró errores en el adaptador ni en la documentación. Se corrigieron tres defectos de los tests: el rango de los cuantiles podía validarlo el fake en lugar del adaptador, sobraba un filtro de avisos y no se comprobaba que los NaN del horizonte llegan al backend.
- **Roadmap**: mover la fila FOUND-plan-09 a la sección 13 con el número de la PR y actualizar las menciones (orden del bloque de foundation, C4, `README.md` y `TRIAJE.md` de esta carpeta).

## 9. Decisiones

| Id | Estado |
|---|---|
| D23 | Se mantiene (conservar las filas con NaN en covariables). Confirmada el 2026-12-30 como decisión de diseño: alinear Nori con el resto de adaptadores |
| D24 | Se mantiene (`synthefy-nori>=0.26` con `_check_backend_version`). La evidencia de hoy la confirma |
| Pasada única | Descartada (sección 7). Confirmado por Joaquín el 2026-12-30 |

## 10. Revisión independiente

Un revisor sin acceso a los veredictos ni a los logs anteriores intentó refutar siete afirmaciones ejecutando su propio código. Lo que refutó o matizó se validó después con datos propios (`s7_validate_review.py`, `s7b_versions_6m.py`).

| Afirmación | Resultado del revisor | Validación |
|---|---|---|
| El backend acepta NaN en `X` y solo rechaza `y` no finito | Se sostiene para los NaN (52 casos, dos modelos). Matiz: también rechaza infinitos en `X` y una matriz sin ninguna columna que varíe | Infinito en `X`: visto en `s1_problem_exists.py`. No afecta al cambio: hoy tampoco se filtran los infinitos |
| El filtro actual descarta filas por cualquier covariable | Se sostiene | |
| Con el filtro nuevo, el resultado es el del backend con los NaN | Se sostiene (0,0 en 16 casos por modelo) | |
| La receta recupera el pronóstico anterior | Exacta en 19 casos por modelo, con tres límites: covariables sin valores futuros, caminos de error y métrica del backtesting | Covariable sin valores futuros: 256 filas con y sin sus NaN, diferencia 0,0 |
| Orden de cuantiles y salida numpy | Se sostiene (96 de 96 comparaciones por la API pública) | |
| Versión mínima | Se sostiene. Añade que los pronósticos de 6M cambian entre 0.25.0 y 0.26.0 | Confirmado: 0,01 % a 0,4 % de la desviación con datos propios, 3,2 % con los suyos |
| Pasada única | La media de `"full"` no coincide con `"mean"` por encima de asimetría 10, y `'median'` distinto del cuantil 0,5 no es exclusivo de Nori-1-5 | Confirmado: 3,86 (6M) y 0,39 (Nori-1-5) con asimetría 15,6; por debajo de 10, 1e-7. Cambia el veredicto de la sección 7 |
| El fake difiere del backend | Se sostiene | |

## 11. Anotado aparte, sin arreglar

- `verification/verify_nori.py`: se ha reparado para el código de hoy (el nombre se sustituye en `_adapters._nori` y la sección A2 espera el `ValueError` de Nori-Causal). Su docstring todavía nombra el entorno de Linux de la revisión anterior. La sección D compara el adaptador anterior con la variante que conserva los NaN, así que solo distingue algo sobre el código anterior al cambio: en esta rama las dos son iguales.
- `evidence/nori/patch_keep_nan_covariates.py` está obsoleto: copia el `predict` antiguo y llama a `_known_future_columns`, que ya no existe.
- En CPU, una llamada de 6M con contexto 512 tarda unos 15 s; con contexto 4096 no terminó una tanda en 100 minutos y se paró sin medida.
- El pronóstico de `Synthefy/Nori-30M` con NaN en `X` cambia 2,4e-2 (sobre 34) entre 0.25.0 y 0.26.0: el paquete cambió algo en ese camino.
- El aviso `UserWarning` visto con Nori-1-5 apareció solo en la ejecución que descargó los pesos y no se reproduce con la caché: se atribuye a la descarga, sin confirmar.
- Una serie con un solo valor observado en el contexto llega al backend y falla con su error (`ValueError: All features are constant! Please check your data.`), antes y después del cambio.
- El backend fija la semilla global de torch a 0 en cada `predict` (comprobado: el primer `torch.rand` posterior es siempre el de la semilla 0), lo que afecta a cualquier otro código de torch del usuario en el mismo proceso.
- Con una covariable futura entera a NaN, Nori-1-5 emite `RuntimeWarning: Mean of empty slice` desde el paquete; ya ocurre hoy.

## 12. Sin comprobar

- MPS, y CUDA con más de una GPU.
- Las versiones 0.23.0, 0.22.0 y 0.21.1 no se repitieron hoy; el registro de D24 (2026-12-27) dice que 6M funciona con todas y que Nori-1-5 falla con `TypeError` en 0.21.1.
- `Synthefy/Nori-100M` solo se probó con 0.26.0 y 0.27.0.
- El tiempo en CPU con contexto 4096.
- NaN en covariables con contextos de más de 512 filas, y las opciones de `nori_config` que cambian el tipo de salida (`large_context_policy`, `discretize`).
- pandas 2: todo se ejecutó con pandas 3.1.2.
