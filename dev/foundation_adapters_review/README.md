# Planes de implementación: alineación de los adaptadores foundation con sus backends

> **Estado a 2026-12-09** (el seguimiento está en [`dev/ROADMAP.md`](../ROADMAP.md), filas FOUND-plan-02 a FOUND-plan-10):
>
> - **Triaje hecho el 2026-12-09**: [TRIAJE.md](TRIAJE.md) dice, propuesta a propuesta, qué sigue valiendo con el código de `0.28.x` y con las versiones nuevas de los backends (5 de los 9 tienen una), y la columna "Triaje" de la sección 4 lo resume por decisión. Hay que leerlo antes que cualquier plan de 04 a 10: esos planes no se han reescrito y describen el 2026-11-06. Las secciones 1 a 3 y 5 a 7 de este índice solo se han actualizado en lo que toca a 02 y 03; el resto de sus correcciones están en "Correcciones comunes a todos los planes" de TRIAJE.md.
> - **01 (T0) hecho** en #1478 (fusionada en `0.27.x` el 2026-11-11; cierra #1385), con D1, D2 y D3 en la opción (a). D5 (T0-P8) quedó pospuesta: fila FOUND-t0-options del roadmap. `01_t0.md` y casi toda `evidence/t0/` se borraron el 2026-11-19: se leen con `git show 91a8d2f13:dev/foundation_adapters_review/<ruta>`. De `evidence/t0/` quedan los 7 ficheros que cita 02 (ids ONNX y D-REG).
> - **10, parte de guías, hecho** en #1480 (2026-11-11). La parte de CI (3.5 a 3.7) sigue pendiente, y las comprobaciones 3.2 y 3.3 hay que repetirlas cuando se fusionen 02 a 09.
> - **02 (comunes) hecho** en #1588, #1595 y #1600, y **03 (TS-ICL) hecho** en #1589. `02_common.md` se conserva porque lo citan los planes 04 a 10. `03_tsicl.md` y `evidence/tsicl/` se borraron el 2026-12-17: se leen con `git show v0.28.0:dev/foundation_adapters_review/<ruta>`.
> - **09 (Nori) hecho** en #1650, con D23 y D24 como se decidieron el 2026-12-27. `09_nori.md`, reescrito el 2026-12-30, se conserva porque lo citan FOUND-nori-package-features y FOUND-nori-categoricals.
> - **04 a 08 sin implementar.** Ramas desde la rama de release en curso (hoy `origin/0.28.x`) y PR contra ella (no `0.27.x` como dicen los planes 04 a 10); nota de versión en la sección de la versión en desarrollo.
> - **Revisión a fondo de 02 y 03, hecha el 2026-12-09**: los dos planes están reescritos contra `0.28.x` (`923fa3152`) y con la evidencia repetida ese día, así que se leen directamente (las secciones 2 y 3 del triaje quedan como registro de lo que había que comprobar). [02](02_common.md) conserva sus seis propuestas, ahora con medidas de 9 backends, y propone pasar la 3.5 (`stacklevel`) a la fila MAINT-warnings-stacklevel. 03 cambia de contenido: `tsicl` 0.3.0 corrige en el backend lo que el plan sorteaba en skforecast, así que se reduce a exigir esa versión y a cuatro decisiones nuevas (D34 a D37: checkpoint por defecto, precisión, `tta` y `device="auto"`); ya no cambia el contrato de los adaptadores. Las versiones de noviembre se leen con `git show 923fa3152:dev/foundation_adapters_review/<fichero>`.
> - **Decisiones de 02 y 03, tomadas el 2026-12-09**: las 13 de esos dos planes (D11, D29 a D37, D-REG, D-Q y D-VER) y dos cuestiones que no son de D-FAR (el `stacklevel` de foundation pasa a la fila MAINT-warnings-stacklevel, y el PR del helper de versión puede tocar `_t0.py`). Están en la sección 4 y en la sección 6 de cada plan, que describe ya la opción elegida. Dos difieren de lo que recomendaba el plan: D11 (aviso y predicción NaN para las series sin observaciones en el contexto, en lugar de un error) y D33 (solo docstring, sin aviso). Las de 04 a 09 están en el punto siguiente.
> - **Decisiones de 04 a 09, tomadas el 2026-12-27**: las 21 (D6 a D10, D12 a D21 y D23 a D28), en la sección 4 y en la sección 6 de cada plan. Seis cambian lo que proponía el plan: D17 (el parámetro se llama `model_kwargs` y después lo adoptan los demás adaptadores, fila FOUND-model-kwargs), D18 (`True`, si antes se valida con TabPFN-3.5), D24 (`synthefy-nori>=0.26`), D25 (pospuesta a la fila FOUND-nori-categoricals), D27 (el paquete prepara las fechas de Nori, fila FOUND-nori-package-features) y D28 (Nori-1-5 pasa a ser la referencia si no sale peor en el benchmark).
> - **Revisión a fondo de 04 a 08 y de 10, pendiente**: cada plan, justo antes de implementarlo; el orden está en la sección 11 de `dev/ROADMAP.md` ("Bloque de foundation: orden de trabajo", revisado el 2026-12-28) y el primero de los que quedan es 05.

Índice de los planes de implementación que salen de la revisión del 2026-11-06 de los adaptadores de `skforecast.foundation`. Cada plan corresponde a un pull request futuro y es autocontenido: para implementarlo basta con abrir ese fichero y la evidencia que enlaza.

Cómo recrear los entornos de la revisión y volver a ejecutar sus comprobaciones está en [evidence/README.md](evidence/README.md). Ese fichero no se copia aquí.

## 1. Propósito y alcance

- **Objetivo**: implementar, en un PR por adaptador más un PR de cambios comunes y otro final de guía y CI, la alineación de los adaptadores foundation con la última versión de sus backends y de sus checkpoints que encontró la revisión del 2026-11-06 [documentado] (`evidence/diagnosis_report.md`, sección 1).
- **Base de la revisión**: `origin/0.27.x`, commit `d9b8f4f` (skforecast 0.27.0 en desarrollo) [verificado en código]. Las líneas que citan los planes son de ese commit y se dan como "aprox. línea N en d9b8f4f". `origin/0.27.x` ha avanzado después: por ejemplo, el commit `2282824` cambia `_to_covariate_array` en cada adaptador (conversión a `float32` sin `Series` intermedia) [verificado en código]. Hay que localizar el código por nombre de clase y método, no por número de línea.
- **Adaptadores en el alcance (9)**: `T0Adapter`, `TSICLAdapter`, `TimesFM25Adapter`, `TimesFM3Adapter`, `ChronosAdapter`, `MoiraiAdapter`, `TabPFNAdapter`, `TabICLAdapter` y `NoriAdapter` [documentado].
- **Excluidos**: Timestral y TimeH2O, a petición del mantenedor [documentado]. `TimestralAdapter` solo aparece en los planes de forma indirecta: su sección de la guía se re-ejecuta en `10_docs_ci.md` [verificado en código] (el atributo de capacidad nuevo que le añadía `03_tsicl.md` desaparece en la revisión del 2026-12-09).
- **Fuera de alcance**: medir si un modelo o una versión del backend es más rápido, más lento o más preciso (tiempos, barridos de `batch_size`, dtype, `torch.compile`, comparaciones de precisión entre versiones o variantes) [documentado]. Sí entran las comprobaciones de corrección: la salida del adaptador debe coincidir con una llamada directa al backend sobre la misma entrada, y el backtest de la guía (`evidence/common/backtest_guide.py`) se usa solo como comprobación antes y después de un cambio que pueda alterar predicciones.

## 2. Resumen por adaptador

Valores de la sección 2 de `evidence/diagnosis_report.md`, ya corregidos por la verificación.

| Adaptador | Versión probada antes | Última versión | Estado | Prioridad | Plan |
|---|---|---|---|---|---|
| `T0Adapter` | tfc-t0 0.3.2, la última que funciona según la issue #1385; el CI del 2026-11-06 instaló 0.6.0 y falló [probado] | tfc-t0 0.6.0 (2026-10-13) [documentado] | roto [probado] | alta | [01_t0.md](01_t0.md) |
| `TSICLAdapter` | tsicl 0.2.1 (CI: contrato 3, smoke 6) [probado]; el 2026-12-09, tsicl 0.3.0 (contrato 3, smoke 6 más 1 omitido) [probado] | tsicl 0.3.0 (2026-12-08), con `tsicl-v2.ckpt` como checkpoint por defecto [documentado] | funciona con 0.3.0 sin tocarlo; con 0.2.1, resultados erróneos sin aviso [probado] | alta | 03_tsicl.md |
| `TimesFM25Adapter` | timesfm 3.0.2 (CI: contrato 6, smoke 5 más 1 skipped) [probado] | timesfm 3.0.2 (2026-09-09) [documentado] | alineado [probado] | media | [04_timesfm.md](04_timesfm.md) |
| `TimesFM3Adapter` | timesfm 3.0.2 (CI: contrato 3, smoke 6) [probado] | timesfm 3.0.2 (2026-09-09) [documentado] | alineado [probado] | media | [04_timesfm.md](04_timesfm.md) |
| `ChronosAdapter` | chronos-forecasting 2.3.2 (CI: contrato 3, smoke 6) [probado] | chronos-forecasting 2.3.2 (2026-09-08) [documentado] | alineado [probado] | media | [05_chronos.md](05_chronos.md) |
| `MoiraiAdapter` | uni2ts 2.0.0 (CI: contrato y smoke en verde) [probado] | uni2ts 2.0.0 (2025-11-04) [documentado] | alineado [probado] | media | [06_moirai.md](06_moirai.md) |
| `TabICLAdapter` | tabicl 2.2.0 (CI: contrato 3, smoke 6) [probado] | tabicl 2.2.0 (2026-09-02); 2 commits en `main` sin publicar [verificado en código] | alineado [probado] | media | [07_tabicl.md](07_tabicl.md) |
| `TabPFNAdapter` | tabpfn-time-series 1.4.0 con tabpfn 9.2.0 (CI: contrato 5, smoke 6) [probado] | tabpfn-time-series 1.4.0 (2026-10-28) con tabpfn 9.2.0 [documentado] | alineado [probado] | media | [08_tabpfn.md](08_tabpfn.md) |
| `NoriAdapter` | synthefy-nori 0.23.0 (CI: contrato 4, smoke 6) [probado] | synthefy-nori 0.23.0 (2026-11-04) [documentado] | alineado [probado] | media | [09_nori.md](09_nori.md) |

"Alineado" significa que el adaptador funciona con la última versión del backend; no quiere decir que no haya cambios pendientes (mínimos de versión sin declarar, textos desfasados, casos límite). Los cambios comunes a varios adaptadores están en [02_common.md](02_common.md) y la re-ejecución de la guía y el CI de compatibilidad en [10_docs_ci.md](10_docs_ci.md).

## 3. Orden de los PR

Todas las ramas se crean desde `origin/0.27.x` y todos los PR se abren contra `0.27.x`, nunca contra `main` [documentado] (`CLAUDE.md`, sección "Git workflow").

| Nº | Fichero | Rama propuesta | Prioridad | Depende de | Contenido |
|---|---|---|---|---|---|
| 01 | [01_t0.md](01_t0.md) | `fix/t0-tfc-t0-0.6` | alta y urgente | nada | T0 con `tfc-t0[torch]>=0.6`: API nueva (`model_input`, `quantile_levels`), extra torch y mínimo con ImportError claro, relleno como PAD (`trim_leading_missing=True`), `supports_heterogeneous_covariates=False`, `torch_dtype`, fakes, contrato y docs; cierra skforecast/skforecast#1385. |
| 02 | [02_common.md](02_common.md) | `fix/foundation-all-nan-context` (3.1), `chore/foundation-backend-version-check` (3.4) y `fix/foundation-common-guards` (3.2, 3.3 y 3.6); o todo en la última | alta (X-1); media (X-2, X-3, X-4); baja (X-6, X-8) | nada | Código común en `FoundationModel`, el registro y `_utils.py`: las series con el contexto todo NaN no se envían al backend y se devuelven con NaN y un aviso (error si no queda ninguna), tabla central de ids no soportados, niveles de cuantil a `float`, helper de comprobación de versión que sustituye las tres copias de T0, ChakraTS y ci-proto y que adopta TimeH2O, y matiz de la garantía de independencia entre series. El `stacklevel` de los avisos (3.5) pasa a la fila MAINT-warnings-stacklevel. (Fila reescrita el 2026-12-09, con las decisiones de ese día.) |
| 03 | `03_tsicl.md` (hecho en #1589 y borrado) | `fix/tsicl-alignment` (opcionalmente, además `feature/tsicl-v2-default`) | alta | 02 (solo 3.4) | TS-ICL: exigir `tsicl>=0.3.0`, `tsicl-v2.ckpt` como checkpoint por defecto (D34), `fp32` cuando no se ejecuta en CUDA (D35), `tta` del backend documentado (D36), `device="auto"` sin MPS (D37), docstring de `context_length` con el máximo del checkpoint (D33), docs de instalación, fake y tests. Sin cambio del contrato de los adaptadores. (Fila reescrita el 2026-12-09, con las decisiones de ese día.) |
| 04 | [04_timesfm.md](04_timesfm.md) | `fix/timesfm-alignment` | media | 02 (suave) | TimesFM 2.5 y 3: helper de import de `timesfm` (TV-1), `timesfm>=3.0` para 2.5 y retirada de `_TimesFMCompat`, "mediana" en lugar de "media", `padding_mode`, kwargs reservados y docs. |
| 05 | [05_chronos.md](05_chronos.md) | `fix/chronos-alignment` | media | 02 (CHR-P1 y, con D-VER (b), el helper de versión) | Chronos-2: mínimo `chronos-forecasting>=2.2`, contrato de `cross_learning`, `pd.Categorical` numérica enviada como categórica, `device_map` y textos. |
| 06 | [06_moirai.md](06_moirai.md) | `fix/moirai-alignment` | media | 02 | Moirai-2: `uni2ts>=2.0` y mensaje claro en Python>=3.13, no recargar pesos en `set_params`, guarda de niveles de cuantil, `stacklevel` del aviso MPS y docs. |
| 07 | [07_tabicl.md](07_tabicl.md) | `fix/tabicl-alignment` | media | 02 (D-Q y D-VER) | TabICL: crea los helpers comunes (reemitir warnings ocultos por `redirect_stderr`; timestamps sin `pd.Timedelta(days=n)`), mínimo de tabicl, niveles de cuantil y docs. |
| 08 | [08_tabpfn.md](08_tabpfn.md) | `fix/tabpfn-alignment` | media | 07; 02 solo con D19 (B) y D-VER | TabPFN-TS: aplica los helpers de 07, docstring de `temporal_features`, opciones de `TabPFNTSPipeline` (D17), categóricas (D18), mínimo (D19) y fakes. |
| 09 | [09_nori.md](09_nori.md) (hecho en #1650) | `fix/nori-adapter-alignment` | media | 02 (parcial) | Nori: conservar las filas de contexto con covariables NaN, `synthefy-nori>=0.26`, quitar workarounds redundantes, docs con Nori-1-5 y fake. |
| 10 | [10_docs_ci.md](10_docs_ci.md) | `docs/foundation-guide-refresh` | media (guía); baja (CI) | 01 a 09 fusionados | Re-ejecución única de la guía de usuario (incluidas las celdas de TabPFN-TS, con `TABPFN_TOKEN`), repaso de la guía de series heterogéneas, caché de `~/.cache/tabpfn`, entrada de Nori-1-5 y otros cambios del CI de compatibilidad. |

**Dependencias** [inferido salvo donde se indica]:

- **01 es independiente y urgente**: `T0Adapter` está roto con la instalación por defecto (`pip install tfc-t0` instala 0.6.0 sin torch) [probado]. No espera a 02. Si 01 se fusiona antes que 02, la entrada de los ids ONNX de T0 en la tabla central de ids no soportados y, si se adopta D-VER (b), la migración de la comprobación de versión de T0 al helper común se hacen en 02 sobre el código ya fusionado de 01.
- **02 va antes de los PR de adaptador que lo citan** (03 a 09): allí viven el tratamiento del contexto todo NaN (D11), la tabla de ids no soportados (D-REG), la conversión de cuantiles (D-Q) y el helper de versión (D-VER). Cada plan de adaptador describe qué hacer si 02 aún no está fusionado o si se eligió otra opción.
- **07 va antes de 08**: 07 crea en `skforecast/foundation/_utils.py` los helpers que 08 aplica a `TabPFNAdapter`.
- **03 ya no condiciona el orden de 04 a 09** (revisión del 2026-12-09): el plan no añade ningún atributo al contrato de los adaptadores, así que los PR siguientes no tienen que rebasar sobre él. De 02 solo necesita el helper de versión (3.4).
- **03 a 09 en serie, no en paralelo**: tocan zonas cercanas de `skforecast/foundation/_adapters.py`, `fixtures_adapters.py`, `tools/foundation_compat/adapters.toml`, `tools/ai/llms-base.txt` y `skills/foundation-forecasting/`.
- **10 va el último**, cuando 01 a 09 están fusionados en `0.27.x`, y conviene fusionarlo poco antes del PR de release a `main`.
- **`stacklevel` de los avisos**: el arreglo compartido (`_warn_if_non_commercial`, `_resolve_torch_device` y los demás valores fijos de `skforecast/foundation/`, 19 en total) está descrito en `02_common.md`, sección 3.5, y se hace como la parte de foundation de la fila MAINT-warnings-stacklevel del roadmap, en un PR propio (decidido el 2026-12-09). El helper ya existe (`skforecast/utils/_warnings.py:_find_stack_level`). `06_moirai.md` se limita a quitar el `stacklevel=7` propio del aviso MPS de Moirai.

**Regla para la guía de usuario**: cada PR de adaptador (01 y 03 a 09) edita solo el texto de su propio adaptador en `docs/user_guides/foundation-forecasting-models.ipynb` (su fila de la tabla de modelos, su sección y, si toca, su fila de la guía de series heterogéneas) y **no re-ejecuta** el cuaderno. 10 lo re-ejecuta una sola vez. Motivos: una re-ejecución cambia salidas y `execution_count` de todas las celdas de código, así que varios PR que re-ejecutan chocarían en el JSON [inferido]; la tabla comparativa final lee las variables `metrics_*` de todas las secciones y exige un único kernel con todos los backends y el `TABPFN_TOKEN` [verificado en código].

## 4. Decisiones

D1, D2 y D3 se tomaron en #1478 con la opción (a) y D5 quedó pospuesta. El 2026-12-09 el mantenedor tomó las 13 de los planes 02 y 03 (D11, D29 a D37, D-REG, D-Q y D-VER); lo que se midió para cada una y lo que quedó sin comprobar está en la sección 6 de su plan. El 2026-12-27 tomó 13 más, las de los planes 04, 05, 06 y 08 (D6 a D10 y D12 a D19); lo medido para ellas está también en la sección 6 de su plan. Ese mismo día tomó las 8 restantes, de los planes 07 (D20 y D21) y 09 (D23 a D28): no queda ninguna pendiente. La columna "Triaje" resume [TRIAJE.md](TRIAJE.md) y, para las decisiones de 02 y 03, la revisión a fondo del 2026-12-09 (las filas que empiezan por "Revisada"; en ellas la columna "Recomendación" es la del plan reescrito, anterior a la decisión): "se puede decidir" significa que la premisa y la recomendación siguen valiendo; "volver a probar", que antes conviene repetir la evidencia con la versión nueva del backend; y "reabrir", que las opciones o la recomendación hay que replantearlas. Dos decisiones tomadas cierran condiciones de otras filas: con D-VER = (b), donde una recomendación dice "si se adopta D-VER", se adopta; y con D-REG = (a), la recomendación de D9 es su opción B. Los ids son los de la sección 6 de `evidence/diagnosis_report.md` (no existen D4 ni D22 en esa numeración). `evidence/cross_cutting.md` usa otra numeración propia (XC-n para los hallazgos y D1 a D14 para sus decisiones) [verificado en código]; los planes usan siempre los ids del informe (X-n, TV-n, Dn, D-REG, D-VER, D-Q).

| Id | Decisión | Plan donde se describe | Recomendación | Estado | Triaje (2026-12-09) |
|---|---|---|---|---|---|
| D1 | Mínimo de T0 (T0-P1) | 01 | (a) `tfc-t0[torch]>=0.6` | tomada: (a), en #1478 |  |
| D2 | Relleno de lote en T0 (T0-P2) | 01 | (a) `trim_leading_missing=True` | tomada: (a), en #1478 |  |
| D3 | Covariables heterogéneas en T0 (T0-P3) | 01 | (a) `supports_heterogeneous_covariates=False`; complementaria de D2 | tomada: (a), en #1478 |  |
| D5 | Opciones de inferencia de T0 (T0-P8) | 01 | (a) posponer | pospuesta en #1478 | Fila FOUND-t0-options del roadmap |
| D6 | `padding_mode` de TimesFM 3 (TFM3-P2) | 04 | (a) mantener "edge" y corregir el docstring, más (c) configurable por `predict_kwargs` | tomada el 2026-12-27: (a) sin (c): `"edge"` y docstring corregido, no configurable | Se puede decidir. Nada cambió |
| D7 | Opciones de carga de TimesFM 3 (TFM3-P4) | 04 | (a) nada por ahora; decidir (b) `model_kwargs` de forma común | tomada el 2026-12-27: (a) en 04; la forma común (b), `model_kwargs`, en un PR posterior (fila FOUND-model-kwargs, por D17) | Se puede decidir. Precedente nuevo: `CIprotoAdapter` expone un `revision` propio |
| D8 | Mínimo de TimesFM 2.5 (T25-P1) | 04 | A: `>=3.0` con ImportError y sin `_TimesFMCompat` | tomada el 2026-12-27: A, con `ImportError` | Se puede decidir; reforzada: T0, ChakraTS y ci-proto ya aplican una cota más un `ImportError`. La forma depende de D-VER |
| D9 | Prefijo de TimesFM 2.5 (T25-P3) | 02 y 04 | B, como entrada de la tabla central de D-REG (a) (02, sección 3.2); A (prefijo exacto `google/timesfm-2.5-200m-pytorch`) solo si D-REG se resuelve con (c) | tomada el 2026-12-27: B, ya hecha en #1600 | Se puede decidir, con D-REG. Los dos repos (`-flax` y `-transformers`) siguen en el Hub el 2026-12-09 (listado en 02, sección 1) |
| D10 | XReg de TimesFM 2.5 (T25-P7) | 04 | A: no implementar y matizar docs | tomada el 2026-12-27: A | Se puede decidir. Es el estado del código; faltan los textos |
| D11 | Contexto todo NaN (CHR-P1, MOI-P5, TV-2) | 02 (citada en 05, 06 y 09) | (a) ValueError que nombre las series | tomada el 2026-12-09: (b), aviso y predicción NaN para esas series (filas a NaN, no omitidas), y `ValueError` si no queda ninguna serie que predecir | Revisada. Medido el 2026-12-09 con 9 backends: seis devuelven valores sin sentido o ceros (cinco de ellos sin ningún aviso) y tres hacen fallar toda la llamada. La recomendación se cambió a (b) al valorar el uso con muchas series; Chronos-2 y TabICL tampoco predicen de forma útil sin observaciones cuando tienen covariables o series relacionadas (medido ese día). Rama propia (`fix/foundation-all-nan-context`) |
| D12 | Mínimo de Chronos (CHR-P2) | 05 | (a) `>=2.2`; (b) `>=2.3.2` si se quiere garantizar transformers 5 | tomada el 2026-12-27: (a) `>=2.2` | Reabrir, solo para Chronos-2 (Chronos-3 declara su mínimo, `>=3.0`, en FOUND-chronos3, hecho en #1613). Se recomendó con 2.3.2 como última: la 3.0.0 exige transformers >=5 y torch >=2.7. Probado el 2026-12-15 en CPU: Chronos-2 predice igual con 2.3.2 y con 3.0.0, y `torch_dtype` sigue funcionando aunque la 3.0.0 ya no lo traduce |
| D13 | `pd.Categorical` numérica en Chronos (CHR-P4) | 05 | (a) enviarla como categórica | tomada el 2026-12-27: (a); el `Categorical` de booleanos sigue como numérico | Se puede decidir; reforzada: Timestral, ci-proto y ChakraTS ya lo hacen. Las medidas hay que repetirlas con 3.0.0. Subdecisión nueva: el `Categorical` de booleanos |
| D14 | `device_map="auto"` en Chronos (CHR-P6) | 05 | (a) documentar el comportamiento de accelerate | tomada el 2026-12-27: (a) | Se puede decidir. (b) gana peso: 8 adaptadores usan ya `_resolve_torch_device` |
| D15 | Mínimo y mensaje de Moirai (MOI-P1) | 06 | (c) mensaje, `uni2ts>=2.0`, Python<=3.12 y conflicto con pip, con comillas | tomada el 2026-12-27: (c), con la receta de instalación de #1500 y un mensaje para cada caso | Reabrir. #1500 documentó la instalación con otra receta (numpy 2); quedan el mínimo, el mensaje con casos y decir que solo funciona en Python 3.11 y 3.12 |
| D16 | Covariables en Moirai (MOI-P7) | 06 | (a) mantener sin exog | tomada el 2026-12-27: (a) | Se puede decidir. Es el estado del código |
| D17 | Opciones de `TabPFNTSPipeline` (TPF-P2) | 08 | A: `pipeline_kwargs` reenviado solo si no es None | tomada el 2026-12-27: A, con el nombre `model_kwargs` | Se puede decidir. Antes de documentar `compile`, probarlo en CUDA con `tabpfn` 10.3.0 |
| D18 | Categóricas en TabPFN (TPF-P6) | 08 | A: mantener False hasta probar con TabPFN-3.5 y token | tomada el 2026-12-27: `True`, con una condición: validarlo antes con TabPFN-3.5; si no lo supera, sigue en `False` | Volver a probar. Ya hay `TABPFN_TOKEN`, que era el motivo de aplazarla, y `tabpfn` 10.3.0 cambia la limpieza de las categóricas |
| D19 | Mínimo de TabPFN-TS (TPF-P8) | 08 | B: `>=1.4` (arrastra tabpfn>=9.2.0) | tomada el 2026-12-27: B | Se puede decidir; reforzada: 1.4.0 es lo que prueba el CI, con `tabpfn` 10.3.0 |
| D20 | Mínimo de TabICL (TAB-P3) | 07 | (b) `>=2.2.0`, con comprobación en ejecución si se adopta D-VER | tomada el 2026-12-27: (b) `>=2.2.0` | Se puede decidir, con otra justificación: el CI prueba 2.2.1 desde el 2026-12-04. Elegir entre `>=2.2.0` y `>=2.2.1` |
| D21 | Papel de `model_id` en TabICL (TAB-P4) | 07 | (a) documentar | tomada el 2026-12-27: (a) | Se puede decidir. Nada cambió |
| D23 | NaN en covariables de Nori (NORI-P2) | 09 | (a) aplicar | tomada el 2026-12-27: (a) | Volver a probar con 0.24.0 y con el Nori-1-5 nuevo. El script del prototipo ya no funciona |
| D24 | Mínimo de Nori (NORI-P3) | 09 | (a) `synthefy-nori>=0.22` con comillas; (c) si se adopta D-VER | tomada el 2026-12-27: `synthefy-nori>=0.26`, con la comprobación de D-VER | Reabrir. Nori-1-5 exige `synthefy-nori` 0.24.0 desde el 2026-11-24 |
| D25 | Categóricas nativas de Nori (NORI-P6) | 09 | (a) adoptar DataFrame con dtypes, con baja prioridad | tomada el 2026-12-27: pospuesta a un PR propio (fila FOUND-nori-categoricals) | Volver a probar: `synthefy` pasó de 8 a 10 y falta pandas 3 |
| D26 | Cobertura CI de Nori-1-5 (NORI-P7) | 09 (se implementa en 10) | (a) segunda entrada | tomada el 2026-12-27: (a) | Se puede decidir; más urgente: los pesos nuevos de Nori-1-5 no tienen cobertura. Cambiar el mínimo de la entrada |
| D27 | Featurización de Nori (NORI-P9) | 09 | (b) mantener la propia | tomada el 2026-12-27: el paquete prepara las fechas y el adaptador sigue llamando a `NoriRegressor`; PR propio, fila FOUND-nori-package-features. Aplazada el 2026-12-31 hasta que `synthefy` funcione con pandas 3 | Se puede decidir; (b) reforzada. `_known_future_columns` ya no existe; el resto de la propuesta sigue |
| D28 | Checkpoint por defecto de Nori (NORI-P10) | 09 | (a) mantener `Synthefy/Nori` 6M | tomada el 2026-12-27: medir los dos en el PR de D27 y pasar a `Synthefy/Nori-1-5` si no sale peor. Aplazada con D27 | Se puede decidir; (a) reforzada: Nori-1-5 cambió de pesos sin aviso |
| D29 | Partición de llamadas de TS-ICL con exog (TSI-P1) | 03 | (a) no partir y exigir `tsicl>=0.3.0` | tomada el 2026-12-09: (a) | Revisada. Con `tsicl` 0.3.0 el defecto no se reproduce (una serie junto a otra más corta da lo mismo que sola). Ya no hay atributo nuevo del contrato ni hace falta `max_series_per_call=1` |
| D30 | Covariables solo de pasado en TS-ICL (TSI-P2) | 03 | La que corresponda al checkpoint por defecto: `True` con el v2, `False` con el v1 | tomada el 2026-12-09: (a) `True`, por D34 = (a) | Revisada. El v1 las ignora y el v2 las usa (medido con 0.3.0) |
| D31 | Niveles de cuantil de TS-ICL (TSI-P3) | 03 | (a) nada: lo corrige la versión mínima | tomada el 2026-12-09: (a) | Revisada. Con 0.3.0, ningún nivel de la rejilla rechazado: el backend compara con tolerancia |
| D32 | Versión mínima de `tsicl` (TSI-P4; antes "Horizonte de TS-ICL") | 03 | (b) exigir `tsicl>=0.3.0` | tomada el 2026-12-09: (b) | Revisada. La 0.3.0 corrige el rollout, la exog con longitudes distintas y los niveles de cuantil. Actualizar cambia las predicciones con el mismo checkpoint y puede bajar numpy, pandas y numba |
| D33 | `context_length` mayor que el máximo del checkpoint, en TS-ICL (TSI-P6) | 03 | (a) docstring y aviso al cargar, con el límite leído del modelo | tomada el 2026-12-09: (c), solo docstring, sin aviso | Revisada. Límite comprobado: 4096 con el v1 y 8192 con el v2 |
| D34 | Checkpoint por defecto de TS-ICL (TSI-P9) | 03 | (a) `tsicl-v2.ckpt`, como upstream | tomada el 2026-12-09: (a). Criterio: usar por defecto el último checkpoint disponible | Revisada. Cambia todas las predicciones de TS-ICL de quien no fije el checkpoint. No se ha medido cuál de los dos predice mejor |
| D35 | Precisión de TS-ICL (TSI-P10) | 03 | (b) `fp32` cuando el dispositivo no es CUDA, más una issue upstream | tomada el 2026-12-09: (b), sin abrir la issue upstream | Revisada. En una máquina con CUDA, `device="cpu"` ejecuta en bf16: unas 5 veces más lento y con otros números (medido) |
| D36 | `tta` de TS-ICL (TSI-P11) | 03 | (a) dejar `"lite"`, el valor por defecto del backend, y documentarlo | tomada el 2026-12-09: (a) | Revisada. `"lite"` ordena los cuantiles y redondea o recorta los pronósticos de series enteras o no negativas |
| D37 | `device="auto"` de TS-ICL en Apple Silicon (TSI-P5) | 03 | (a) `auto` elige CUDA o CPU, y MPS solo si se pide | tomada el 2026-12-09: (a). La forma (en el adaptador, no en `_resolve_torch_device`) es la que recomienda el plan; sobre ella no hubo pronunciamiento | Revisada. Leído en el código de `tsicl` 0.3.0 (MPS experimental); sin probar en MPS |
| D-REG | Ids aceptados por prefijo que no cargan (X-3: NORI-P1, T0-P5, T25-P3) | 02 (citada en 04 y 09) | (a) tabla central de ids no soportados en `_resolve_adapter`; (c) solo para TimesFM 2.5 si se prefiere | tomada el 2026-12-09: (a) | Revisada. Hub listado el 2026-12-09 para los 15 prefijos: 8 ids entran en la tabla, uno de ellos nuevo (`t0-gamma-onnx-fp16`); bajo los 5 prefijos nuevos no hay ninguno |
| D-VER | Política de versión mínima (X-4) | 02 (citada en 03 a 09) | (b) mínimo en `backend_package` más un helper común que sustituye las tres comprobaciones iguales (T0, ChakraTS y ci-proto) y acepta versiones preliminares del mínimo | tomada el 2026-12-09: (b), con el mínimo derivado de `backend_package`, las versiones preliminares aceptadas y `TimeH2OAdapter` adoptando el helper | Revisada. El helper propuesto acepta y rechaza lo mismo que las tres copias en los casos de sus tests y corrige dos rarezas (medido). La comprobación de TimesFM 3, distinta, queda para 04 |
| D-Q | Tipo de los niveles de cuantil (X-2, TAB-P2) | 02 (citada en 07) | (a) convertir a `float` en `FoundationModel` | tomada el 2026-12-09: (a), manteniendo los nombres de columna | Revisada. De 9 backends probados, solo TabICL 2.2.0 rechaza `int` y `float32`. 03 ya no la necesita |

Dos cuestiones que no son de D-FAR, resueltas también el 2026-12-09:

- **`stacklevel` de los avisos de foundation** (02, sección 3.5): sale de FOUND-plan-02 y se hace en la fila MAINT-warnings-stacklevel del roadmap, en un PR propio con los 19 valores fijos.
- **`_t0.py` en el PR del helper de versión** (02, sección 3.4): se puede tocar. La actualización de T0 que llevaba otra persona del equipo terminó en #1478; quien la llevó revisa ese cambio.

Decisiones que el triaje añade, todavía sin id (se numeran en la revisión a fondo de cada plan; la de TS-ICL ya es D34):

- **Chronos (05)**: tomada el 2026-12-28 (CHR-P8, sección 6 del plan): `ValueError` con la función común de claves reservadas de FOUND-adapter-helpers, que va antes del plan. Lo demás está cerrado: `torch_dtype` sigue funcionando con `chronos-forecasting` 3.0.0 (probado el 2026-12-15) y Chronos-3 tiene su adaptador (#1613).
- **CI (10, sección 3.5)**: si la licencia de TabPFN-3.5 permite cachear sus pesos, con el criterio que el workflow ya aplica a TimeH2O, ChakraTS y ci-proto.
- **Guía (10, sección 3.1)**: si la reejecución sigue siendo "una vez, en un solo kernel" o se mantiene el modelo actual de secciones ejecutadas aparte con nota de origen.

## 5. Cómo usar un plan

1. **Antes de empezar**: seguir el paso "Antes de empezar" de la sección 1 del plan. Los planes describen el estado del 2026-11-06 y pueden quedar desfasados: comprobar en PyPI y en el Hub si hay versiones nuevas, por ejemplo:

   ```bash
   python dev/foundation_adapters_review/evidence/common/pypi_info.py tfc-t0
   python dev/foundation_adapters_review/evidence/common/hub_info.py theforecastingcompany --prefix t0
   python dev/foundation_adapters_review/evidence/common/hub_info.py --repo google/timesfm-3.0-pytorch
   ```

   Si apareció una versión o un checkpoint nuevo, actuar como indique el plan (por lo general: recrear el entorno, repetir las comprobaciones de la sección 4 del plan y ajustar mínimos y textos antes de implementar). Recrear los entornos de la revisión con [evidence/README.md](evidence/README.md).
2. **Rama**: crear la rama propuesta desde `origin/0.27.x` (la rama de release `X.Y.x` se deriva de `__version__` en `skforecast/__init__.py`: 0.27.0 da `0.27.x`) y rebasar sobre los PR de la serie ya fusionados.
3. **Implementar** la sección 3 del plan, respetando `.claude/rules/foundation.md`: los adaptadores son finos y el tratamiento genérico va a `FoundationModel`. Las decisiones de la sección 6 del plan deben estar tomadas antes de implementar las propuestas que dependen de ellas.
4. **Tests**: ejecutar los tests de la sección 4 del plan (solo los ficheros tocados, sin `-n` y sin lanzar la suite completa) y las comprobaciones de evidencia indicadas, con el intérprete del entorno de la revisión del adaptador (`~/.venvs/fm-review-<key>/bin/python`).
5. **Criterios de aceptación**: repasar la sección 7 del plan (por ejemplo `python tools/foundation_compat/run.py --adapter <key>` y los valores esperados de los scripts de evidencia).
6. **Documentación y contexto de IA**: aplicar la sección 5 del plan; si cambian `tools/ai/llms-base.txt` o `skills/`, regenerar los ficheros generados con la skill `ai-context-sync` (nunca editar a mano `AGENTS.md`, `llms-full.txt` ni `docs/llms*.txt`).
7. **Release note**: añadir la entrada propuesta en la sección 5 del plan a `docs/releases/releases.md`, en la sección de la versión en desarrollo (skill `release-note`).
8. **Verificación**: ejecutar la skill `verify` antes de dar el cambio por terminado y antes del commit.
9. **PR**: abrirlo contra la rama de release `0.27.x` (nunca contra `main`), con `Closes #NNNN` si el plan cierra una issue (por ejemplo `Closes #1385` en 01).

## 6. Estructura de la carpeta

```
dev/foundation_adapters_review/
├── README.md               este índice
├── TRIAJE.md               triaje del 2026-12-09: qué sigue valiendo de cada plan
├── 01_t0.md                T0 (tfc-t0), urgente
├── 02_common.md            cambios comunes en FoundationModel, el registro y _utils.py
├── 04_timesfm.md           TimesFM 2.5 y TimesFM 3 (timesfm)
├── 05_chronos.md           Chronos-2 (chronos-forecasting)
├── 06_moirai.md            Moirai-2 (uni2ts)
├── 07_tabicl.md            TabICL (tabicl), crea los helpers que usa 08
├── 08_tabpfn.md            TabPFN-TS (tabpfn-time-series)
├── 09_nori.md              Nori (synthefy-nori)
├── 10_docs_ci.md           re-ejecución de la guía y CI de compatibilidad
└── evidence/
    ├── README.md           entornos de la revisión y cómo reproducir las comprobaciones
    ├── diagnosis_report.md diagnóstico completo y verificado (hallazgos, propuestas, decisiones)
    ├── cross_cutting.md    revisión transversal del código común
    ├── cross_cutting/      sondas del código común: probe_shared.py y, desde el 2026-12-09,
    │                       all_nan_context_backends.py, all_nan_cold_start.py,
    │                       quantile_types_backends.py, version_check_semantics.py y
    │                       warning_locations.py, con sus logs
    ├── common/             make_env.sh, pypi_info.py, hub_info.py, backtest_guide.py,
    │                       run_evidence.py (ejecuta un script con el skforecast del checkout)
    └── <key>/              una carpeta por adaptador: scripts y logs (también pip-freeze.log)
        ├── verification/   segunda pasada independiente: verification.md, scripts y logs
        └── rerun_2026-12-09/  solo en tsicl: logs de la repetición con tsicl 0.2.1 y 0.3.0
```

Claves de adaptador (`<key>`, iguales a las entradas de `tools/foundation_compat/adapters.toml`): `t0`, `tsicl`, `timesfm25`, `timesfm3`, `chronos`, `moirai`, `tabpfn`, `tabicl`, `nori` [verificado en código].

Fuentes, por orden de autoridad: `evidence/<key>/verification/verification.md` (confirma, corrige o refuta cada hallazgo y propuesta) y `evidence/diagnosis_report.md` (solo da como hechos los hallazgos confirmados o corregidos, en su forma corregida); `evidence/cross_cutting.md` es la base de los cambios comunes de 02. Los planes solo recogen hallazgos confirmados o corregidos; los refutados aparecen en la sub-lista "Descartado" de cada plan. Para 02 y 03, el plan reescrito el 2026-12-09 y sus logs de ese día prevalecen sobre esas fuentes, que describen noviembre.

## 7. Leyenda de etiquetas y límites de la revisión

Cada afirmación de los planes lleva una etiqueta:

- **[probado]**: ejecutado en la revisión o en la verificación.
- **[verificado en código]**: leído en el código del backend o de skforecast (se cita fichero y tag o commit).
- **[documentado]**: lo dice una fuente escrita (CHANGELOG, README, model card, metadatos de PyPI, issue), sin comprobarlo.
- **[inferido]**: deducción sin prueba directa.

Los identificadores de los hallazgos y propuestas se conservan del informe: `<ADAPTADOR>-Fn` (hallazgos), `<ADAPTADOR>-Pn` (propuestas), `<ADAPTADOR>-Vn` (hallazgos o propuestas añadidos por la verificación), `X-n` (transversales), `TV-n` (transversales de TimesFM), `Dn`, `D-REG`, `D-VER` y `D-Q` (decisiones).

Límites de la revisión [documentado] (`evidence/diagnosis_report.md`, sección 1, "Lo que no se ha podido comprobar"):

- arXiv y los blogs de las empresas estaban bloqueados por la red: no se usaron papers ni anuncios (afecta, por ejemplo, al contexto de entrenamiento de Moirai-2 y a si TS-ICL se entrenó con covariables solo de pasado).
- La API REST de GitHub solo estaba disponible para skforecast/skforecast: el código upstream se leyó con `git clone`, tags, `git log`, CHANGELOG y README, y las issues upstream con la búsqueda de GitHub (título, estado y cuerpo, sin comentarios).
- No hay GPU: el comportamiento en CUDA, MPS, XPU y MLX solo se ha leído en código.
- No hay `TABPFN_TOKEN`: los pesos de TabPFN-3.5 no se descargan, así que el smoke real de TabPFN no se ejecutó en la revisión (sí en el CI). La alineación de TabPFN-TS se comprobó a nivel de features y con el checkpoint público `Prior-Labs/TabPFN-v2-reg`.
- Ningún checkpoint del alcance está gated en el Hub; TabPFN-3.5 exige aceptar la licencia de Prior Labs mediante token propio.
- El código sin publicar de `main` upstream de tsicl (arreglo del rollout, PR #1) no se ejecutó.
- `tools/foundation_compat/run.py` solo se ejecutó para Chronos; para el resto, el CI del mismo día (run 42212742430 del workflow Foundation Backends Compatibility, rama 0.27.x) lo ejecutó con las mismas versiones, y en la revisión se corrieron contrato y smoke directamente.
- Todas las pruebas se hicieron en Linux x86_64 con 4 CPU, sin GPU, Python 3.12.3 y torch CPU (versiones exactas por entorno en `evidence/README.md`) [probado].
- La revisión a fondo de 02 y 03 (2026-12-09) no comparte estos límites: se hizo en Windows 11, con CUDA (una GPU de 8 GB) y con `tsicl` 0.3.0 ejecutado. Sus propios límites están en cada plan (sección 1 y "Fuera de alcance"): sin MPS, y sin los backends que no estaban instalados (Moirai-2, TabPFN-TS, TiRex-2, ci-proto y T0).
