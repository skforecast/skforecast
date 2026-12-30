# Triaje de los planes 02 a 10 (2026-12-09)

Los planes de esta carpeta describen el commit `d9b8f4f` de `0.27.x` y los backends del
2026-11-06. Este fichero dice, para cada propuesta y cada decisión, si sigue valiendo con
el código de `0.28.x` (`923fa3152`) y con las versiones de los backends publicadas hasta el
2026-12-09. No reescribe los planes: indica qué hay que reescribir o volver a probar en
cada uno antes de implementarlo. La tabla de decisiones (D-FAR) está en la sección 4 del
[README](README.md), con una columna que resume este triaje.

> **Planes 02 y 03: revisados a fondo el mismo 2026-12-09, después de este triaje.** Los dos
> están reescritos contra `923fa3152` y con la evidencia repetida, así que para ellos manda
> el plan y no este fichero. Las secciones 2 y 3 se conservan como registro de lo que el
> triaje pidió comprobar, con una nota inicial que dice qué salió. El resumen, las
> secciones 11 a 13 y los recuentos de decisiones sí están actualizados con ese resultado.

## Cómo leerlo

Cada propuesta lleva una de estas marcas:

| Marca | Significa |
|---|---|
| vigente | Sigue aplicando como está escrita. Solo cambian las rutas y la rama (ver "Correcciones comunes a todos los planes"). |
| vigente con cambios | El problema sigue en el código, pero el texto del plan hay que reescribirlo porque el código de skforecast que cita cambió. |
| hecha / hecha en parte | El código actual ya lo hace (se cita dónde). |
| obsoleta | Ya no aplica (se dice por qué). |
| volver a probar | Su premisa es un comportamiento del backend, y el backend tiene una versión nueva. Hay que repetir la comprobación de la evidencia antes de implementarla o de decidir. |

Y, cuando corresponde, dos marcas sobre el roadmap ([`dev/ROADMAP.md`](../ROADMAP.md)):

- **Solapa con `<fila>`**: la propuesta coincide o choca con una fila del roadmap que no es
  la de su plan. La misma nota está en la cadena C4 de la sección 11 del roadmap.
- **Candidata a fila propia**: puede publicarse sola, tiene otra prioridad que su plan o
  bloquea algo de fuera. Es una propuesta, por valorar: el triaje no crea la fila.

Lo que el triaje no hace: no ejecuta los scripts de `evidence/` con las versiones nuevas,
no instala ningún backend y no toca el código del paquete (la revisión a fondo de 02 y 03
sí ejecutó la evidencia de esos dos planes). Las líneas citadas son de
`923fa3152`; como en los planes, hay que buscar el código por nombre.

## Resumen

| Plan | Backend | Hechas | Vigentes | Vigentes con cambios | Volver a probar | Reescritura antes de implementar |
|---|---|---|---|---|---|---|
| 02 comunes | (varios) | 3.5, en parte | 3.1, 3.3, 3.6 | 3.2, 3.4 | | **Hecha el 2026-12-09.** Las seis propuestas siguen; 3.4 sustituye tres comprobaciones copiadas y 3.5 se propone pasarla a MAINT-warnings-stacklevel |
| 03 TS-ICL | `tsicl` 0.3.0, nueva | | | TSI-P1, P2, P7, P8 | TSI-P1 a P6 | **Hecha el 2026-12-09.** TSI-P1, TSI-P3 y la guarda de horizonte se retiran: las sustituye exigir `tsicl>=0.3.0`. Cuatro decisiones nuevas (D34 a D37) |
| 04 TimesFM | sin cambio | | 8 | 7 | | Poca, salvo 3.1 y 3.3 (D-VER) |
| 05 Chronos-2 | `chronos-forecasting` 3.0.0, mayor | | CHR-P1, P3, P5, P7 | CHR-P2, P6, P8 | CHR-P2, P4 y dos hallazgos nuevos | Media |
| 06 Moirai-2 | sin cambio | MOI-P1 y MOI-P2, en parte | MOI-P3, P4, P5, P7 | MOI-P6 con MOI-V1 | | Media (MOI-P1 con D15) |
| 07 TabICL | `tabicl` 2.2.1, de parche | | TAB-P2, P4, P6, V1 | TAB-P1, P3, P5 y TPF-P5 | | Poca, salvo TAB-P1, TAB-P3 y TPF-P5 |
| 08 TabPFN-TS | `tabpfn` 10.3.0, mayor | TPF-P4 | TPF-P3, P9 | TPF-P1, P2, P5, P7, P8 | TPF-P6 y los pesos reales | Media |
| 09 Nori | `synthefy-nori` 0.24.0 | | NORI-P1, P8, P10 | NORI-P3, P4, P7, P9 | NORI-P2, P3, P5, P6 | Media |
| 10 guía y CI | (todos) | 3.1; 3.2 y 3.3, en parte | | 3.4 a 3.7 y la repetición de 3.1 | 3.5, 3.6, 4.3 | Poca en CI, mucha en la reejecución |

En conjunto:

- **Nada de los planes 02 a 09 está implementado como tal.** Lo único hecho llegó de
  paso: el traslado del helper de `stacklevel`, la documentación de instalación de Moirai
  (#1500) y la parte de guías del plan 10 (#1480).
- **En los planes 04 a 10 casi nada es obsoleto**: solo la nota de versión del plan 10. Lo
  que caduca son premisas: el mínimo de Nori (D24), el de Chronos (D12) y la receta de
  Moirai (D15). En el plan 03, en cambio, la revisión a fondo retira tres propuestas
  (TSI-P1, TSI-P3 y la guarda de horizonte) y cambia de sentido TSI-P5, porque `tsicl`
  0.3.0 corrige esos defectos en el backend.
- **De las 34 decisiones abiertas** (las 30 del triaje más D34 a D37, que añade la revisión
  de 03), 28 se pueden tomar ya, 3 hay que replantearlas (D12, D15 y D24) y 3 esperan a
  repetir la evidencia con la versión nueva del backend (D18, D23 y D25). Antes de la
  revisión de 02 y 03 eran 19, 4 (con D29) y 7 (con D30 a D33). Quedan 3 decisiones sin id
  (sección 4 del README): la cuarta, el checkpoint de TS-ICL, es ya D34. Después de este
  triaje, el mismo día, el mantenedor tomó las 13 de los planes 02 y 03 (entre ellas D-VER,
  con la opción (b)): quedan 21 abiertas, 15 de las cuales se pueden tomar ya.
- **D-VER es la decisión que más planes desbloquea**: 04, 05, 06, 07, 08 y 09 tienen una
  propuesta que depende de su forma, y ya hay cuatro adaptadores con su propia comprobación
  de versión.

## 1. Qué ha cambiado desde la revisión

### Versiones de los backends (PyPI, 2026-12-09)

| Backend | Plan | Probada en la revisión | Última | Cambio |
|---|---|---|---|---|
| `tsicl` | 03 | 0.2.1 | 0.3.0 (2026-12-08) | Versión nueva con cambios grandes (ver el plan 03) |
| `timesfm` | 04 | 3.0.2 | 3.0.2 | Sin cambio |
| `chronos-forecasting` | 05 | 2.3.2 | 3.0.0 (2026-12-04) | Versión mayor |
| `uni2ts` | 06 | 2.0.0 | 2.0.0 | Sin cambio |
| `tabicl` | 07 | 2.2.0 | 2.2.1 (2026-12-04) | Versión de parche |
| `tabpfn-time-series` | 08 | 1.4.0 | 1.4.0 | Sin cambio, pero `tabpfn` pasa de 9.2.0 a 10.3.0 (2026-11-26) |
| `synthefy-nori` | 09 | 0.23.0 | 0.24.0 (2026-11-24) | Dos versiones nuevas (0.23.1 y 0.24.0) |
| `tfc-t0` | (01, hecho) | 0.6.0 | 0.6.1 (2026-11-09) | Versión de parche |

El run 48336834732 de `foundation-backends.yml` (2026-12-09, lanzado a mano sobre la rama
de #1585, commit `d473c73b7`, con el mismo código de adaptadores que `0.28.x`) instaló
estas versiones y sus 14 jobs pasaron: los adaptadores funcionan con ellas en lo que cubre
el smoke (parámetros por defecto, `Synthefy/Nori` de 6M, sin `torch_dtype`, sin
`cross_learning`, sin categóricas). Lo desfasado son los planes. El run programado sí
falla: la issue #1578 está abierta desde el 2026-12-07 (ver el plan 10).

### Código de skforecast

- `skforecast/foundation/_adapters.py` es ahora el paquete `skforecast/foundation/_adapters/`,
  con un módulo por adaptador y el registro en `_adapters/__init__.py` (#1585). Los fakes de
  los tests están en `tests/tests_foundation_models/fixtures_<adaptador>.py`.
- Hay 14 adaptadores, no 9: se añadieron Timestral, TiRex-2 (#1463), TimeH2O (#1563),
  ChakraTS (#1581) y ci-proto (#1582). Los cambios comunes (02) y cualquier atributo nuevo
  del contrato les afectan.
- Los atributos de clase de los adaptadores están en minúsculas (`f5b2385ba`):
  `supported_quantiles`, `_model_id_prefix`, `_reserved_predict_kwargs` y, en
  `_AdapterBase`, `_required_class_attributes`. Este último tiene un atributo más,
  `max_series_per_call` (#1459): `FoundationModel` parte cada grupo de series en trozos de
  ese tamaño como mucho.
- Desde #1479, con `supports_past_only_covariates=False` `FoundationModel` quita las
  columnas solo de pasado antes de llamar al adaptador (`drop_past_only_exog`), además de
  avisar.
- #1478 (T0) dejó hechas D1, D2 y D3 y añadió a `T0Adapter` una comprobación propia de la
  versión instalada. ChakraTS y ci-proto traen otra cada uno.
- `_resolve_torch_device` vive en `skforecast/foundation/_utils.py`, y el helper de
  `stacklevel` existe: `skforecast/utils/_warnings.py:_find_stack_level`.
- skforecast exige Python >=3.11, numpy >=2.0 y pandas >=2.3, y admite pandas 3.

### Correcciones comunes a todos los planes

Valen para los planes 02 a 10 y no se repiten en cada tabla:

- Donde dice `skforecast/foundation/_adapters.py`, es el módulo del adaptador en
  `skforecast/foundation/_adapters/` (o `_adapters/__init__.py` para el registro, o
  `_utils.py` para `_resolve_torch_device`). Donde dice `fixtures_adapters.py` para un fake,
  es `fixtures_<adaptador>.py`.
- Los nombres en mayúsculas (`SUPPORTED_QUANTILES`, `_RESERVED_PREDICT_KWARGS`,
  `_MODEL_ID_PREFIX`, `_REQUIRED_CLASS_ATTRIBUTES`) van en minúsculas, también en los
  fragmentos de código de los planes.
- Los números de línea de `SKILL.md`, `adapter-parameters.md` y `llms-base.txt`, y los de
  celda de las guías, se han movido (la guía principal tiene 139 celdas, no 111). Además,
  la #1586 (fusionada el 2026-12-09, después de este triaje) sustituyó
  `adapter-parameters.md` por un fichero por adaptador (`references/adapter-<nombre>.md`)
  y uno común (`adapters-common.md`), con el texto trasladado sin cambios: las citas a
  `adapter-parameters.md` de los planes 04 a 10 y de las tablas de abajo hay que buscarlas
  en esos ficheros. Los planes 02 y 03 ya citan los nuevos.
- Las ramas salen de la rama de release en curso (hoy `origin/0.28.x`), no de `0.27.x`, y
  la nota de versión va en la sección de la versión en desarrollo.
- Los recuentos del smoke de compatibilidad ("smoke 6") son 7 tests por entrada desde
  #1479 (`test_predict_output_when_exog_has_no_future_values`).
- "Los 10 adaptadores" son 14.
- "skforecast admite Python >=3.10 y numpy >=1.26.1" es Python >=3.11 y numpy >=2.0.
- Los `requirements-freeze.txt` de `evidence/` se borraron en `a1a837b4a` (se leen con
  `git show a1a837b4a^:<ruta>`).
- Los entornos `~/.venvs/fm-review-<key>` de la revisión eran de una máquina Linux; hay que
  recrearlos (`evidence/README.md`) antes de repetir cualquier comprobación.
- Tres scripts de `evidence/` sustituyen un nombre en `skforecast.foundation._adapters` y
  tienen que hacerlo en el módulo del adaptador (están en la cadena C4 del roadmap).

## 2. Plan 02: cambios comunes

> **Revisado a fondo el 2026-12-09**: [02_common.md](02_common.md) está reescrito y es la
> referencia. Qué salió de lo que esta sección pedía comprobar:
>
> - 3.1: medido con 9 backends (también `chronos-forecasting` 3.0.0 y `tsicl` 0.3.0). Seis
>   devuelven valores sin sentido o ceros y tres hacen fallar toda la llamada. El plan le da
>   rama propia.
> - 3.2: Hub listado para los 15 prefijos. Entran 8 ids en la tabla (uno nuevo,
>   `t0-gamma-onnx-fp16`); bajo los 5 prefijos nuevos no hay ninguno que rechazar.
> - 3.3: de 9 backends, solo TabICL 2.2.0 rechaza `int` y `float32`.
> - 3.4: el helper sustituye las tres comprobaciones iguales (T0, ChakraTS y ci-proto) y
>   acepta las versiones preliminares del mínimo, como ellas. La de TimesFM 3 queda para 04.
> - 3.5: el plan propone sacarla hacia MAINT-warnings-stacklevel; son 19 valores fijos.
> - 3.6: medido el ruido de TS-ICL, TimeH2O y ChakraTS.
> - El vínculo con BUG-04 desaparece: el plan 03 ya no añade ningún atributo al contrato.
>
> Hechas: 3.4 (#1588), 3.1 (#1595), y 3.2, 3.3 y 3.6 (#1600). Queda 3.5, que se propone
> pasar a MAINT-warnings-stacklevel.
>
> Lo que sigue es el texto del triaje, sin actualizar.

Ninguna propuesta está hecha entera. El plan necesita poca reescritura en 3.1, 3.3 y 3.6, y
bastante en 3.2, 3.4 y 3.5.

| Id | Qué propone | Triaje | Qué lo demuestra o qué falta | Roadmap |
|---|---|---|---|---|
| 3.1 (X-1; CHR-P1, MOI-P5, TV-2) | `ValueError` en `FoundationModel.predict` cuando la ventana de contexto de una serie no tiene ningún valor observado | vigente | `FoundationModel` sigue recortando sin comprobarlo (`_foundation_model.py:649`; la única comprobación de NaN, en `:1313`, es la de `supports_nan_in_series`). El comentario falso sigue en `model_selection/_validation.py:3465`, y la frase "A context window that is entirely NaN is rejected", en la guía de series heterogéneas. Lo que hace cada backend con ese contexto (cuantiles de ±1e5 en Chronos-2) solo se midió con las versiones de noviembre: repetirlo con `chronos-forecasting` 3.0.0 afecta al texto de la nota de versión, no al cambio | Candidata a fila propia: es la única propuesta de prioridad alta del plan, no depende de las otras cinco y solo espera a D11 |
| 3.2 (X-3; NORI-P1, T0-P5, T25-P3) | Tabla central `_UNSUPPORTED_MODEL_IDS` que `_resolve_adapter` consulta antes de los prefijos | vigente con cambios | `_resolve_adapter` sigue resolviendo solo por prefijo (`_adapters/__init__.py:57`). #1478 no añadió un rechazo de los repos ONNX en `T0Adapter` (sigue el `OSError` "could not be downloaded", `_t0.py:463`), así que no hay nada que retirar. Falta: listar en el Hub los repos de los 5 prefijos nuevos (`NX-AI/TiRex-2`, `mistralai/Timestral`, `h2oai/timeh2o`, `yhatlabs/ChakraTS-OS`, `ContinuousIntelligence/ci-proto`) y repetir el listado de los 9 antiguos, que es del 2026-11-06 | Solapa con FOUND-adapter-arg: las dos cambian `_resolve_adapter` (ya está en la cadena C3) |
| 3.3 (X-2; TAB-P2) | Convertir los niveles de cuantil a `float` antes de llamar al adaptador, sin cambiar los nombres de columna | vigente | `FoundationModel.predict` pasa `quantiles` tal como llega (`_foundation_model.py:1377`) y construye las columnas con los niveles pedidos (`:1401`). Que `tabicl` siga rechazando `int` y `float32` está en el triaje del plan 07; el plan ya prevé mantener la conversión aunque el backend lo corrija | |
| 3.4 (X-4) | Helpers comunes `_check_backend_min_version` y `_pip_install_command` en `_utils.py`, sin tocar ningún adaptador | vigente con cambios | No existe ningún helper común. Lo que cambió: ya hay cuatro comprobaciones propias de la versión instalada (`T0Adapter`, `_t0.py:429`; `ChakraTSAdapter`, `_chakrats.py:624`; `CIprotoAdapter`, `_ciproto.py:681`; `TimesFM3Adapter`, `_timesfm.py:1129`) y cinco adaptadores declaran un mínimo en `backend_package` (T0, TabPFN-TS, TimeH2O, ChakraTS y ci-proto), no uno. El plan tiene que decir qué pasa con esas cuatro copias, y resolver una diferencia de criterio: `T0Adapter` acepta a propósito las versiones preliminares (`0.6.0rc1`) y el helper del plan las rechaza. La tabla de mínimos por backend es de noviembre (ver cada plan). Siguen sin comillas los mensajes de Chronos, Moirai, TabICL, TS-ICL y Nori, y el de TiRex-2 | |
| 3.5 (X-6; MOI-V1) | `stacklevel` dinámico en `_warn_if_non_commercial` y `_resolve_torch_device`, trasladando antes el helper a `utils` | hecha en parte | El traslado (paso 1) está hecho: `_find_stack_level` y `_first_frame_outside_skforecast` están en `skforecast/utils/_warnings.py`. Quedan los pasos 2 y 3: `_warn_if_non_commercial` sigue con `stacklevel=3` (`_utils.py:465`) y `_resolve_torch_device`, con `stacklevel: int = 2` (`_utils.py:824`). Hay más valores fijos que en la revisión: TimeH2O (5 y 6) y ci-proto (6) | Solapa con MAINT-warnings-stacklevel, que propone lo mismo para todo el paquete y ya remite aquí para foundation. Candidata a salir del plan hacia esa fila (el propio plan ofrece sacarla a un PR aparte) |
| 3.6 (X-8) | Separar en los textos comunes "no recibe la exog de otras series" de "la salida es idéntica a predecirla sola" | vigente | La frase sigue en el docstring de `FoundationModel.predict` (`_foundation_model.py:1175`), en `tools/ai/llms-base.txt:542` y en `skills/foundation-forecasting/SKILL.md:140`. Sin comprobar: si los 5 adaptadores nuevos cumplen la garantía (la revisión midió 4 backends que no) | |
| 3.7 | Reparto del resto de hallazgos transversales entre los planes | vigente con cambios | X-5 (timestamps sin `pd.Timedelta(days=n)`) tiene además fila propia | Solapa con MAINT-numpy-timedelta-warning (X-5; ya anotado en esa fila) |

Otras referencias desfasadas del plan 02:

- La tabla "Repos del Hub que entran en la tabla de ids no soportados" (sección 1) y los ids
  "que sí deben seguir resolviendo" son del 2026-11-06.
- La sección 3.5 explica cómo trasladar `_stacklevel_user_code` desde
  `model_selection/_utils.py`: ese helper ya no existe con ese nombre.
- Los criterios de aceptación citan `git diff origin/0.27.x -- skforecast/foundation/_adapters.py`
  y un test `test_stacklevel_user_code.py` por crear.
- El plan dice que no edita el código propio de ningún adaptador. Sigue siendo cierto, pero
  BUG-04 (roadmap, cadena C3) se aplazó "con la revisión de los adaptadores" porque cambia el
  contrato de todos: ese vínculo es con el plan 03 (TSI-P1), no con el 02, y depende de que
  TSI-P1 conserve un atributo nuevo (ver el plan 03).

## 3. Plan 03: TS-ICL

> **Revisado a fondo el 2026-12-09 y hecho en #1589**: la referencia es `03_tsicl.md`, borrado
> (`git show v0.28.0:dev/foundation_adapters_review/03_tsicl.md`). Qué salió al repetir la evidencia con `tsicl` 0.3.0:
>
> - TSI-P1 (D29): retirada. Con 0.3.0, una serie junto a otra más corta da lo mismo que
>   sola, y el efecto de un NaN en la exog de otra serie no se reproduce (la issue upstream
>   #8 sigue abierta, así que no se da por corregido en todos los casos). No hace falta ni
>   el atributo nuevo ni `max_series_per_call=1`.
> - TSI-P2 (D30): depende del checkpoint. El v1 sigue ignorando las covariables solo de
>   pasado y el v2 las usa. Queda ligada a D34.
> - TSI-P3 (D31): retirada. El backend compara los niveles con tolerancia: 0 rechazados.
> - TSI-P4 (D32): la 0.3.0 incluye el arreglo del rollout (700 y 1344 pasos, con y sin
>   exog). La propuesta pasa a ser exigir `tsicl>=0.3.0`.
> - TSI-P5: cambia de sentido. La 0.3.0 ejecuta en MPS (experimental) lo que antes pasaba a
>   CPU, así que la propuesta es que `device="auto"` no elija MPS (D37).
> - TSI-P6 (D33): límite comprobado, 4096 con el v1 y 8192 con el v2.
> - Checkpoint: es D34 (recomendación: v2, como upstream).
> - Dos hallazgos que el triaje no preveía: la precisión se decide según haya CUDA en la
>   máquina y no según el dispositivo de la llamada (D35), y `forecast` posprocesa los
>   pronósticos por defecto con `tta="lite"` (D36).
>
> Lo que sigue es el texto del triaje, sin actualizar.

Es el plan más afectado. `tsicl` 0.3.0 cambia el checkpoint por defecto y varias de las
premisas, y el diseño de TSI-P1 es anterior a `max_series_per_call`. Casi todo queda en
"volver a probar": la revisión a fondo de este plan empieza por repetir la evidencia con
0.3.0.

Lo que se sabe de `tsicl` 0.3.0 sin ejecutarlo (notas de la versión en
`EDF-Lab/ts-icl`, metadatos de PyPI y estado de las issues el 2026-12-09):

- Carga por defecto un checkpoint nuevo, `tsicl-v2.ckpt`, que lee hasta 8192 pasos de
  contexto (el v1, 4096). El adaptador pasa siempre `checkpoint_version="tsicl-v1.ckpt"`
  (`_tsicl.py:160` y `:404`), así que sigue en el v1.
- Inferencia "fast" por defecto: bf16 en GPU, lotes por presupuesto de tokens y series
  agrupadas por longitud.
- `device="mps"` experimental (PR upstream #30).
- Dependencias nuevas: `aeon` y `numba>=0.63.1`; las notas dicen que numba limita numpy a
  2.3. Siguen `requires_python >=3.12` y `torch>=2.5.1,<2.10`.
- La 0.3.0 se publicó después de fusionar el PR #1 (arreglo del rollout, 2026-07-17), así
  que debería incluirlo [inferido, no ejecutado].
- Siguen abiertas las issues #3, #5, #7, #8, #9, #10 y #19 a #23, y los PR #2, #4 y #6. Hay
  PR nuevos abiertos para la máscara de covariables (#24, #29). Ninguna issue trata la
  comparación exacta de los niveles de cuantil (títulos #1 a #36).

| Id | Qué propone | Triaje | Qué lo demuestra o qué falta | Roadmap |
|---|---|---|---|---|
| TSI-P1 (D29) | Atributo nuevo del contrato (`requires_single_series_with_exog`) para que cada serie con exog vaya en su propia llamada | vigente con cambios, y volver a probar | El defecto sigue sin tratar en skforecast (`TSICLAdapter` no parte nada). Dos cosas cambian el diseño: (1) ya existe `max_series_per_call` (`_adapter_base.py`, `_foundation_model.py:1334`), que parte los grupos en `FoundationModel`; con valor 1, como ci-proto, da una serie por llamada sin atributo nuevo, a cambio de separar también las series sin exog. El plan tiene que comparar esa opción con el atributo nuevo. (2) La 0.3.0 agrupa las series por longitud y upstream sigue con #8 y #10 abiertas: repetir E3 y E4 (`check_covariates_rollout.py`) y V4 y V5 | Solapa con BUG-04 solo si se conserva el atributo nuevo (los dos cambian `_required_class_attributes`; cadena C3) |
| TSI-P2 (D30) | `supports_past_only_covariates = False` en `TSICLAdapter` | vigente con cambios, y volver a probar | Sigue en `True` (`_tsicl.py:142`). El texto del plan es falso desde #1479: con `False` las columnas solo de pasado ya no "se siguen reenviando al backend", `FoundationModel` las quita (`_foundation_model.py:1294`). Con 0.2.1 las predicciones no cambiaban; con el caso mixto tampoco. Las issues #3 y #5 siguen abiertas, así que la premisa probablemente se mantiene: repetir E1 y E2 con 0.3.0 | |
| TSI-P3 (D31) | Traducir los niveles de cuantil a un `Decimal` exacto de la rejilla y validar la rejilla en el adaptador | volver a probar | El adaptador sigue delegando la validación en la librería (`_tsicl.py:139`). Repetir `check_quantile_grid.py` con 0.3.0: si el backend ya no compara floats de forma exacta, la traducción sobra | |
| TSI-P4 (D32) | `ValueError` claro con `steps > 672` y exog futura (o múltiplos de 672) con `tsicl <= 0.2.1` | volver a probar | El adaptador no tiene esa guarda. Si la 0.3.0 incluye el arreglo del rollout, toca la opción (b) de D32 (subir el mínimo) en lugar de la guarda. Repetir E5. El límite de 672 puede ser otro con el checkpoint v2 | |
| TSI-P5 | Aviso de caída a CPU cuando se pide MPS | volver a probar, probablemente obsoleta | El adaptador no pasa `mps_fallback_message` (`_tsicl.py:351`). La 0.3.0 admite `device="mps"` de forma experimental: comprobar qué hace `_get_device` antes de añadir un aviso que diría lo contrario | |
| TSI-P6 (D33) | Documentar y avisar que `context_length > 4096` se recorta | volver a probar | El adaptador solo valida entero positivo. El límite depende ahora del checkpoint: 4096 con el v1, 8192 con el v2 | |
| TSI-P7 | Documentar Python >=3.12, torch <2.10 y corregir las afirmaciones de TSI-F17 | vigente con cambios | Los requisitos de Python y torch siguen en la 0.3.0; hay que añadir `numba` y el tope de numpy, y con Python >=3.11 en skforecast solo queda fuera la 3.11. El resto de textos depende de repetir P1 a P6 | |
| TSI-P8 | `FakeTSICL` fiel al backend, tests de P1 a P6 e invariantes en el smoke | vigente con cambios | El fake está en `fixtures_tsicl.py`. Su contenido depende del diseño de TSI-P1 y de lo que devuelva la 0.3.0 (issue #19 abierta) | |
| (nuevo, sin id) | Qué checkpoint usa el adaptador | sin plan | La 0.3.0 carga `tsicl-v2.ckpt` por defecto y el adaptador fija `tsicl-v1.ckpt`. Seguir en el v1, pasar al v2 (cambia las predicciones y el contexto máximo) o documentarlo es una decisión que el plan no tiene. Añadirla en la revisión a fondo | Roza FOUND-finetune-small (`model_path` en TS-ICL), sin solaparse |

Otras referencias desfasadas del plan 03:

- La sección 1 (versiones, requisitos, issues upstream, línea base del CI) describe 0.2.1.
- TSI-P1 pide declarar el atributo "en los 10 adaptadores" y cita `_REQUIRED_CLASS_ATTRIBUTES`.
- TSI-P4 dice leer la versión "como `TimesFM3Adapter._load_model`": hoy hay tres ejemplos
  más (ver 3.4 del plan 02).
- La nota de versión propuesta va a la sección 0.27.0.
- La fila FOUND-plan-03 del roadmap ya avisa de que TSI-P2 hay que reescribirlo.

## 4. Plan 04: TimesFM 2.5 y TimesFM 3

`timesfm` sigue en 3.0.2 y el código de los dos adaptadores casi no cambió (nombres en
minúsculas, `max_series_per_call` y una línea de `_to_covariate_array`). Ninguna propuesta
está hecha y ninguna hay que volver a probar por el backend. Reescritura: poca, salvo 3.1 y
3.3, que dependen de cómo quede D-VER.

| Id | Qué propone | Triaje | Qué lo demuestra o qué falta | Roadmap |
|---|---|---|---|---|
| T25-P5 (3.1, con TV-1) | `_import_timesfm` como entrada única: `ImportError`, `TypeError` de `paper_url`, versión y sonda | vigente con cambios | `_import_timesfm` sigue igual (`_timesfm.py:25`). Sus pasos condicionados a D-VER describen un helper común que no existe, mientras cuatro adaptadores comprueban la versión por su cuenta (ver 3.4 del plan 02) | |
| TFM3-P1 (3.2) | Sustituir el bloque `hasattr` de `TimesFM3Adapter._load_model` por el helper con sonda | vigente | `_timesfm.py:1128`, sin cambios. `T0Adapter` da un texto de referencia para la sonda de torch (`_t0.py:451`) | |
| T25-P1 (3.3; D8) | `timesfm[torch]>=3.0` para TimesFM 2.5, `ImportError` con versiones anteriores y quitar `_TimesFMCompat` | vigente con cambios | `backend_package` sin cota (`_timesfm.py:189`, `adapters.toml`); `_TimesFMCompat` sigue (`_timesfm.py:465`). Misma dependencia de D-VER que 3.1 | |
| T25-P2 (3.4) | "media" por "mediana (cuantil 0.5)" en el docstring, el comentario de `predict` y los docs | hecha en parte | #1598 corrigió el docstring, la celda 11 de la guía y `adapter-timesfm25.md`. Queda el comentario de `TimesFM25Adapter.predict` ("idx 0 = mean") | |
| T25-P4 (3.5) | Rechazar `max_context`, `max_horizon` y `return_backcast` en `forecast_config_kwargs` | vigente con cambios | No hay validación (`_timesfm.py:243`, `:301`). El patrón que imita se llama `_reserved_predict_kwargs` | Solapa con FOUND-adapter-helpers (candidato 2, hecho): la propuesta usa `_validate_reserved_kwargs`, en `foundation/_utils.py` |
| T25-P6 (3.6) | Smoke con horizonte >128 y fake fiel | vigente con cambios | El fake (`fixtures_timesfm.py:8`) y `STEPS = 12` del smoke siguen igual. El test de orden de cuantiles coincide con el de la sección 3.6 del plan 10 | Solapa con FOUND-ci-ideas (invariantes genéricas del smoke) |
| T25-P7 (3.7; D10) | No implementar XReg y matizar los docs | vigente | `allow_exog = False` (`_timesfm.py:178`); faltan los textos | |
| T25-P3 (3.8; D9) | Ids `-flax` y `-transformers` de TimesFM 2.5 (se implementa en 02) | hecha | #1600 (3.2 del plan 02): los dos ids dan `ValueError` con el motivo. D9 (estrechar el prefijo) sigue abierta y no cambia la tabla, que se consulta antes que los prefijos | |
| T25-P8 (3.9) | `torch_compile=False` explícito y documentar `per_core_batch_size`, dispositivo y el límite de 16384 | vigente | `from_pretrained(self.model_id)` sin kwargs (`_timesfm.py:470`). Sin comprobar: si el `config.json` del Hub sigue con `torch_compile: false` | |
| TV-3 (en 3.9) | Aviso cuando un modelo precompilado tiene `max_context < context_length` | vigente | `_timesfm.py:507` solo compara `max_horizon`. El aviso nuevo puede usar `_find_stack_level` | |
| TV-2 (en 02) | Contexto recortado todo NaN | vigente | Es 3.1 del plan 02. Con numpy >=2.0 siguen las dos ramas: ceros con numpy 2.0 y 2.1, `ValueError` desde 2.2. La evidencia con numpy 1.26.4 ya no aplica | |
| TFM3-P2 (3.10; D6) | Corregir el docstring de `padding_mode` (a) y hacerlo configurable (c) | vigente | La frase falsa sigue (`_timesfm.py:912`); `padding_mode` sigue reservado (`:670`) | |
| TFM3-P3 (3.11) | Quitar la afirmación de invariancia del lote y añadir el matiz de `per_core_batch_size` | vigente con cambios | La frase sigue en `adapter-parameters.md:93`. Hay una alternativa que no existía: `max_series_per_call`, que con valor 1 haría la predicción independiente del lote, a costa de una llamada por serie. El plan debe citarla | |
| TFM3-P4 (3.12; D7) | Opciones de carga de TimesFM 3: nada por ahora | vigente | `_timesfm.py:1171` solo pasa `device`. Precedente nuevo: `CIprotoAdapter` expone `revision` propio (`_ciproto.py:249`), lo que pesa en la decisión "común o por adaptador" | |
| TFM3-P5 (3.13) | "non-commercial and non-production" y "15,360" exacto | vigente con cambios | "roughly 15,360" sigue (`_timesfm.py:538`). Las frases de licencia de `SKILL.md` y `llms-base.txt` se reescribieron al añadir adaptadores: hay que encajar el texto en las nuevas | |

Otras referencias desfasadas del plan 04: `test_get_model_info.py` (la línea de TimesFM 2.5
es la 199); el bloque "Before upgrading" de la nota de versión ya no tiene la sublista que
cita el plan; los PR upstream (#486, #487, #531, #549, #550, #552) y los shas del Hub no
se han vuelto a consultar; las comparaciones "maxdiff 0.0" de la sección 4 se midieron con
pandas 2.3.3 y hoy el entorno llevaría pandas 3.

## 5. Plan 05: Chronos-2

`ChronosAdapter` casi no cambió, así que ninguna propuesta está hecha ni obsoleta. Lo que
cambia es el backend: `chronos-forecasting` 3.0.0. Reescritura: media (mínimo de versión,
un hallazgo nuevo y toda la evidencia del backend real por repetir).

Lo que se sabe de 3.0.0 sin ejecutarlo (PyPI, notas de la versión y comparación de los
tags `v2.3.2` y `v3.0.0` en GitHub):

- Exige `torch>=2.7` (antes 2.2) y `transformers>=5.0` (antes `>=4.41`).
- Las notas solo anuncian Chronos-3 (`amazon/chronos-3-*`, con `Chronos3Pipeline`).
  `ChronosAdapter` solo sirve `amazon/chronos-2` y `autogluon/chronos-2`: Chronos-3 tiene
  adaptador y fila propios (`Chronos3Adapter`, FOUND-chronos3, hecho en #1613) y el plan no lo trata.
- En Chronos-2 no cambian las firmas de `predict` ni de `predict_quantiles`, ni
  `_stack_covariate`, ni la formación de lotes.
- `BaseChronosPipeline.from_pretrained` ya no traduce `torch_dtype` a `dtype`. El
  adaptador sigue enviando `torch_dtype` cuando el usuario lo pasa (`_chronos.py:398`), así
  que ahora llega tal cual a transformers 5. Probado el 2026-12-15 con transformers 5.27.0:
  lo acepta (Chronos-2 y Chronos-3 cargan en el dtype pedido, también a través del
  adaptador) y solo escribe en su log que `torch_dtype` está obsoleto. El smoke del CI no
  pasa `torch_dtype`.
- La issue upstream #544 (contexto todo NaN) sigue abierta.

| Id | Qué propone | Triaje | Qué lo demuestra o qué falta | Roadmap |
|---|---|---|---|---|
| CHR-P1 (D11) | Contexto todo NaN: nada en el adaptador, se implementa en 02 | vigente | Es 3.1 del plan 02. Repetir `all_nan_context.py` con 3.0.0 solo cambia el texto de la nota de versión | |
| CHR-P2 (D12) | Declarar el mínimo en `backend_package`, entrecomillar el `ImportError` y quitar ">=2.0" | vigente con cambios, y volver a probar | Sin mínimo (`_chronos.py:143`, `adapters.toml`); el mensaje del `ImportError` (sin ">=2.0" y con el comando entre comillas) y la llamada al helper de versión se hacen en FOUND-chronos3. Cambian tres cosas: el helper común de 02 no existe; el valor del mínimo se eligió con 2.3.2 como última (ver D12); y una instalación nueva recibe ya la 3.0.0, no la 2.3.x | Roza FOUND-finetune-small (mismo `_load_pipeline`) |
| CHR-P3 | `cross_learning` como kwarg obligatorio del contrato de `Chronos2Pipeline.predict` | vigente | `contracts.py:35` lo tiene solo como `weak_kwargs`. En el código de `v3.0.0`, `predict` declara `cross_learning: bool = False` | |
| CHR-P4 (D13) | Enviar un `pd.Categorical` como categórico aunque sus categorías sean números | volver a probar | El adaptador no lo hace (`_chronos.py:403`). `_stack_covariate` no cambió en 3.0.0, pero las diferencias medidas son de 2.3.2: repetir el caso C de `compare_direct.py` y el backtest. Hay precedente nuevo: Timestral, ci-proto y ChakraTS ya tratan así una categórica de números, y un `Categorical` de booleanos lo mandan por la rama numérica, al revés que el fragmento del plan | Roza #1596 (antes BUG-found-bool-exog-nan): `align_exog_dtypes` clasifica una `category` por el tipo de sus categorías al comprobar que una exog es numérica en el histórico y en el futuro. Al repetir la prueba, incluir una `category` de números frente a una columna numérica y decidir si esa regla se mantiene |
| CHR-P5 | Documentar que el cross-learning depende de `batch_size` | vigente | Docstrings sin cambiar (`_chronos.py:48`, `:188`). #1459 no le afecta: `max_series_per_call = None` en Chronos | |
| CHR-P6 (D14) | `device_map="auto"`: documentar lo que hace accelerate (a) o resolverlo con `_resolve_torch_device` (b) | vigente con cambios | "CUDA > MPS > CPU" sigue en el docstring (`_chronos.py:41`). `_resolve_torch_device` lo usan ya 8 módulos de adaptador, lo que refuerza (b). Lo que el plan dice de accelerate se leyó en su código y nunca se ejecutó con GPU | |
| CHR-P7 (con CHR-V3) | Textos de Chronos-2 en la guía, docstrings, skills y `llms-base.txt` | vigente | #1480 no tocó ninguno. El comando de instalación depende de D12 | |
| CHR-P8 | Tests nuevos y `ValueError` para los `predict_kwargs` que gestiona el adaptador | vigente con cambios | Sigue sin validación (`_chronos.py:195`, `:246`, `:351`). El patrón (`_reserved_predict_kwargs` y `_validate_reserved_kwargs`) lo usan ya 5 adaptadores | Solapa con FOUND-adapter-helpers (candidato 2, hecho): la propuesta usa `_validate_reserved_kwargs`, en `foundation/_utils.py` |
| (nuevo, sin id) | `torch_dtype` con `chronos-forecasting` 3.0.0 | probado el 2026-12-15, no falla | Ver arriba. CHR-F15 ("acepta los dos nombres, sin impacto") sigue valiendo mientras transformers acepte `torch_dtype` | No necesita fila propia |
| (nuevo, sin id) | Chronos-3 | fila propia | Es una funcionalidad, no una alineación: adaptador propio, `Chronos3Adapter` | FOUND-chronos3 (hecho, #1613) |

Otras referencias desfasadas del plan 05: la sección 1 y "Antes de empezar" solo prevén
"2.3.x o 2.4", no una versión mayor; los "2 commits sin publicar" ya están en 3.0.0; el
entorno "old" (2.1.0 y 2.2.0) necesita transformers <5, incompatible con el de 3.0.0;
"no reejecutar la guía, lo hace 10" es hoy FOUND-plan-10-rerun.

## 6. Plan 06: Moirai-2

`uni2ts` sigue en 2.0.0. Solo MOI-P1 está hecha en parte, por #1500. Reescritura: media
(MOI-P1 con D15, y MOI-P6 con MOI-V1).

| Id | Qué propone | Triaje | Qué lo demuestra o qué falta | Roadmap |
|---|---|---|---|---|
| MOI-P1 (D15) | `uni2ts>=2.0`, `ImportError` que distinga tres casos y documentar la instalación | hecha en parte | #1500 reescribió el mensaje (`_moirai.py:367`) y toda la documentación de instalación con otra receta: `pip install uni2ts "pandas>=2.3"` y después `"numpy>=2" "scipy>=1.13"`, porque `uni2ts` fija `numpy~=1.26` y skforecast exige numpy 2 (`adapters.toml`: `overrides = ["numpy>=2", "scipy>=1.13"]`). Queda: el mínimo `>=2.0` (`_moirai.py:148` sigue en `"uni2ts"`), el mensaje con casos (con `uni2ts` 1.1.1 instalado sigue diciendo "is required") y decir que solo funciona en Python 3.11 y 3.12. La plantilla de mensaje del plan parte del texto antiguo | |
| MOI-P2 | `set_params(context_length=...)` o `device=...` no recargan los pesos y conservan el módulo inyectado | hecha en parte | #1601 separó el reinicio: `context_length` conserva el módulo y rehace solo el envoltorio (`_forecast_obj`); `model_id` y `device` lo siguen descartando, `device` porque mover el envoltorio mueve el módulo, que puede estar compartido con otros estimadores | FOUND-moirai-context-length, hecha en #1601 (sección 13 del roadmap) |
| MOI-P3 | `ValueError` si la rejilla de cuantiles del checkpoint difiere de la soportada | vigente | Sin guarda en `_ensure_forecast_obj` (`_moirai.py:398`) | |
| MOI-P4 (con MOI-V2) | Correcciones de texto: solo R-small, contexto sin tope duro, licencia en la guía | vigente | `_moirai.py:30` sigue con `R-{small,base,large}`; la guía sigue con `2048` como contexto máximo | |
| MOI-P5 (D11) | Contexto todo NaN (se implementa en 02) | vigente | Es 3.1 del plan 02 | |
| MOI-P6 y MOI-V1 | `stacklevel` del aviso MPS y del `LicenseWarning` | vigente con cambios | `stacklevel = 7` sigue (`_moirai.py:420`), y `stacklevel=3` en `_warn_if_non_commercial` (`_utils.py:465`). El helper que el plan dice crear ya existe (`_find_stack_level`). La salida guardada de la guía muestra `Location : skforecast/foundation/_adapters.py:2086`, un fichero que ya no existe | Solapa con MAINT-warnings-stacklevel |
| MOI-P7 (D16) | Mantener `allow_exog=False` | vigente | `_moirai.py:137`. La issue upstream #224 sigue abierta | |

Volver a probar, aunque el backend no cambió: los scripts de equivalencia
(`compare_direct.py`, `set_params_reload.py`) se midieron con numpy 1.26.4 y el entorno
real lleva hoy numpy 2; `evidence/moirai/overrides.txt` solo tiene `scipy>=1.12`; y falta
saber qué hace la receta actual en Python 3.13 y 3.14.

Añadida el 2026-12-17 desde la entrada de #1600 en el roadmap (propuesta, por valorar; afecta
a todos los adaptadores de niveles fijos, no solo a Moirai-2): subir a 1e-6 la tolerancia de
`_validate_supported_quantiles` y de la búsqueda de cuantiles de Moirai-2, para aceptar un
`float` con valor de `float32` (`array.tolist()`), que hoy rechazan (medido en 5 backends).

## 7. Plan 07: TabICL

`tabicl` 2.2.1 no toca `src/tabicl/forecast` (los ficheros son idénticos en los tags
`v2.2.0` y `v2.2.1`), así que ninguna premisa sobre el backend cambió, y el adaptador
tampoco. Ninguna propuesta está hecha. Reescritura: poca, salvo TAB-P1, TAB-P3 y TPF-P5.

| Id | Qué propone | Triaje | Qué lo demuestra o qué falta | Roadmap |
|---|---|---|---|---|
| TAB-P1 | Helper común en `_utils.py` que oculta la barra de tqdm y reemite los avisos del backend que hoy tapa `redirect_stderr` | vigente con cambios | El bloque sigue (`_tabicl.py:419`) y el helper no existe. Desde #1467 hay código parecido en `skforecast/utils/_warnings.py` (`_reemit_worker_warnings`, que reemite con `warn_explicit` pasando el módulo): el esbozo del plan debe alinearse con él o reutilizarlo. Tras #1585, `import contextlib` e `import io` son de cada módulo y hay que quitarlos de `_tabicl.py` (el plan dice que se quedan) | BUG-06 (#1598, hecho) cambió ese `predict`: con cuantiles devuelve `target` primero. El bloque de `redirect_stderr` no cambió |
| TPF-P5 en TabICL (X-5) | `_get_future_timestamps` sin `pd.Timedelta(days=n)`, con un helper común | vigente con cambios | `_tabicl.py:538` sigue igual. El aviso de numpy solo sale con pandas 2.3, no con pandas 3: el motivo, el criterio `-W error::DeprecationWarning` (solo discrimina con pandas 2) y la nota de versión hay que reescribirlos | Solapa con MAINT-numpy-timedelta-warning, que es este mismo cambio para TabICL y TabPFN y puede ir antes: si va, la propuesta sale de 07 y de 08 |
| TAB-P2 (D-Q) | Niveles de cuantil a `float` | hecha | #1600 (3.3 del plan 02): `FoundationModel` los convierte antes de llamar al adaptador. `tabicl` sigue exigiendo `isinstance(q, float)` (`_engine.py:111`, igual en 2.2.1) | |
| TAB-P3 (D20) | Mínimo en `backend_package`, comillas en el `ImportError` y comprobación de versión en ejecución | vigente con cambios | Sin mínimo (`_tabicl.py:165`) y sin comillas (`:466`). Depende de cómo quede D-VER. `llms-base.txt:465` y `SKILL.md:297` ya listan mínimos por paquete: con D20 hay que añadir ahí el de tabicl (el plan decía no tocar esa línea) | |
| TAB-P4 (D21) | Documentar que `model_id` solo elige el adaptador | vigente | El docstring sigue diciendo "HuggingFace model ID" (`_tabicl.py:30`) | |
| TAB-P5 (con TAB-V2) | Textos de docstrings, guía, skill y `llms-base.txt` | vigente con cambios | Ninguno corregido. El aviso de `"fourier"` debe decir 2.2.0 y 2.2.1 (la issue upstream #172 y el PR #174 siguen abiertos). La descripción de `supported_quantiles` es un texto repetido en los 14 adaptadores: decidir si solo cambia la de TabICL | |
| TAB-P6 | `FakeTabICLForecaster` fiel al backend | vigente | `fixtures_tabicl.py:8`: no valida tipos ni emite avisos | BUG-06 (#1598, hecho) cambió este fake: `target` sigue a `point_estimate`. #1600 le hizo rechazar los niveles que no son una lista de `float`, como el backend. Quedan los demás tipos y los avisos |
| TAB-V1 | Documentar que `context_length` cuenta filas, NaN incluidos | vigente | El recorte sigue en `_foundation_model.py:649` | |

Otras referencias desfasadas del plan 07: "tabicl 2.2.0 es la última" y los "2 commits sin
publicar" (ya están en 2.2.1; la comprobación es ahora `git log v2.2.1..origin/main`);
el tercer punto de TAB-F9, porque desde #1479 `FoundationModel` quita las columnas solo de
pasado antes de llamar a TabICL; toda la evidencia es con pandas 2.3.3, y con pandas 3 solo
hay el smoke del CI (conviene repetir `verify_tabicl.py` y `stderr_redirect_check.py`).

## 8. Plan 08: TabPFN-TS

`tabpfn-time-series` sigue en 1.4.0 y declara `tabpfn>=9.2.0` sin tope, así que una
instalación nueva recibe `tabpfn` 10.3.0, que cambia las predicciones del regresor
(normalización del objetivo en 10.0.0, arreglo de `safepower` en 10.3.0, según su
CHANGELOG). El adaptador no cambió. TPF-P4 está hecha. Reescritura: media.

| Id | Qué propone | Triaje | Qué lo demuestra o qué falta | Roadmap |
|---|---|---|---|---|
| TPF-P1 | Usar el helper de 07 en lugar de `redirect_stderr` | vigente con cambios | Igual que TAB-P1 (`_tabpfn.py:458`). El aviso de CPU de `tabpfn-time-series` sale al construir el pipeline, fuera de la redirección, así que esta propuesta no cambia su visibilidad | BUG-06 (#1598, hecho) cambió ese `predict`: con cuantiles devuelve `target` primero. El bloque de `redirect_stderr` no cambió |
| TPF-P3 | Docstrings de `temporal_features` y de la versión fijada | vigente | `_tabpfn.py:28` y `:130` ("pinned by tabpfn-time-series 1.3") | |
| TPF-P5 (X-5) | `_get_future_timestamps` sin `pd.Timedelta(days=n)` | vigente con cambios | `_tabpfn.py:587`. Igual que en el plan 07. Para TabPFN el caso real sigue siendo pandas 2: `gluonts` exige `pandas<3` y el job del CI resuelve pandas 2.3.3 | Solapa con MAINT-numpy-timedelta-warning |
| TPF-P9 | `FakeTabPFNTSPipeline` con `**kwargs` y tests de `_load_model`; opcional, comprobación con el checkpoint público v2 | vigente; la parte opcional, volver a probar | El fake sigue con firma fija (`fixtures_tabpfn.py:23`). Los valores de `real_weights_v2_check.py` son de `tabpfn` 9.2.0 y no valen con 10.3.0 | BUG-06 (#1598, hecho) cambió este fake: `target` sigue a `tabpfn_output_selection`. Queda el `**kwargs` |
| TPF-P2 (D17) | Opciones de `TabPFNTSPipeline` (`compile`, `num_workers_per_gpu`, `max_featurize_rows`) | vigente con cambios | `_load_model` sigue con los kwargs fijos (`_tabpfn.py:511`). "No verificable sin GPU" ya no vale: hay una máquina con CUDA, y `compile` se puede probar, con `tabpfn` 10.3.0 | |
| TPF-P6 (D18) | `supports_categorical_covariates` | volver a probar | Sigue en `False` (`_tabpfn.py:177`). El motivo de aplazarla (no había `TABPFN_TOKEN`) ya no existe. `tabpfn` 10.3.0 cambia la limpieza de las columnas categóricas | |
| TPF-P8 (D19) | Mínimo `tabpfn-time-series>=1.4` | vigente con cambios | Sigue en `>=1.3` (`_tabpfn.py:186`, `adapters.toml`, guía). Depende de D-VER para la comprobación en ejecución. Con la opción (A), `>=1.3`, habría que probar 1.3.0 con `tabpfn` 10, que nadie ha probado | |
| TPF-P4 | Reejecutar las celdas de TabPFN-TS de la guía con `TABPFN_TOKEN` | hecha | #1480 (`50564903a`): la celda 79 imprime `True` y la 82 muestra el `LicenseWarning` de TabPFN-3.5. Se ejecutó con `tabpfn` 9.2.0, dos días antes de la 10.0.0 | |
| TPF-P7 | Cachear `~/.cache/tabpfn` en el CI de compatibilidad (se implementa en 10) | vigente con cambios | Ver 3.5 del plan 10: el paso de caché tiene ahora un criterio de licencias que hay que aplicar a TabPFN-3.5 | |

Otras referencias desfasadas del plan 08: "skforecast fija `pandas<3`" (TPF-F14); la
línea base (smoke 7, `tabpfn` 10.3.0, `tabpfn-client` 0.11.4); el smoke del CI muestra un
`DeprecationWarning` nuevo (`tabpfn.model.loading` pasa a `tabpfn.model_loading`), sin
identificar quién lo dispara; las citas al código de `tabpfn` 9.2.0 (`_download_model`,
`ensure_license_accepted`) no se han vuelto a leer en 10.3.0.

## 9. Plan 09: Nori

> **Revisado a fondo el 2026-12-30 y hecho en #1650**: la referencia es `09_nori.md`. Esta sección
> queda como registro de lo que había que comprobar.

El código de `NoriAdapter` apenas cambió (#1479 y la conversión de nullable a NaN). Lo que
cambia viene de fuera: el 2026-11-24 `Synthefy/Nori-1-5` se volvió a subir al Hub (sha
`67cfc16`, antes `79afc5a`) y su `config.json` declara ahora
`min_synthefy_nori_version` 0.24.0 (antes 0.22.0). El backend descarga siempre `main`, así
que el mínimo `>=0.22` del plan ya no sirve para ese checkpoint. El CI solo prueba
`Synthefy/Nori` (6M): nadie ha probado Nori-1-5 con los pesos nuevos a través del
adaptador. Reescritura: media.

| Id | Qué propone | Triaje | Qué lo demuestra o qué falta | Roadmap |
|---|---|---|---|---|
| NORI-P1 (D-REG) | Rechazar `Synthefy/Nori-Causal` (se implementa en 02) | hecha | #1600 (3.2 del plan 02): da `ValueError` con el motivo | |
| NORI-P2 (D23) | Quitar solo las filas con el objetivo NaN y pasar al backend las covariables NaN | volver a probar | El filtro sigue (`_nori.py:455`). #1479 no le afecta. Desde `f63af2985` las columnas nullable con `pd.NA` llegan como NaN. Repetir la sección D de `verify_nori.py` con 0.24.0 y con el Nori-1-5 nuevo. El script `evidence/nori/patch_keep_nan_covariates.py` llama a `_known_future_columns`, que ya no existe: falla. La guía de series heterogéneas también describe el descarte de filas | |
| NORI-P3 (D24; con NORI-V1 y V2) | `synthefy-nori>=0.22`, comillas en el `ImportError` y comprobación en ejecución | vigente con cambios, y volver a probar | Sin mínimo (`_nori.py:173`) y sin comillas (`:508`). El valor 0.22 está desfasado para Nori-1-5 (ver D24). "El único patrón de comprobación en ejecución es `TimesFM3Adapter`" ya es falso | |
| NORI-P4 | Documentar Nori-1-5, `'mode'` igual a `'median'`, el texto de NaN y los enlaces | vigente con cambios | Nada hecho: ningún fichero fuera de `dev/` menciona `Nori-1-5`. La nota del mínimo cambia (0.24) y falta en la lista del plan la guía de series heterogéneas | BUG-06 (#1598, hecho) documentó que `'mode'` da lo mismo que `'median'` con los checkpoints de cabeza de cuantiles y que ninguno es el cuantil 0.5 exacto (`NoriAdapter` y `adapter-nori.md`) |
| NORI-P5 | Quitar la ordenación y el deduplicado de cuantiles y la rama de torch | volver a probar | El código sigue (`_nori.py:413`, `:468`, `:521`). Riesgo bajo: los commits de 0.23.0 a 0.24.0 inspeccionados no tocan `api.py`. Repetir `compare_direct.py` con 0.24.0 | Sin conflicto con BUG-06 (#1598, hecho): no cambió `NoriAdapter.predict`; el punto sale de una segunda llamada desde `FoundationModel` |
| NORI-P6 (D25) | Covariables categóricas nativas (pospuesta) | volver a probar | `supports_categorical_covariates = False` (`_nori.py:164`). El preprocesado vive en el paquete `synthefy`, que pasó de 8 a 10, y la revisión usó pandas 2.3.3: falta pandas 3 | |
| NORI-P7 (D26) | Segunda entrada de CI para Nori-1-5 (se implementa en 10) | vigente con cambios | `adapters.toml` solo tiene `[nori]`. Es más urgente que en la revisión, por el cambio de pesos sin cobertura, y el `backend_package` propuesto para `[nori15]` hay que cambiarlo | |
| NORI-P8 | Alinear `FakeNoriRegressor` con el backend | vigente | `fixtures_nori.py:30`: acepta NaN | BUG-06 (#1598, hecho) cambió este fake: `mode` devuelve la mediana y registra las llamadas. Queda el rechazo de NaN |
| NORI-P9 (D27) | Delegar la featurización en `NoriTSForecaster` (pospuesta) | vigente con cambios | #1479 borró `_known_future_columns`, uno de los cuatro helpers que la propuesta quería quitar. Los otros tres siguen (`_featurize`, `_to_float_array`, `_timestamps`), así que la propuesta y D27 siguen en pie. La fila FOUND-plan-09 del roadmap decía que ya no aplicaba: se ha corregido | |
| NORI-P10 (D28) | Cambiar el checkpoint por defecto a Nori-1-5 (pospuesta) | vigente | `representative_model_id = "Synthefy/Nori"` (`_nori.py:174`) | |

Lo que se sabe de `synthefy-nori` 0.23.1 y 0.24.0 sin ejecutarlo (PyPI, notas de las
versiones y commits): la 0.23.1 solo acepta `synthefy` 9; la 0.24.0 carga los checkpoints
de la receta nueva y, según sus notas, las versiones anteriores fallan con `TypeError`
ante esos pesos; `synthefy<11,>=7` (antes `<9`). La issue upstream #194 (`nori_ts` no
importa con pandas 3) sigue abierta. Sin comprobar: el orden de los cuantiles, el NaN en
`X` y la salida en numpy con 0.24.0.

Añadida el 2026-12-17 desde la entrada de BUG-06 (#1598) en el roadmap (propuesta, por
valorar): Nori en una sola pasada con `output_type="full"`, en lugar de las dos llamadas al
backend de hoy (su media difiere de la de `'mean'` en 2,5e-8 a 9e-8).

## 10. Plan 10: guía de usuario y CI de compatibilidad

El roadmap ya lo parte en dos filas, FOUND-plan-10-ci y FOUND-plan-10-rerun; el fichero
sigue como un único PR. La parte de CI (3.5 a 3.7) necesita poca reescritura. La de
reejecución (1.1 a 1.4, 3.1 a 3.3 y 4.3), mucha: sus premisas ya no describen la guía.

Tres cosas que el plan no recoge:

- **La issue #1578 está abierta** desde el run programado del 2026-12-07: `timeh2o: no
  result`. El run programado toma la matriz de `main` (11 entradas) y el código de
  `0.28.x` (`adapters.toml` con 14). Es el riesgo que la sección 3.6 preveía para
  `nori15`, pero ya ocurre con los adaptadores nuevos y seguirá hasta la publicación.
- **La guía principal ya no sale de un solo kernel.** Es un compuesto de cuatro
  ejecuciones: 11 modelos del 2026-11-11 (#1480, skforecast 0.27.0, CPU), y TimeH2O,
  ChakraTS y ci-proto ejecutados aparte (2026-12-02 a 2026-12-08, dos de ellos en CUDA),
  cada uno con una nota de origen en la guía. No hay un entorno con los 14 backends.
- **El paso de caché del workflow tiene ahora un criterio de licencias**
  (`foundation-backends.yml:92`): no cachea los pesos de TimeH2O, ChakraTS ni ci-proto.

| Id | Qué propone | Triaje | Qué lo demuestra o qué falta | Roadmap |
|---|---|---|---|---|
| 3.1 (TPF-P4) | Reejecutar la guía principal una vez, en un kernel, con `TABPFN_TOKEN` | hecha (#1480), para los 11 adaptadores de entonces | Las salidas de #1480 siguen en las celdas 20 a 113. Las "Location" de los avisos apuntan a `skforecast/foundation/_adapters.py:NNNN`, que ya no existe | |
| 3.1, repetición | Volver a ejecutarla cuando se fusionen 02 a 09 | vigente con cambios, y volver a probar | Es FOUND-plan-10-rerun. Hay que reescribir el entorno único de la sección 1.4 (14 backends; los overrides se validaron con 11) y decidir si se mantiene el modelo actual de secciones ejecutadas aparte con nota de origen. Cambiaron cinco backends | |
| 3.2 | Repaso de las celdas comunes de la guía | hecha en parte | Hechos en #1480 y en los PR de los adaptadores nuevos: comandos de instalación, lista con exog y enlaces a la API (14 adaptadores). Pendiente: la salida guardada de `list_adapters` (celda 14) tiene 13 filas, falta `CIprotoAdapter`. La regla "sin tablas de versiones ni explicaciones de la reejecución" es obsoleta: las notas de origen hacen lo contrario desde #1563 | |
| 3.3 | Guía de series heterogéneas: textos de TS-ICL, X-1 y X-8 | hecha en parte | #1480 añadió T0. Siguen "Not for Chronos-2, TS-ICL and TabICL", "A context window that is entirely NaN is rejected", TS-ICL "Past-only covariates: Yes" y la fila de Nori sobre las filas con NaN: dependen de 02, 03 y 09. La guía se reejecutó (#1480, #1558, #1563) | |
| 3.4 | Otras páginas que mencionan adaptadores | vigente con cambios | "Diez adaptadores" son 14. `comparing-forecasting-models` sí se reejecutó (2026-11-11 y 2026-12-01) | |
| 3.5 (TPF-P7) | Añadir `~/.cache/tabpfn` al paso de caché | vigente con cambios, y volver a probar | No hecho (`foundation-backends.yml:104`; el job de `tabpfn` restaura unos 9 KB). Antes hay que decidir si la licencia de TabPFN-3.5 permite cachear los pesos con el criterio que ya se aplica a los otros tres. La ruta de la caché se verificó con `tabpfn` 9.2.0 | |
| 3.6 (NORI-P7; D26) | Entrada `nori15` en `adapters.toml` y en la matriz, alias en `contracts.py` y smoke de cuantiles desordenados | vigente con cambios, y volver a probar | No hecho: 14 entradas, sin `nori15`; `test_smoke.py` tiene 7 tests y ninguno de cuantiles desordenados. Cambiar el `backend_package` de la entrada (Nori-1-5 exige 0.24.0) y reescribir el riesgo "no result" a la vista de #1578 | Solapa con FOUND-ci-ideas (invariantes del smoke y matriz generada desde `adapters.toml`) |
| 3.7 | README de `tools/foundation_compat` | vigente con cambios | Ninguno de los cuatro puntos está hecho, salvo que `tfc-t0` ya salió de la frase de MLX (#1478). La frase de caché debe decir también qué pesos no se cachean | |
| 4.3 | Valores de referencia de la guía (MAE por modelo) | volver a probar | Siguen valiendo TimesFM 3 (162.4352), T0 y Moirai. Dejan de valer como referencia Chronos-2, Nori, TabPFN-TS, TS-ICL y TabICL: su backend cambió. `evidence/t0/backtest_t0.py` y `t0_shim.py` ya no existen | |
| 5 | Nota de versión en la sección 0.27.0 | obsoleta | #1480 no la puso y la 0.27.0 ya se publicó. Una reejecución futura la llevaría en la versión en desarrollo | |

## 11. Solapes con filas del roadmap

Las mismas notas están en la cadena C4 de la sección 11 del roadmap, para que se vean
desde los dos lados.

| Fila del roadmap | Propuestas de los planes | Qué pasa |
|---|---|---|
| #1598 (BUG-06, hecho) | TAB-P1 y TAB-P6 (07); TPF-P1 y TPF-P9 (08); NORI-P4, NORI-P5 y NORI-P8 (09) | Cambió `predict` y `point_estimate` de TabICL, TabPFN-TS y Nori, y sus fakes. Los planes parten de ese código; lo que deja a cada propuesta está en su fila (secciones 7, 8 y 9) |
| FOUND-adapter-helpers | T25-P4 (04) y CHR-P8 (05) | La parte 1 de la fila (candidato 2) está hecha (#1646): `_validate_reserved_kwargs`, en `foundation/_utils.py`, sustituye a las cinco copias de `_validate_predict_kwargs`. Las dos propuestas la usan en lugar de añadir otra validación |
| FOUND-moirai-context-length (hecha) | MOI-P2 (06) | #1601 hizo la parte de `context_length` de MOI-P2; la de `device` queda fuera mientras el módulo pueda estar compartido |
| MAINT-numpy-timedelta-warning | TPF-P5 (07 y 08) | Es el mismo cambio. La fila puede ir antes y entonces la propuesta sale de los dos planes |
| MAINT-warnings-stacklevel | 3.5 del plan 02; MOI-P6 y MOI-V1 (06) | La fila propone `_find_stack_level` en todo el paquete. El plan 02 revisado propone hacer ahí, en un PR propio, los 19 `stacklevel` fijos de `skforecast/foundation/` (lista en su sección 3.5), y MOI-P6 es uno de ellos |
| FOUND-adapter-arg | 3.2 del plan 02 (D-REG), con T25-P3 (04) y NORI-P1 (09), hechas en #1600 | La tabla de ids no soportados está en `_check_model_id_supported`, que `_resolve_adapter` llama antes de los prefijos. Con el adaptador elegido a mano, FOUND-adapter-arg la aplica también |
| BUG-04 | TSI-P1 (03) | El solape desaparece con la revisión a fondo de 03: TSI-P1 se retira y ningún plan de esta carpeta añade ya un atributo a `_required_class_attributes`. BUG-04 no tiene que esperar a los planes por ese motivo |
| FOUND-ci-ideas | T25-P6 (04); 3.6 del plan 10 | El test de orden de cuantiles del smoke es una de las invariantes genéricas de la fila, y la matriz generada desde `adapters.toml` es lo que evitaría de forma estable el fallo de #1578 |
| #1596 (BUG-found-bool-exog-nan y BUG-found-exog-dtype-mismatch, hechos) | CHR-P4 (05) | `align_exog_dtypes` trata una `category` de números como numérica al validar la exog. Si CHR-P4 hace que Chronos-2 la envíe como categórica, esa regla (`_is_numeric_exog_dtype` en `foundation/_utils.py`) se revisa en el mismo PR |
| FOUND-finetune-small | CHR-P2 (05); el checkpoint de TS-ICL (03) | Tocan la misma carga (`_load_pipeline` de Chronos-2, `checkpoint_version` de TS-ICL), sin solaparse |

## 12. Candidatas a fila propia

Propuestas, por valorar. El triaje no crea ninguna fila.

| Qué | De dónde sale | Por qué |
|---|---|---|
| Error cuando la ventana de contexto no tiene ningún valor observado | 3.1 del plan 02 (D11) | Es la única propuesta de prioridad alta del plan 02 (valores sin sentido o ceros en seis backends, medido el 2026-12-09), se publica sola y solo espera a D11. El plan revisado ya le da rama propia (`fix/foundation-all-nan-context`); falta decidir si también fila propia |
| Soporte de Chronos-3 | Hallazgo nuevo del plan 05 | Funcionalidad nueva (otro pipeline y otros ids), no una alineación. Hecho en #1613 (FOUND-chronos3) |
| El run programado del CI de compatibilidad informa "no result" (#1578) | Sección 3.6 del plan 10 | Ya ocurre, no depende de ningún plan y mantiene abierta la issue automática. Hoy solo lo roza FOUND-ci-ideas, de prioridad P4 |
| `stacklevel` dinámico en `_warn_if_non_commercial` y `_resolve_torch_device` | 3.5 del plan 02 | No hace falta fila nueva: es candidata a pasar a MAINT-warnings-stacklevel, con otra prioridad que el plan 02 |

No se proponen como fila propia, aunque cambian de urgencia: la entrada de CI de Nori-1-5
(ya está en FOUND-plan-10-ci; ahora cubriría unos pesos que nadie prueba) y el checkpoint
v2 de TS-ICL (decisión D34 del plan 03).

Añadida por la revisión a fondo de 03 (propuesta, por valorar): la precisión de TS-ICL
(TSI-P10, D35) es un defecto visible hoy en cualquier máquina con CUDA y `tsicl` 0.3.0
(`device="cpu"` tarda unas 5 veces más y da otros números). No necesita fila propia si
FOUND-plan-03 se hace pronto; sí es el motivo para no retrasarlo.

## 13. Lo que este triaje no ha comprobado

- El triaje no ejecutó nada con las versiones nuevas de los backends. Lo que se dice de
  `tabicl` 2.2.1, `tabpfn` 10.3.0 y `synthefy-nori` 0.24.0 sale de PyPI, de las notas de
  cada versión, de comparar tags en GitHub y del log del CI. La revisión a fondo de 02 y 03
  sí ejecutó `tsicl` 0.3.0 (toda la evidencia del plan 03) y `chronos-forecasting` 3.0.0
  (el contexto todo NaN y los tipos de cuantil; el 2026-12-15, además, que Chronos-2
  predice igual que con 2.3.2 en CPU y que `torch_dtype` funciona; el caso C de
  `compare_direct.py` y el backtest del plan 05 siguen sin repetir con esa versión).
- El Hub se ha listado para los 15 prefijos del registro (revisión de 02,
  `evidence/cross_cutting/hub_listing_2026-12-09.log`). Las licencias solo se han vuelto a
  leer para TS-ICL.
- Tests: solo se han ejecutado los de TS-ICL (unitarios, contrato y smoke con `tsicl`
  0.3.0). Los recuentos de tests unitarios de los planes 04 a 10 están sin verificar.
- De la revisión de 02 y 03 queda sin comprobar: cualquier cosa en MPS; CUDA más allá de un
  caso en una GPU de 8 GB; el contexto todo NaN y los tipos de cuantil en Moirai-2,
  TabPFN-TS, TiRex-2, ci-proto y T0 (no instalados); cuál de los dos checkpoints de TS-ICL
  predice mejor; y por qué las predicciones con exog difieren entre `tsicl` 0.2.1 y 0.3.0
  con el mismo checkpoint.
- Los cinco adaptadores que la revisión no cubrió (Timestral, TiRex-2, TimeH2O, ChakraTS y
  ci-proto) no tienen plan. Les afectan los cambios comunes del plan 02 y cualquier cambio
  del contrato, pero nadie ha buscado en ellos los defectos que la revisión buscó en los
  otros nueve.
- Los PR e issues upstream de TimesFM y los de `tabpfn-time-series` no se han vuelto a
  mirar.
