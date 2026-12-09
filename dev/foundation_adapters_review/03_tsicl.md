# 03. TS-ICL (tsicl): exigir tsicl 0.3.0, checkpoint, precisión y dispositivo

> **Revisión a fondo del 2026-12-09.** Este plan sustituye al del 2026-11-06 (se lee con `git show 923fa3152:dev/foundation_adapters_review/03_tsicl.md`). Está escrito contra `0.28.x` en `923fa3152` y contra `tsicl` 0.3.0, con la evidencia repetida ese día (`evidence/tsicl/rerun_2026-12-09/`). Resultado: `tsicl` 0.3.0 corrige en el backend casi todos los defectos que el plan anterior sorteaba en skforecast. La partición de llamadas (TSI-P1), la traducción a `Decimal` (TSI-P3) y la guarda de horizonte (antigua TSI-P4) se retiran y las sustituye una versión mínima. A cambio aparecen cuatro decisiones nuevas (D34 a D37): checkpoint por defecto, precisión, `tta` y `device="auto"` en Apple Silicon. Ya no hay cambio del contrato de `_AdapterBase`, así que desaparece el solape con BUG-04.

- **Rama propuesta**: `fix/tsicl-alignment`, creada desde `origin/0.28.x` con `--no-track`. Un solo PR. Si se quiere separar lo que cambia predicciones por decisión propia de lo que solo alinea con el backend, ver "División opcional" al final de la sección 3.
- **Prioridad** (propuesta, por valorar): alta para TSI-P4 (la versión mínima: con `tsicl` 0.2.1 hay resultados erróneos silenciosos) y TSI-P10 (precisión: en una máquina con CUDA, `device="cpu"` tarda 5 veces más y da otros números); media para TSI-P9 con TSI-P2 (checkpoint), TSI-P5, TSI-P7 y TSI-P8; baja para TSI-P6 y TSI-P11.
- **Adaptadores afectados**: solo `TSICLAdapter`. No cambia `_AdapterBase` ni `FoundationModel`.
- **Ficheros afectados**:
  - Código: `skforecast/foundation/_adapters/_tsicl.py`. Con D37 (a) en su forma de helper común, además `skforecast/foundation/_utils.py` (`_resolve_torch_device`).
  - Tests: en `skforecast/foundation/tests/tests_foundation_models/`: `fixtures_tsicl.py`, `test_TSICLAdapter.py`, `test_backends_compat_config.py` (sin editar, debe seguir en verde) y, solo si D34 se resuelve con (b), `test_check_exog_columns.py`, `test_predict.py` y `test_get_model_info.py`. En `tools/foundation_compat/`: `adapters.toml` y `tests/contracts.py`.
  - Documentación: `docs/user_guides/foundation-forecasting-models.ipynb` y `docs/user_guides/foundation-forecasting-with-heterogeneous-series.ipynb` (solo texto de TS-ICL, sin reejecutar), `skills/foundation-forecasting/SKILL.md`, `skills/foundation-forecasting/references/adapter-tsicl.md`, `skills/prediction-intervals/SKILL.md`, `tools/ai/llms-base.txt`, ficheros generados (regeneración), `docs/releases/releases.md`.
- **Depende de**: `02_common.md`, solo por el helper de versión mínima (sección 3.4 de 02, D-VER). Si 02 no está fusionado, TSI-P4 lleva una comprobación propia igual que la de `T0Adapter` (`_t0.py:429-446`) y 02 la migra después. Ya no depende de D-Q (los niveles de cuantil no se traducen) ni del resto de 02.
- **Bloquea a**: la reejecución de la guía (`FOUND-plan-10-rerun`): con D34 (a) cambian las predicciones y la métrica de la sección de TS-ICL (celdas 98 a 101). Los planes 04 a 09 ya no tienen que rebasar sobre este: no hay atributo nuevo que declarar.
- **Cierra issue**: ninguna de skforecast. Upstream (`EDF-Lab/ts-icl`): conviene abrir una issue sobre la precisión `auto` (TSI-F21), que no existe (títulos #1 a #36 comprobados el 2026-12-09). La issue sobre la comparación exacta de los niveles de cuantil que pedía el plan anterior ya no hace falta: la 0.3.0 lo corrige.

## 1. Estado en la revisión (2026-12-09)

Base: commit `923fa3152` de `0.28.x` (skforecast 0.28.0 en desarrollo). Las líneas citadas son de ese commit; como siempre, hay que buscar el código por nombre. Abreviaturas: `TS` = `skforecast/foundation/_adapters/_tsicl.py`, `FM` = `skforecast/foundation/_foundation_model.py`, `UT` = `skforecast/foundation/_utils.py`. Las líneas de `tsicl` son del paquete 0.3.0 instalado (`tsicl/pipeline.py`, `tsicl/utils/inference.py`).

| Elemento | Revisión del 2026-11-06 | Ahora |
|---|---|---|
| `tsicl` (PyPI) | 0.2.1 | 0.3.0 (2026-12-08); tag `v0.3.0` = `d6e8449`, `main` = `8deb23c` (2026-12-08) [documentado] |
| Checkpoint por defecto del backend | `tsicl-v1.ckpt` | `tsicl-v2.ckpt` (`pipeline.py:100`) [verificado en código]. El adaptador sigue pasando `checkpoint_version="tsicl-v1.ckpt"` (`TS:160`, `TS:404`) |
| Repo `taharnbl/TS-ICL` | revisión `19c9403`, 219.2 MB, solo el v1 | revisión `9e2469f` (2026-12-08), los dos checkpoints, 572.7 MB en total. LICENSE sin cambios ("Last Revised: June 30, 2026"), licencia `tsicl-v1-license-v1.0`: la entrada de `_MODEL_LICENSES` (`UT:333-338`) sigue siendo correcta [probado] (`evidence/cross_cutting/hub_listing_2026-12-09.log`) |
| Límites del modelo | contexto 4096, horizonte directo 672 | v1: 4096 y 672. v2: 8192 y 720 [probado] |
| Requisitos de `tsicl` | `requires_python >=3.12`, `torch>=2.5.1,<2.10`, `numpy>=2.1.3`, `scikit-learn>=1.8.0`, `huggingface-hub>=1.19.0`, `pandas>=2.2.3` | Los mismos, más `aeon>=1.0` y `numba>=0.63.1` [documentado] (metadatos del paquete). Ver TSI-F23 |
| Entornos de la repetición | (Linux, Python 3.12.3, sin GPU) | Windows 11. (1) Entorno aparte con Python 3.12.3, tsicl 0.3.0, torch 2.9.1+cpu, numpy 2.3.5, pandas 3.0.6, numba 0.63.1, aeon 1.6.0, scikit-learn 1.9.1. (2) Entorno de desarrollo con Python 3.13.18, tsicl 0.2.1, torch 2.14.1+cu130, numpy 2.5.5, CUDA (RTX 2000 Ada de 8 GB): línea base con 0.2.1 y, con `tsicl` 0.3.0 superpuesto por `PYTHONPATH`, las pruebas de CUDA. skforecast siempre desde el checkout |

**Línea base** [probado]: con `tsicl` 0.3.0 y el código actual (que carga el v1), contrato 3 passed y smoke 6 passed más 1 omitido (`test_predict_output_when_exog_has_no_future_values`, porque el adaptador declara `supports_past_only_covariates=True`); unitarios `test_TSICLAdapter.py` 54 passed. El run 48336834732 de `foundation-backends.yml` (2026-12-09) instaló `tsicl` 0.3.0 y pasó. Es decir, el adaptador funciona con la 0.3.0 sin tocarlo; lo que este plan decide es qué exigir y qué valores por defecto dejar.

**Comparación entre versiones** [probado]: con `tsicl` 0.2.1 el código actual reproduce los números de noviembre (E1 a E5, V1 a V8), así que las diferencias con la 0.3.0 son del backend y no de los cambios de skforecast desde `d9b8f4f`.

**Issues upstream** (2026-12-09) [documentado]: siguen abiertas todas las de noviembre (#3, #5, #7 a #23) y los PR #2, #4 y #6, aunque la 0.3.0 corrige en la práctica #3 y #5 (solo con el v2), #10 y la comparación de cuantiles (el código cita la #22). Nuevas: PR #24 y #29 (máscara de covariables por muestra, abiertos), #25 (pronóstico puntual independiente de los niveles pedidos, abierta), #35 y PR #36 (falta de memoria en GPU de 8 GB, abiertos). Cerrados justo antes de publicar la 0.3.0: PR #28 y #33 (v2) y #30 (MPS experimental).

### Antes de empezar

Este plan puede quedar desfasado. Comprobar si hay una versión posterior a la 0.3.0 o una revisión nueva del repo:

```bash
python dev/foundation_adapters_review/evidence/common/pypi_info.py tsicl
python dev/foundation_adapters_review/evidence/common/hub_info.py --repo taharnbl/TS-ICL
gh api "repos/EDF-Lab/ts-icl/issues?state=all&per_page=100" --jq '.[] | [.number, .state, .title] | @tsv'
```

Para repetir la evidencia hace falta un entorno aparte con Python 3.12 (ver TSI-F23: instalar `tsicl` en el entorno de desarrollo baja numpy, pandas y numba):

```bash
<python 3.12> -m venv <dir>/venv-tsicl
<dir>/venv-tsicl/Scripts/python -m pip install "tsicl==0.3.0" pytest pandas scikit-learn scipy optuna joblib tqdm rich packaging
```

Los scripts imprimen `version("skforecast")`, que falla si skforecast no está instalado como distribución: `evidence/common/run_evidence.py` los ejecuta con el skforecast del checkout (`PYTHONPATH=<raíz del repo>`) y, con `--ckpt tsicl-v2.ckpt`, cambia el checkpoint por defecto del adaptador solo en ese proceso. Comandos en la sección 4.

Qué hacer si algo cambió:

- **Versión de `tsicl` posterior a 0.3.0**: repetir la sección 4. Si corrige la precisión `auto` (TSI-F21), TSI-P10 se reduce a subir el mínimo. Si declara MPS estable, revisar D37. Si cambia el checkpoint por defecto o añade otro, revisar D34.
- **Revisión nueva del repo del Hub**: comprobar los ficheros y la LICENSE; si cambia la licencia, revisar `_MODEL_LICENSES`.
- **Cambios en `origin/0.28.x`**: rebasar y buscar el código por nombre.

Nota sobre la caché de Hugging Face: al descargar un fichero de una revisión nueva del repo, `refs/main` pasa a apuntar a la instantánea nueva, que no contiene los ficheros que no se han pedido. Con `HF_HUB_OFFLINE=1` la carga del otro checkpoint falla (`LocalEntryNotFoundError`) hasta que se descarga una vez con conexión.

## 2. Hallazgos

Cada hallazgo de noviembre conserva su id y lleva su estado con `tsicl` 0.3.0. Los TSI-F18 a TSI-F25 son nuevos. Las cifras "v1" y "v2" son con `tsicl` 0.3.0 y cada checkpoint, a través de `FoundationModel`, en CPU. E1 a E5 son las secciones de `check_covariates_rollout.py` y V0 a V8 las de `verification/verify_backend_direct.py`; los logs están en `evidence/tsicl/rerun_2026-12-09/<script>__<etiqueta>.log` con etiquetas `tsicl021`, `tsicl030_v1` y `tsicl030_v2`.

### Estado de los hallazgos de noviembre

| Id | Hallazgo con tsicl 0.2.1 | Con tsicl 0.3.0 |
|---|---|---|
| TSI-F1 | La salida del adaptador coincide con `TSICL.forecast` directo | Sigue: 0.000e+00 en los tres casos (0.2.1, v1 y v2) [probado] (`compare_direct`, V1) |
| TSI-F2 | Las covariables solo de pasado no tienen efecto | **Depende del checkpoint.** v1: siguen sin efecto (E1 0.000e+00). v2: se usan (E1 1.525e-01; MAE sin exog 0.4638, solo pasado 0.4545, pasado y futuro 0.3084) [probado]. El backend las conserva solo si el checkpoint declara `cov_mode="rows"` (`pipeline.py:286`, `:543`) [verificado en código] |
| TSI-F3 | En el caso mixto, la columna solo de pasado se descarta en silencio | Igual que TSI-F2: v1 0.000e+00, v2 2.056e-01 [probado] (E2) |
| TSI-F4 | Con longitudes distintas en una llamada se pierde la exog futura de todas las series (1.347) | **Corregido** en los dos checkpoints: una serie junto a otra más corta da 0.000e+00 frente a predecirla sola, y difiere de "sin exog" (1.354 con v1, 1.108 con v2) [probado] (E3, V4) |
| TSI-F5 | Un NaN en la exog de una serie cambia la predicción de otra (4.2e-03 y 7.9e-03) | **No se reproduce**: 1.907e-06 en E4, igual al ruido de lote sin NaN, y 0.000e+00 en V5 [probado]. La issue #8 sigue abierta y sus PR (#24, #29) sin fusionar, así que no se da por corregido en todos los casos [documentado] |
| TSI-F6 | El relleno (`requires_equal_length_context=True`) cambia la serie rellenada | Sin relleno ya no hay diferencia: 0.000e+00 con y sin exog, en los dos checkpoints [probado] (`check_padding_option`) |
| TSI-F7 | 8 niveles de la rejilla 0.01 rechazados | **Corregido**: 0 rechazos directos y 0 a través de `FoundationModel.predict` [probado] (`check_quantile_grid`). El backend busca el nivel más cercano con tolerancia 1e-6 (`pipeline.py:446-452`) y rechaza listas vacías y niveles duplicados [verificado en código] |
| TSI-F8 | El rollout falla (1344 pasos sin exog; 700 y 1344 con exog) | **Corregido**: 700 y 1344 pasos, con y sin exog, dan filas finitas en los dos checkpoints [probado] (E5, V7). El rollout empieza a partir de 672 pasos (v1) o 720 (v2). La mediana en el tramo de rollout no depende de los niveles pedidos (0.000e+00) [probado] (`check_rollout_levels`) |
| TSI-F9 | MPS pasa a CPU en silencio | Cambia: el backend admite `device="mps"` como experimental. Ver TSI-F22 |
| TSI-F10 | `context_length > 4096` se recorta sin aviso | Sigue, con el límite del checkpoint: 4096 (v1) u 8192 (v2), `min(self.max_context_length, context_length)` en `pipeline.py:1095` [probado] (V8) |
| TSI-F11 | Registro, checkpoint y acceso correctos | Sigue. El repo está fijo en el backend; `checkpoint_version` elige el fichero [probado] (`check_registry_options`) |
| TSI-F12 | LICENSE sin cambio material | Sigue: el texto no ha cambiado [probado] |
| TSI-F13 | Python >=3.12 y torch <2.10 sin documentar | Sigue, y hay más requisitos. Ver TSI-F23 |
| TSI-F14 | El backend devuelve `Tensor` con longitudes iguales y lista si no; `FakeTSICL` siempre lista | Sigue: `Tensor (2, 1, 24, 1)` y lista de `(1, 24, 1)` [probado] (V0) |
| TSI-F15 | Opciones del backend que el adaptador no usa | Hay más. Ver TSI-F19 a TSI-F21 |
| TSI-F16 | El adaptador es fino y sus parches siguen vigentes | Sigue [verificado en código] |
| TSI-F17, TSI-V1 | Afirmaciones falsas de la documentación | Cambian con la versión y el checkpoint. La lista vigente está en la sección 5 |
| TSI-V2 | Los 8 niveles se pueden servir con `Decimal` | Innecesario con la 0.3.0 |

Ruido de lote que queda: con series de igual longitud en una llamada, la predicción difiere de predecir la serie sola en 1.9e-06 a 7.6e-06 (E3, V4) [probado]. Con longitudes distintas es 0.000e+00. La frase de la guía "identical to forecasting it alone" es, por tanto, inexacta para TS-ICL por redondeo de float32, no por un defecto.

### Hallazgos nuevos

- **TSI-F18** [probado] **El checkpoint por defecto de upstream es el v2 y el adaptador fija el v1.** `checkpoint_version` ya es un parámetro del constructor, así que el v2 se puede usar hoy (`FoundationModel("taharnbl/TS-ICL", checkpoint_version="tsicl-v2.ckpt")`). Las predicciones de v1 y v2 difieren de forma apreciable con las mismas entradas: hasta 1.08 sin exog y 0.34 con exog en una serie de valores cercanos a 36, y 1.34 con NaN en el contexto (`check_backend_upgrade__compare.log`). `supports_past_only_covariates` es un atributo de clase, pero su veracidad depende del checkpoint (TSI-F2): con el v1 es falso y con el v2, cierto. El valor por defecto de `context_length` del adaptador (4096) es el máximo del v1 y la mitad del máximo del v2.
- **TSI-F19** [probado] **Actualizar de 0.2.1 a 0.3.0 cambia las predicciones con el mismo checkpoint v1** (`check_backend_upgrade__compare.log`, `check_backend_upgrade__tsicl030_v1.log`): sin exog ni NaN, solo ruido (3.8e-06 como mucho); con exog, 0.109 en valores cercanos a 36; con NaN en el contexto, 0.21; en una serie de valores enteros, 0.50. Causas identificadas: en el caso con NaN, la inferencia `fast` por defecto (`inference="fast"`: `nan_fill="duplicates"`, `group_ragged=True`, `token_budget="auto"`), porque `fast` frente a `legacy` da la misma diferencia, 2.095e-01; en la serie de valores enteros, `tta` (TSI-F20). La del caso con exog no se ha aislado. El adaptador no pasa ninguna de esas opciones.
- **TSI-F20** [probado] **`forecast` aplica por defecto `tta="lite"`** (`pipeline.py:956`): ordena los cuantiles, recorta a no negativos y redondea a enteros según los datos del contexto. Efecto medido: los pronósticos de una serie de valores enteros salen redondeados (primera fila `[2.0, 5.0, 8.0]`; con `tta="none"`, valores con decimales y mínimo 0.76 con el v2); diferencia `lite` frente a `none` de 0.47 (v2) y 0.50 (v1) en esa serie, y 0.000e+00 en una serie con signo y en una suave con el v1. En una serie suave con el v2, ordenar los cuantiles cambia el resultado en 3.7e-02 (`check_backend_upgrade__tsicl030_v2.log`). El docstring de `forecast` dice "all off by default" y la firma tiene `tta="lite"` (`pipeline.py:956`, `:1051`) [verificado en código]. Ningún otro adaptador de skforecast devuelve pronósticos posprocesados de esta forma [inferido].
- **TSI-F21** [probado] **La precisión se decide al cargar el modelo según haya CUDA en la máquina, no según el dispositivo de la llamada.** `precision="auto"` (preajuste `fast`) se resuelve a bf16 si `torch.cuda.is_available()` y a fp32 si no (`utils/inference.py:135-149`) [verificado en código]. En una máquina con CUDA, `FoundationModel(..., device="cpu")` ejecuta en CPU con bf16:
  - las predicciones difieren de fp32 en 0.18 (v1) y 0.10 (v2) sobre valores cercanos a 36 (`check_cuda_precision__tsicl030_v*_overlay.log`);
  - tarda unas 5 veces más: 4.65 s frente a 0.88 s (v2) y 5.09 s frente a 0.94 s (v1) para 8 series con contexto de 512 y 24 pasos (`check_cpu_precision_time__tsicl030_v*_overlay.log`; es una comprobación de orden de magnitud, no un benchmark). El propio backend avisa de "about 10x slower than fp32 on CPU" solo cuando se pide bf16 de forma explícita sin CUDA (`pipeline.py:128-129`), no en este caso;
  - con fp32 forzado, CUDA y CPU coinciden (1.5e-05 con v1, 2.1e-05 con v2), igual que con `tsicl` 0.2.1 (1.9e-05).

  Consecuencia: la misma llamada con `device="cpu"` da números distintos en un portátil sin GPU y en una máquina con GPU. En CUDA, bf16 frente a fp32 difiere en 0.19 (v1) y 0.08 (v2): es el comportamiento buscado por upstream y no se propone cambiarlo.
- **TSI-F22** [verificado en código; MPS no ejecutado, sin hardware] **Con la 0.3.0, `device="auto"` en Apple Silicon pasa a ejecutar en MPS experimental.** `_resolve_torch_device("auto")` elige `"mps"` cuando no hay CUDA y MPS está disponible (`UT:852-860`), y el adaptador lo pasa al backend (`TS:350-352`). Con `tsicl` 0.2.1 el backend lo convertía en CPU en silencio; la 0.3.0 lo ejecuta en MPS y avisa de que "results may be wrong or slow on some inputs; check them against device='cpu'" (`resolve_device`, `utils/inference.py:97-117`). El valor por defecto de upstream es "CUDA when available, else CPU. MPS is used only when asked for" (`default_device`, `utils/inference.py:84-86`). Si se pide `"mps"` y no está disponible, el backend avisa y usa CPU. La propuesta anterior (avisar de la caída a CPU) diría hoy lo contrario de lo que ocurre.
- **TSI-F23** [probado] **Instalar `tsicl` 0.3.0 arrastra topes de versión.** `aeon` 1.6.0 limita `numba<0.64`, `numpy<2.5`, `pandas<3.1`, `scikit-learn<1.10` y `scipy<1.18`, y `numba` 0.63.1 limita `numpy<2.4`: un entorno limpio queda con numpy 2.3.5, pandas 3.0.6 y torch 2.9.1 (`pip`, 2026-12-09). En un entorno que ya tenga numpy 2.5 o pandas 3.1, `pip install tsicl` los baja. Los pronósticos funcionan con versiones por encima de esos topes (tsicl 0.3.0 instalado con `--no-deps` sobre Python 3.13, numpy 2.5.5, numba 0.68.0 y torch 2.14.1), pero es una instalación que pip no resuelve por sí solo. Siguen `requires_python >=3.12` (skforecast admite 3.11) y `torch<2.10`.
- **TSI-F24** [probado] **Con una ventana de contexto toda NaN el backend lanza su propio error** en las dos versiones: `ValueError: Input tensor of shape ... contains at least one sample full of NaNs, stop here`, para toda la llamada (`evidence/cross_cutting/all_nan_context_backends_2026-12-09.log`). Lo cubre la comprobación central de 02 (sección 3.1), que nombra la serie.
- **TSI-F25** [probado] **Los avisos del adaptador apuntan a una línea interna.** El `LicenseWarning` de TS-ICL señala `skforecast/foundation/_adapters/_tsicl.py:331` (la llamada a `_load_model` dentro de `predict`), tanto por `FoundationModel.predict` como por `ForecasterFoundation.predict` (`evidence/cross_cutting/warning_locations_2026-12-09.log`). Es X-6, de 02 (sección 3.5); aquí solo se anota para no fijar la línea en ningún test.

### Descartado

- Partición central de llamadas con exog y atributo nuevo `requires_single_series_with_exog` (TSI-P1 de noviembre): innecesaria con `tsicl` 0.3.0 (TSI-F4, TSI-F5). Tampoco hace falta `max_series_per_call=1`, la alternativa que apuntó el triaje.
- Traducción de los niveles a `Decimal` (TSI-P3, D31 (d)) e issue upstream sobre la comparación de cuantiles: el backend ya compara con tolerancia.
- Guarda de horizonte por encima de 672 pasos (TSI-P4 de noviembre, D32 (a)): el rollout funciona.
- Aviso de caída a CPU con MPS (TSI-P5 de noviembre): con la 0.3.0 el backend ejecuta en MPS y avisa él mismo.
- Mantener compatibilidad con `tsicl` 0.2.1 mediante ramas por versión en el adaptador: obligaría a conservar las tres soluciones anteriores para una versión que upstream ya ha sustituido, en contra de `.claude/rules/foundation.md` (adaptadores finos).
- Añadir `_validate_supported_quantiles` en `TSICLAdapter.predict`: su tolerancia (1e-9, `UT:68`) es más estricta que la del backend (1e-6) y rechazaría niveles `numpy.float32` que el backend acepta. El error del backend ya nombra la rejilla.

## 3. Cambios a implementar

Orden recomendado dentro del PR: TSI-P4, TSI-P9 con TSI-P2, TSI-P10, TSI-P11, TSI-P5, TSI-P6, TSI-P8 y, al final, TSI-P7.

### TSI-P1. Partición central de llamadas con exog: retirada

- **Qué**: nada. No se añade ningún atributo al contrato ni se toca `FoundationModel.predict`. `TSICLAdapter` conserva `supports_heterogeneous_covariates=False`, `requires_equal_length_context=False` y `max_series_per_call=None` (`TS:144-146`).
- **Por qué**: TSI-F4 corregido y TSI-F5 no reproducible con 0.3.0. El defecto solo existe con `tsicl` 0.2.1, que TSI-P4 deja de admitir.
- **Decisión**: D29, que pasa a "no partir" (ver sección 6).

### TSI-P2. `supports_past_only_covariates` de `TSICLAdapter`: ligada al checkpoint

- **Qué**: depende de D34.
  - Con D34 (a) (v2 por defecto, recomendada): el atributo sigue en `True` (`TS:142`) y no cambia ningún test. Documentar que con `checkpoint_version="tsicl-v1.ckpt"` el modelo ignora las columnas históricas sin valores futuros, sin aviso (Notes de `TSICLAdapter` y `adapter-tsicl.md`).
  - Con D34 (b) (seguir en el v1): pasar el atributo a `False`. Desde #1479, `FoundationModel` quita entonces esas columnas antes de llamar al adaptador (`FM:1299-1307`) y avisa con `IgnoredArgumentWarning` en el camino `check_inputs=True` (`FM:1063-1070`); las predicciones con el v1 no cambian (E1 y E2 dan 0.000e+00). Hay que actualizar `test_check_exog_columns.py` (`(TSICLAdapter, True)` en la línea 89 pasa a `False`, y `"taharnbl/TS-ICL"` pasa de `_PAST_ONLY_ADAPTERS` a `_FUTURE_ONLY_ADAPTERS`, líneas 48-63), `test_predict.py:1004` (`("taharnbl/TS-ICL", ["p", "k"])` pasa a `["k"]`), el docstring de la propiedad `FoundationModel.supports_past_only_covariates` (`FM:442-459`) y los textos de la sección 5. El test 6 del smoke (`test_predict_output_when_exog_has_no_future_values`) empezaría a ejecutarse para tsicl. Inconveniente: quien elija el v2 a mano pierde las covariables solo de pasado, que ese checkpoint sí usa.
- **Por qué**: TSI-F2, TSI-F3, TSI-F18.
- **Riesgo**: bajo en las dos opciones.
- **Compatibilidad**: (a) no cambia nada por sí misma; (b) añade un aviso.
- **Decisión**: D30, subordinada a D34.

### TSI-P3. Niveles de cuantil: retirada

- **Qué**: nada en el código. El comentario "Validation of this grid is delegated to the tsicl library" (`TS:139`) y la frase de Notes (`TS:127-129`) pasan a ser ciertos con la 0.3.0. Solo cambia el fake (TSI-P8).
- **Por qué**: TSI-F7 corregido.
- **Decisión**: D31, que pasa a "nada, lo corrige la versión mínima".

### TSI-P4. Exigir `tsicl>=0.3.0`

- **Qué**:
  - `backend_package = "tsicl>=0.3.0"` en `TSICLAdapter` (`TS:152`) y en `tools/foundation_compat/adapters.toml` (`[tsicl]`, líneas 63-66). `test_adapters_toml_entries_match_the_adapter_classes` y `test_adapters_toml_backend_package_is_a_PEP_508_requirement` exigen que coincidan y que sea un requisito PEP 508.
  - En `TSICLAdapter._load_model` (`TS:392-407`), después del `import` y antes de `_warn_if_non_commercial`, comprobar la versión instalada con el helper común de 02 (sección 3.4). El mensaje del `ImportError` de "no instalado" (`TS:397-400`) pasa a entrecomillar el requisito: con `>=` sin comillas el shell redirige la salida a un fichero.
  - Si 02 no está fusionado: copiar la comprobación de `T0Adapter` (`_t0.py:429-446`) con el umbral `(0, 3)`, que acepta versiones preliminares y se salta la comprobación si no hay metadatos; 02 la migrará al helper.
  - La comprobación no se ejecuta con un modelo inyectado (`model=`): `_load_model` retorna antes (`TS:392-393`), así que los tests con `FakeTSICL` no necesitan `tsicl` instalado.
- **Por qué**: con 0.2.1 hay cuatro defectos silenciosos o con errores crípticos (TSI-F4, TSI-F5, TSI-F7, TSI-F8) que la 0.3.0 corrige. Una versión mínima los resuelve sin código propio.
- **Riesgo**: bajo. Quien tenga `tsicl` 0.2.1 recibe un `ImportError` con el comando de actualización. Al actualizar cambian sus predicciones (TSI-F19) y puede bajar numpy, pandas o numba (TSI-F23): hay que decirlo en la nota de versión.
- **Compatibilidad**: rompe para instalaciones con `tsicl` 0.2.1 (deben actualizar). `get_model_info("taharnbl/TS-ICL").backend_package` y `list_adapters()` pasan a mostrar `tsicl>=0.3.0`; actualizar la aserción de `test_get_model_info.py:214-215` (`"tsicl"`).
- **Decisión**: D32, opción (b), y D-VER de 02 para la forma de la comprobación.

### TSI-P5. `device="auto"` no debe elegir MPS mientras sea experimental

- **Qué** (opción (a) de D37, recomendada): para TS-ICL, `"auto"` resuelve a CUDA si está disponible y a CPU si no, como el valor por defecto de upstream. Un `"mps"` explícito se pasa tal cual al backend, que avisa de que es experimental. Dos formas de implementarlo:
  - en `TSICLAdapter.predict`, donde se resuelve `self._resolved_device` (`TS:350-352`): si `self.device == "auto"` y el resultado empieza por `"mps"`, usar `"cpu"`;
  - o un parámetro nuevo en `_resolve_torch_device` (`UT:821-866`), por ejemplo `auto_uses_mps: bool = True`, que TS-ICL pasa a `False`. Es preferible si se prevé que otro adaptador lo necesite; el helper lo usan 8 adaptadores.

  No se pasa `mps_fallback_message`: bloquearía también el `"mps"` explícito. Actualizar el docstring de `device` (`TS:46-51`, `TS:186-188`), que hoy dice "`"mps"` has no effect on Apple Silicon".
- **Por qué**: TSI-F22. Sin el cambio, actualizar el backend mueve a los usuarios de Mac de CPU a un dispositivo que upstream declara experimental, sin que lo hayan pedido.
- **Riesgo**: bajo. No se ha podido ejecutar en MPS: el comportamiento del backend está leído en su código.
- **Compatibilidad**: respecto a `tsicl` 0.2.1 no cambia nada (ya ejecutaba en CPU). Respecto a `tsicl` 0.3.0 sin este cambio, `auto` deja de usar MPS.
- **Decisión**: D37.

### TSI-P6. `context_length` mayor que el máximo del checkpoint

- **Qué**: documentar en el docstring de `context_length` (`TS:40-45`, `TS:179-185`) que el backend usa como mucho el contexto máximo del checkpoint (4096 con el v1, 8192 con el v2) y, de forma opcional, emitir un `IgnoredArgumentWarning` cuando `self.context_length` supera `self._model.max_context_length`. El límite se lee del modelo cargado, no de una constante. Sitio: al final de `_load_model` (una vez por carga), con `getattr(self._model, "max_context_length", None)` para no romper con un modelo inyectado que no lo tenga. No en `__init__`: `ForecasterFoundation.__init__` clona el estimador (`_forecaster_foundation.py:157`) y el aviso se repetiría. No en cada `predict`: el backtesting lo repetiría en cada fold.
- **Por qué**: TSI-F10.
- **Riesgo**: muy bajo. Un `set_params(context_length=...)` posterior a la carga no vuelve a avisar; es aceptable para un aviso informativo.
- **Compatibilidad**: no rompe.
- **Decisión**: D33.

### TSI-P7. Documentación y contexto de IA

- **Qué**: sección 5. En resumen: requisitos de instalación (Python >=3.12, torch <2.10, topes de numpy, pandas y numba, entorno aparte), versión mínima, checkpoint y sus límites, covariables solo de pasado según el checkpoint, horizonte y rollout, `device`, y corregir "identical to forecasting it alone".
- **Por qué**: TSI-F13, TSI-F17, TSI-F18 a TSI-F23.
- **Riesgo**: nulo.
- **Decisión**: el texto depende de D34 a D37.

### TSI-P8. Tests y compatibilidad

- **Qué**: sección 4. `FakeTSICL` más fiel (rama tensor, `max_context_length`, argumentos del constructor), tests de TSI-P4, P5, P6, P9, P10 y P11, y `contracts.py` con los argumentos nuevos que el adaptador pase.
- **Por qué**: TSI-F14, y que los valores por defecto nuevos queden fijados por tests.
- **Riesgo**: nulo.
- **Decisión**: ninguna.

### TSI-P9. Checkpoint por defecto

- **Qué** (opción (a) de D34, recomendada): cambiar el valor por defecto de `checkpoint_version` a `"tsicl-v2.ckpt"` en `TSICLAdapter.__init__` (`TS:160`) y en los docstrings (`TS`, y `FM:159-162`). `context_length` sigue en 4096 por defecto (cambiarlo es otra decisión, no se propone). Quien quiera los resultados anteriores pasa `checkpoint_version="tsicl-v1.ckpt"`.
- **Por qué**: TSI-F18. Es el checkpoint por defecto de upstream desde la 0.3.0; usa las covariables solo de pasado, que el adaptador ya declara (con el v1 la declaración es falsa); y evita que skforecast quede fijado a un checkpoint que upstream ha dejado de usar por defecto. Este plan no mide cuál de los dos es más preciso: queda fuera del alcance de la revisión.
- **Riesgo**: medio. Cambian todas las predicciones de TS-ICL de quien no fije el checkpoint (TSI-F18) y se descarga un fichero nuevo, de unos 353 MB (el repo pasa de 219.2 a 572.7 MB con los dos) [inferido de los tamaños del Hub]. La métrica de TS-ICL de la guía cambia al reejecutarla.
- **Compatibilidad**: no rompe la API. Cambia resultados: nota de versión en **Changed** y en "Before upgrading".
- **Decisión**: D34. Con (b) no se toca el valor por defecto y TSI-P2 pasa a `False`; con (c) solo se documenta que existe el v2.

### TSI-P10. Precisión coherente con el dispositivo

- **Qué** (opción (b) de D35, recomendada): cargar el backend con `precision="fp32"` cuando el dispositivo resuelto no es CUDA, y dejar el valor por defecto del backend (bf16) en CUDA. Implica:
  - resolver el dispositivo antes de cargar el modelo: hoy `predict` llama a `_load_model()` (`TS:331`) y resuelve el dispositivo después (`TS:350-352`). Mover la resolución a un paso previo, o hacerla dentro de `_load_model`;
  - pasar `precision` a `TSICL(...)` en `_load_model` (`TS:404-407`) solo cuando hace falta (`"fp32"` fuera de CUDA), para no fijar el valor en CUDA;
  - en `set_params`, que un cambio de `device` también descarte el modelo cargado (`TS:245-262`: hoy solo descarta `_resolved_device`), porque la precisión queda fijada al cargar;
  - añadir `"precision"` a los argumentos de `tsicl:TSICL` en `tools/foundation_compat/tests/contracts.py` (líneas 156-173).
- **Por qué**: TSI-F21. Con `device="cpu"` en una máquina con CUDA, hoy la llamada tarda unas 5 veces más y da resultados distintos a los de una máquina sin CUDA.
- **Riesgo**: bajo. Es un detalle propio del backend, que es lo que debe vivir en el adaptador. Si upstream cambia la resolución de `auto`, el código sobra pero no estorba.
- **Compatibilidad**: no rompe. Cambia (corrige) las predicciones en CPU en máquinas con CUDA respecto a `tsicl` 0.3.0 sin el cambio.
- **Decisión**: D35. Además, abrir la issue upstream (precisión según el dispositivo de la llamada).

### TSI-P11. `tta`

- **Qué** (opción (a) de D36, recomendada): no pasar `tta` (queda el valor por defecto del backend, `"lite"`) y documentarlo en Notes de `TSICLAdapter` y en `adapter-tsicl.md`: los cuantiles salen ordenados y, en series de valores enteros o no negativos, los pronósticos se redondean o se recortan.
- **Por qué**: TSI-F20. Es el comportamiento que upstream ha elegido por defecto y evita cuantiles cruzados. La alternativa (b), fijar `tta="none"`, devuelve la salida sin posprocesar, como con 0.2.1 y como el resto de adaptadores; es defendible si se prefiere que skforecast no entregue pronósticos redondeados sin que el usuario lo pida.
- **Riesgo**: nulo con (a). Con (b) hay que añadir `"tta"` a los argumentos de `tsicl:TSICL.forecast` en `contracts.py`.
- **Compatibilidad**: no rompe.
- **Decisión**: D36.

### División opcional

Si se prefiere aislar el cambio de resultados que es decisión de skforecast:

1. `fix/tsicl-alignment`: TSI-P4, P5, P6, P10, P11, P7 y P8 (versión mínima y alineación; los resultados solo cambian por el backend).
2. `feature/tsicl-v2-default`: TSI-P9 con TSI-P2 y sus textos.

El segundo depende del primero. Con D34 (b) o (c) el segundo no existe.

## 4. Tests

Unitarios (entorno principal; todos usan `FakeTSICL`, sin `tsicl` instalado):

- `fixtures_tsicl.py`, clase `FakeTSICL` (líneas 8-56):
  - devolver un array apilado de forma `(b, 1, steps, q)` cuando todas las series tienen la misma longitud y una lista de `(1, steps, q)` si no, como el backend (V0). Hoy devuelve siempre listas;
  - atributo `max_context_length` (por ejemplo 8192) para TSI-P6;
  - registrar los argumentos de construcción y de cada llamada (`calls`), para comprobar `precision`, `tta` y el dispositivo;
  - no hace falta reproducir ninguna comparación de cuantiles.
- `test_TSICLAdapter.py` (27 funciones, 54 casos hoy):
  - salida correcta con la rama tensor (series de igual longitud) y con la rama lista (TSI-P8);
  - `_load_model` con `tsicl` simulado: `ImportError` con una versión anterior a 0.3.0 (`"0.2.1"`), sin error con `"0.3.0"`, `"0.3.0rc1"` y sin metadatos (`PackageNotFoundError`), con `monkeypatch` de `importlib.metadata.version` como en `test_T0Adapter.py:431` y `:492`; el `ImportError` de "no instalado" contiene el requisito entre comillas (TSI-P4);
  - `checkpoint_version` por defecto y lo que recibe `TSICL(...)` (TSI-P9);
  - con `torch.cuda.is_available()` simulado a `False`, `TSICL(...)` recibe `precision="fp32"`; simulado a `True` y `device="cuda"`, no recibe `precision`; con `device="cpu"` y CUDA disponible, `"fp32"`; `set_params(device=...)` descarta el modelo cargado (TSI-P10);
  - con CUDA no disponible y MPS disponible simulados, `device="auto"` hace que el backend reciba `torch.device("cpu")` y `device="mps"` que reciba `torch.device("mps")` (TSI-P5), siguiendo `test_TSICLAdapter_predict_caches_resolved_device_across_calls` (líneas 427-466). Ese test sustituye `_resolve_torch_device` por una función de un solo argumento (`counting_resolve(device)`): si se añade un parámetro al helper, darle `**kwargs`;
  - `IgnoredArgumentWarning` con `context_length` mayor que el `max_context_length` del fake y ninguno con un valor igual o menor (TSI-P6);
  - `forecast` no recibe `tta` (D36 (a)) o recibe `tta="none"` (D36 (b)) (TSI-P11);
  - `test_TSICLAdapter_predict_model_receives_correct_args` (línea 395) sigue igual: los niveles llegan sin traducir.
- `test_get_model_info.py`: `backend_package` de TS-ICL (líneas 214-215). Con D34 (b), además, una aserción de `supports_past_only_covariates` para TS-ICL, que hoy no existe.
- Solo con D34 (b): `test_check_exog_columns.py` y `test_predict.py:1004`, como se indica en TSI-P2.
- `test_backends_compat_config.py`: sin cambios; debe pasar con el `adapters.toml` nuevo.

Compatibilidad (`tools/foundation_compat`):

- `adapters.toml`: `backend_package = "tsicl>=0.3.0"`.
- `tests/contracts.py` (líneas 156-173): añadir `"precision"` a `tsicl:TSICL` (TSI-P10) y, con D36 (b), `"tta"` a `tsicl:TSICL.forecast`.
- `tests/test_smoke.py`: sin cambios. Con D34 (a) el test 6 sigue omitido para tsicl; con D34 (b) pasa a ejecutarse. Las invariantes genéricas que detectarían una regresión de TSI-F4 ("la exog futura cambia la predicción", "una serie junto a otra más corta da lo mismo que sola") son de la fila FOUND-ci-ideas del roadmap, no de este plan.

Comprobaciones con la evidencia, antes y después (desde la raíz del repositorio; `V` es el Python del entorno con `tsicl` 0.3.0):

```bash
export PYTHONPATH="<raíz del repo>" PYTHONIOENCODING=utf-8
R=dev/foundation_adapters_review/evidence
for s in compare_direct check_covariates_rollout check_quantile_grid check_padding_option \
         check_registry_options verification/verify_backend_direct; do
    $V $R/common/run_evidence.py $R/tsicl/$s.py < /dev/null
done
$V $R/tsicl/check_rollout_levels.py [checkpoint] < /dev/null
$V $R/tsicl/check_backend_upgrade.py <salida>.npz [checkpoint] < /dev/null
$V $R/tsicl/check_backend_upgrade.py --compare <a>.npz <b>.npz
```

Antes del cambio el adaptador usa el v1; para probar el v2 sin tocar el código, añadir `--ckpt tsicl-v2.ckpt` a `run_evidence.py`. En una máquina con CUDA, además: `check_cuda_precision.py [checkpoint]` y `check_cpu_precision_time.py [checkpoint]`.

Valores esperados después del cambio (los de "antes" son los de `rerun_2026-12-09/`):

- `compare_direct.py` y V1: 0.000e+00 (el adaptador sigue siendo una llamada directa). Atención: si el adaptador pasa `precision="fp32"` o `tta` y el script llama a `TSICL()` con sus valores por defecto, en una máquina con CUDA la comparación dejará de ser exacta; el script debe construir el backend con los mismos argumentos.
- `check_covariates_rollout.py`: con D34 (a), los valores de `check_covariates_rollout__tsicl030_v2.log` (E1 1.525e-01, E2 2.056e-01, E3 1.907e-06 y 0.000e+00, E4 1.907e-06, E5 con filas finitas en los cuatro casos). La cabecera de E5 imprime "max_target_len=672" como texto fijo; con el v2 el límite real es 720.
- `check_quantile_grid.py`: 0 rechazos en las dos líneas.
- `check_cuda_precision.py` (máquina con CUDA): con TSI-P10, la línea `device=cpu` muestra `'precision': 'fp32'` y "device=cpu: default precision vs fp32" da 0.000e+00; `cuda vs cpu` seguirá en el orden de 0.05 a 0.08, que es la diferencia entre bf16 y fp32.
- `check_cpu_precision_time.py`: las dos líneas dan tiempos del mismo orden.
- Contrato y smoke: `$V -m pytest tools/foundation_compat/tests/test_contract.py --backend tsicl -q -p no:cacheprovider` (3 passed) y lo mismo con `test_smoke.py` (6 passed y 1 omitido con D34 (a); 7 passed con D34 (b)).

Backtest de la guía: con D34 (a) cambia el resultado de la sección de TS-ICL; no hay que reejecutarla en este PR (regla de la serie: la reejecución es de `FOUND-plan-10-rerun`), pero conviene anotar el MAE nuevo en el PR con `evidence/common/backtest_guide.py --model-id taharnbl/TS-ICL --exog`.

## 5. Documentación y contexto de IA

Docstrings (`skforecast/foundation/`):

- `TS`, clase `TSICLAdapter`: Notes (`TS:118-129`): versión mínima, checkpoint por defecto y límites de cada uno, covariables solo de pasado según el checkpoint, `tta`, precisión; parámetros `checkpoint_version`, `context_length` (`TS:40-45`, `TS:179-185`) y `device` (`TS:46-51`, `TS:186-188`); `backend_package` en Attributes. La sección Attributes no tiene entrada para `allow_exog` ni `supports_past_only_covariates`: añadirlas.
- `FM`: docstring de clase (`FM:159-162`, valor por defecto de `checkpoint_version`). Solo con D34 (b): propiedad `supports_past_only_covariates` (`FM:442-459`).

Guía principal `docs/user_guides/foundation-forecasting-models.ipynb` (solo texto, sin reejecutar):

- Tabla "Supported Foundation Models" (celda 11), fila TS-ICL: "Max context length" dice "No hard limit" y debe decir 8192 (v2) o 4096 (v1); "Max horizon" ("No hard limit, set via `steps`") es cierto con la 0.3.0, y se puede añadir que por encima de 720 pasos (672 con el v1) el pronóstico se encadena; "Install command": `pip install "tsicl>=0.3.0"` con la nota de Python >=3.12.
- Introducción de la sección "EDF-Lab TS-ICL" (celda 97): una o dos frases con los requisitos (Python >=3.12, torch <2.10, entorno aparte recomendado porque la instalación puede bajar numpy, pandas y numba) y el checkpoint. Las celdas 98 a 101 no se reejecutan aquí.

Guía de series heterogéneas `docs/user_guides/foundation-forecasting-with-heterogeneous-series.ipynb` (solo markdown):

- Celda 2, fila "Does batching series together change their forecasts?": TS-ICL sale de "Not for Chronos-2, TS-ICL and TabICL: ... identical" y pasa al grupo de "differences of the order of float32 rounding" (TSI-F4 corregido; ruido de 1.9e-06 a 7.6e-06 con series de igual longitud).
- Celda 21: la fila TS-ICL ("Past-only covariates: Yes", "Grouped") y el texto "Past-only covariates are supported" son ciertos con el v2; añadir "with the default checkpoint". Con D34 (b), pasan a "No (ignored with a warning)".
- Celda 18 (mismas columnas por lote): sigue siendo cierta.

Skill y contexto de IA. Las líneas del skill `foundation-forecasting` son de `273f5e4ba`: la #1586, fusionada el mismo día después del commit base, sustituyó `references/adapter-parameters.md` por un fichero por adaptador (`adapter-<nombre>.md`) y uno común (`adapters-common.md`), y sacó del `SKILL.md` lo que es de un solo adaptador. Las demás líneas son de `923fa3152`:

- `skills/foundation-forecasting/SKILL.md`: línea 65 (`pip install tsicl` pasa a `pip install "tsicl>=0.3.0"`, con el requisito `(Python >= 3.12)` en el comentario, como en las líneas de TiRex-2 y TimeH2O); línea 172 (fila de TS-ICL en la tabla de "Choosing a Model": contexto por defecto y máximo; columna "Quantiles", `0.01 grid`, cierta con la 0.3.0; columna "Exog", `past, future`, cierta con el v2, y con D34 (b) pasa a `future`). Las frases generales de cuantiles y de covariables solo de pasado ya no nombran a TS-ICL: remiten a esa tabla. La frase de independencia entre series (línea 129) es de 02 (sección 3.6).
- `skills/foundation-forecasting/references/adapter-tsicl.md` (20 líneas): versión mínima; fila `checkpoint_version` (línea 13: valor por defecto y qué cambia entre v1 y v2); fila `context_length` (línea 14: máximo del checkpoint); fila `device` (línea 15: el texto "falls back to CPU ... so `'mps'` has no effect" es falso con la 0.3.0; describir `auto` según D37 y MPS experimental); una nota sobre `tta` y la precisión. Con D34 (b), además las líneas 70 y 73 de `adapters-common.md` (tabla de covariables solo de pasado).
- `skills/prediction-intervals/SKILL.md:153` (rejilla de TS-ICL): cierta, sin cambios.
- `tools/ai/llms-base.txt`: línea 465 (lista de backends: `tsicl` con `>= 0.3.0, Python >= 3.12`); línea 503 (fila `TSICLAdapter`: contexto); línea 541 (covariables solo de pasado: sin cambios con D34 (a)). No hay viñeta propia de TS-ICL entre las líneas 543-547; añadir una breve si se documentan `tta` y el checkpoint.
- Regenerar con la skill `ai-context-sync` (no editar a mano `AGENTS.md`, `.github/copilot-instructions.md`, `llms-full.txt` ni `docs/llms*.txt`).

Nota de versión para `docs/releases/releases.md`, sección de la versión en desarrollo (hoy 0.28.0; skill `release-note`; el texto final depende de D34 a D37):

```markdown
**Changed**

+ <code>[TSICLAdapter]</code> requires `tsicl>=0.3.0`, which fixes several problems of earlier versions (future exogenous variables dropped when the series of a call had different lengths, quantile levels such as `0.07` rejected, horizons longer than 672 steps failing) and raises an `ImportError` with older versions. The default checkpoint is now `tsicl-v2.ckpt`, with a maximum context of 8192 observations; pass `checkpoint_version="tsicl-v1.ckpt"` to keep the previous one. ([#PR](https://github.com/skforecast/skforecast/pull/PR))

**Fixed**

+ <code>[TSICLAdapter]</code> with `device="cpu"` on a machine with CUDA ran the model in bfloat16 on the CPU, several times slower and with different forecasts than on a machine without CUDA. It now uses float32 whenever the model does not run on CUDA. ([#PR](https://github.com/skforecast/skforecast/pull/PR))
```

Y en el bloque "Before upgrading" (lista plana en la 0.28.0, `releases.md:37-61`):

```markdown
+ TS-ICL: upgrade the backend with `pip install -U "tsicl>=0.3.0"`. The forecasts change with the new backend version and with the new default checkpoint.
```

## 6. Decisiones pendientes

| Id | Decisión | Opciones | Recomendación | Impacto en el plan | Estado |
|---|---|---|---|---|---|
| D29 | Partición de llamadas de TS-ICL con exog (TSI-P1) | (a) no partir y exigir `tsicl>=0.3.0`; (b) `max_series_per_call=1` (una serie por llamada también sin exog); (c) atributo nuevo del contrato, como proponía el plan de noviembre | (a): con la 0.3.0 el defecto no existe. (b) y (c) solo tendrían sentido para seguir admitiendo 0.2.1 | Con (a), ninguno. Con (c) vuelve el solape con BUG-04 | pendiente; se resuelve con D32 |
| D30 | Covariables solo de pasado en TS-ICL (TSI-P2) | (a) `True`; (b) `False` | La que corresponda al checkpoint por defecto: `True` con el v2, `False` con el v1 | Con `False`: tres ficheros de tests, docstring de la propiedad y textos | pendiente; se resuelve con D34 |
| D31 | Niveles de cuantil de TS-ICL (TSI-P3) | (a) nada, lo corrige la versión mínima; (b) traducir a `Decimal` para seguir admitiendo 0.2.1 | (a) | Ninguno | pendiente; se resuelve con D32 |
| D32 | Versión mínima de `tsicl` (TSI-P4) | (a) guarda de horizonte y seguir admitiendo 0.2.1; (b) exigir `tsicl>=0.3.0`; (c) nada | (b) | `backend_package`, `adapters.toml`, comprobación en `_load_model`, nota de versión. Resuelve D29 y D31 | pendiente |
| D33 | `context_length` mayor que el máximo del checkpoint (TSI-P6) | (a) docstring y aviso al cargar; (b) error; (c) solo docstring | (a), con prioridad baja; (c) es aceptable | Aviso y su test | pendiente |
| D34 | Checkpoint por defecto (TSI-P9) | (a) `tsicl-v2.ckpt`, como upstream; (b) seguir en `tsicl-v1.ckpt` y declarar `supports_past_only_covariates=False`; (c) seguir en el v1 sin tocar nada y documentar el v2 | (a). No se ha medido cuál predice mejor | Valor por defecto, textos, métrica de la guía; decide D30 | pendiente, nueva |
| D35 | Precisión de TS-ICL (TSI-P10) | (a) dejar la del backend y documentarla; (b) `fp32` cuando el dispositivo no es CUDA; (c) `fp32` siempre; (d) exponer `precision` como parámetro | (b), más la issue upstream | Orden de carga y resolución del dispositivo, `set_params`, `contracts.py` | pendiente, nueva |
| D36 | `tta` de TS-ICL (TSI-P11) | (a) dejar `"lite"` (valor por defecto del backend) y documentarlo; (b) fijar `"none"`; (c) exponerlo como parámetro | (a); (b) si se prefiere no entregar pronósticos redondeados | Textos; con (b), `contracts.py` y un test | pendiente, nueva |
| D37 | `device="auto"` de TS-ICL en Apple Silicon (TSI-P5) | (a) `auto` elige CUDA o CPU, y `"mps"` solo si se pide; (b) dejar que `auto` elija MPS; (c) bloquear MPS con `mps_fallback_message` | (a), que es el criterio de upstream | Resolución del dispositivo y docstring. Sin probar en MPS | pendiente, nueva |

Relacionada, de `02_common.md`: D-VER (forma de la comprobación de versión de TSI-P4). D-Q ya no afecta a este plan.

## 7. Criterios de aceptación

- [ ] `pytest skforecast/foundation/tests/tests_foundation_models/test_TSICLAdapter.py -x -q`: en verde, con los tests nuevos (más de los 54 casos actuales).
- [ ] `pytest skforecast/foundation/tests/tests_foundation_models/test_get_model_info.py skforecast/foundation/tests/tests_foundation_models/test_backends_compat_config.py skforecast/foundation/tests/tests_foundation_models/test_device_handling.py -q`: en verde. Con D34 (b), también `test_check_exog_columns.py` y `test_predict.py`.
- [ ] Una vez, al terminar: `pytest skforecast/foundation/tests/tests_foundation_models/ -q`.
- [ ] Contrato (3 passed) y smoke (6 passed y 1 omitido con D34 (a)) con `tsicl` 0.3.0, y `python tools/foundation_compat/run.py --adapter tsicl` en verde.
- [ ] Con `tsicl` 0.2.1 instalado, `FoundationModel("taharnbl/TS-ICL").predict(...)` lanza el `ImportError` con el comando `pip install -U "tsicl>=0.3.0"`, antes del `LicenseWarning` y sin descargar pesos.
- [ ] `check_covariates_rollout.py`, `check_quantile_grid.py`, `compare_direct.py` y `verify_backend_direct.py`: los valores de la sección 4.
- [ ] En una máquina con CUDA: `check_cuda_precision.py` muestra fp32 con `device=cpu`, y `check_cpu_precision_time.py`, tiempos del mismo orden en sus dos líneas.
- [ ] Ficheros de IA regenerados con `ai-context-sync` y el check de contexto de IA en verde.
- [ ] Entradas en `docs/releases/releases.md` (skill `release-note`), incluida la de "Before upgrading".
- [ ] Skill `verify` en verde antes del commit.
- [ ] Issue abierta upstream en `EDF-Lab/ts-icl` sobre la precisión `auto` con `device="cpu"` en máquinas con CUDA (si D35 no es (a), o en cualquier caso).

## 8. Fuera de alcance

- Comparar la precisión de v1 y v2, o de `tta="lite"` frente a `"none"`, y medir velocidad más allá de la comprobación de orden de magnitud de TSI-F21.
- Admitir `tsicl` 0.2.1 con ramas por versión.
- Exponer como parámetros del adaptador `inference`, `precision`, `token_budget`, `compile`, `nan_fill`, `tta` y sus opciones, `batch_size`, `allow_covar_forecast`, `point_estimator` o `model_path` (este último roza la fila FOUND-finetune-small del roadmap). Si se quiere alguno, es una funcionalidad nueva con su propia decisión.
- Cambiar el valor por defecto de `context_length` (4096) para aprovechar el contexto de 8192 del v2.
- `taharnbl/TS-ICL-v2` y otros ids aceptados por prefijo: el `model_id` de TS-ICL es una etiqueta y el fichero lo elige `checkpoint_version` (`02_common.md`, sección 3.2).
- Contexto todo NaN (TSI-F24), `stacklevel` de los avisos (TSI-F25), frase común de independencia entre series y helper de versión: `02_common.md`.
- Reejecución de la guía principal: `FOUND-plan-10-rerun`. Invariantes genéricas del smoke y clave `python` por entrada en `adapters.toml`: FOUND-ci-ideas y `10_docs_ci.md`.
- Comportamiento real en MPS (sin hardware) y en CUDA más allá de un caso (una serie con exog, contexto de 512, una GPU de 8 GB). La issue upstream #35 (falta de memoria en GPU de 8 GB con lotes grandes) no se ha intentado reproducir.
- La pregunta de si el v1 se entrenó con covariables solo de pasado (issue upstream #7, abierta).
