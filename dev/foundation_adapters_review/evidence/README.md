# dev/foundation_adapters_review/evidence

Material de la revisión (2026-11-06) de la alineación del código de 9 adaptadores foundation de skforecast con la última versión de sus backends y checkpoints. Base: rama `docs/foundation-adapters-review` desde `origin/0.27.x` (skforecast 0.27.0 en desarrollo), commit `d9b8f4f`. Solo diagnóstico: nada fuera de `dev/foundation_adapters_review/` se ha modificado. Los planes de implementación están en la carpeta superior (`../README.md`); las rutas relativas de este fichero parten de `evidence/`. Timestral y TimeH2O quedan fuera. No contiene medidas de velocidad ni comparaciones de precisión entre versiones o variantes.

Todos los comandos se ejecutan desde la raíz del repositorio.

> **2026-12-09.** Para los planes 02 y 03 la evidencia se repitió contra `0.28.x` (`923fa3152`), en Windows y con las versiones nuevas de los backends: ver la sección "Repetición del 2026-12-09 (planes 02 y 03)", al final. El resto de este fichero describe la revisión de noviembre (Linux, `0.27.x`) y no se ha reescrito.

## Estructura

```
dev/foundation_adapters_review/
├── README.md                       índice de los planes de implementación
├── 01_t0.md ... 10_docs_ci.md      un plan por pull request
└── evidence/
    ├── README.md                   este fichero
    ├── diagnosis_report.md         diagnóstico completo y verificado
    ├── cross_cutting.md            revisión transversal
    ├── common/                     utilidades compartidas
    │   ├── make_env.sh             crea ~/.venvs/fm-review-<key> y escribe evidence/<key>/pip-freeze.log
    │   ├── pypi_info.py            historial de versiones de un paquete en PyPI
    │   ├── hub_info.py             listado del Hub (sha, fechas, licencia, gated, tamaño)
    │   └── backtest_guide.py       backtesting de la tabla comparativa de la guía de usuario
    ├── cross_cutting/              sondas del código común de skforecast/foundation
    │   ├── probe_shared.py
    │   └── probe_shared.log
    └── <key>/                      una carpeta por adaptador
        ├── env.log, pip-freeze.log   creación del entorno y versiones exactas (git los ignora)
        ├── ci_baseline*.log        extracto del job del CI (run 42212742430, 2026-11-06)
        ├── contract.log, smoke.log, unit_tests.log
        ├── compare_direct.py/.log  adaptador frente a llamada directa al backend
        ├── *.py / *.log            comprobaciones específicas (cada script imprime sus versiones)
        └── verification/       segunda pasada independiente: verification.md, scripts y logs
```

Claves (`<key>`, iguales a las entradas de `tools/foundation_compat/adapters.toml`): `t0`, `tsicl`, `timesfm25`, `timesfm3`, `chronos`, `moirai`, `tabpfn`, `tabicl`, `nori`.

Los `__pycache__/` de `common/` y `t0/` no forman parte del material. Los logs (`*.log`) se añaden con `git add -f`.

## Reglas de ejecución

- Los entornos viven fuera del repositorio, en `~/.venvs/fm-review-<key>`; nunca se usa el python del entorno principal.
- Hugging Face: el token, si hace falta, lo inyecta el proxy de red. No definir `HF_TOKEN` ni llamar a `login()`.
- TabPFN: ejecutar con `TABPFN_DISABLE_TELEMETRY=1 TABPFN_NO_BROWSER=1`. Sin `TABPFN_TOKEN` los pesos de TabPFN-3.5 no se descargan y el smoke real falla con `TabPFNLicenseError`.
- Código upstream: clones git en `~/fm-review-src/<repo>` (fuera del repositorio), solo para lectura.
- Comprobar el disco (`df -h ~`) antes de descargar checkpoints grandes.
- `common/backtest_guide.py` solo se usa para medir antes y después de un cambio de código que pueda alterar predicciones.

## Versiones usadas

Sacadas de los `<key>/requirements-freeze.txt` de la revisión, borrados en `a1a837b4a` (se leen con `git show a1a837b4a^:dev/foundation_adapters_review/evidence/<key>/requirements-freeze.txt`): GitHub lee cualquier `requirements*.txt` como un manifiesto de dependencias, y sus versiones fijadas abrían alertas de Dependabot. Por eso `make_env.sh` escribe ahora `<key>/pip-freeze.log`, que git ignora como los demás logs.

Todos los entornos: Python 3.12.3, skforecast 0.27.0 editable, Linux x86_64, 4 CPU (Intel Xeon 2.10 GHz), 15 GB de RAM, sin GPU.

| key | Backend | torch | numpy | pandas | huggingface-hub | Otros |
|---|---|---|---|---|---|---|
| t0 | tfc-t0 0.6.0 | 2.15.0+cpu | 2.5.4 | 2.3.3 | 2.4.0 | scikit-learn 1.9.1, scipy 1.18.1 |
| t0 (aux. `-032`) | tfc-t0 0.3.2 | 2.15.0+cpu | 2.5.4 | 2.3.3 | 2.4.0 | `t0/requirements-freeze-032.txt` (borrado en `a1a837b4a`) |
| tsicl | tsicl 0.2.1 | 2.9.1+cpu | 2.5.4 | 2.3.3 | 2.4.0 | scikit-learn 1.9.1 |
| timesfm25 | timesfm 3.0.2 | 2.15.0+cpu | 2.5.4 | 2.3.3 | 2.4.0 | scikit-learn 1.9.1 |
| timesfm3 | timesfm 3.0.2 | 2.15.0+cpu | 2.5.4 | 2.3.3 | 2.4.0 | scikit-learn 1.9.1 |
| chronos | chronos-forecasting 2.3.2 | 2.15.0+cpu | 2.5.4 | 2.3.3 | 2.4.0 | transformers 5.22.1, accelerate 1.15.0 |
| moirai | uni2ts 2.0.0 | 2.4.1+cpu | 1.26.4 | 2.3.3 | 2.4.0 | scipy 1.17.1 (override), gluonts 0.14.3 |
| tabpfn | tabpfn-time-series 1.4.0, tabpfn 9.2.0 | 2.15.0+cpu | 2.5.4 | 2.3.3 | 1.33.0 | tabpfn-client 0.7.1, gluonts 0.17.0, scikit-learn 1.9.0 |
| tabicl | tabicl 2.2.0 | 2.15.0+cpu | 2.5.4 | 2.3.3 | 2.4.0 | scikit-learn 1.9.1 |
| nori | synthefy-nori 0.23.0 | 2.13.0+cpu | 2.5.4 | 2.3.3 | 1.33.0 | scikit-learn 1.9.1, scipy 1.18.1 |

## Recrear los entornos

Uso general: `bash dev/foundation_adapters_review/evidence/common/make_env.sh <key> "<requisito del backend>" <python> [requisitos extra]`.

```bash
# T0: con tfc-t0 0.6.0 el paquete base no trae torch; se añadió el runtime después
bash dev/foundation_adapters_review/evidence/common/make_env.sh t0 "tfc-t0" 3.12
uv pip install --python ~/.venvs/fm-review-t0/bin/python --torch-backend cpu \
    torch einops rotary-embedding-torch safetensors
# T0 de referencia (0.3.2)
uv venv ~/.venvs/fm-review-t0-032 --python 3.12
uv pip install --python ~/.venvs/fm-review-t0-032/bin/python --torch-backend cpu \
    -e . pytest "tfc-t0==0.3.2"

bash dev/foundation_adapters_review/evidence/common/make_env.sh tsicl "tsicl" 3.12
bash dev/foundation_adapters_review/evidence/common/make_env.sh timesfm25 "timesfm[torch]" 3.12
bash dev/foundation_adapters_review/evidence/common/make_env.sh timesfm3 "timesfm[torch]" 3.12
bash dev/foundation_adapters_review/evidence/common/make_env.sh chronos "chronos-forecasting" 3.12
UV_OVERRIDE=dev/foundation_adapters_review/evidence/moirai/overrides.txt \
    bash dev/foundation_adapters_review/evidence/common/make_env.sh moirai "uni2ts" 3.12
bash dev/foundation_adapters_review/evidence/common/make_env.sh tabpfn "tabpfn-time-series>=1.3" 3.12
bash dev/foundation_adapters_review/evidence/common/make_env.sh tabicl "tabicl[forecast]" 3.12
bash dev/foundation_adapters_review/evidence/common/make_env.sh nori "synthefy-nori" 3.12
```

Entornos auxiliares para versiones antiguas (mismo patrón; `<v>` es la versión):

```bash
uv venv ~/.venvs/<nombre> --python 3.12
uv pip install --python ~/.venvs/<nombre>/bin/python --torch-backend cpu -e . pytest "<paquete>==<v>"
```

| Entorno | Paquetes | Para |
|---|---|---|
| `fm-review-timesfm3-v300` | `timesfm[torch]==3.0.0` | mensaje de import (TFM3-F3) |
| `fm-review-timesfm25-oldhf` | `timesfm[torch]==2.0.0/2.0.1/2.0.2/3.0.2` con `huggingface_hub==0.36.0` | workaround y cuantiles autorregresivos (T25-F5, F6) |
| `fm-review-chronos-old` | `chronos-forecasting==2.1.0` y `==2.2.0` | mínimo real (CHR-F3) |
| `fm-review-tabicl-<v>` | `tabicl[forecast]==2.0.2` y `==2.0.3` | mínimo real (TAB-F2) |
| `fm-review-tabpfn-130` | `tabpfn-time-series==1.3.0` (tabpfn 9.0.0) | mínimo declarado (TPF-F7) |
| `fm-review-nori-old` | `synthefy-nori==0.21.1` y `==0.18.2` | Nori-1-5 y NaN en X (NORI-F4, F11) |

## Volver a ejecutar las comprobaciones

Con `PY=~/.venvs/fm-review-<key>/bin/python` y `KEY=<key>`:

```bash
# Contrato y smoke de tools/foundation_compat
$PY -m pytest tools/foundation_compat/tests/test_contract.py --backend $KEY -q -p no:cacheprovider
$PY -m pytest tools/foundation_compat/tests/test_smoke.py --backend $KEY -q -p no:cacheprovider
# Opcional: flujo completo del CI (crea su propio entorno temporal)
python tools/foundation_compat/run.py --adapter $KEY
# Tests unitarios del adaptador (nombres de fichero abajo)
$PY -m pytest skforecast/foundation/tests/tests_foundation_models/test_<Adapter>.py -q -p no:cacheprovider
# PyPI y Hub
$PY dev/foundation_adapters_review/evidence/common/pypi_info.py <paquete>
$PY dev/foundation_adapters_review/evidence/common/hub_info.py <autor> --prefix <prefijo>
```

Ficheros de tests unitarios: `test_T0Adapter.py`, `test_TSICLAdapter.py`, `test_TimesFM25Adapter.py`, `test_TimesFM3Adapter.py`, `test_ChronosAdapter.py`, `test_MoiraiAdapter.py`, `test_TabPFNAdapter.py`, `test_TabICLAdapter.py`, `test_NoriAdapter.py`.

Scripts por adaptador (todos con `~/.venvs/fm-review-<key>/bin/python <ruta>` salvo que se indique):

- **t0**: `t0/compare_direct.py` (también con `fm-review-t0-032`), `t0/options_060.py`, `t0/registry_and_loading.py`, `t0/check_load_errors.py`, `t0/check_config_ignored.py`, `t0/adapter_no_torch.py`, `t0/backtest_t0.py` (antes y después de `trim_leading_missing`, usa `t0/t0_shim.py`); verificación: `t0/verification/verify_t0.py`, `no_torch_import.py`, `config_fields.py`, `load_errors.py`, `past_covariates.py`, `hetero_trim.py`.
- **tsicl**: `tsicl/compare_direct.py`, `check_covariates_rollout.py`, `check_padding_option.py`, `check_quantile_grid.py`, `check_registry_options.py`; verificación: `tsicl/verification/verify_backend_direct.py`, `check_quantile_exact_types.py`.
- **timesfm25**: `timesfm25/compare_direct.py`, `registry_and_loading.py`, `hub_checks.py`, `check_import_errors.py`, `check_flip_ar_quantiles.py` (también con `fm-review-timesfm25-oldhf`), `check_workaround.py` (con `fm-review-timesfm25-oldhf`); verificación: `timesfm25/verification/verify_direct.py`, `verify_registry_checkpoints.py`, `verify_batch_size.py`, `verify_all_nan_context.py`, `verify_all_nan_old_numpy.py <ruta a timesfm_2p5_base.py>`.
- **timesfm3**: `timesfm3/compare_direct.py`, `batch_invariance.py`, `check_import_errors.py` y `check_import_fix.py` (también con `fm-review-timesfm3-v300`); verificación: `timesfm3/verification/check_p1_probe.py` y `check_guide_fold0.py`.
- **chronos**: `chronos/compare_direct.py [model_id ...]`, `capabilities_check.py`, `all_nan_context.py`, `signature_check.py`, `old_backend_check.py` (con `fm-review-chronos-old`), `backtest_patch.py` (backtest de la guía con el parche de CHR-P4); verificación: `chronos/verification/single_series_cross_learning.py`.
- **moirai**: `moirai/compare_direct.py`, `covariates_probe.py`, `set_params_reload.py`, `misc_checks.py`, `all_nan_context.py`; verificación: `moirai/verification/extra_checks.py`.
- **tabpfn** (con `TABPFN_DISABLE_TELEMETRY=1 TABPFN_NO_BROWSER=1`): `tabpfn/compare_direct.py`, `capabilities_check.py`, `heterogeneous_check.py`, `probe_int_timestamps.py`; verificación: `tabpfn/verification/feature_level_check.py`, `nontrivial_check.py`, `real_weights_v2_check.py` (checkpoint público `Prior-Labs/TabPFN-v2-reg`, sin token), `categorical_v2_check.py`, `test_p1_pytest_warns.py` (con `-m pytest`).
- **tabicl**: `tabicl/compare_direct.py`, `capabilities_check.py`, `resolve_adapter.py`, `stderr_redirect_check.py <True|False>`, `proto_fixes.py`; verificación: `tabicl/verification/verify_tabicl.py`.
- **nori**: `nori/compare_direct.py`, `edge_cases.py [model_id]`, `patch_keep_nan_covariates.py nan-check` y `patch_keep_nan_covariates.py guide --variant current|patched --out ...`; verificación: `nori/verification/verify_nori.py`, `dataframe_numeric_check.py`, `old_backend_check.py` y `old_backend_nan_x.py` (con el entorno antiguo).
- **transversal**: `~/.venvs/fm-review-chronos/bin/python dev/foundation_adapters_review/evidence/cross_cutting/probe_shared.py`.

Backtest de la guía (solo antes y después de un cambio que altere predicciones):

```bash
~/.venvs/fm-review-<key>/bin/python dev/foundation_adapters_review/evidence/common/backtest_guide.py \
    --model-id <model_id> --exog --out dev/foundation_adapters_review/evidence/<key>/<nombre>.csv
```

## Repetición del 2026-12-09 (planes 02 y 03)

> `tsicl/` y `../03_tsicl.md` se borraron el 2026-12-17, con el plan 03 hecho (#1589). Se leen
> con `git show v0.28.0:dev/foundation_adapters_review/<ruta>`.

Base: `0.28.x` en `923fa3152`. Los logs muestran `5ba4674da`: es ese mismo commit antes de que el 2026-12-09 se reescribiera el historial de `0.28.x`, con el paquete `skforecast/` idéntico. Máquina: Windows 11, con una GPU CUDA de 8 GB. No se usaron los entornos `~/.venvs/fm-review-<key>` (eran de la máquina Linux de noviembre), sino tres entornos, todos con el skforecast del checkout (`PYTHONPATH=<raíz del repo>`):

| Entorno | Contenido | Para |
|---|---|---|
| Desarrollo | Python 3.13.18, numpy 2.5.5, pandas 3.1.1, torch 2.14.1+cu130; chronos-forecasting 2.3.2, timesfm 3.0.2, tabicl 2.2.0, synthefy-nori 0.23.0, tsicl 0.2.1, timestral 1.0.0, h2ofm 0.43.1, yhatmodels 0.1.3 | Sondas de `cross_cutting/`, línea base de TS-ICL con 0.2.1 (etiqueta `tsicl021`) y pruebas de CUDA |
| `venv-tsicl030` | Python 3.12.3, tsicl 0.3.0, torch 2.9.1+cpu, numpy 2.3.5, pandas 3.0.6, numba 0.63.1, aeon 1.6.0, scikit-learn 1.9.1 | TS-ICL con 0.3.0 (etiquetas `tsicl030_v1` y `tsicl030_v2`), contrato, smoke y unitarios |
| `venv-chronos300` | Python 3.12.3, chronos-forecasting 3.0.0, torch 2.15.0+cpu, numpy 2.5.5, pandas 3.1.2, transformers 5.27.0 | Contexto todo NaN y tipos de cuantil con Chronos-2 |

Los dos entornos aparte se crearon con `python -m venv` y `pip` (receta en la sección 1 de `../03_tsicl.md`); `make_env.sh` no se usó, porque instala skforecast en modo editable y aquí se usa el checkout por `PYTHONPATH`. Para las pruebas de CUDA con `tsicl` 0.3.0 (etiqueta `_overlay`), `tsicl` 0.3.0 y `aeon` 1.6.0 se instalaron sin sus dependencias en un directorio aparte (`pip install --no-deps --target <dir>`), que se antepuso al `PYTHONPATH` del entorno de desarrollo, el que tiene torch con CUDA.

Ficheros nuevos:

- `common/run_evidence.py <script> [--ckpt tsicl-v2.ckpt]`: ejecuta un script de evidencia con el skforecast del checkout. Hace que `importlib.metadata.version("skforecast")` devuelva la versión del checkout (los scripts la imprimen y fallarían sin la distribución instalada) y, con `--ckpt`, cambia el checkpoint por defecto de `TSICLAdapter` solo en ese proceso. No pasa argumentos al script: los que los necesitan se ejecutan directamente.
- `cross_cutting/` (plan 02): `all_nan_context_backends.py <model_id>`, `all_nan_cold_start.py <model_id> [cross]` (sonda de la decisión D11: si una serie sin observaciones en el contexto se predice de forma útil cuando hay covariables o series relacionadas; ejecutada con Chronos-2 y TabICL), `quantile_types_backends.py <model_id>`, `warning_locations.py <model_id> [--all-nan] [--dynamic]` (un proceso por modelo, con los pesos reales) y `version_check_semantics.py` (no necesita ningún backend). Logs: `<script>_2026-12-09.log`, con un bloque por modelo, más `probe_shared_2026-12-09.log` y `hub_listing_2026-12-09.log` (listado del Hub de los 15 prefijos del registro).
- `tsicl/` (plan 03): `check_backend_upgrade.py <salida>.npz [checkpoint]` y `--compare <a>.npz <b>.npz` (qué cambia al actualizar de 0.2.1 a 0.3.0; los `.npz` no se guardan en el repositorio), `check_rollout_levels.py [checkpoint]`, `check_cuda_precision.py [checkpoint]` y `check_cpu_precision_time.py [checkpoint]` (los dos últimos, solo con torch CUDA). Logs en `tsicl/rerun_2026-12-09/<script>__<etiqueta>.log`.

Scripts de noviembre que se editaron para que funcionen con el código actual y en Windows (el fake de Chronos está en `fixtures_chronos.py`, `supported_quantiles` va en minúsculas, y las rutas de los tracebacks llevan barra invertida): `cross_cutting/probe_shared.py` (que además comprueba el id nuevo `t0-gamma-onnx-fp16`), `tsicl/check_covariates_rollout.py`, `tsicl/check_quantile_grid.py`, `tsicl/verification/check_quantile_exact_types.py` y `tsicl/verification/verify_backend_direct.py`. Los logs de noviembre (`<script>.log`) no se han tocado.

Cómo se ejecutó (Git Bash; `V` es el Python de `venv-tsicl030`):

```bash
export PYTHONPATH="<raíz del repo>" PYTHONIOENCODING=utf-8
R=dev/foundation_adapters_review/evidence
$V $R/common/run_evidence.py $R/tsicl/check_covariates_rollout.py < /dev/null                      # tsicl030_v1
$V $R/common/run_evidence.py $R/tsicl/check_covariates_rollout.py --ckpt tsicl-v2.ckpt < /dev/null # tsicl030_v2
$V $R/tsicl/check_rollout_levels.py tsicl-v2.ckpt < /dev/null
$V -m pytest tools/foundation_compat/tests/test_contract.py --backend tsicl -q -p no:cacheprovider
```

Las listas completas de comandos y los valores esperados están en la sección 4 de `../02_common.md` y de `../03_tsicl.md`.

Notas de esta repetición:

- En los logs, las rutas absolutas de la máquina se recortaron (quedan relativas a la raíz del repositorio o al paquete instalado) y se quitaron las líneas de progreso de las descargas; el resto es la salida tal cual.
- Caché de Hugging Face: al descargar `tsicl-v2.ckpt`, `refs/main` de `taharnbl/TS-ICL` pasa a una instantánea que no contiene `tsicl-v1.ckpt` hasta que se vuelve a pedir con conexión. Con `HF_HUB_OFFLINE=1` la carga del otro checkpoint falla (`LocalEntryNotFoundError`).
- Sin medir: Moirai-2, TabPFN-TS, TiRex-2, ci-proto y T0 (no instalados), `tabicl` 2.2.1, `synthefy-nori` 0.24.0 y cualquier cosa en MPS.

## Notas

- Algunos `env.log` contienen la ruta del intérprete del sistema (`/usr/bin/python3.12`) tal como la imprime `uv`.
- Los entornos auxiliares marcados como temporales se borraron por falta de disco; se recrean con el patrón anterior.
- Los ficheros `upstream_*.log` (issues, cuerpos de issues, diffs y títulos de commits) reproducen el texto upstream tal cual, incluidos guiones largos (U+2013, U+2014) que no se han sustituido para no alterar la evidencia.
