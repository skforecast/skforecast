# MAINT-warnings-stacklevel

## Estado vigente

- **Propuesta del 2026-12-06, por valorar** (prioridad y alcance). Sale de la revisión de
  la #1573, que movió a `skforecast/utils/_save_load.py` los 6 avisos de
  `save_forecaster` y `load_forecaster`, ninguno con `stacklevel`. Corregir solo esos
  dejaría el paquete con dos comportamientos, así que la propuesta es para todos.
- **Qué pasa hoy**: un aviso sin `stacklevel` se atribuye a la línea de skforecast que
  llama a `warnings.warn`. Los paneles de aviso muestran entonces
  `Location : skforecast/utils/utils.py:NNNN` (así aparecen en las salidas guardadas de los
  notebooks de `docs/`), y no la línea del usuario que lo provocó.
- **Lo que ya existe**: `_find_stack_level` (`skforecast/utils/_warnings.py`) calcula el
  `stacklevel` del primer frame fuera del paquete (los tests de skforecast cuentan como
  código de fuera). Solo lo usan 11 avisos de `model_selection/_utils.py`, y sus tests
  comprueban que el aviso señala al llamador (`test_search_warnings.py`).
- **Recuento** del 2026-12-06 sobre `0.28.x` (`7e30086c2`): llamadas a `warnings.warn` del
  paquete, sin tests, leídas con `ast`. "Dinámico" es `_find_stack_level` o una variable
  que la función calcula con él; "fijo", un número, también cuando llega como parámetro
  (`_resolve_torch_device`, `_warn_deprecated_params` y `_warn_nan_training_rows` lo
  reciben así de quien las llama).

  | Subpaquete | Total | Dinámico | Fijo | Sin `stacklevel` |
  |---|---|---|---|---|
  | `utils` | 43 | 0 | 1 | 42 |
  | `model_selection` | 29 | 11 | 1 | 17 |
  | `recursive` | 27 | 0 | 0 | 27 |
  | `stats` (con sus modelos) | 40 | 0 | 4 | 36 |
  | `foundation` | 15 | 0 | 15 | 0 |
  | `preprocessing` | 11 | 0 | 3 | 8 |
  | `drift_detection` | 8 | 0 | 0 | 8 |
  | `direct` | 6 | 0 | 0 | 6 |
  | Resto (`datasets`, `deep_learning`, `exceptions`, `feature_selection`, `plot`) | 11 | 0 | 6 | 5 |
  | **Total** | **190** | **11** | **30** | **149** |

- **Lo que cambia para el usuario**: el `Location` de los paneles y el módulo al que se
  atribuye el aviso. Un `warnings.filterwarnings(..., module="skforecast...")` deja de
  aplicarse a los avisos que pasen a señalar el código del usuario; los filtros por
  categoría y `suppress_warnings` no cambian. Necesita una línea en la nota de versión.
- **Foundation, decidido el 2026-12-09**: sus `stacklevel` fijos pasan a
  `_find_stack_level` en esta fila, en un PR propio (`chore/foundation-warning-stacklevel`)
  que no espera al resto del paquete, y no dentro de FOUND-plan-02. Son 19 valores en
  `923fa3152` (las 15 llamadas de la tabla más los 4 que Moirai-2, Timestral, TimeH2O y
  ci-proto pasan a `_resolve_torch_device`); la lista y los tests están en las secciones
  3.5 y 4 de `dev/foundation_adapters_review/02_common.md`, y el criterio de aceptación en
  su sección 8. Medido el 2026-12-09: con `_find_stack_level`, el `LicenseWarning` de un
  modelo foundation pasa de señalar una línea del adaptador a señalar la línea del usuario
  (`evidence/cross_cutting/warning_locations_2026-12-09.log` de esa carpeta). Los otros 18
  valores no se han simulado.
  Desde #1591 (2026-12-11) hay una llamada más con `stacklevel` fijo en `FoundationModel`:
  el `IgnoredArgumentWarning` de `past_only_exog` para los adaptadores sin covariables
  solo pasadas (`_warn_past_only_exog_not_supported`, desde el constructor y desde
  `set_params`). Cuando `set_params` llega a través de `ForecasterFoundation.set_params`,
  el aviso señala esa línea y no la del usuario.
- **Sin decidir**: si los `stacklevel` fijos del resto del paquete pasan también a
  `_find_stack_level`. Cómo se comportan los avisos que vienen de procesos de joblib y se
  reemiten en el proceso principal (`_reemit_worker_warnings`): sin mirar.
- **Al hacerlo**: un test por aviso o por grupo que compruebe que señala al llamador, como
  los de `model_selection`; reejecutar los notebooks de `docs/` cuyos paneles de aviso
  cambien, o aceptar que se actualicen en la siguiente reejecución. Se puede repartir por
  subpaquetes, en varias PRs.
