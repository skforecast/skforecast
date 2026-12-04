# MAINT-utils-save-load-module

Detalle de la fila MAINT-utils-save-load-module de [`dev/ROADMAP.md`](../ROADMAP.md)
(sección 8). La prioridad, lo que requiere y el orden están en la fila. Este fichero se
borra con la PR que cierre la fila.

## Estado vigente (2026-12-04)

- **Qué se mueve**: el bloque continuo de `skforecast/utils/utils.py` que va de
  `_decompose_offset` a `load_forecaster` (unas 1.500 líneas el 2026-12-04, con los cambios
  de `load_forecaster` de la #1569). Incluye las funciones `_decompose_*` y `_compose_*`,
  `_check_time_zone_name`, `_skops_decompose_forecaster`, `_skops_reconstruct_forecaster`,
  las constantes `_SKOPS_*` y las funciones auxiliares de skops,
  `_get_source_with_imports`, `save_forecaster`, `_add_note_pandas_3_file`,
  `_add_note_pytz_not_installed` y `load_forecaster`. Buscar el bloque por nombre: las
  líneas cambian. Antes de moverla, comprobar con `grep` que ninguna de esas funciones la
  usa otro código de `utils.py` fuera del bloque.
- **Destino**: un módulo privado de `skforecast/utils/`. Nombre propuesto, por valorar:
  `_save_load.py`. Importa de `.utils` lo que necesite (`check_optional_dependency` y
  otras).
- **Solo mover**: el mismo código, sin cambios de comportamiento ni de mensajes, en una PR
  sin otros cambios, para que el diff se pueda revisar como un movimiento
  (`git diff --color-moved`, `git blame -C`).
- **Rutas de import que no cambian**:
  - `from skforecast.utils import save_forecaster, load_forecaster`: la reexporta
    `skforecast/utils/__init__.py`.
  - `skforecast.utils.utils.save_forecaster` y `skforecast.utils.utils.load_forecaster`
    tienen que seguir importándose, porque es la ruta que muestra la referencia de la API
    (`docs/api/utils.md`) y puede haber código de usuarios que la use. Cuidado con la
    importación circular: el módulo nuevo importa de `utils.py`, así que `utils.py` no puede
    importarlo al principio (opciones: importarlo al final del fichero, o un `__getattr__`
    de módulo).
- **Qué hay que actualizar**:
  - `docs/api/utils.md`: la ruta de mkdocstrings de las dos funciones.
  - `docs/releases/releases.md`: las definiciones de enlace `[save_forecaster]` y
    `[load_forecaster]` del final (anchors `#skforecast.utils.utils.save_forecaster` y
    `#skforecast.utils.utils.load_forecaster`).
  - Tests de `skforecast/utils/tests/tests_utils/`: los imports de las funciones privadas
    en `test_skops_decompose_compose.py`; en `test_save_load_forecaster.py`, los parches
    de `skforecast.utils.utils.joblib.load` y `skforecast.utils.utils.pickle.load`, y el
    test de `trusted=True` que usa `skforecast.utils.utils.Path` como clase que un módulo
    importa pero no define (debe seguir usando una clase así, del módulo nuevo o de otro);
    y el import de `_SKOPS_MIN_VERSION` en `test_check_optional_dependency.py`.
- **Sin nota de versión**: es un cambio interno sin efecto para los usuarios. El contexto IA
  no cambia (usa `skforecast.utils`).
- **Comprobación**: los tests de `skforecast/utils/tests/tests_utils/` con pandas 2 y pandas
  3, `ruff`, y que `mkdocs build` resuelve la página de la API de utils.
