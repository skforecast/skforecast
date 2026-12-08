# FOUND-adapters-split

Detalle de la fila FOUND-adapters-split de [`dev/ROADMAP.md`](../ROADMAP.md) (sección 3).
La prioridad, lo que requiere y el orden están en la fila y en la cadena C4 de la sección
11. Este fichero se borra con la PR que cierre la fila.

## Estado vigente (2026-12-08)

- **Qué es**: convertir `skforecast/foundation/_adapters.py` en un paquete
  `skforecast/foundation/_adapters/` con un módulo por adaptador. Es una reorganización
  interna: no cambia la API pública, el comportamiento ni la ruta
  `skforecast.foundation._adapters`. Lo pidió Joaquín el 2026-12-02, tras valorar la
  pregunta de si dividir el archivo.
- **Por qué** (datos del 2026-12-02, rama `feature/timeh2o-adapter`):
  - El archivo tiene 7.333 líneas, el mayor de `skforecast/` (el siguiente,
    `recursive/_forecaster_recursive_multiseries.py`, tiene 5.243). Son 12 adaptadores de
    entre 500 y 750 líneas, más `_ADAPTER_REGISTRY` y `_resolve_adapter`.
  - Los adaptadores casi no dependen unos de otros: solo comparten `_resolve_torch_device`
    (todos los que usan torch) e `_import_timesfm` (los dos TimesFM). Cada uno importa su
    backend dentro de `_load_model`, así que la división no cambia el tiempo de importación.
  - Cada adaptador nuevo toca el mismo archivo (el final y el registro): 43 commits desde el
    2026-09-01, de 7 autores, varios externos que añaden su propio adaptador. Con un módulo
    por adaptador, un adaptador nuevo es un archivo nuevo y una línea en el registro.
  - El resto del paquete ya sigue la convención de una clase principal por módulo
    (`recursive/_forecaster_recursive.py`, `stats/_arima.py`), y los tests de foundation ya
    tienen un archivo por adaptador (`test_ChronosAdapter.py`, ...).
- **Estructura propuesta**:

  ```
  foundation/_adapters/
      __init__.py     # importa las 12 clases, _ADAPTER_REGISTRY y _resolve_adapter
      _base.py        # el actual foundation/_adapter_base.py (_AdapterBase)
      _common.py      # _resolve_torch_device
      _chronos.py
      _timesfm.py     # TimesFM25Adapter y TimesFM3Adapter (comparten _import_timesfm)
      _moirai.py
      _tabicl.py
      _tabpfn.py
      _t0.py
      _tsicl.py
      _nori.py
      _timestral.py
      _tirex2.py
      _timeh2o.py
  ```

  `pyproject.toml` encuentra el subpaquete solo (`include = ["skforecast*"]`).
- **Forecasters guardados**: `FoundationModel` guarda la instancia del adaptador en
  `self.adapter`, y `save_forecaster` admite `ForecasterFoundation` con joblib, pickle y
  cloudpickle (skops no). Un archivo guardado hoy apunta a
  `skforecast.foundation._adapters.<Clase>`. Como `__init__.py` importa las clases para el
  registro, esa ruta sigue existiendo y esos archivos cargan sin código añadido. Falta un
  test que lo compruebe: hoy ningún test de `foundation` guarda ni carga un forecaster. No
  fijar `__module__` en las clases para congelar la ruta. Los archivos guardados después de
  la división apuntarán al submódulo (`..._adapters._chronos.ChronosAdapter`), como
  cualquier otra clase de skforecast.
- **Qué más hay que cambiar en la misma PR** (lo que cita `_adapters.py` o
  `_adapter_base.py` fuera de `dev/`):
  - `.github/workflows/foundation-models-metadata.yml`: su filtro de rutas
    (`skforecast/foundation/_adapters.py`) pasa a `skforecast/foundation/_adapters/**`. Si
    no, la comprobación de metadatos deja de lanzarse sin que nada falle.
  - `.claude/skills/verify/affected.py` (y su `test_affected.py`): la tabla que lleva de un
    archivo cambiado a sus tests.
  - `test_TSICLAdapter.py` (hacia la línea 433): sustituye `_resolve_torch_device` en el
    módulo `_adapters`; tras la división tiene que sustituirla en el módulo de TS-ICL, o el
    test falla.
  - `test_AdapterBase.py` importa de `_adapter_base`.
  - `docs/api/FoundationModel.md`: rutas de mkdocstrings. Sin comprobar si mkdocstrings
    resuelve las clases importadas en `__init__.py`; mejor apuntar a los submódulos.
  - Textos que nombran el archivo: `.claude/rules/foundation.md`,
    `tools/check_foundation_models_metadata.py` (mensaje de error),
    `tools/foundation_compat/adapters.toml` y `tools/foundation_compat/tests/contracts.py`
    (comentarios), y el comentario inicial de `_adapter_base.py`.
  - Sin nota de versión: el módulo es privado y los archivos guardados siguen cargando.
- **Cómo hacerlo**: una PR solo de movimiento, sin editar ninguna línea movida, para que se
  pueda revisar con `git diff --color-moved`. `git blame` no sigue el código movido a otro
  archivo (en GitHub tampoco); en local se sigue con `git blame -C -C`. Los documentos de
  `dev/foundation_adapters_review/` citan líneas de `_adapters.py`: el código se busca por
  nombre de clase o función.
- **Orden**: después de FOUND-timeh2o (#1563), de FOUND-chakrats (#1581, que dejó el
  archivo en 7.960 líneas y 13 adaptadores) y de la PR externa #1532 (abierta, añade el
  adaptador ci-proto en el mismo archivo y entra en la 0.28.0: sección 11, "Selección
  de la 0.28.0"); si #1532 se cierra sin fusionar, deja de bloquear. Antes de
  FOUND-plan-02 a 09, BUG-04 y FOUND-adapter-helpers, que tocan varios adaptadores: así
  cada plan toca solo el módulo de su adaptador. El orden es una propuesta, por valorar
  (cadena C4).
- **Fuera de alcance**: unificar código repetido. Los cuatro métodos auxiliares de TabICL y
  TabPFN (`_get_timestamps`, `_get_future_timestamps`, `_build_context_df` y
  `_build_future_df`) son casi idénticos (similitud textual de 0,99 o más), pero
  compartirlos ya está en FOUND-plan-07 y 08; el resto, en FOUND-adapter-helpers.
