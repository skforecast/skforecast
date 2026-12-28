# FOUND-representative-model-id

Detalle de la fila FOUND-representative-model-id de [`dev/ROADMAP.md`](../ROADMAP.md)
(sección 3). La prioridad, lo que requiere y el orden están en la fila. Este fichero se borra
con la PR que cierre la fila.

## Estado vigente (2026-12-28)

- **Qué es**: renombrar `default_model_id` a `representative_model_id`. Nombre decidido por
  Joaquín el 2026-12-16.
- **Por qué**: el nombre sugiere que `FoundationModel` carga ese modelo cuando no se indica
  otro, y no es así: `model_id` siempre es obligatorio. El atributo es el modelo con el que
  se describe cada adaptador: `list_adapters` construye la fila de cada clase con
  `get_model_info(cls.default_model_id)`, el comprobador de metadatos del Hub
  (`tools/check_foundation_models_metadata.py`) lo recibe a través de `list_adapters`, y
  los tests genéricos (`test_AdapterBase.py`, `test_list_adapters.py`) lo usan para crear
  cada adaptador con un id válido. Desde #1618, el
  hook del catálogo (`tools/docs/hooks/foundation_catalog.py`) lo usa como primer id de
  cada modelo, en el script de ejemplo de la página y para buscar su resultado en el
  benchmark. Con Chronos-3 la confusión es concreta: el representante
  es `amazon/chronos-3-small` (era `-tiny` hasta el 2026-12-16), pero el alias `amazon/chronos-3` carga `amazon/chronos-3-base`.
- **Qué hay hecho**: en la PR #1613 (FOUND-chronos3), el docstring
  del atributo en los 15 adaptadores y el de `FoundationModelInfo` dicen ya que es el modelo
  que representa al adaptador y que no es un valor por defecto; también
  `tools/ai/llms-base.txt` y `skills/foundation-forecasting/references/adapters-common.md`.
- **Qué es público**: el campo de `FoundationModelInfo` (lo devuelve `get_model_info`) y la
  columna de `list_adapters(as_frame=True)`, desde la 0.26.0 (#1324); el atributo de clase
  está en el docstring de cada adaptador. La guía de foundation muestra la columna.
- **Qué hay que cambiar**: el atributo en los 15 adaptadores, `_required_class_attributes`
  de `_AdapterBase`, `FoundationModelInfo` y `_model_info.py`, los tests que lo leen, el
  contexto de IA (`llms-base.txt`, `adapters-common.md`), la guía de foundation (salida de
  `list_adapters`), `tools/docs/hooks/foundation_catalog.py`,
  `benchmarks/foundation_models/README.md` y la nota de versión.
- **Decidido por Joaquín el 2026-12-28**: cambio directo, sin alias deprecado, con una línea
  en "Before upgrading". Motivos: un alias solo se puede hacer limpio en el campo de
  `FoundationModelInfo` (la columna de `list_adapters` no se puede deprecar, y el atributo
  de clase necesitaría un descriptor en `_AdapterBase`); el precedente de
  `SUPPORTED_QUANTILES`, que pasó a `supported_quantiles` en la 0.28.0 sin alias; y que
  quien lea el nombre viejo recibe un `AttributeError` o un `KeyError` inmediato, no un
  resultado erróneo. La búsqueda de código de GitHub en la organización (2026-12-28) solo
  encuentra el nombre, fuera de este repositorio, en la copia de `llms-base.txt` de
  skforecast-ai; esa búsqueda va por índice y puede no ser completa.
- **Cuándo**: antes de los planes de adaptador (sección 11 del roadmap, "Bloque de
  foundation: orden de trabajo"), para que los planes y la elección del modelo de referencia
  de Nori (D28) escriban ya el nombre final. La salida guardada de `list_adapters` en la
  guía de foundation se actualiza a mano, y la reejecución final (FOUND-plan-10-rerun) la
  regenera.
