# BUG-search-all-trials-nan

Detalle de la fila BUG-search-all-trials-nan de [`dev/ROADMAP.md`](../ROADMAP.md) (sección 4).
El problema, el arreglo propuesto, la prioridad y el orden están en la fila. Este fichero se
borra con la PR que cierre la fila.

## Estado vigente (2026-12-29)

- **Reproducido el 2026-12-29** en `0.29.x` con MASE y todas las series constantes antes de
  los orígenes de predicción: 3 de 3 trials fallan con NaN y el resultado tiene 0 filas. Con
  una sola serie constante ya no pasa (BUG-ms-weighted-average-nan, sección 13).
- **Búsqueda de rejilla**: en el mismo caso, `grid_search_forecaster_multiseries` devuelve
  sus filas con la métrica NaN. Sin comprobar: qué candidato toma `return_best`.
- **Resultado vacío** (2026-11-27): las columnas son `[..., 'params', ..., 'params']` y
  `to_json` falla.
- **Informe externo** (2026-11-27): 20 trials, 22 minutos con `suppress_warnings=True`; solo
  lo vio al guardar los resultados.
- **Código**: las tres funciones bayesianas montan el resultado igual (buscar
  `TrialState.COMPLETE`).
- Los scripts de las reproducciones no están versionados.
