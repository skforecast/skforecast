# BUG-07

Detalle de la fila BUG-07 de [`dev/ROADMAP.md`](../ROADMAP.md) (sección 5).
La prioridad, lo que requiere y el orden están en la fila. Este fichero se borra con la PR
que cierre la fila.

## Estado vigente (2026-12-28)

- **Qué pasa**: el formato largo con MultiIndex (ID de la serie y fecha) solo funciona si lo
  crea `reshape_series_wide_to_long`, que deja la frecuencia en el nivel de fechas. Con
  `df.set_index(["series_id", "date"])`, la forma habitual de cargar un panel desde un CSV o
  una base de datos, el nivel no tiene frecuencia y `check_preprocess_series` lanza un
  `ValueError` que empieza por "If `series` is a dictionary", aunque no se haya pasado un
  diccionario.
- **A qué afecta**: a todo lo que llama a `check_preprocess_series`:
  `ForecasterRecursiveMultiSeries`, el backtesting y las búsquedas multiserie y
  `ForecasterFoundation`. Las guías de multiserie y de foundation presentan el MultiIndex
  como entrada válida, sin esa condición.
- **Reproducido el 2026-12-28** en `0.29.x` (Python 3.13, pandas 3.1.1), con tres series
  diarias completas de 120 observaciones y `ForecasterRecursiveMultiSeries` con Ridge: con
  `reshape_series_wide_to_long`, `fit` funciona; con `set_index`, `ValueError`. La exog
  larga creada con `set_index` sí funciona: la diferencia es solo de `series`. Script no
  versionado.
- **Decidido por Joaquín el 2026-12-28**: corregir el código, no solo la documentación.
  Cuando una serie del MultiIndex llega sin frecuencia, se infiere. Si no se puede (fechas
  con huecos, menos de tres observaciones), un error propio del MultiIndex que nombra las
  series y remite a `reshape_series_long_to_dict(..., freq=...)`. Dos límites: no se
  rellenan huecos de forma implícita (para eso está esa función, que pide `freq` y avisa), y
  no cambia nada de lo que hoy funciona, así que no lleva nota en "Before upgrading".
- **Coste medido** (2026-12-28, portátil sin fijar núcleos, orientativo): `pd.infer_freq`
  cuesta unos 20 microsegundos por serie. Con 100 series de 1.000 observaciones horarias, 2
  ms; con 1.000 series de 1.000, 21 ms; con 5.000 series de 500, 100 ms.
  `check_preprocess_series` tarda hoy 9, 73 y 442 ms con esos mismos paneles cuando el
  MultiIndex trae frecuencia. La inferencia solo se paga cuando falta la frecuencia.
- **En la misma PR**: la errata "If it a" (dos mensajes de `check_preprocess_series`), el
  mensaje de error y alinear `skills/forecasting-multiple-series/SKILL.md` con la guía.
- **Sin comprobar**: índices con zona horaria; frecuencias que `pd.infer_freq` no reconoce
  (por ejemplo, días laborables con festivos); e inferir una sola vez sobre el nivel de
  fechas, que es la unión de las fechas de todas las series, en lugar de serie a serie.
