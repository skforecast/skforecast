# QW-arima-partial-auto

Detalle de la fila QW-arima-partial-auto de [`dev/ROADMAP.md`](../ROADMAP.md) (sección 4).
La prioridad, lo que requiere y el orden están en la fila. Este fichero se borra con la PR
que cierre la fila.

## Estado vigente (2026-12-10)

- **El comportamiento**: en `Arima`, la selección automática se activa si `order` o
  `seasonal_order` es `None`. Si solo lo es uno de los dos, la tupla del otro no se respeta
  como orden fijo. Comprobado el 2026-12-10 sobre `0.28.x` con una serie mensual sintética
  de 240 valores (tendencia, estacionalidad de periodo 12 y ruido):
  - `Arima(order=None)` selecciona un modelo no estacional, `(4,1,1)` con `m=1`.
  - `Arima(order=None, seasonal_order=None, m=12)` selecciona `(1,0,0)(1,1,2)[12]`.
  - `Arima(order=None, m=12)` selecciona `(2,1,0)(1,0,0)[12]`: busca términos estacionales
    con la `D=0` de la tupla por defecto de `seasonal_order`.
  - `Arima(order=(3,0,2), seasonal_order=None, m=12)` selecciona `(1,0,0)(1,1,2)[12]`: el
    `(3,0,2)` pedido no se conserva.
- **Medida del estudio del selector** (rama `docs/forecaster-finder`, 2026-11-28): en las 8
  series mensuales y trimestrales, `Arima(order=None, m=...)` da más error que la selección
  completa (`order=None, seasonal_order=None`) en 5, con una mediana del cociente de 1,35.
- **Cambio escrito y retirado**: los commits `3d1abeb6e`, `80bdddc9d` y `d40109e84` de la
  rama `docs/forecaster-finder` (#1550) hacían que la selección automática admitiera solo
  sus dos formas, `order=None` sola (no estacional, `m=1`) y
  `order=None, seasonal_order=None` (estacional con `m`), y que cualquier otra mezcla de
  `None` y tupla lanzara `ValueError` al crear el estimador o en `set_params`, con tests y
  nota de versión. Se retiró de la PR el 2026-12-10 (Javier y Joaquín): no es correcto del
  todo. Con él se perdía la forma no documentada de forzar `d` o `D` con una tupla
  `(0, d, 0)`; la vía explícita serían argumentos `d` y `D` como los de R, pmdarima y
  statsforecast (sin hacer). Los commits siguen en la historia de esa rama (y en
  `refs/pull/1550/head` de GitHub).
- **Por decidir**: qué hacer (un error, un aviso, respetar la tupla, argumentos `d` y `D`
  o solo documentarlo). Mientras tanto, la skill `statistical-models` recomienda poner los
  dos a `None` para una serie estacional.
