# FOUND-conformal-intervals

Detalle de la fila FOUND-conformal-intervals de [`dev/ROADMAP.md`](../ROADMAP.md) (sección 3).
La prioridad, lo que requiere y el orden están en la fila. Este fichero se borra con la PR
que cierre la fila.

## Estado vigente (2026-12-27)

- **Qué es**: que `ForecasterFoundation` pueda corregir con el método conformal los intervalos
  que devuelven los modelos, para que su cobertura se acerque a la nominal. La idea de elegir
  entre `native` (los intervalos tal como salen del adaptador) y `conformal` es de Joaquín
  (2026-12-27). El diseño de abajo es una propuesta, por valorar.
- **Primer paso, el estudio**: no hay ninguna medida todavía. Decide si se implementa.
- **Prioridad**: estaba en el backlog sin fila (P4, aplazada en el triaje de la 0.27.0). P3 es una
  propuesta, por valorar.
- **Qué hay hoy**: `backtesting_foundation` devuelve `coverage` e `interval_width` cuando
  recibe `interval` o dos cuantiles, y `ConformalIntervalCalibrator` (en `skforecast.preprocessing`) no
  depende del forecaster. Según el código, sin ejecutarlo, se puede calibrar a mano:
  1. `backtesting_foundation(..., interval=0.8)` en un periodo de calibración, que devuelve
     `lower_bound` y `upper_bound`.
  2. Ajustar el calibrador con esas predicciones y `y_true`.
  3. Aplicar `transform` a la salida de `predict_interval`.
- **Límites del calibrador actual**: una corrección constante por serie, igual en todo el
  horizonte; `transform` no devuelve `pred`; y una serie que no estaba en el ajuste da error.

## Estudio previo

- **Qué compara**: el intervalo nativo, el nativo corregido (CQR, lo que hace
  `ConformalIntervalCalibrator`) y `pred` más y menos un cuantil del error absoluto.
- **Con qué**: varios modelos y datasets, con el periodo de calibración anterior al de
  evaluación y sin solaparse con él.
- **Métricas**: cobertura, anchura, WIS y cobertura por paso del horizonte.
- **Criterio, fijado antes de medir**: se implementa si CQR acerca la cobertura a la nominal
  sin empeorar el WIS en la mayoría de los datasets. Si no, basta con un ejemplo del flujo
  manual en la guía de foundation.
- **Relación con otra fila**: FEAT-finder-probabilistic se pregunta también si los cuantiles
  nativos de Chronos-2 están calibrados sin ajuste. Un mismo estudio puede servir a las dos.

## Diseño propuesto (por valorar)

- **`method` en `predict_interval`, no en el constructor**: `method='native'` (por defecto, no
  cambia nada) o `'conformal'`. Es el nombre que usan los forecasters de machine learning, y
  permite comparar los dos con el mismo objeto. En `backtesting_foundation` sería
  `interval_method`, como en las demás funciones de backtesting.
- **Sin residuos in-sample**: el modelo es zero-shot y `fit` solo guarda el contexto, así que
  no hay residuos de entrenamiento. Los de un backtest ya son out-of-sample, salvo que la
  serie estuviera en los datos de preentrenamiento, que ningún parámetro puede evitar. `fit`
  tampoco los calcula: dejaría de ser casi gratis.
- **Corregir las cotas nativas (CQR), no `pred` más y menos un residuo**: conserva la anchura
  que el modelo da a cada fecha y cada paso. A cambio:
  - Hay que guardar `y_true` y las dos cotas, así que la firma de `set_out_sample_residuals`
    (`y_true`, `y_pred`) no sirve.
  - La corrección vale solo para los niveles calibrados: pedir otro da un error claro.
- **Un método que aprende la corrección** a partir de las predicciones del backtesting, que ya
  traen `level`, `step` e `y_true` (nombre provisional: `calibrate_intervals`).
- **Backtesting con `conformal`**: la corrección tiene que salir de datos anteriores al periodo
  evaluado, o la cobertura sale inflada. En la primera versión se calibra antes, en un periodo
  separado, y se documenta.

## Por decidir, si el estudio sale bien

- Cómo sabe el método el nivel del intervalo: las columnas `lower_bound` y `upper_bound` no lo
  llevan (las `q_*` sí), así que haría falta un argumento.
- Una corrección por serie o también por tramos del horizonte.
- Qué hacer con una serie que no estaba en la calibración: error o una corrección conjunta.
- Cuándo se descarta la corrección guardada: al cambiar el modelo o `context_length`, por
  ejemplo.

## Documentación afectada

- `skills/foundation-forecasting/SKILL.md` dice que estos modelos no necesitan calibración
  conformal. Hay que matizarlo si el estudio muestra falta de cobertura, aunque no se
  implemente nada.
