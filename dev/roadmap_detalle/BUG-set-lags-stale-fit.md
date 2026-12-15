# BUG-set-lags-stale-fit

Detalle de la fila BUG-set-lags-stale-fit de [`dev/ROADMAP.md`](../ROADMAP.md) (sección 5). La prioridad,
lo que requiere y el orden están en la fila. Este fichero se borra con la PR que cierre la
fila.

## Estado vigente (2026-12-15)

- **Causa**: `set_lags` y `set_window_features` cambian la configuración (`lags`,
  `window_size`...) pero no tocan el estimador entrenado ni `is_fitted`, que sigue en
  `True`. `set_params` sí pone `is_fitted = False`, y `predict` da entonces un
  `NotFittedError` claro.
- **Sin aviso, con el mismo número de columnas**: entrenado con `lags=[1, 2, 3]`, tras
  `set_lags([5, 6, 7])` la predicción es exactamente el intercepto más los coeficientes de
  los lags 1, 2 y 3 aplicados a los valores de los lags 5, 6 y 7. Pasa en Recursive, Direct y
  multiserie si se da un `last_window` lo bastante largo. Si la ventana no crece (de
  `[1, 2, 7]` a `[1, 2, 3]`), pasa también sin dar `last_window`. Con
  `set_window_features`, cambiar `mean` por `max` da el mismo problema (probado en
  Recursive).
- **Con error confuso, con otro número de columnas**: `shapes (1,3) and (7,) not aligned` en
  Recursive y Direct. `ForecasterDirectMultiVariate` da `IndexError` o `TypeError: list
  indices must be integers`: `set_lags` no actualiza `lags_` y deja `lags_names` como lista
  en lugar de dict. Si se le pasa un dict de lags, predice con los lags del entrenamiento.
- **Arreglo propuesto, sin probar**: `self.is_fitted = False` en los dos métodos, como en
  `set_params`. Afecta a quien hoy llama a `set_lags` y predice sin reentrenar, así que
  necesita una nota de versión.
- **Sin comprobar**: `ForecasterRecursiveClassifier`.
- **Entorno de las pruebas**: `0.28.x` (`b0ea8967c`), pandas 3.1.2, numpy 2.5.5 y
  `LinearRegression`. Sin probar con pandas 2.
