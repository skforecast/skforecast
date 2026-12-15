# BUG-dmv-lags-none-window-features

Detalle de la fila BUG-dmv-lags-none-window-features de [`dev/ROADMAP.md`](../ROADMAP.md) (sección 5). La prioridad,
lo que requiere y el orden están en la fila. Este fichero se borra con la PR que cierre la
fila.

## Estado vigente (2026-12-15)

- **Ejemplo**: `lags={'a': 7, 'b': None, 'c': 3}` con
  `window_features=RollingFeatures(['mean'], 7)`. El `None` es la forma de excluir los lags
  de una serie que indica el propio mensaje de error de la clase.
- **Causa**: con window features, la serie sin lags sigue en `X_train_series_names_in_`
  (correcto: aporta sus window features). `_create_predict_inputs` comprueba
  `self.lags is not None`, que es cierto para un dict, y calcula `-self.lags_[series]` con
  `None`. La condición tendría que mirar `self.lags_[series]` (sin probar).
- **Alcance**: falla también si la serie sin lags es `level`. Sin window features funciona.
- **Búsquedas**: `grid_search_forecaster_multiseries` descarta el candidato con un
  `RuntimeWarning` que incluye el `TypeError`. Si es el único, devuelve una tabla vacía y el
  forecaster queda sin entrenar.
- **Relación**: REVIEW-dmv-categorical incluye los lags en dict.
- **Entorno de las pruebas**: `0.28.x` (`b0ea8967c`), pandas 3.1.2, numpy 2.5.5 y
  `LinearRegression`. Sin probar con pandas 2.
