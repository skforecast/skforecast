# DOC-custom-window-feature-examples

Detalle de la fila DOC-custom-window-feature-examples de [`dev/ROADMAP.md`](../ROADMAP.md) (sección 8). La prioridad,
lo que requiere y el orden están en la fila. Este fichero se borra con la PR que cierre la
fila.

## Estado vigente (2026-12-15)

- **Skill** (`skills/feature-engineering/references/rolling-stats-reference.md`, clase
  `LastDeltaFeature`): tiene dos errores.
  1. Define `max_window_size`, y el forecaster exige `window_sizes`: `ValueError` al crearlo.
     La tabla de atributos del mismo fichero también lo dice mal.
  2. `transform` usa `X[0]` sin recortar la ventana. El forecaster pasa `window_size` filas,
     el máximo entre los lags y las window features: con ventana 14 y 21 lags, la feature de
     `predict` no es la del entrenamiento, sin aviso. Con `X = X[-self.window_sizes:]` al
     principio de `transform` coincide, también en el bootstrapping.
- **Guía** (`docs/user_guides/window-features-and-custom-features.ipynb`, clase
  `RollingSkewness`): su `transform` solo admite un array 1D. Para el bootstrapping,
  `ForecasterRecursive` le pasa todas las muestras a la vez, un array 2D
  `(ventana, n_boot)`. `X[~np.isnan(X)]` lo aplana y la clase devuelve un único valor, con
  forma `(1,)`, en lugar de `(n_boot, 1)`: `AxisError: axis 1 is out of bounds for array of
  dimension 1`. `predict`, el intervalo conformal y `ForecasterDirect` funcionan.
- **Arreglo de la guía**: explicar las dos formas de la entrada de `transform` y usar una
  clase que admita 2D. `RollingSkewnessMultiSeries`, de la misma guía, ya lo hace y funciona
  en `ForecasterRecursive`, `ForecasterDirect` y multiserie.
- **Al editar la skill**: regenerar el contexto de IA (`ai-context-sync`).
- **Relación**: BUG-boot-window-grows (el código) y DISC-1153 (errores difíciles de
  diagnosticar en window features propias).
- **Entorno de las pruebas**: `0.28.x` (`b0ea8967c`), pandas 3.1.2, numpy 2.5.5 y
  `LinearRegression`. Sin probar con pandas 2.
