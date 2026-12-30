# BUG-differentiation-integer-dtype

Detalle de la fila BUG-differentiation-integer-dtype de [`dev/ROADMAP.md`](../ROADMAP.md)
(sección 6). La prioridad, lo que requiere y el orden están en la fila. Este fichero se borra
con la PR que cierre la fila.

## Estado vigente (2026-12-30)

- **Causa**: `TimeSeriesDifferentiator.fit` y `transform` llaman a `np.diff` con el dtype de
  la serie. Con `uint8`, la diferencia entre 10 y 8 sale 254 en lugar de -2.
- **Dtypes afectados**: los enteros sin signo de cualquier tamaño, en cuanto la serie baja.
  Los enteros con signo solo fallan si un salto no cabe en su dtype (por ejemplo, de -100 a
  100 con `int8`).
- **Forecasters afectados**: `ForecasterRecursive`, `ForecasterDirect`,
  `ForecasterRecursiveMultiSeries` y `ForecasterDirectMultiVariate`, este solo con
  `transformer_series=None`. Un transformador que devuelva `float` (`StandardScaler`, el
  valor por defecto en `ForecasterDirectMultiVariate`) evita el problema.
- **Efecto en el backtesting**: el MAE de `ForecasterRecursive` sale 576,4 con `uint8` y 5,6
  con `float64`, con los mismos datos.
- **Versiones**: el código es el mismo en la 0.28.0, así que no es una regresión.
- **Arreglo propuesto, sin implementar**: convertir la entrada a `float` en `fit` y
  `transform`. Con `float64` no cambiaría ningún resultado.
- **Sin comprobar**: `differentiation` mayor que 1, y las series que ya son `float32`, que
  con la conversión pasarían a calcularse en `float64`.

## Medidas

Predicción de 3 pasos con `LinearRegression`, `lags=7`, `differentiation=1` y sin
transformador, con una serie diaria de 100 valores entre 52 y 163 (Python 3.13.18, numpy
2.5.5, pandas 3.1.1):

| dtype | `ForecasterRecursive` |
|---|---|
| `float64`, `int16`, `int32`, `int64` | 156,3 / 125,4 / 82,8 |
| `uint8` | 202,8 / 434,8 / 633,9 |
| `uint16` | 13258,6 / 78835,0 / 143662,0 |
| `uint32` | 8,6e8 / 5,2e9 / 9,4e9 |
| `uint64` | 3,7e18 / 2,2e19 / 4,0e19 |

## Reproducción mínima

```python
import numpy as np
from skforecast.preprocessing import TimeSeriesDifferentiator

TimeSeriesDifferentiator(order=1).fit_transform(np.array([10, 8, 12], dtype="uint8"))
# [nan, 254., 4.], en lugar de [nan, -2., 4.]
```
