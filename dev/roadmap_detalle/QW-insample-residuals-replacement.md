# QW-insample-residuals-replacement

Detalle de la fila QW-insample-residuals-replacement de [`dev/ROADMAP.md`](../ROADMAP.md) (sección 5). La prioridad,
lo que requiere y el orden están en la fila. Este fichero se borra con la PR que cierre la
fila.

## Estado vigente (2026-12-15)

- **Dónde**: `_binning_in_sample_residuals` de Recursive, Direct, multiserie y
  `ForecasterDirectMultiVariate`, y el código equivalente de `ForecasterEquivalentDate` y
  `ForecasterRnn` (este último, por lectura).
- **Efecto en los residuos**: con 20.000 observaciones, de los 10.000 residuos guardados
  2.114 son duplicados en Recursive, multiserie y `ForecasterEquivalentDate`, y 486 en Direct
  y `ForecasterDirectMultiVariate` (5 pasos).
- **Efecto en el intervalo**: error relativo del ancho del 90 % frente al de todos los
  residuos, con 300 simulaciones (t de Student con 5 grados de libertad) y sin bins:

  | Residuos disponibles | Con reemplazo (desviación típica) | Sin reemplazo |
  |---|---|---|
  | 12.000 | 1,22 % | 0,45 % |
  | 20.000 | 1,17 % | 0,83 % |
  | 100.000 | 1,20 % | 1,10 % |

  La media del error es menor del 0,1 % en todos los casos: no hay sesgo.
- **Coste del cambio**: `rng.choice(..., replace=False)` cambia los residuos guardados y, por
  tanto, los intervalos de las series largas y los valores esperados de algunos tests.
- **Entorno de las pruebas**: `0.28.x` (`b0ea8967c`), pandas 3.1.2, numpy 2.5.5 y
  `LinearRegression`. Sin probar con pandas 2.
