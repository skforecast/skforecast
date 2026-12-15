# BUG-boot-window-grows

Detalle de la fila BUG-boot-window-grows de [`dev/ROADMAP.md`](../ROADMAP.md) (sección 5). La prioridad,
lo que requiere y el orden están en la fila. Este fichero se borra con la PR que cierre la
fila.

## Estado vigente (2026-12-15)

- **Causa**: en `_recursive_predict_bootstrapping`, `ForecasterRecursive` pasa a las window
  features `last_window[:-remaining, :]`, y `ForecasterRecursiveMultiSeries`,
  `last_window_boot[:window_size + step, :, :]`. Falta el desplazamiento inicial (`i` o
  `step`), que `_recursive_predict` sí tiene. Con una ventana de 7, `transform` recibe 7, 8,
  9, 10... filas en lugar de 7.
- **A quién afecta**: a una clase propia cuyo `transform` usa el principio del array (por
  ejemplo, `X[-1] - X[0]`) sin recortarlo antes con `X[-ws:]`. `RollingFeatures` lo recorta.
- **Medida**: con todos los residuos a cero, el bootstrapping tiene que reproducir
  `predict`. Con esa clase y 10 pasos se desvía hasta un 3,0 % en Recursive y un 1,0 % en
  multiserie. El primer paso coincide.
- **Arreglo**: `last_window[i:-remaining, :]` en Recursive deja la diferencia en 0,
  comprobado con un prototipo. El equivalente en multiserie
  (`last_window_boot[step:window_size + step, :, :]`) está sin probar.
- **Falta**: el arreglo en las dos clases, con un test que compare el bootstrapping con
  residuos a cero y `predict` usando una window feature que no recorte la ventana.
- **Relación**: DOC-custom-window-feature-examples (mismo contrato de `transform`).
- **Entorno de las pruebas**: `0.28.x` (`b0ea8967c`), pandas 3.1.2, numpy 2.5.5 y
  `LinearRegression`. Sin probar con pandas 2.
