# BUG-pandas2-shared-memory

Detalle de la fila BUG-pandas2-shared-memory de [`dev/ROADMAP.md`](../ROADMAP.md) (sección 5). La prioridad,
lo que requiere y el orden están en la fila. Este fichero se borra con la PR que cierre la
fila.

## Estado vigente (2026-12-15)

- **Solo con pandas 2**: el alias entre `X_train` e `y_train` (y entre los `y_train` de cada
  paso de `ForecasterDirect`) y la memoria que `X_train` comparte con la salida de una window
  feature propia. El primero, comprobado con pandas 3.1.2: no comparten memoria. El segundo
  viene del informe de la migración y no se ha vuelto a ejecutar.
- **Con pandas 2 y 3**: `filter_train_X_y_for_step`, de `ForecasterDirect` y
  `ForecasterDirectMultiVariate`, cuando no hay exógenas ni calendario.
  - Causa: `X_train_step = X_train` es el mismo objeto, no una copia, y después se le asigna
    el índice del paso. El copy-on-write de pandas 3 no protege de asignar atributos al mismo
    objeto.
  - Efecto: cada llamada cambia el índice del `X_train` del usuario y el de las matrices
    devueltas antes. Los valores son correctos. Con `remove_suffix=True` cambia además el
    nombre del `y_train` del paso (`y_step_1` pasa a `y`).
  - Arreglo propuesto, sin probar: una copia superficial de `X_train` y de `y_train[step]`.
- **Entorno**: `0.28.x` (`b0ea8967c`), pandas 3.1.2. El comportamiento con pandas 2 es el que
  registró el informe de la migración.
