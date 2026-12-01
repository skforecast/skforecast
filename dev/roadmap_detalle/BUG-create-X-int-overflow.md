# BUG-create-X-int-overflow

Detalle de la fila BUG-create-X-int-overflow de [`dev/ROADMAP.md`](../ROADMAP.md) (sección
5). La prioridad, lo que requiere y el orden están en la fila. Este fichero se borra con la
PR que cierre la fila.

## Estado vigente (2026-11-29)

- **Cuándo se convierte a float**: cuando la columna va junto a una `bool`, nullable, de
  pyarrow o `category` de enteros.
- **Desbordamiento**: con `int64` y `uint64` de numpy, 2^63-1 sale como -2^63, y 2^64-1 como
  2^63; con `Int64` y `UInt64`, `TypeError: cannot safely cast`.
- **`fit` y `predict` no cambian**: el estimador ya recibía float.
- **Reproducido** (2026-11-24, pandas 3.1.1, `create_train_X_y` de Recursive): antes de
  #1542 salían exactos, porque la matriz era `object`.
- **Ya decidido**: el redondeo es la decisión D-NP3 y está en el docstring de
  `_exog_to_numpy`.
- **Plausibilidad**: uso poco plausible (identificadores enormes como predictor numérico).

## Registro literal

Texto que tenía la fila el 2026-11-29, sin cambios, partido en párrafos. Es un registro
acumulado: lo posterior corrige a lo anterior y, si difiere de "Estado vigente", vale
"Estado vigente".

### Qué

Enteros mayores que 2^53 en una exog que se convierte a float (junto a una columna `bool`,
nullable, de pyarrow o `category` de enteros): `create_train_X_y` y `create_predict_X` los
devuelven redondeados y, si el valor redondeado sale del rango del dtype, desbordados sin
error con `int64` y `uint64` de numpy (2^63-1 sale como -2^63, y 2^64-1 como 2^63) o con
`TypeError: cannot safely cast` con `Int64` y `UInt64`. `fit` y `predict` no cambian: el
estimador ya recibía float

### Estado

Aparece con PERF-exog-float-matrix (#1542). Reproducido el 2026-11-24 con pandas 3.1.1 en su
rama (`create_train_X_y` de Recursive; antes de esa PR salían exactos, porque la matriz era
`object`). El redondeo es la decisión D-NP3 y está en el docstring de `_exog_to_numpy`.
Queda por decidir si el desbordamiento sin error merece un error claro, o no volver al dtype
entero por encima de 2^53. Uso poco plausible (identificadores enormes como predictor
numérico)
