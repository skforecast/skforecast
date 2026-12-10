# QW-ms-category-warning-per-fold

Detalle de la fila QW-ms-category-warning-per-fold de [`dev/ROADMAP.md`](../ROADMAP.md)
(sección 5). La prioridad, lo que requiere y el orden están en la fila. Este fichero se
borra con la PR que cierre la fila.

## Estado vigente (2026-11-29)

- **Medido** con los filtros de avisos `always` y `default`.
- **Sin reproducir**: también salta con estimadores cuyo modelo no cambia (lo señaló uno de
  los agentes de la revisión de #1548).
- **Documentos que citaba la fila**: Sesión del 2026-11-27.

## Registro literal

Texto que tenía la fila el 2026-11-29, sin cambios, partido en párrafos. Es un registro
acumulado: lo posterior corrige a lo anterior y, si difiere de "Estado vigente", vale
"Estado vigente".

### Qué

El `DataTypeWarning` de la PR 1 de BUG-ms-fit-dataframe-categorical (#1548; una `category`
que `categorical_features` no gestiona llega al estimador como numérica) sale en cada `fit`,
así que un backtesting con refit lo repite una vez por fold. Emitirlo una sola vez por
llamada, como QW-14

### Estado

Medido el 2026-11-27: backtesting de 8 folds con refit, `None` y una exog `category`, 0
avisos en la base y 8 con la rama (filtros `always` y `default`). También salta con
estimadores cuyo modelo no cambia (lo señaló uno de los agentes de la revisión, sin
reproducir aquí)

### Detalle

Sesión del 2026-11-27
