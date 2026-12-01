# BUG-ms-fit-exog-rangeindex

Detalle de la fila BUG-ms-fit-exog-rangeindex de [`dev/ROADMAP.md`](../ROADMAP.md) (sección
5). La prioridad, lo que requiere y el orden están en la fila. Este fichero se borra con la
PR que cierre la fila.

## Estado vigente (2026-11-29)

- **Relación**: es el mismo problema de BUG-ms-exog-rangeindex (#1540), en `fit`.
- **Ejemplo**: serie en 10..69 y su exog (filas 10..99) con índice 0..89, en un dict. Los
  primeros valores de la exog de esa serie en `X_train` son `[-0.137, -0.665, -0.527]`
  frente a los correctos `[-0.564, -0.133, -1.171]`. Con la misma longitud que la serie
  (índice 0..59) sí hay `MissingValuesWarning` (10 NaN).
- **Por qué no sirve el error de `predict`**: una exog que empieza antes que su serie es el
  caso normal (una exog ancha compartida por series que empiezan más tarde).
- **Reproducido** sobre la rama de BUG-ms-exog-rangeindex, en la que `fit` no cambia.
- **Documentos que citaba la fila**: Revisión independiente de BUG-ms-exog-rangeindex
  (2026-11-24, scripts no versionados).

## Registro literal

Texto que tenía la fila el 2026-11-29, sin cambios, partido en párrafos. Es un registro
acumulado: lo posterior corrige a lo anterior y, si difiere de "Estado vigente", vale
"Estado vigente".

### Qué

`ForecasterRecursiveMultiSeries` con series de RangeIndex: el mismo problema de
BUG-ms-exog-rangeindex, en `fit`. La exog se alinea con cada serie por etiqueta, así que la
exog de una serie que no empieza en la etiqueta 0, con el índice reseteado y más filas que
la serie, entrena con los valores de otras posiciones sin aviso. Ejemplo: serie en 10..69 y
su exog (filas 10..99) con índice 0..89, en un dict: los primeros valores de la exog de esa
serie en `X_train` son `[-0.137, -0.665, -0.527]` frente a los correctos `[-0.564, -0.133,
-1.171]`.

Con la misma longitud que la serie (índice 0..59) sí hay `MissingValuesWarning` (10 NaN).
Aquí no sirve el error de `predict`: una exog que empieza antes que su serie es el caso
normal (una exog ancha compartida por series que empiezan más tarde). Decidir si cabe alguna
guarda o solo una nota en la documentación

### Estado

Reproducido el 2026-11-24 (pandas 2.3.3 y 3.1.1, sobre la rama de BUG-ms-exog-rangeindex;
`fit` no cambia en ella). Sin diseñar

### Detalle

Revisión independiente de BUG-ms-exog-rangeindex (2026-11-24, scripts no versionados)
