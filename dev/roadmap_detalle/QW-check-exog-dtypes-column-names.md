# QW-check-exog-dtypes-column-names

Detalle de la fila QW-check-exog-dtypes-column-names de [`dev/ROADMAP.md`](../ROADMAP.md)
(sección 5). La prioridad, lo que requiere y el orden están en la fila. Este fichero se
borra con la PR que cierre la fila.

## Estado vigente (2026-11-29)

- **Referencia**: en multiserie, con una lista que omite la columna, el error nuevo de #1548
  sí nombra las columnas.
- **Origen**: revisión final de #1548.
- **Documentos que citaba la fila**: Sesión del 2026-11-27.

## Registro literal

Texto que tenía la fila el 2026-11-29, sin cambios, partido en párrafos. Es un registro
acumulado: lo posterior corrige a lo anterior y, si difiere de "Estado vigente", vale
"Estado vigente".

### Qué

El `TypeError` de `check_exog_dtypes` ("Categorical dtypes in exog must contain only integer
values"), que salta con `categorical_features=None` y una `category` de texto o de
decimales, no dice qué columnas son. En multiserie, con una lista que omite la columna, el
error nuevo de la PR 1 de BUG-ms-fit-dataframe-categorical sí las nombra. Que el mensaje las
nombre, en todos los forecasters

### Estado

Propuesto el 2026-11-27 (revisión final de la PR 1), sin valorar. Función compartida: sus
tests comprueban el mensaje literal en las carpetas de cinco forecasters

### Detalle

Sesión del 2026-11-27
