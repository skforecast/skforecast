# PERF-categorical-codes

Detalle de la fila PERF-categorical-codes de [`dev/ROADMAP.md`](../ROADMAP.md) (sección 5).
La prioridad, lo que requiere y el orden están en la fila. Este fichero se borra con la PR
que cierre la fila.

## Estado vigente (2026-11-29)

- **Por qué no es directo**: `get_indexer` difiere del `OrdinalEncoder` cuando `fit` vio un
  valor faltante (`categories_` acaba en NaN; incluye una columna de texto con `None` en
  pandas 3), y usar `.cat.codes` directamente es incorrecto con otro orden de categorías.
- **En multiserie**: una vez por tabla y no serie a serie.
- **Valor**: pierde valor con PERF-backtesting-ms-fast-path, porque el codificador deja de
  ejecutarse en cada fold. Le quedan el `predict` de una serie con categóricas y el `fit`.
- **Documentos que citaba la fila**: PREP (T2); NPREV §4 (P4).

## Registro literal

Texto que tenía la fila el 2026-11-29, sin cambios, partido en párrafos. Es un registro
acumulado: lo posterior corrige a lo anterior y, si difiere de "Estado vigente", vale
"Estado vigente".

### Qué

Codificar las exógenas `category` por sus códigos en lugar de `OrdinalEncoder` (x1,8 a x1,9
con pandas 3 y `pyarrow`)

### Estado

No empezado. Revisado el 2026-11-19: `get_indexer` difiere del `OrdinalEncoder` cuando `fit`
vio un valor faltante (`categories_` acaba en NaN; incluye una columna de texto con `None`
en pandas 3) y usar `.cat.codes` directamente es incorrecto con otro orden de categorías. En
multiserie, una vez por tabla y no serie a serie. Pierde valor con
PERF-backtesting-ms-fast-path (el codificador deja de ejecutarse en cada fold): le quedan el
`predict` de una serie con categóricas y el `fit`

### Detalle

PREP (T2); NPREV §4 (P4)
