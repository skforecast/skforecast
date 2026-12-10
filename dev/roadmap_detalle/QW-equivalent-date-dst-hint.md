# QW-equivalent-date-dst-hint

Detalle de la fila QW-equivalent-date-dst-hint de [`dev/ROADMAP.md`](../ROADMAP.md) (sección
5). La prioridad, lo que requiere y el orden están en la fila. Este fichero se borra con la
PR que cierre la fila.

## Estado vigente (2026-11-29)

- **Error de pandas**: `Cannot infer dst time ...` o `nonexistent time`. Con pandas 3, `Day`
  es un día de calendario.
- **Tres sitios**: `fit`, `predict` y el camino de `n_offsets`. La pista depende de los
  datos: `24 * n` con datos horarios, `n` con diarios.
- **Origen**: es la parte opcional del punto 5 de REV28 §7, que DOC-028-review (#1539) dejó
  fuera. Las notas ("Before upgrading") y la FAQ ya documentan el error.
- **Caso de REV28**: backtesting de datos horarios de `Europe/Madrid` desde 2021-10-24 12:00
  con `Day(1)` y `n_offsets=2`.
- **Documentos que citaba la fila**: REV28 §7 (punto 5).

## Registro literal

Texto que tenía la fila el 2026-11-29, sin cambios, partido en párrafos. Es un registro
acumulado: lo posterior corrige a lo anterior y, si difiere de "Estado vigente", vale
"Estado vigente".

### Qué

`ForecasterEquivalentDate` con `offset=pd.offsets.Day(n)` y datos horarios con zona horaria:
con pandas 3 (`Day` es un día de calendario), cerca de un cambio de hora sale el
`ValueError` de pandas (`Cannot infer dst time ...` o `nonexistent time`), que no dice qué
hacer. Relanzarlo con la pista `offset=24 * n`

### Estado

No empezado. Es la parte opcional del punto 5 de REV28 §7, que DOC-028-review dejó fuera:
las notas ("Before upgrading") y la FAQ ya documentan el error. No es un relanzamiento de
una línea: el error sale de tres sitios (`fit`, `predict` y el camino de `n_offsets`) y la
pista depende de los datos (`24 * n` con datos horarios, `n` con diarios). Caso de REV28:
backtesting de datos horarios de `Europe/Madrid` desde 2021-10-24 12:00 con `Day(1)` y
`n_offsets=2`

### Detalle

REV28 §7 (punto 5)
