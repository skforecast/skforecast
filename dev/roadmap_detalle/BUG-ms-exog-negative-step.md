# BUG-ms-exog-negative-step

Detalle de la fila BUG-ms-exog-negative-step de [`dev/ROADMAP.md`](../ROADMAP.md) (sección
5). La prioridad, lo que requiere y el orden están en la fila. Este fichero se borra con la
PR que cierre la fila.

## Estado vigente (2026-11-29)

- **Con pandas 2.3.3**: `fit` da `TypeError: All exog must have the same index type as
  series`.
- **Con pandas 3.1.1**: avisa de que la exog queda vacía al alinearla con las series,
  entrena sin ella (`exog_in_ = False`) y `predict(exog=...)` falla después con "Forecaster
  trained without exogenous variable/s".
- **Por decidir**: si el paso negativo no se admite, un error claro en `fit` con los dos
  pandas; si se admite, arreglar la alineación de la exog (la revisión apunta al
  `sort_index()` de `check_preprocess_exog_multiseries`, sin comprobar).
- **Mientras tanto**: la rama de paso negativo de `_check_exog_range_index_start`
  (BUG-ms-exog-rangeindex, #1540) solo se alcanza llamando a `check_predict_input`
  directamente.
- **Sin exog**: sin comprobar aquí; la revisión independiente dice que entrena y predice.
- **Documentos que citaba la fila**: `/code-review` de BUG-ms-exog-rangeindex (2026-11-24).

## Registro literal

Texto que tenía la fila el 2026-11-29, sin cambios, partido en párrafos. Es un registro
acumulado: lo posterior corrige a lo anterior y, si difiere de "Estado vigente", vale
"Estado vigente".

### Qué

`ForecasterRecursiveMultiSeries` con series de RangeIndex de paso negativo y exog: con
pandas 2.3.3, `fit` da `TypeError: All exog must have the same index type as series`; con
pandas 3.1.1 avisa de que la exog queda vacía al alinearla con las series, entrena sin ella
(`exog_in_ = False`) y `predict(exog=...)` falla después con "Forecaster trained without
exogenous variable/s". Decidir si el paso negativo se admite: si no, un error claro en `fit`
con los dos pandas; si sí, arreglar la alineación de la exog (la revisión apunta al
`sort_index()` de `check_preprocess_exog_multiseries`, sin comprobar).

Mientras tanto, la rama de paso negativo de `_check_exog_range_index_start`
(BUG-ms-exog-rangeindex) solo se alcanza llamando a `check_predict_input` directamente

### Estado

Reproducido el 2026-11-24 (los dos pandas). Uso improbable; nadie lo ha reportado. Sin exog
no se ha comprobado aquí (la revisión independiente dice que entrena y predice)

### Detalle

`/code-review` de BUG-ms-exog-rangeindex (2026-11-24)
