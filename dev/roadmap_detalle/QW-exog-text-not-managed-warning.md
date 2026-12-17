# QW-exog-text-not-managed-warning

Detalle de la fila QW-exog-text-not-managed-warning de [`dev/ROADMAP.md`](../ROADMAP.md)
(sección 5). La prioridad, lo que requiere y el orden están en la fila. Este fichero se
borra con la PR que cierre la fila.

## Estado vigente (2026-11-29)

- **Dónde pasa**: en `ForecasterRecursive` y, con MAINT-ms-fit-numpy-estimator (rama
  `fix/ms-fit-numpy-estimator`), también en multiserie. Sin esa rama, en multiserie LightGBM
  falla en `fit` y Ridge ajusta.
- **Incoherencia**: la `category` de cadenas numéricas da `TypeError`.
- **Propuesta**: el mismo aviso con una lista, en todos los forecasters.
- **Texto que no es numérico**: da en multiserie un `TypeError` que nombra la columna, y en
  `ForecasterRecursive` un `ValueError` que no la nombra.
- **Descartado**: los complejos quedan fuera (Joaquín: nadie los usa en la exog).
- **Documentos que citaba la fila**: Sesión del 2026-11-27.

## Registro literal

Texto que tenía la fila el 2026-11-29, sin cambios, partido en párrafos. Es un registro
acumulado: lo posterior corrige a lo anterior y, si difiere de "Estado vigente", vale
"Estado vigente".

### Qué

Una exog de texto numérico (`object` o `string` con "10", "20"...) que
`categorical_features` no gestiona se convierte a número: con `None` sale el
`DataTypeWarning` genérico, con una lista que la omite no sale ningún aviso. Igual en
`ForecasterRecursive` y, con MAINT-ms-fit-numpy-estimator (rama
`fix/ms-fit-numpy-estimator`), en multiserie (antes, LightGBM fallaba en `fit` y Ridge
ajustaba). Es incoherente con la `category` de cadenas numéricas, que da `TypeError`.

Propuesta: el mismo aviso con una lista, en todos los forecasters

### Estado

Propuesto el 2026-11-27 (revisión final de la PR 1), sin valorar. Medido ese día con
LightGBM y Ridge, `fit` más `predict`, pandas 3.1.1. El texto que no es numérico da en
multiserie un `TypeError` que nombra la columna, y en `ForecasterRecursive` un `ValueError`
que no la nombra. Los complejos quedan fuera (descartado por Joaquín: nadie los usa en la
exog)

### Detalle

Sesión del 2026-11-27
