# BUG-ms-predict-empty-levels-window

Detalle de la fila BUG-ms-predict-empty-levels-window de [`dev/ROADMAP.md`](../ROADMAP.md)
(sección 5). La prioridad, lo que requiere y el orden están en la fila. Este fichero se
borra con la PR que cierre la fila.

## Estado vigente (2026-11-29)

- **Error propio esperado**: `No series to predict. levels is an empty list...`.
- **Reproducido** (2026-11-24): igual en 0.27.0 y 0.28.x, con pandas 2.3.3 y 3.1.1.
- **Origen**: hallazgo de #1530 (MSPERF `SEGUIMIENTO.md`), que lo conserva a propósito y lo
  fija con un test con exog ancha en `test_predict.py`.
- **Documentos que citaba la fila**: MSPERF.

## Registro literal

Texto que tenía la fila el 2026-11-29, sin cambios, partido en párrafos. Es un registro
acumulado: lo posterior corrige a lo anterior y, si difiere de "Estado vigente", vale
"Estado vigente".

### Qué

`ForecasterRecursiveMultiSeries.predict` con `levels=[]`, `last_window` y `exog` lanza
`ValueError: No objects to concatenate` (error de pandas) en lugar del error propio `No
series to predict. levels is an empty list...`, que sí sale sin `last_window`. Comprobar
`levels=[]` antes de usar la ventana

### Estado

Reproducido el 2026-11-24 igual en 0.27.0 y 0.28.x, con pandas 2.3.3 y 3.1.1. Hallazgo de
#1530 (MSPERF `SEGUIMIENTO.md`), que lo conserva a propósito y lo fija con un test con exog
ancha en `test_predict.py`: al arreglarlo, cambiar ese test

### Detalle

MSPERF
