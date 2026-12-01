# BUG-direct-n_jobs-resolved-at-init

Detalle de la fila BUG-direct-n_jobs-resolved-at-init de [`dev/ROADMAP.md`](../ROADMAP.md)
(sección 5). La prioridad, lo que requiere y el orden están en la fila. Este fichero se
borra con la PR que cierre la fila.

## Estado vigente (2026-11-29)

- **Opciones**: guardar lo pedido y resolverlo en `fit`, o volver a resolverlo al cargar.
- **Antecedente**: la 0.27 guardaba `cpu_count()`; #1513 lo documenta ("always stores the
  resolved number").
- **Antes de empezar**: ver si `set_params` y `load_forecaster` lo tocan.
- **Documentos que citaba la fila**: Revisión de #1513 (2026-11-23).

## Registro literal

Texto que tenía la fila el 2026-11-29, sin cambios, partido en párrafos. Es un registro
acumulado: lo posterior corrige a lo anterior y, si difiere de "Estado vigente", vale
"Estado vigente".

### Qué

`ForecasterDirect` y `ForecasterDirectMultiVariate` guardan en `self.n_jobs` el número ya
resuelto en `__init__`: con `n_jobs=-1` en una máquina de 32 CPU guardan 32, y al cargarlo
en otra de 4 CPU ajustan con 32 procesos (más lento, no falla). Opciones: guardar lo pedido
y resolverlo en `fit`, o volver a resolverlo al cargar

### Estado

Ya pasaba en 0.27 (guardaba `cpu_count()`); #1513 solo lo documenta ("always stores the
resolved number"). Sin medir; ver antes si `set_params` y `load_forecaster` lo tocan

### Detalle

Revisión de #1513 (2026-11-23)
