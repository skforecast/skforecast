# BUG-equivalent-date-offset-validation

Detalle de la fila BUG-equivalent-date-offset-validation de
[`dev/ROADMAP.md`](../ROADMAP.md) (sección 5). La prioridad, lo que requiere y el orden
están en la fila. Este fichero se borra con la PR que cierre la fila.

## Estado vigente (2026-11-29)

- **Hoy**: `__init__` solo comprueba `isinstance(offset, (int, pd.offsets.BaseOffset))`,
  aunque su mensaje dice "an integer greater than 0".
- **Casos**: `offset=0` pasa `fit` y da `ZeroDivisionError: division by zero` en `predict`;
  `offset=-7` da `ValueError: Input data X cannot be empty` en `fit`; `offset=True` se
  acepta y predice como `offset=1`.
- **Reproducido** (2026-11-24): igual en 0.27.0 (pandas 2.3.3) y en la rama
  `docs/028-review` con pandas 2.3.3 y 3.1.1.
- **Relacionado**: `np.int64(7)` da `TypeError`; eso es de MAINT-numpy-int-args.
- **Sin comprobar**: `n_offsets`.
- **Documentos que citaba la fila**: Revisión del diff de DOC-028-review del 2026-11-23
  (scripts no versionados).

## Registro literal

Texto que tenía la fila el 2026-11-29, sin cambios, partido en párrafos. Es un registro
acumulado: lo posterior corrige a lo anterior y, si difiere de "Estado vigente", vale
"Estado vigente".

### Qué

`ForecasterEquivalentDate` no valida el valor de `offset`: `__init__` solo comprueba
`isinstance(offset, (int, pd.offsets.BaseOffset))`, aunque su mensaje dice "an integer
greater than 0". `offset=0` pasa `fit` y da `ZeroDivisionError: division by zero` en
`predict`; `offset=-7` da `ValueError: Input data X cannot be empty` en `fit`; `offset=True`
se acepta y predice como `offset=1`. Validar en `__init__` (entero mayor que 0, sin `bool`)
con un error que lo diga

### Estado

Reproducido el 2026-11-24: igual en 0.27.0 (pandas 2.3.3) y en la rama `docs/028-review` con
pandas 2.3.3 y 3.1.1. `np.int64(7)` da `TypeError`: eso es de MAINT-numpy-int-args; hacerlos
a la vez si se toca la validación. Mirar también `n_offsets` (sin comprobar)

### Detalle

Revisión del diff de DOC-028-review del 2026-11-23 (scripts no versionados)
