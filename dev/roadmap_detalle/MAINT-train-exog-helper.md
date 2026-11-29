# MAINT-train-exog-helper

Detalle de la fila MAINT-train-exog-helper de [`dev/ROADMAP.md`](../ROADMAP.md) (sección 5).
La prioridad, lo que requiere y el orden están en la fila. Este fichero se borra con la PR
que cierre la fila.

## Estado vigente (2026-11-29)

- **Qué se repite**: las comprobaciones, `transformer_exog`, la detección y codificación de
  las categóricas, `check_exog_dtypes`, `_exog_to_numpy` y la alineación con `y`. Además,
  `_create_lags` y `_create_window_features` se repiten en los cinco forecasters tabulares.
- **Divergencia (1)**: el índice que devuelve `transform_batch` se comprueba con `.equals`
  en Recursive, con `(a == b).all()` en Classifier y multiserie, y no se comprueba en Direct
  y DMV, que lo sobrescriben (`X_train_wf.index = train_index`). Una window feature propia
  con el número de filas correcto pero desalineadas entrena sin error en Direct y da
  `ValueError` en Recursive.
- **Divergencia (2)**: la alineación de la exog usa `.equals` en Recursive, Direct y DMV, y
  `(a == b).all()` en Classifier.
- **Qué gana**: deja en un sitio arreglos que hoy se repiten cuatro veces
  (MAINT-exog-shallow-copy-note, ISSUE-1508, CAT-list-incomplete). El helper de las window
  features lleva la comprobación de Recursive.
- **Cambio de comportamiento**: ninguno salvo (1), que pasa a ser un error en Direct y DMV.
  Decidir si va en las notas de la versión.
- **Al pasar todo a `.equals`**: tener en cuenta la salvedad de pandas 2.3 de
  PERF-classifier-fast-predict (`datetime64[s]` frente a `[ns]`).

## Registro literal

Texto que tenía la fila el 2026-11-29, sin cambios, partido en párrafos. Es un registro
acumulado: lo posterior corrige a lo anterior y, si difiere de "Estado vigente", vale
"Estado vigente".

### Qué

La preparación de la exog de entrenamiento (comprobaciones, `transformer_exog`, detección y
codificación de las categóricas, `check_exog_dtypes`, `_exog_to_numpy` y alineación con `y`)
está copiada casi igual, unas 90 líneas, en el `_create_train_X_y` de Recursive, Classifier,
Direct y DMV, y `_create_lags` y `_create_window_features` se repiten en los cinco
forecasters tabulares. Las copias ya divergen: (1) el índice que devuelve `transform_batch`
se comprueba con `.equals` en Recursive, con `(a == b).all()` en Classifier y multiserie, y
no se comprueba en Direct y DMV, que lo sobrescriben (`X_train_wf.index = train_index`): una
window feature propia con el número de filas correcto pero desalineadas entrena sin error en
Direct y da `ValueError` en Recursive; (2) la alineación de la exog usa `.equals` en
Recursive, Direct y DMV, y `(a == b).all()` en Classifier.

Sacar un helper para la exog y otro para las window features (con la comprobación de
Recursive) deja en un sitio arreglos que hoy se repiten cuatro veces
(MAINT-exog-shallow-copy-note, ISSUE-1508, CAT-list-incomplete). Sin cambio de
comportamiento salvo (1), que pasa a ser un error en Direct y DMV: decidir si va en las
notas de la versión. Al pasar todo a `.equals`, tener en cuenta la salvedad de pandas 2.3 de
PERF-classifier-fast-predict (`datetime64[s]` frente a `[ns]`)

### Estado

Lectura de código del 2026-11-28; (1) sin reproducir. Orden en la cadena C13

### Detalle

Esta fila
