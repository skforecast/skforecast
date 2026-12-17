# BUG-direct-fit-temp-folder

Detalle de la fila BUG-direct-fit-temp-folder de [`dev/ROADMAP.md`](../ROADMAP.md) (sección
5). La prioridad, lo que requiere y el orden están en la fila. Este fichero se borra con la
PR que cierre la fila.

## Estado vigente (2026-11-29)

- **Error**: `PicklingError: Could not pickle the task to send it to the workers.`
- **Hueco**: el backtesting lo explica desde BUG-njobs-temp-folder (#1535), pero no en un
  `fit` directo ni en el ajuste inicial del backtesting.
- **Propuesta**: llamar ahí a `_explain_joblib_temp_folder_error` (hoy en
  `model_selection/_validation.py`; moverla a `utils`).
- **Validar antes**: reproducirlo con un caso real (carpeta temporal no escribible). No es
  una regresión.
- **Si se hace**: un mismo error puede pasar dos veces por la función (el `fit` dentro de un
  fold en el proceso principal); hay que evitar que el mensaje se amplíe dos veces.
- **Documentos que citaba la fila**: BUG-njobs-temp-folder (#1535, sección 13);
  `_explain_joblib_temp_folder_error` en `model_selection/_validation.py`.

## Registro literal

Texto que tenía la fila el 2026-11-29, sin cambios, partido en párrafos. Es un registro
acumulado: lo posterior corrige a lo anterior y, si difiere de "Estado vigente", vale
"Estado vigente".

### Qué

`ForecasterDirect.fit` y `ForecasterDirectMultiVariate.fit` con `n_jobs > 1` y matrices de
entrenamiento de más de 1 MB: si joblib no puede escribir en su carpeta temporal, fallan con
`PicklingError: Could not pickle the task to send it to the workers.`, sin explicar. El
backtesting ya lo explica (BUG-njobs-temp-folder), pero solo dentro de sus folds: no en un
`fit` directo ni en el ajuste inicial del backtesting. Propuesta: llamar ahí a
`_explain_joblib_temp_folder_error` (moverla a `utils`)

### Estado

Propuesta sin validar (2026-11-23): deducido del código y de la revisión de
BUG-njobs-temp-folder, sin reproducir con un caso real. Ya pasaba en la 0.27 (no es
regresión). Validar antes: reproducirlo y ver si el caso es real (carpeta temporal no
escribible). Si se hace, un mismo error puede pasar dos veces por la función (el `fit`
dentro de un fold en el proceso principal): hay que evitar que el mensaje se amplíe dos
veces

### Detalle

BUG-njobs-temp-folder (#1535, sección 13); `_explain_joblib_temp_folder_error` en
`model_selection/_validation.py`
