# PERF-ms-xgboost-mixed-copy

Detalle de la fila PERF-ms-xgboost-mixed-copy de [`dev/ROADMAP.md`](../ROADMAP.md) (sección
5). La prioridad, lo que requiere y el orden están en la fila. Este fichero se borra con la
PR que cierre la fila.

## Estado vigente (2026-11-29)

- **Columnas que la provocan**: el nivel de `ordinal_category`, una exog entera o `bool`.
  LightGBM ya hacía esa conversión por su cuenta y no cambia.
- **Cómo quitarla**: que esas columnas vayan en el bloque float de la matriz (cambia su
  dtype en `create_train_X_y`) o construir la matriz directamente en numpy.
- **Medido** (2026-11-27; 300 series de 1000 días, 24 lags, 35 columnas, pico de memoria de
  `fit`, pandas 3.1.1, xgboost 3.4.1): XGBoost con `ordinal_category` y exog entera y
  `bool`, 254 MB en la base y 331 MB con la rama `fix/ms-fit-numpy-estimator` (+77 MB, dos
  medidas iguales); LightGBM con las mismas columnas, 257 y 257; XGBoost con todo float, 238
  y 237. Los dos agentes de la revisión lo midieron también (+78 MB; +17 a +25 MB con 300
  series de 400 filas). El tiempo no cambia.
- **Prototipo de la segunda revisión**: meter todas las columnas en el bloque float y
  reconstruir el DataFrame solo en `create_train_X_y` quitaría la copia. Ida y vuelta de
  dtypes idéntica en 24 combinaciones por versión de pandas
  (`scripts_dudas_fable/roundtrip.py`), con unos 10 métodos que hoy indexan la matriz por
  nombre de columna (estimación, sin implementar).
- **Documentos que citaba la fila**: Sesión del 2026-11-27;
  `dev/categorical_review/ms_fit_numpy/`.

## Registro literal

Texto que tenía la fila el 2026-11-29, sin cambios, partido en párrafos. Es un registro
acumulado: lo posterior corrige a lo anterior y, si difiere de "Estado vigente", vale
"Estado vigente".

### Qué

Con MAINT-ms-fit-numpy-estimator (rama `fix/ms-fit-numpy-estimator`), el `fit` de multiserie
convierte la matriz a float64 antes de darla al estimador; si alguna columna no es float64
(el nivel de `ordinal_category`, una exog entera o `bool`), `to_numpy(dtype=float)` copia la
matriz entera. LightGBM ya hacía esa conversión por su cuenta y no cambia; XGBoost usa una
copia más. Quitarla exige que esas columnas vayan en el bloque float de la matriz (cambia su
dtype en `create_train_X_y`) o construir la matriz directamente en numpy

### Estado

Medido el 2026-11-27 (300 series de 1000 días, 24 lags, 35 columnas, pico de memoria de
`fit`, pandas 3.1.1, xgboost 3.4.1): XGBoost con `ordinal_category` y exog entera y `bool`,
254 MB en la base y 331 MB con la rama (+77 MB, dos medidas iguales); LightGBM con las
mismas columnas, 257 y 257; XGBoost con todo float, 238 y 237. Los dos agentes de la
revisión lo midieron también (+78 MB; +17 a +25 MB con 300 series de 400 filas). El tiempo
no cambia.

Meter todas las columnas en el bloque float y reconstruir el DataFrame solo en
`create_train_X_y` la quitaría: viable según un prototipo de la segunda revisión (ida y
vuelta de dtypes idéntica en 24 combinaciones por versión de pandas,
`scripts_dudas_fable/roundtrip.py`), con unos 10 métodos que hoy indexan la matriz por
nombre de columna (estimación, sin implementar)

### Detalle

Sesión del 2026-11-27; `dev/categorical_review/ms_fit_numpy/`
