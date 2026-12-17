# PERF-ms-binner-batch

Detalle de la fila PERF-ms-binner-batch de [`dev/ROADMAP.md`](../ROADMAP.md) (sección 5). La
prioridad, lo que requiere y el orden están en la fila. Este fichero se borra con la PR que
cierre la fila.

## Estado vigente (2026-11-29)

- **Coste actual**: `_binning_in_sample_residuals` hace un `np.percentile`, un `np.unique`,
  un `searchsorted` y un `bincount` por serie, y emite un aviso por serie si se reducen los
  bins. Se paga aunque no se pidan intervalos, porque el modo por defecto es `'binned'`.
- **Medido** (2026-11-28, pandas 3.1.1): el bucle cuesta 0,44 s con 5000 series de 272
  filas, la mitad en `np.percentile`. En un `fit` real con 2000 series intermitentes y
  LightGBM de 100 árboles, el binning es 0,31 s de 1,49 s (21 %) y emite 1210 avisos de bins
  reducidos (12 textos distintos).
- **Propuesta, con prototipo**: bordes de todas las series con un `np.percentile(X_2d, q,
  axis=1)` por grupo de series con el mismo número de filas (la misma función de numpy, así
  que los bordes son idénticos con cualquier `method`); bins vacíos comprobados en bloque en
  las series sin bordes repetidos, y las reglas actuales de `QuantileBinner.fit` sobre los
  bordes ya calculados en las demás; un constructor privado de `QuantileBinner` a partir de
  los bordes; y un solo aviso con el número de series afectadas.
- **Equivalencia**: cada serie conserva su binner y sus intervalos. `bin_edges_`, `n_bins_`,
  `intervals_` y `transform` son idénticos en los cuatro escenarios del prototipo, y con
  ellos los residuos por bin y `predict_interval`.
- **Ganancia del prototipo**: de x4,9 (todas las series de la misma longitud) a x1,5
  (longitudes casi todas distintas). Para este último caso, rellenar con NaN e interpolar en
  bloque sería más rápido, pero hay que comprobar que da los mismos bits que numpy.
- **Fuera del alcance**: las series con más filas que `subsample` siguen por el camino
  actual. `ForecasterDirectMultiVariate` y `ForecasterRnn` tienen el mismo bucle, con pocas
  series.
- **Falta**: la implementación con tests de equivalencia (`binner_kwargs` variados,
  `subsample`, series constantes y de una fila) y decidir el texto del aviso agregado.
- **Documentos que citaba la fila**: `dev/train_matrices_review/`
  (`binner_batch_prototype.py`, `binner_edges_batch.py`, `binner_warnings_fit.py`,
  `ms_fit_profile.py`).

## Registro literal

Texto que tenía la fila el 2026-11-29, sin cambios, partido en párrafos. Es un registro
acumulado: lo posterior corrige a lo anterior y, si difiere de "Estado vigente", vale
"Estado vigente".

### Qué

Binners de los residuos in-sample de `ForecasterRecursiveMultiSeries` ajustados para todas
las series a la vez, en `fit` y en `set_in_sample_residuals`. Hoy
`_binning_in_sample_residuals` crea y ajusta un `QuantileBinner` por serie (un
`np.percentile`, un `np.unique`, un `searchsorted` y un `bincount` por serie, y un aviso por
serie si se reducen los bins), aunque no se pidan intervalos (el modo por defecto es
`'binned'`). Medido el 2026-11-28 (pandas 3.1.1): el bucle cuesta 0,44 s con 5000 series de
272 filas, la mitad en `np.percentile`; en un `fit` real con 2000 series intermitentes y
LightGBM de 100 árboles, el binning es 0,31 s de 1,49 s (21 %) y emite 1210 avisos de bins
reducidos (12 textos distintos).

Propuesta, con prototipo: bordes de todas las series con un `np.percentile(X_2d, q, axis=1)`
por grupo de series con el mismo número de filas (la misma función de numpy, así que los
bordes son idénticos con cualquier `method`); bins vacíos comprobados en bloque en las
series sin bordes repetidos, y las reglas actuales de `QuantileBinner.fit` sobre los bordes
ya calculados en las demás; un constructor privado de `QuantileBinner` a partir de los
bordes; y un solo aviso con el número de series afectadas.

Cada serie conserva su binner y sus intervalos: `bin_edges_`, `n_bins_`, `intervals_` y
`transform` idénticos en los cuatro escenarios del prototipo, y con ellos los residuos por
bin y `predict_interval`. Ganancia del prototipo: de x4,9 (todas las series de la misma
longitud) a x1,5 (longitudes casi todas distintas); para este caso, rellenar con NaN e
interpolar en bloque sería más rápido, pero hay que comprobar que da los mismos bits que
numpy. Las series con más filas que `subsample` siguen por el camino actual.

`ForecasterDirectMultiVariate` y `ForecasterRnn` tienen el mismo bucle, con pocas series:
fuera del alcance

### Estado

Prototipo con resultados idénticos; falta la implementación con tests de equivalencia
(`binner_kwargs` variados, `subsample`, series constantes y de una fila) y decidir el texto
del aviso agregado. Orden en la cadena C7

### Detalle

`dev/train_matrices_review/` (`binner_batch_prototype.py`, `binner_edges_batch.py`,
`binner_warnings_fit.py`, `ms_fit_profile.py`)
