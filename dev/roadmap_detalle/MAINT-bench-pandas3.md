# MAINT-bench-pandas3

Detalle de la fila MAINT-bench-pandas3 de [`dev/ROADMAP.md`](../ROADMAP.md) (sección 1). La
prioridad, lo que requiere y el orden están en la fila. Este fichero se borra con la PR que
cierre la fila.

## Estado vigente (2026-12-17)

- **Hecho**: la tanda con `pandas==2.3.3` sobre el código de la 0.28.0 (`c75bd6ec9`), cinco
  ejecuciones, en la rama `chore/benchmarks-0.28.0`, sin fusionar.
- **Qué falta**, en orden: una PR que cambia solo ese pin y guarda la versión de
  `pyarrow`; una tanda con pandas 3 sin `pyarrow`, como el entorno de la CI; otra con `pyarrow` instalado (donde pandas 3 pierde
  más frente a pandas 2 y donde más gana PERF-multiseries-names-pyarrow: es la cifra que
  verán muchos usuarios); filtrar por `pandas_version` en
  `docs/faq/skforecast-benchmark.ipynb` (los resultados están en
  `benchmarks/benchmark.csv`, que se lee igual con pandas 2 y con pandas 3, así que ya no
  hace falta que el entorno del notebook tenga pandas 3); volver a ejecutar ese
  notebook y desplegar otra vez la documentación (su código ya muestra las figuras sin MathJax,
  pero sus salidas aún son las de la 0.27.0); y quitar
  `cdnjs.cloudflare.com/ajax/libs/mathjax/*` de `assets_exclude` en `mkdocs.yml`.
- **Estudio del 2026-11-29** (rama temporal `perf/bench-study-0.28-c`, borrada; código de
  `bcd2cec69`, con las PR hasta #1552): dos campañas de 5 ejecuciones (pandas 2.3.3; pandas
  3.1.1 con `pyarrow` 26.0.1) frente a las 15 ejecuciones de la 0.27.0 del histórico, misma
  CPU y mismas versiones (Python 3.12.16, numpy 2.4.6, scikit-learn 1.9.0). Media geométrica
  de los 75 benchmarks frente a la 0.27.0: 0,750 con pandas 2, sin ninguno que empeore más
  de un 15 % (backtesting 0,64, `predict` 0,69, `fit` 0,91), y 0,849 con `pyarrow`
  (backtesting 0,73, `predict` 0,80, `fit` 1,01). Pandas 3 con `pyarrow` frente a pandas 2,
  1,13.
- **Lo que empeora con pandas 3 y `pyarrow` frente a la 0.27.0** (2026-11-29):
  `check_predict_inputs` 1,27 a 1,29, `_create_train_X_y` de una serie 1,17 a 1,25, `fit` de
  `ForecasterRecursive` 1,21, `ForecasterStats` (`_create_predict_inputs`, `predict`,
  `predict_interval`) 1,14 a 1,20, `fit` y backtesting del clasificador 1,16. Con pandas 2,
  esos mismos benchmarks están entre 0,93 y 1,07: es coste de pandas 3, no del código. Salen
  unos 5 puntos por encima de las cifras del 2026-11-20 con la misma media global (0,849
  frente a 0,847); sin concluir, porque las CPU no son las mismas y los datos por benchmark
  del 2026-11-20 ya no están. La tanda puente los vuelve a medir.
- **Estudio del 2026-11-20** (rama temporal `perf/bench-study-0.28-b`, borrada; código de
  `36cf2ce0c`): 0,76 con pandas 2, 0,82 con pandas 3 sin `pyarrow` y 0,85 con él; pandas 3
  frente a pandas 2, 1,03 sin `pyarrow` y 1,11 con él. El detalle está en el registro
  literal.
- **`ForecasterRecursiveMultiSeries__create_lags`**: #1531 (fusionada el 2026-11-21) cambió
  el benchmark a `X_as_pandas=False`, y con él su `function_hash`, así que no es comparable
  con la 0.27.0. Los `_create_lags` de una serie son solo numpy y sus razones son ruido.
- **Documentos que citaba la fila**: R28 "MAINT-bench-pandas3" (pasos y estudio previo del
  2026-11-16).

## Registro literal

Texto que tenía la fila el 2026-11-30, sin cambios, partido en párrafos. Es un registro
acumulado: lo posterior corrige a lo anterior y, si difiere de "Estado vigente", vale
"Estado vigente".

### Qué

Pasar `benchmarks/` a pandas 3 con una medición puente: tanda con `pandas==2.3.3`, PR que
cambia solo ese pin y guarda la versión de `pyarrow`, segunda tanda (sin `pyarrow`, como el
entorno de la CI), una tercera con `pyarrow` instalado (donde pandas 3 perdía más frente a
pandas 2 y donde más gana PERF-multiseries-names-pyarrow: es la cifra que verán muchos
usuarios), filtrar por `pandas_version` en `docs/faq/skforecast-benchmark.ipynb` y comprobar
que su entorno tiene pandas 3 (un `benchmark.joblib` escrito con pandas 3 no se abre con
pandas 2).

Volver a ejecutar ese notebook antes de publicar la documentación de la 0.28.0: su código ya
muestra las figuras sin MathJax (con plotly 7, cada figura cargaba MathJax 3 y la página
daba 5 errores en el navegador), pero sus salidas aún son las de la 0.27.0. Después, quitar
`cdnjs.cloudflare.com/ajax/libs/mathjax/*` de `assets_exclude` en `mkdocs.yml`

### Estado

Pendiente: al final de la 0.28.0, con todo el código fusionado.

Segundo estudio el 2026-11-20 (rama temporal `perf/bench-study-0.28-b`, borrada): código de
`36cf2ce0c` en tres campañas de 5 ejecuciones (pandas 2.3.3; 3.1.1 sin `pyarrow`; 3.1.1 con
`pyarrow` 26.0.1), frente a las 15 ejecuciones de la 0.27.0 del histórico, misma CPU y
mismas versiones (Python 3.12.16, numpy 2.4.6, scikit-learn 1.9.0). Media geométrica de los
75 benchmarks frente a la 0.27.0: 0,76 con pandas 2, 0,82 con pandas 3 y 0,85 con `pyarrow`
(backtesting 0,71, `predict` 0,78 y `fit` 0,97 con `pyarrow`); pandas 3 frente a pandas 2
con el mismo código, 1,03 sin `pyarrow` y 1,11 con él.

Caminos reales que empeoran frente a la 0.27.0 con `pyarrow`: `check_predict_inputs` 1,21 a
1,24, `_create_train_X_y` de una serie 1,13 a 1,19, `ForecasterStats`
(`_create_predict_inputs`, `predict`, `predict_interval`) 1,12 a 1,17, `fit` de
`ForecasterRecursive` y del clasificador 1,12 a 1,14.

`ForecasterRecursiveMultiSeries__create_lags` salía 1,43 sin `pyarrow` y 2,06 con él: el
benchmark lo llamaba con `X_as_pandas=True`, que ningún forecaster usa, y medía la copia que
hace el constructor de `DataFrame` de pandas 3 de una vista de numpy (como D13).

La PR #1531 lo pasa a `X_as_pandas=False` (unos 10 µs con pandas 2 y con pandas 3); tiene
que fusionarse antes de la tanda puente, porque cambia el `function_hash` de ese benchmark.
Los `_create_lags` de una serie son solo numpy y sus razones son ruido

### Detalle

R28 "MAINT-bench-pandas3" (pasos y estudio previo del 2026-11-16)
