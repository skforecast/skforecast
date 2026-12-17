# MAINT-pandas3-final-crossenv

Detalle de la fila MAINT-pandas3-final-crossenv de [`dev/ROADMAP.md`](../ROADMAP.md)
(sección 2). La prioridad, lo que requiere y el orden están en la fila. Este fichero se
borra con la PR que cierre la fila.

## Estado vigente (2026-12-05)

- **Decisión** (Joaquín, 2026-12-01): aplazado; no se mide para la 0.28.0. Sustituye a la
  del 2026-11-29 (hacerlo con el código de la 0.28.0 cerrado, a la vez que
  MAINT-bench-pandas3). Es un A/B acotado, de medio día (estimación), sobre el código de la
  versión que esté en desarrollo cuando se haga.
- **Qué medir**: dos búsquedas con backtesting y LightGBM, una con pocos folds y otra con
  muchos, de las cinco del informe externo (py42, py44, py48, py56 y py66) o equivalentes
  con datos de `skforecast.datasets`. Los scripts del informe externo no están en el
  repositorio.
- **Cómo**: el mismo árbol, por `PYTHONPATH`, en tres entornos: pandas 2.3.3, pandas 3.1.1
  con `pyarrow` y pandas 3.1.1 con la importación de `pyarrow` bloqueada (un buscador en
  `sys.meta_path`). Tres rondas con el orden de los entornos alternado, `n_jobs=1` en la
  búsqueda y en el estimador, procesos fijados a un núcleo con prioridad alta y BLAS y
  OpenMP con un hilo, como en el apéndice A del informe final de la migración
  (`git show 409a263f4:dev/pandas3_migration/INFORME_0.28_pandas3.md`). Los entornos son
  los del arnés (`skforecast_27_py13` y `skforecast_27_py13_p3`); comparar antes su
  `pip freeze`. Con el portátil enchufado y sin otras cargas.
- **Cómo se cierra**: con menos del 5 % de diferencia, "no confirmado" (umbral propuesto,
  ajustable). Si se confirma, una frase en `docs/faq/pandas-2-and-pandas-3.md` y una fila de
  rendimiento. En los dos casos la fila se cierra y la versión se publica.
- **Qué se sabe hoy de las búsquedas**: el informe externo (2026-11-20; pandas 3.1.1 con
  `pyarrow`, una sola ronda) vio del 10 al 20 % más de tiempo con pandas 3 en las de esos
  cinco artículos, con LightGBM, XGBoost y HistGradientBoosting. Sin confirmar: con la
  variabilidad de LightGBM hace falta un A/B. El arnés no mide las búsquedas.
- **Medido en la validación con los artículos** (cienciadedatos_raw,
  `skforecast/0.28.x_validation/`, informe `reports/2026-12-04_e311983.md`):
  `validation.py ab` sobre `e31198353`, dos rondas alternando 0.27.0 con pandas
  2.3.3, 0.28 con pandas 2.3.3 y 0.28 con pandas 3.1.1, todos con `pyarrow`
  26.0.1 y LightGBM 4.7.0, en Windows y sin fijar núcleos ni hilos. Diferencia de
  pandas 3 frente a pandas 2 con el mismo código: py42 celda 33 (búsqueda
  bayesiana de cuantiles con LightGBM) +14 %, py29 celda 28 (búsqueda bayesiana
  con LightGBM) +5 %, py59 celda 21 (`fit` multiserie) +7 % y py59 celda 15
  (búsqueda con `OneStepAheadFold`, 1578 series) sin diferencia. En la ronda del
  2026-11-21, con `a89d1a5`, eran +17 %, +6 %, +18 % y +8 %. py39 celda 34
  (+23 %) solo está medida en el run completo, sin A/B. Con pandas 2, 0.28 no es
  más lenta que 0.27 en ninguna celda medida. Confirma la pérdida en las
  búsquedas de una sola serie, que PERF-ms-train-pandas3 no explica porque solo
  trata el multiserie. Falta: medir sin `pyarrow` y perfilar dónde se va el
  tiempo (pandas o código de skforecast).
- **Parte hecha, el arnés** (2026-11-20, sobre `bdc9ae521`): 31 benchmarks con pandas 2 y
  pandas 3 con y sin `pyarrow`. La tabla está en el apéndice A del informe final de la
  migración (mismo commit que arriba); los resultados en bruto no se versionan. `predict`
  en bucle, de 1,20 a 1,43 con `pyarrow`; el resto, entre 0,79 y 1,20, salvo la matriz de
  solo lags (D13). No se repite: MAINT-bench-pandas3 (#1625) ya midió los tres entornos con
  el código final de la 0.28.0.
- **El arnés ya no está en el repositorio**: se borró con `dev/pandas3_migration/` y se
  recupera con `git checkout 409a263f4 -- dev/pandas3_migration/harness` (su `README.md`
  explica cómo usarlo). El A/B puede usarlo o medir con un script propio.
- **Documentos que citaba la fila**: P3 §10; `409a263f4:dev/pandas3_migration/harness/`.

## Registro literal

Texto que tenía la fila el 2026-11-29, sin cambios, partido en párrafos. Es un registro
acumulado: lo posterior corrige a lo anterior y, si difiere de "Estado vigente", vale
"Estado vigente".

### Qué

Comparación final p3 frente a p2 sobre la 0.28.x definitiva: el arnés y las búsquedas

### Estado

Arnés hecho el 2026-11-20 sobre `bdc9ae521` (31 benchmarks, p2 y p3 con y sin `pyarrow`;
tabla en el apéndice A de `pandas3_migration/INFORME_0.28_pandas3.md`, los resultados en
bruto no se versionan): `predict` en bucle 1,20 a 1,43 con `pyarrow`, el resto entre 0,79 y
1,20 salvo la matriz de solo lags (D13). Pendientes las búsquedas, que el arnés no mide: un
informe externo (2026-11-20, pandas 3.1.1 con `pyarrow`, una sola ronda) vio del 10 al 20 %
más de tiempo con pandas 3 en las de cinco artículos (py42, py44, py48, py56 y py66, con
LightGBM, XGBoost y HistGradientBoosting), sin confirmar: con la variabilidad de LightGBM
hace falta un A/B

### Detalle

P3 §10; `dev/pandas3_migration/harness/`
