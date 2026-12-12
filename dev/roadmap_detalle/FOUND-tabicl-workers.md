# FOUND-tabicl-workers

Detalle de la fila FOUND-tabicl-workers de [`dev/ROADMAP.md`](../ROADMAP.md) (sección 3).
La prioridad, lo que requiere y el orden están en la fila. Este fichero se borra con la PR
que cierre la fila.

## Estado vigente (2026-12-11)

- **Qué es**: una propuesta, por valorar. Salió del benchmark de modelos foundation
  (`benchmarks/foundation_models/`) y Javier pidió apuntarla el 2026-12-11.
- **Qué pasa**: `TabICLAdapter` pasa todas las series a `TabICLForecaster.predict_df` en una
  llamada. El paquete `tabicl` (2.2.1) las reparte con `SeriesDispatcher`
  (`tabicl/forecast/_dispatch.py`): si `torch.cuda.is_available()` es falso, arranca
  `min(os.cpu_count(), 8, número de series)` procesos con joblib (`loky`), cada uno con su
  copia del modelo. Con una GPU de NVIDIA las series van una tras otra en un solo proceso.
  Afecta por tanto a las máquinas con solo CPU y a los Mac con Apple Silicon.
- **Medido** (2026-12-11, Mac con 16 GB y `device` `mps`, contexto por defecto de 4096,
  huella física del árbol de procesos):
  - Un solo proceso: 6,2 GB con una serie de 1.095 observaciones, 5,0 GB con 4 series y
    7,5 GB con 10 series de 1.969.
  - Valores por defecto: con 4 series pasa de 12 GB y con 10 también (13,3 GB cuando se
    paró). Con 50 series, 8 procesos sumaban unos 22 GB y seguían creciendo: el sistema
    usaba 36 GB de swap y el caso no terminó en 10 minutos.
  - Con un solo proceso, el caso de 10 series tarda 134 segundos y el de 4, de 30 a 38. Las
    predicciones son las mismas (mismo MASE en las dos pruebas del caso de 4 series).
- **TabPFN-TS hace lo mismo** (comprobado el 2026-12-12, `tabpfn-time-series` 1.4.0):
  sin CUDA usa `CPUParallelWorker` (`worker/parallel_workers/cpu_worker.py`), con 8
  procesos por defecto, también con `mps`. En el benchmark, con los valores por defecto,
  los 9 casos de 4 o más series pasaron de 12 GB; con un solo proceso, el de 4 series
  tarda 139 segundos y usa 3,7 GB. `TabPFNTimeSeriesPipeline` solo expone
  `num_workers_per_gpu`, que se usa con CUDA. Nori (`synthefy-nori` 0.24.0) no reparte
  las series en procesos.
- **Por qué no se puede evitar hoy desde skforecast**: `TabICLForecaster` no tiene argumento
  para el número de procesos (crea el `SeriesDispatcher` sin pasarle `num_workers`) y
  `tabicl_config` va a `TabICLRegressor`, no al reparto. El usuario solo puede cambiar un
  atributo privado del backend: `forecaster.predictor._dispatcher.num_workers`, sobre un
  `TabICLForecaster` creado a mano y pasado con `model=`.
- **Qué hace el benchmark**: `one_process` de `benchmark.py` cambia a un proceso el valor
  por defecto del `SeriesDispatcher` de TabICL (decidido por Javier el 2026-12-11) y del
  `CPUParallelWorker` de TabPFN-TS (mismo criterio, aplicado el 2026-12-12). Es la única
  excepción a "argumentos por defecto" y solo cambia el tiempo.
- **Opciones, por valorar**:
  1. Una nota en `skills/foundation-forecasting/references/adapter-tabicl.md` (sale en el
     catálogo): memoria con varias series sin GPU de NVIDIA. Barata y sin tocar el paquete.
  2. Un argumento en `TabICLAdapter` (por ejemplo `num_workers`) que fije el del
     `SeriesDispatcher` al crear el modelo. Depende de un atributo privado de `tabicl`.
  3. Pedir en el repositorio de `tabicl` que `TabICLForecaster` exponga `num_workers`, y
     usarlo desde el adaptador cuando exista. Es la opción limpia y la más lenta.
- **Sin comprobar**: cuánta memoria usa cada proceso en una máquina con solo CPU, sin `mps`; si la
  versión de `tabicl` más reciente ya expone el argumento; si hay una issue abierta en su
  repositorio.
