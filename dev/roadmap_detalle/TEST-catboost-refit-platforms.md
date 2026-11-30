# TEST-catboost-refit-platforms

Detalle de la fila TEST-catboost-refit-platforms de [`dev/ROADMAP.md`](../ROADMAP.md)
(sección 5). La prioridad, lo que requiere y el orden están en la fila. Este fichero se
borra con la PR que cierre la fila.

## Estado vigente (2026-11-30)

- **Qué queda**: solo saber si el fallo existe en macOS, con los dos scripts de
  "Qué se comprueba" (1). Propuesta, por valorar: no hacerlo y cerrar la fila, porque el
  arreglo (ajustar un clon sin ajustar) no depende de la plataforma y sus tests ya pasan
  allí.
- **macOS y el resto de la matriz de la CI** (2026-11-30, `3e6d45121`, el mismo código que
  la 0.28.x en `ac47703b5`): pasan las 13 celdas de `unit-tests.yml` (ubuntu, macos-26 y
  windows, Python 3.11 a 3.14, la suite entera, con las últimas versiones), entre ellas las
  4 de macOS, y `unit-tests-min-deps.yml` (ubuntu, Python 3.11, CatBoost 1.2.8). Los 5
  ficheros de tests de #1546 no se saltan en ninguna plataforma.
- **Qué se comprueba**: (1) si el fallo existe, con `catboost_alone.py` y
  `catboost_copy_refit_hang.py`, cada caso en su proceso y con límite de tiempo; (2) que
  pasan los 5 ficheros de tests que añade o cambia #1546 (174 tests en Windows):
  `test_is_fitted_catboost.py`, el `test_fit.py` de los tres forecasters recursivos y
  `test_backtesting_forecaster_catboost_refit.py`. Importan los 4 con subproceso, que
  comparan con un forecaster nuevo, y de ellos el de backtesting, que lanza dos `fit` de
  CatBoost a la vez en dos hilos de un proceso; (3) lo mismo con el mínimo de CatBoost de
  los tests (`catboost>=1.2.8`).
- **Windows**: el arreglo se midió con CatBoost 1.2.10, y los 4 tests con subproceso se
  repitieron 8 veces sin fallos.
- **Linux, entorno principal** (2026-11-26, x86_64, commit `ccf80b24d`; Python 3.13.18,
  CatBoost 1.2.10, pandas 3.1.1, scikit-learn 1.9.1): el fallo existe.
  `catboost_copy_refit_hang.py` con "300 6 0" agota los 40 s con `pickle` y con `deepcopy`
  (3 de 3 cada uno); con "300 24 0" y "1500 24 0" las copias terminan, con un modelo
  distinto del nuevo; `clone` es idéntico al nuevo en los tres; `catboost_alone.py` agota
  los 120 s en 3 de 6 ejecuciones (en Windows terminaba). Los 5 ficheros de tests, 174
  passed; los tests con subproceso, sin fallos en 8 de 8 repeticiones. La suite entera,
  8.781 passed, 3 failed y 34 skipped: los 3 fallos son de `test_fit_tensorflow.py`, que
  fuera de GitHub Actions exige el backend tensorflow.
- **Linux, versiones mínimas** (Python 3.11.18, CatBoost 1.2.8, pandas 2.3.0, scikit-learn
  1.6.0, XGBoost 2.1.0): el fallo existe; los tests con subproceso, sin fallos en 3 de 3
  repeticiones; los 5 ficheros, 170 passed y 4 failed, que son los de
  TEST-min-deps-pipeline-tests.
- **Linux, backtesting con refit y `n_jobs=2` sin el backend de hilos**: con el arreglo, 5
  de 5 ejecuciones terminan en unos 5 s, idénticas al forecaster nuevo por fold; en `0.28.x`
  sin el arreglo, 3 de 3 terminan con una diferencia máxima de 7,69. En ese caso, sin el
  arreglo, Linux no se bloquea: da otro modelo sin aviso. No se comprobó que los trabajos
  fueran procesos.
- **Fuera de la CI y sin ejecutar**: GPU (`task_type='GPU'`) y `text_features`.
- **Referencia**: catboost#2905 reporta el bloqueo en Linux con CatBoost 1.2.8.
- **Documentos que citaba la fila**: `dev/categorical_review/repro/`: `catboost_alone.py` y
  `catboost_copy_refit_hang.py`.

## Registro literal

Texto que tenía la fila el 2026-11-29, sin cambios, partido en párrafos. Es un registro
acumulado: lo posterior corrige a lo anterior y, si difiere de "Estado vigente", vale
"Estado vigente".

### Qué

El arreglo de BUG-catboost-refit-categorical (#1546, sección 13) se midió en Windows con
CatBoost 1.2.10. Comprobar en Linux (hecho, ver "Estado") y macOS: (1) si el fallo existe
allí, con `catboost_alone.py` y `catboost_copy_refit_hang.py` (cada caso en su proceso y con
límite de tiempo); se espera que sí, porque catboost#2905 reporta el bloqueo en Linux con
CatBoost 1.2.8; (2) que pasan los 5 ficheros de tests que añade o cambia la rama (174 tests
en Windows): `test_is_fitted_catboost.py`, el `test_fit.py` de los tres forecasters
recursivos y `test_backtesting_forecaster_catboost_refit.py`.

Los que importan son los 4 con subproceso, que comparan con un forecaster nuevo, y de ellos
el de backtesting, que lanza dos `fit` de CatBoost a la vez en dos hilos de un proceso; (3)
lo mismo con el mínimo de CatBoost de los tests (`catboost>=1.2.8`). Cómo: lanzar a mano
sobre la rama `unit-tests.yml` (`workflow_dispatch`; ubuntu, macos-26 y windows, Python 3.11
a 3.14, la suite entera) y `unit-tests-min-deps.yml` (ubuntu, Python 3.11), o ejecutar solo
esos ficheros y los dos scripts en una sesión en la nube (Linux).

Si no se hace, esos tests se ejecutan por primera vez en Linux y macOS en la PR de la
versión a `main`, cuando un fallo llega tarde. Fuera de la CI y también sin ejecutar: GPU
(`task_type='GPU'`) y `text_features`

### Estado

**Linux, hecho el 2026-11-26; queda macOS.** Sesión en una máquina Linux x86_64, con dos
entornos nuevos y el commit `ccf80b24d` (el código del paquete de la rama, salvo un
docstring posterior).

**Entorno principal** (Python 3.13.18, CatBoost 1.2.10, pandas 3.1.1, scikit-learn 1.9.1):
(1) el fallo existe: `catboost_copy_refit_hang.py` con "300 6 0" agota los 40 s con `pickle`
y con `deepcopy` (3 de 3 cada uno); con "300 24 0" y "1500 24 0" las copias terminan, con un
modelo distinto del nuevo (0,6960 y 0,1271); `same` da otro modelo (0,4271, 0,6960 y 0,1271)
y `clone` es idéntico al nuevo en los tres; `catboost_alone.py` agota los 120 s en 3 de 6
ejecuciones (en Windows terminaba); ningún fallo de segmentación. (2) Los 5 ficheros de
tests, 174 passed; los tests con subproceso, sin fallos en 8 de 8 repeticiones.

La suite entera, 8.781 passed, 3 failed y 34 skipped en 781 s: los 3 fallos son de
`test_fit_tensorflow.py`, que fuera de GitHub Actions exige el backend tensorflow y se lanzó
con `KERAS_BACKEND=torch` (pasan con `GITHUB_ACTIONS=true`).

**Mínimos** (Python 3.11.18, CatBoost 1.2.8, pandas 2.3.0, scikit-learn 1.6.0, XGBoost
2.1.0): el fallo existe (`pickle` con "300 6 0" se bloquea y `clone` es idéntico al nuevo);
los tests con subproceso, sin fallos en 3 de 3 repeticiones; los 5 ficheros, 170 passed y 4
failed, los 4 de tests de #1544 que fallan igual en `0.28.x` (TEST-min-deps-pipeline-tests,
con la suite entera de los mínimos).

**Backtesting con refit y `n_jobs=2` sin el backend de hilos** (el código del test nuevo de
backtesting; los trabajos son los del backend por defecto de joblib, sin comprobar que
fueran procesos), entorno principal: en la rama, 5 de 5 ejecuciones terminan en unos 5 s,
idénticas al forecaster nuevo por fold con 1 y con 2 trabajos; en `0.28.x`, 3 de 3 terminan,
con una diferencia máxima de 7,69 con 1 y con 2 trabajos. En ese caso, sin el arreglo, Linux
no se bloquea: da otro modelo sin aviso.

**Queda:** macOS y el resto de la matriz de la CI (Python 3.11, 3.12 y 3.14 con las últimas
versiones), que se ejecutan en la PR de la versión a `main` o lanzando `unit-tests.yml` a
mano. En Windows, los 4 tests con subproceso se repitieron 8 veces sin fallos

### Detalle

`dev/categorical_review/repro/`: `catboost_alone.py` y `catboost_copy_refit_hang.py`
