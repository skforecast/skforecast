# MAINT-rnn-backend-tests

Detalle de la fila MAINT-rnn-backend-tests de [`dev/ROADMAP.md`](../ROADMAP.md) (sección 8).
La prioridad, lo que requiere y el orden están en la fila. Este fichero se borra con la PR que
cierre la fila.

## Estado vigente (2026-12-13)

- **Sin empezar.** Visto leyendo el código, sin ejecutar los tests con TensorFlow ni JAX.
- **Por qué los tests de TensorFlow no prueban TensorFlow**:
  - `tensorflow` no está en el extra `test`, y los workflows (`unit-tests.yml`,
    `codecov.yml`, `unit-tests-min-deps.yml`, `unit-tests-latest-deps.yml`) fijan
    `KERAS_BACKEND: torch`.
  - `skforecast/deep_learning/tests/tests_forecaster_rnn/test_fit_tensorflow.py` fija
    `os.environ["KERAS_BACKEND"] = "tensorflow"` al importarse, pero en una ejecución de
    pytest keras ya está importado con torch por los módulos anteriores, así que no cambia
    el backend. La comprobación `forecaster.keras_backend_ == "tensorflow"` está desactivada
    cuando `GITHUB_ACTIONS == 'true'`. Ejecutado solo y sin TensorFlow instalado, falla al
    importar.
  - `tests_utils/test_create_and_compile_model_exog_tensorflow.py` y
    `test_create_and_compile_model_no_exog_tensorflow.py` son casi copias de los
    `*_torch.py` de la misma carpeta, no fijan el backend y se saltan en Python 3.14 sin que
    haga falta.
- **JAX**: ningún test ni workflow lo usa.
- **Propuesta**: borrar los dos `tests_utils/*_tensorflow.py`, y sustituir
  `test_fit_tensorflow.py` por una prueba de humo de `ForecasterRnn` (crear el modelo,
  `fit` con y sin validación y exog, `predict`) en un subproceso con `KERAS_BACKEND` fijado,
  parametrizada por backend (torch, jax, tensorflow), que se salte con `importorskip` cuando
  el backend no esté instalado. En CI solo correrá torch; los otros, en local.
