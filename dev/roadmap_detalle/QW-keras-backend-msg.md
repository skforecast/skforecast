# QW-keras-backend-msg

Detalle de la fila QW-keras-backend-msg de [`dev/ROADMAP.md`](../ROADMAP.md) (sección 8). La
prioridad, lo que requiere y el orden están en la fila. Este fichero se borra con la PR que
cierre la fila.

## Estado vigente (2026-12-13)

- **Sin empezar.** Va en la misma PR que DOC-keras-backend-install, que usa el mismo texto.
- **Dónde**: el bloque `try: import keras` de `skforecast/deep_learning/_forecaster_rnn.py` y
  de `skforecast/deep_learning/utils.py` (mismo mensaje en los dos), y el test
  `test_import_ImportError_when_tensorflow_backend_is_not_installed` de
  `skforecast/deep_learning/tests/tests_utils/test_optional_dependencies.py`, que comprueba
  el texto.
- **Hoy**: el mensaje dice "Keras uses TensorFlow as its default backend and TensorFlow is
  not installed. Install it with `pip install tensorflow` or, if TensorFlow is not available
  for your Python version, use the PyTorch backend ...". Presenta TensorFlow como la opción
  normal y PyTorch como recurso.
- **Propuesta de texto** (por valorar): que Keras necesita un backend; recomendado PyTorch
  (enlace de instalación y `os.environ['KERAS_BACKEND'] = 'torch'` antes de importar keras o
  skforecast); alternativas JAX y TensorFlow; y que el backend también se fija en
  `~/.keras/keras.json`, que Keras crea con `"tensorflow"` la primera vez que se importa.
- **Se mantiene** la detección del `ModuleNotFoundError` de `tensorflow`: Keras 3.16 sigue
  usando TensorFlow por defecto (contexto en DEP-tensorflow-extra-all).
- **Cuándo salta**: siempre que no haya TensorFlow y no se haya fijado otro backend. En
  particular, con solo `pip install skforecast[deeplearning]`, que instala keras sin backend.
