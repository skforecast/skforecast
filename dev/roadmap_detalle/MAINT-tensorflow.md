# MAINT-tensorflow

Detalle de la fila MAINT-tensorflow de [`dev/ROADMAP.md`](../ROADMAP.md) (sección 2). La
prioridad, lo que requiere y el orden están en la fila. Este fichero se borra con la PR que
cierre la fila.

## Estado vigente (2026-12-13)

- **Sin empezar.** Cuatro partes. Las partes 1 y 2 van en una misma PR (P2, propuesta): usan
  el mismo texto. Las partes 3 y 4 pueden ir después (P3, propuesta); la 3 requiere la
  decisión D-TF (sección 10) y va después de la parte 1 o en su misma PR.
- **Sustituye a MAINT-tensorflow-223**, que esperaba a TensorFlow 2.22 final para subir el
  límite a `<2.23`. Ese trabajo es la opción (b) de D-TF.
- **Sin cambiar**: el código de `ForecasterRnn` sigue funcionando con TensorFlow (solo tiene
  una rama específica, para torch), y no se propone retirar ese soporte mientras Keras lo
  tenga. El límite `keras<4.0` protege de un cambio del backend por defecto en Keras 4.
- Las líneas citadas son de esta fecha: buscar por el texto.

## Contexto (comprobado el 2026-12-13)

- **TensorFlow**: según la prensa especializada, Google anunció con la 2.22 que deja de
  añadir funcionalidades; solo publicará correcciones críticas, parches de seguridad y
  soporte de nuevas versiones de Python, sin fecha de fin, y recomienda Keras 3, JAX y
  PyTorch. El anuncio oficial no se pudo leer desde la sesión en que se escribió esta fila.
  La 2.22.0 se publicó en PyPI el 2026-11-30, y sus notas oficiales (`RELEASE.md` de la rama
  `r2.22`) confirman: Python 3.10 a 3.14, TensorBoard deja de instalarse por defecto y se
  exige `keras>=3.12`.
- **Keras**: la 3.16.0 (2026-12-03) y la rama `master` mantienen `_BACKEND = "tensorflow"` en
  `keras/src/backend/config.py`. La primera importación de Keras crea `~/.keras/keras.json`
  con `"backend": "tensorflow"`, y ese fichero manda después (salvo `KERAS_BACKEND`), así que
  un cambio futuro del valor por defecto no llegaría a las instalaciones existentes. No se
  ha encontrado ningún anuncio de ese cambio.
- **skforecast**: CI, los benchmarks y los notebooks ejecutados de la documentación ya usan
  torch (`KERAS_BACKEND: torch` en los workflows). TensorFlow solo aparece en el extra
  `all`, en el mensaje del `ImportError`, en los tests de la parte 4 y en textos de la
  documentación (parte 2).

## Parte 1: mensaje del `ImportError` (P2, propuesta; XS)

- **Dónde**: el bloque `try: import keras` de `skforecast/deep_learning/_forecaster_rnn.py` y
  de `skforecast/deep_learning/utils.py` (mismo mensaje en los dos), y el test
  `test_import_ImportError_when_tensorflow_backend_is_not_installed` de
  `skforecast/deep_learning/tests/tests_utils/test_optional_dependencies.py`, que comprueba
  el texto.
- **Hoy**: el mensaje dice "Keras uses TensorFlow as its default backend and TensorFlow is
  not installed. Install it with `pip install tensorflow` or, if TensorFlow is not available
  for your Python version, use the PyTorch backend ...". Presenta TensorFlow como la opción
  normal y PyTorch como recurso.
- **Cuándo salta**: siempre que no haya TensorFlow y no se haya fijado otro backend. En
  particular, con solo `pip install skforecast[deeplearning]`, que instala keras sin backend.
- **Propuesta de texto** (por valorar): que Keras necesita un backend; recomendado PyTorch
  (enlace de instalación y `os.environ['KERAS_BACKEND'] = 'torch'` antes de importar keras o
  skforecast); alternativas JAX y TensorFlow; y que el backend también se fija en
  `~/.keras/keras.json`, que Keras crea con `"tensorflow"` la primera vez que se importa.
- **Se mantiene** la detección del `ModuleNotFoundError` de `tensorflow`, porque Keras sigue
  usando TensorFlow por defecto.

## Parte 2: documentación y contexto de IA (P2, propuesta; S)

- `docs/quick-start/how-to-install.md`, sección "Deep Learning": decir que el extra
  `deeplearning` instala keras sin backend, recomendar torch (con el índice de CPU de PyTorch
  para quien no tenga GPU) y cómo fijar `KERAS_BACKEND`, también con `~/.keras/keras.json`.
  No se propone añadir torch al extra: sus ruedas con CUDA ocupan varios GB en Linux, y es
  mejor que el usuario elija entre CPU y GPU.
- `docs/user_guides/forecasting-with-deep-learning-rnn-lstm.ipynb`, celda 7 (markdown): pone
  `"tensorflow"` como ejemplo de `KERAS_BACKEND` y de `keras.json`; ponerlo con `"torch"` y
  decir que TensorFlow solo recibe correcciones desde la 2.22. Solo texto: las salidas ya son
  de torch y no hace falta volver a ejecutarlo.
- Docstring de `ForecasterRnn` (`skforecast/deep_learning/_forecaster_rnn.py`): "JAX,
  TensorFlow, or PyTorch" y la descripción de `keras_backend_`; poner torch primero.
- `tools/ai/llms-base.txt` y `skills/deep-learning-forecasting/SKILL.md` (línea 20:
  "`pip install skforecast[deeplearning]` (installs keras)"): ninguno menciona
  `KERAS_BACKEND`, así que un agente que los siga genera código que falla al importar.
  Añadir la instalación de un backend y `os.environ['KERAS_BACKEND'] = 'torch'` antes de
  importar keras. Después, regenerar el contexto de IA (skill `ai-context-sync`).
- Fuera de esta parte: `docs/user_guides/comparing-forecasting-models.ipynb` ya fija
  `KERAS_BACKEND = "torch"` (solo nombra `'tensorflow'` en un comentario de opciones).

## Parte 3: `tensorflow` en el extra `all` (P3, propuesta; XS; requiere D-TF)

- **Hoy**: `pyproject.toml` declara `'tensorflow>=2.18, <2.22; python_version < "3.14"'` en
  el extra `all`, junto con keras y torch. Como Keras usa TensorFlow por defecto, quien
  instala `[all]` entrena con TF aunque la documentación use torch. El límite `<2.22` deja
  fuera la última versión.
- **Opción (a), propuesta**: quitarlo, con nota de versión. Quien no fije `KERAS_BACKEND`
  recibe el `ImportError` de la parte 1, que debe decir cómo usar torch.
- **Opción (b)**: mantenerlo una versión más con `<2.23`, quitar el marcador de Python 3.14 y
  los `skipif` de Python 3.14 de los tres tests de TensorFlow, y anunciar la retirada.

## Parte 4: tests por backend (P3, propuesta; S)

Visto leyendo el código, sin ejecutar los tests con TensorFlow ni JAX.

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
  `test_fit_tensorflow.py` por una prueba de humo de `ForecasterRnn` (crear el modelo, `fit`
  con y sin validación y exog, `predict`) en un subproceso con `KERAS_BACKEND` fijado,
  parametrizada por backend (torch, jax, tensorflow), que se salte con `importorskip` cuando
  el backend no esté instalado. En CI solo correrá torch; los otros, en local.
