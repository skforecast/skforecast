# FOUND-chronos3

Detalle de la fila FOUND-chronos3 de [`dev/ROADMAP.md`](../ROADMAP.md) (sección 3). La
prioridad, lo que requiere y el orden están en la fila. Este fichero se borra con la PR que
cierre la fila.

## Estado vigente (2026-12-16)

- **Qué es**: soporte de Amazon Chronos-3 en `FoundationModel` y `ForecasterFoundation`.
  Los ids son `amazon/chronos-3-tiny`, `-mini`, `-small`, `-base` y `-large` (25M, 46M,
  156M, 473M y 1,5B parámetros; pesos de 49,5 MB a 3,0 GB, en float16, Apache-2.0, sin
  acceso restringido). Los pesos están en el Hub desde el 2026-11-30 y
  `chronos-forecasting` 3.0.0, que trae `Chronos3Pipeline`, en PyPI desde el 2026-12-04.
  `amazon/chronos-3` es un alias de `amazon/chronos-3-base`.
- **Diseño** (Joaquín, 2026-12-15): `Chronos3Adapter`, en
  `skforecast/foundation/_adapters/_chronos3.py`, es una subclase de `ChronosAdapter` que
  declara sus atributos de clase (`backend_package = "chronos-forecasting>=3.0"`,
  `default_model_id = "amazon/chronos-3-tiny"`) y su `__init__` (`context_length=32768`,
  `cross_learning=False`, sin el alias obsoleto `pipeline`). Hereda `fit`, `predict`,
  `get_params`, `set_params` y la carga: la llamada al backend es la misma que la de
  Chronos-2. No cambia ningún valor por defecto del backend. Es el primer adaptador que
  hereda de otro adaptador.
- **Salida prevista si el diseño se queda corto**: dos clases hermanas sobre un mixin
  privado con `predict`, la carga y la construcción de entradas. Se hace si Chronos-3
  necesita sobrescribir dos o más métodos o si se retira Chronos-2. Los nombres de las
  clases y de los módulos no cambian con ese paso.
- **Hecho en la PR #1613** (rama `feature/chronos3-adapter`, en revisión): el adaptador, el registro del
  prefijo `amazon/chronos-3`, la licencia, los tests, la entrada `chronos3` del CI de
  backends (`adapters.toml`, `contracts.py` y la matriz de `foundation-backends.yml`), la
  referencia `adapter-chronos3.md` del skill, las listas de modelos del contexto de IA y
  la nota de versión. `ChronosAdapter._load_pipeline` llama al helper de versión
  (`_check_backend_version`) y su `ImportError` escribe el comando de instalación entre
  comillas (parte de CHR-P2 de FOUND-plan-05). El mínimo de Chronos-2 (D12) no cambia.
- **Comprobado** en CPU con `amazon/chronos-3-tiny`, `chronos-forecasting` 3.0.0, torch
  2.15.0 y transformers 5.27.0:
  - `FoundationModel` da la misma predicción que la llamada directa al backend
    (diferencia 0,0): una serie, con y sin cuantiles, y tres series de distinta longitud
    con NaN y cuatro covariables (numérica, categórica, booleana y solo de pasado), con
    `cross_learning` False y True.
  - `backtesting_foundation` con una y con tres series, clon, copia, pickle y
    `set_params`.
  - Con `chronos-forecasting` 2.3.2, el primer `predict` da un `ImportError` que pide
    actualizar a `chronos-forecasting>=3.0`.
  - Chronos-2 predice lo mismo con 2.3.2 y con 3.0.0 (idéntico bit a bit en 12 casos).
  - Los tests de contrato y de humo de `tools/foundation_compat` pasan con `chronos3`
    (3.0.0) y con `chronos` (2.3.2 y 3.0.0).
  - `mini`, `small` y el alias `amazon/chronos-3` (473M parámetros, los de `base`) cargan
    desde su `model_id` y dan la misma predicción que la llamada directa.
  - En CUDA (RTX 2000 Ada de 8 GB, torch 2.14.1+cu130), con `tiny` y `small`: sin
    `torch_dtype`, 129 de los 144 tensores de parámetros quedan en float16 (el
    `model.dtype` de transformers dice float32) y la predicción se separa de la de CPU en
    torno a 5e-5 en relativo; con `torch_dtype=torch.float32`, en torno a 1e-7.
  - Un repositorio del Hub de la otra familia en `model` y un `set_params(model_id=...)`
    que cambia de familia dan `ValueError`, en los dos sentidos.
- **Falta**:
  - Lanzar a mano `foundation-backends.yml` sobre la rama: el run programado toma la
    matriz de `main`, que no tiene `chronos3`.
  - En la rama `docs/foundation-user-guides-restructure`, cuando fusione `0.28.x`: la
    página de API del adaptador y su entrada en `mkdocs.yml`, la entrada del catálogo de
    modelos, su título en `page_meta.yml`, y un resultado o una línea de no medido en el
    benchmark de foundation. La entrada de API tiene que decidir si muestra los métodos
    heredados (`inherited_members`), que hoy mkdocstrings no muestra.
  - El enlace `[Chronos3Adapter]` de `docs/releases/releases.md` apunta a
    `api/FoundationModel.md` sin ancla hasta que exista esa página.
- **Por qué la página de API no entra en la PR de código**: medido con `mkdocs build`
  (mkdocs 1.6.1, mkdocstrings 1.0.7, mkdocstrings-python 2.0.9), `api/FoundationModel.html`
  pesa 2.057.015 bytes (1,96 MiB) con los 14 adaptadores actuales, 2.117.918 (2,02 MiB)
  con la entrada de `Chronos3Adapter` y 2.169.356 (2,07 MiB) si además muestra los
  métodos heredados. El límite de Googlebot son 2 MiB (2.097.152 bytes).
- **Lo que el usuario tiene que saber**, y está en `adapter-chronos3.md` y en el docstring:
  - El pipeline de Chronos-3 aplica por defecto pasos que Chronos-2 no tiene: redondea a
    enteros si toda la ventana de contexto es entera (`snap_integers`), recorta en 0 si no
    tiene negativos (`clip_nonnegative`) y promedia varias pasadas
    (`symmetric_averaging`, `context_upsampling`). Se deciden por ventana, así que pueden
    cambiar de un fold a otro, y se desactivan con `predict_kwargs`.
  - La predicción de un paso puede cambiar con `steps`, porque el modelo predice en
    parches de 16 pasos, o de 4 con `context_upsampling` (contexto de hasta 1024
    observaciones y hasta 256 pasos). Desactivarlo no quita esa dependencia: medido en
    CPU con `tiny`, `steps=16` frente a `steps=17` cambia los 16 primeros pasos en 0,027.
  - En CUDA el backend deja los pesos en float16 si no se pasa `torch_dtype`.
  - `Chronos3Pipeline.fit` lanza `NotImplementedError`: no hay ajuste fino en 3.0.
- **Sin comprobar**: MPS; `large`; tiempos y memoria con contextos de 32768;
  `compile()`; Chronos-2 con `chronos-forecasting` 2.2.x.
- **Fuera de esta fila**: que `FoundationModel` rechace un objeto o una carpeta local de
  la otra familia (fila FOUND-model-family-check) y el mínimo de versión de Chronos-2
  (D12, FOUND-plan-05).
