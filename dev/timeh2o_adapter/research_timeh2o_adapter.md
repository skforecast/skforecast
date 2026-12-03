# TimeH2O (H2O.ai): especificación de un adapter para `skforecast.foundation`

Documento de trabajo: especificación del adapter `TimeH2OAdapter`, con sus experimentos en `dev/timeh2o_adapter/experiments/`. Sigue la estructura y el método del informe del adapter de Timestral (`dev/timestral_adapter/research_timestral_adapter.md`, fusionado en `0.27.x` con el PR #1449 y retirado de `dev/` el 07/11/2026 al terminar su plan; sigue en la historia de git).

**Versión recortada del 02/12/2026**, hecha después de implementar la parte 1 (el adapter, commit `7fe0dc180`). Desde ahora el documento tiene dos usos: especificación de trabajo de la parte 2 (tests) y de la parte 3 (documentación), y registro breve de las decisiones tomadas. La versión completa (los experimentos en detalle, el esqueleto de código del adapter, las quince decisiones con sus opciones y recomendaciones, y los anexos A a C) está en el commit `702c55397` y se lee con `git show 702c55397:dev/timeh2o_adapter/research_timeh2o_adapter.md`.

Leyenda de la procedencia de cada dato:

- **[probado]**: comprobado ejecutándolo (en el entorno de los experimentos de la sección 11, con los pesos reales salvo que se diga otra cosa).
- **[verificado en código]**: leído en el código fuente de `h2ofm` 0.43.1 (wheel y sdist de PyPI) o en el código de skforecast de la rama de referencia.
- **[documentado]**: lo dice una fuente escrita (README del paquete, model card, `LICENSE` o `config.json` de Hugging Face, metadatos de PyPI o del Hub), sin comprobarlo aparte.
- **[inferido]**: deducción propia a partir de lo anterior.

## 0. Estado y cómo retomar

- **Rama de referencia:** `0.28.x` (skforecast 0.28.0 en desarrollo), commit `f8356bb9a57246f883eaae5a885cf50e6fb3a321` (01/12/2026). Las referencias al código de skforecast de las secciones 3 a 9 son a ese commit.
- **Qué se ejecutó con qué código:** `exp1` a `exp9`, el 05/11/2026 con `0.27.x` (commit `924ab7f`) en una máquina Linux sin GPU, y no se han repetido; `exp10` (GPU) y los chequeos de `skeleton/run_checks.py`, el 01/12/2026 con `0.28.x` en Windows con GPU (sección 11).
- **Qué hay en `dev/timeh2o_adapter/experiments/`:** el prototipo del adapter, diez experimentos (`exp1` a `exp10`) con sus logs y resultados, `review_part1/` (casos y calibración de la regla del aviso de D15) y `skeleton/run_checks.py` (sección 12). `.gitignore` excluye los `*.log`: se añaden con `git add -f` archivo a archivo, nunca sobre la carpeta entera, que añadiría las cachés de `ruff` y `__pycache__`.
- **Diseño:** decidido. Las quince decisiones de la sección 6 se tomaron el 01/12/2026.
- **Parte 1 (adapter): hecha.** Implementada y con commit el 02/12/2026, `7fe0dc180` ("Add TimeH2OAdapter to skforecast.foundation"), en la rama `feature/timeh2o-adapter`. Comprobaciones **[probado]**: `skforecast/foundation/tests/`, 1.133 tests en verde con pandas 2.3.3 y con pandas 3.1.1; los 72 tests de backtesting y de búsqueda bayesiana con foundation models; contract test de `tools/foundation_compat`, 5 tests; smoke test, 7 tests con los pesos reales; `run_checks.py --package`, 68 de 68; `ruff` sin errores. Sin ejecutar: el cambio de `foundation-backends.yml` en GitHub.
- **Parte 2 (tests): hecha.** Con commit el 02/12/2026, `44a60047c` ("Add unit tests for TimeH2OAdapter"), en la misma rama: `test_TimeH2OAdapter.py`, con las 40 funciones de la sección 8 (100 casos con los parametrizados), y las filas de TimeH2O en los ocho tests que enumeran los adapters, opcionales incluidas. Ningún test encontró un fallo del adapter, que no cambia. Comprobaciones **[probado]**: `skforecast/foundation/tests/`, 1.254 tests en verde con pandas 2.3.3 y con pandas 3.1.1; contract test de `tools/foundation_compat`, 5 tests (con `pytest` directamente: `run.py` necesita `uv`); `ruff` sin errores; una revisión independiente y mutaciones del adapter, una a una, cada una detectada por algún test. Sin test: las ramas para un exog `pd.Series`, a las que `FoundationModel` nunca llega (Después de este PR, sección 7). Diferencias con la sección 8 en el plan de la sección 7, parte 2.
- **Parte 3 (documentación): hecha el 02/12/2026, sin commit, pendiente de revisión.** Docstrings de `FoundationModel`, página de la API, guía rápida, portada, fuentes del contexto de IA y archivos generados, release note (en la sección 0.28.0, la única en desarrollo; la versión sigue sin decidir) y los dos notebooks. Todo con el entorno `skforecast_28_pd3` (Python 3.13.18, pandas 3.1.1, torch 2.14.1+cu130, `h2ofm` 0.43.1; su skforecast no es editable: hace falta `PYTHONPATH=<raíz>` fuera de la raíz del repositorio y para el kernel de los notebooks). Comprobaciones **[probado]**: `ruff` sin errores; 1.156 tests de `tests_foundation_models` y `test_init.py` en verde con pandas 3.1.1; contract test, 5 tests; `generate_ai_context_files.py --check`, `page_meta.py` y `execute_notebooks.py --check` (60 notebooks) en verde; con el backend real en GPU, el backtesting de la guía da un MAE de 103.06 con 500 de contexto, 112.35 sin el *ensemble* y 84.24 con 16384, y el aviso de `Holiday` sale solo en el fold del 24/12/2014. Los 5 fallos de `.claude/hooks/test_hooks.py` son de Windows y anteriores (enlaces simbólicos sin privilegio y dos casos de `attribution_guard`); la rama no toca esos archivos. Diferencias con el plan en la sección 7, parte 3.

**Primeros pasos para retomarlo:**

1. **Preguntar qué entorno de Python usar, antes de ejecutar nada**, sin elegirlo por cuenta propia, sin listar los entornos (`conda env list`) y sin crear ninguno. Hay dos usos, que pueden ser el mismo entorno o dos distintos:
   - **Desarrollo y tests** (`pytest`, `ruff`, skill `verify`, regenerar el contexto de IA): el entorno habitual de skforecast. Los tests usan el objeto falso y no importan `h2ofm`.
   - **Backend real** (`skeleton/run_checks.py --package`, los experimentos y los notebooks de la guía; estos, en GPU): Python >= 3.12 con `h2ofm` y torch (sección 11), la rama de trabajo importable (con `PYTHONPATH=<raíz de la rama>` si skforecast no está instalado en modo editable) y una cuenta de Hugging Face que haya aceptado las condiciones de los dos checkpoints.
2. Leer la sección 6 (si la implementación pide apartarse de alguna decisión, preguntar antes) y repasar la checklist de upstream (sección 10).
3. Seguir el plan de la sección 7, parte a parte, en la rama `feature/timeh2o-adapter` (comprobar antes que es la rama activa). Las tres partes están hechas; quedan la revisión y el commit de la parte 3 y lo de "Commits, borrado de esta carpeta y PR" y "Antes de fusionar" (sección 7).

## 1. Resumen y recomendación

**Recomendación: implementarlo.** La decisión está tomada (D1, 01/12/2026): con `context_length=16384` por defecto, el `LicenseWarning` y una documentación que deje claro el acceso gated, el requisito de Python >= 3.12 y que la licencia excluye el uso comercial y el uso en producción. La implementación va en tres partes revisables por separado (adapter, tests y documentación; sección 7), y lo que tenga en común con otros adapters se unifica después, en otro PR.

Motivos:

- **Es, con Timestral-209M, el más preciso que hemos medido en la configuración de comparación de la guía de usuario** (`vic_electricity` horario con exog, diciembre de 2014), **y el mejor calibrado de los dos; con 16.384 de contexto, también el más rápido.** Con 16.384 de contexto, TimeH2O-v1 da un MAE de 84.24 y Timestral-209M, 84.32; TimeH2O cubre el 82,6 % con el intervalo del 80 % (Timestral, el 73,3 %) y tarda 114 s frente a 307 s **[probado]**. Con contextos más cortos, Timestral-209M tarda menos (con 4096, 68,8 s frente a 194,6 s; sección 2, Experimento). Con contexto corto la ventaja es clara: con 500, 103.06 frente a 135.67 de Timestral-209M y 137.49 de Chronos-2. Su cobertura del 80 % está entre 0.787 y 0.826 en todas las configuraciones con exog y el *ensemble*, frente a 0.67 a 0.78 de todos los demás modelos medidos aquí y en el informe de Timestral (el 0.67 es el checkpoint tiny). Las cifras de TimeH2O se reprodujeron el 01/12/2026 con `0.28.x`, pandas 3 y GPU (mismo MAE y cobertura, sección 2, GPU). Las cifras de GIFT-Eval de la model card (por delante de Timestral-209M por poco) se reproducen con los resultados del leaderboard, pero los envía H2O; nuestro experimento es un solo dataset.
- **Es un adapter delgado.** No cambia código compartido ni otros adapters: el aviso de covariables planas es un método propio, como el de Timestral (D15). `forecast_many` recibe una lista de series de longitudes distintas, cada una con sus covariables (también categóricas, codificadas por el backend), acepta cualquier nivel de cuantil y trocea los lotes por sí mismo. El adapter solo construye las filas de covariables (histórico seguido del futuro) y reordena las columnas de cuantiles; declara `requires_equal_length_context=False` porque el relleno de `FoundationModel` cambiaría la previsión.
- **Está en PyPI**, con el código de inferencia bajo Apache-2.0 y un wheel puro de Python.
- **Está implementado y comprobado con el backend real**: el adapter de la rama (commit `7fe0dc180`) pasa los 68 chequeos de `skeleton/run_checks.py --package` con los pesos reales (sección 0).
- **Otras tres librerías ya lo integran** (sktime, foundationforecast y TimeCopilot; sección 10).

Lo que pesa en contra:

- La licencia de los pesos, que solo permite uso no comercial **y no productivo** (D1); el acceso gated, el primero en skforecast (D3); y Python >= 3.12 para `h2ofm`, mientras que skforecast admite 3.11.
- El coste en CPU del *ensemble* de parches con historias cortas (D6, D7) y la memoria en GPU con el `batch_size` del backend, por la que el adapter usa 64 (D9).
- Un backend joven y sin repositorio público del código, que no funciona en MPS.
- Las covariables futuras planas en el contexto, que disparan los cuantiles altos: el adapter avisa solo con el contexto exactamente constante (D15).

El detalle de cada punto está en la sección 14.

**Tres puntos surgidos en la revisión del 01/12/2026**, fuera de las quince decisiones:

- **`batch_size` por defecto: 64, no el 256 del backend.** Decidido por Joaquín el 01/12/2026, a la vista de la medida en GPU (D9).
- **`_validate_predict_kwargs` no se unifica en este PR.** Decidido por Joaquín el 01/12/2026: TimeH2O lleva su copia, y la unificación de las cuatro va en un PR posterior (sección 4, decisión de diseño 10). Con la revisión de D15, ese PR posterior es también el del aviso de covariables planas: primero el adapter, funcionando y revisado, y después se decide qué partes comunes con otros adapters se unifican (sección 7, Después de este PR).
- **Versión en la que entra: sin decidir.** El 01/12/2026 Joaquín aún no sabe si entrará en la 0.28.0, que tiene las notas de release consolidadas, o en la siguiente. Este documento habla de "la versión en desarrollo" y de la rama `X.Y.x`; al empezar hay que preguntarlo, porque fija la rama de partida y la sección de la release note.

## 2. Ficha del modelo

### Qué es

- Familia de foundation models de H2O.ai para previsión probabilística *zero-shot*, con covariables futuras en el checkpoint grande **[documentado]** (model card).
- **Parches de tamaño variable y *ensemble* de parches.** El checkpoint grande se entrenó con parches de 2, 4, 8 y 16 pasos y una ventana fija de 1.024 tokens (2.048, 4.096, 8.192 y 16.384 pasos de historia). Por defecto (`patch_ensemble=True`) cada serie se predice con todos los tamaños cuya ventana contiene su historia y se promedian las previsiones, una pasada por tamaño **[verificado en código]**: cuatro pasadas con 500 pasos de historia; tres con 4.096; dos con 8.192; una con más de 8.192.
- Dos checkpoints, con los pesos siempre en float32 **[verificado en código]**. El tiny tiene un solo tamaño de parche y no usa covariables:

| Checkpoint | Parámetros | Pesos | Capas | `d_model` | Parches | Covariables | Revisión en HF (fijada) |
|:-----------|-----------:|------:|------:|----------:|:--------|:------------|:------------------------|
| `h2oai/timeh2o-v1` | 108.764.558 | 435 MB | 28 | 768 | 2, 4, 8, 16 | Futuras | `1310be782553943a4c520d2810a98ce8f56b2709` |
| `h2oai/timeh2o-v1-tiny` | 5.825.636 | 23 MB | 8 | 384 | 8 | No | `33e4aa27a3d8c971419c2c4a0cdab9c0a10a687e` |

### Licencia

- **Pesos: "H2O MODEL NON-COMMERCIAL LICENCE v1.0"**, con el mismo `LICENSE` en los dos repositorios; la tarjeta declara `license_name: h2o-model-non-commercial-licence-v1.0` **[probado]**. Puntos que afectan a skforecast **[documentado]**:
  - **No comercial y no productivo.** Solo para "Non-Commercial Purpose" (cláusula 1.4): pruebas, evaluación, *benchmarking* e investigación sin fines comerciales, también la evaluación interna de una empresa, "provided the Outputs are not used in live business decisions, client deliverables, or paid products or services". Prohíbe además el uso en producción aunque no sea comercial (Schedule 1, punto 1).
  - **Sin redistribución** (cláusula 5.1(b)): skforecast no distribuye los pesos; cada usuario los descarga del Hub tras aceptar la licencia con su propia cuenta.
  - **Publicación de resultados de evaluación (cláusula 4):** permitida si se identifica el modelo y la versión evaluada, la fecha y la metodología. Afecta a la tabla de la guía de usuario (decisión D1).
  - **Revocable** "at any time on notice" (7.3).
- **Código del backend (`h2ofm`): Apache-2.0** **[probado]**.

### Distribución

- **PyPI, paquete `h2ofm`** (también incluye TabH2O); la última versión es la 0.43.1 (27/10/2026) **[probado]**. Requiere **Python >= 3.12** y `torch>=2.10,<3` **[probado]**. skforecast admite Python >= 3.11 (desde la 0.28.0): con Python 3.11, `pip install h2ofm` no encuentra ninguna versión **[inferido]**.
- **Hace falta `h2ofm>=0.43`**: la 0.42.0 no carga `timeh2o-v1` **[probado]**.
- **Pesos en el Hub de Hugging Face, gated (`gated: auto`)**: hay que aceptar las condiciones con una cuenta (la aprobación es automática) y autenticarse con un token **[probado]**. Se descargan a la caché estándar del Hub **[verificado en código]**; con los pesos en caché, `HF_HUB_OFFLINE=1` funciona **[probado]**.
- **Sin token**, el usuario recibe `GatedRepoError` (subclase de `RepositoryNotFoundError` y de `OSError`), con el mensaje "Cannot access gated repo for url ... Access to model h2oai/timeh2o-v1 is restricted. You must have access to it and be authenticated to access it. Please log in." **[probado]** (decisión D3). `h2ofm` convierte `RepositoryNotFoundError` en `FileNotFoundError("'h2oai/timeh2o-v1' is neither a local checkpoint nor an accessible Hugging Face repo")` **[verificado en código]**, que solo sale con un `model_id` inexistente. El caso de un token cuya cuenta no ha aceptado las condiciones (403) no se ha probado.

### API de inferencia

```python
from h2ofm import TimeH2O

model = TimeH2O.from_pretrained(
    pretrained_model_name_or_path,  # repo del Hub ("owner/name") o directorio local
    *,
    device="auto",                  # "auto" (CUDA si existe, si no CPU), "cpu", "cuda", "cuda:N"
    revision=None, token=None, cache_dir=None, local_files_only=False,
    batch_size=256,                 # filas (objetivos y covariables) por pasada; no cambia la previsión
)
forecasts = model.forecast_many(
    contexts,                       # lista de series 1-D (o 2-D multiobjetivo), longitudes distintas
    horizon,                        # int >= 1
    *,
    past_covariates=None,           # una entrada por serie; los checkpoints v1 las ignoran (aviso)
    future_covariates=None,         # una entrada por serie: None o filas de longitud historia + horizonte
    quantile_levels=(0.1, ..., 0.9),# niveles distintos en (0, 1), en el orden pedido
    flip_equivariant=True,          # sin efecto en los dos checkpoints (equivariantes por construcción)
    clip_nonnegative=False,         # recorta a 0 si la historia es no negativa
    snap_integer=False,             # redondea si la historia es entera
    context_length=None,            # acorta la ventana del checkpoint (16.384)
    autoregressive=None,            # None: el valor del checkpoint (False: una sola pasada)
    patch_ensemble=True,            # promedia los tamaños de parche que caben en la historia
)
forecasts[i].point            # (horizon,) float32: la mediana (también .median)
forecasts[i].quantiles        # (horizon, len(quantile_levels)) float32, NumPy en CPU
forecasts[i].quantile_levels  # tuple, en el orden pedido
forecasts[i].mean             # (horizon,): media aproximada integrando los 9 cuantiles entrenados
forecasts[i].quantile(0.9)    # (horizon,); KeyError si el nivel no se pidió
```

Fuente: `h2ofm/timeh2o/_api.py` y `h2ofm/_checkpoints.py` **[verificado en código]**; formas y tipos comprobados ejecutándolos (`exp1.log`) **[probado]**. El adapter usa `forecast_many`.

### Entrada

- Una lista de series 1-D de **longitudes distintas**. El backend las agrupa en lotes de unas `batch_size` filas (objetivos más covariables) y rellena cada lote por dentro, sin cambiar la previsión (`exp1.log`) **[probado]**.
- **El relleno hecho por quien llama sí cambia la previsión**, porque el conjunto de tamaños de parche del *ensemble* depende de la longitud de la historia, NaN incluidos: una serie de 300 puntos rellenada con NaN hasta 9.000 pasa de cuatro tamaños a uno, y en v1 la previsión difiere hasta 0,25 (un 0,5 % del nivel) (`exp1.log`) **[probado]**. Por eso el adapter declara `requires_equal_length_context = False`.
- NaN marca un valor ausente. Un contexto entero a NaN da una previsión en torno a 0 sin avisar (sección 14).
- Un infinito lanza `ValueError`: en la serie, "Series may contain NaN for missing observations, but not infinity" (también a través de `FoundationModel`, `exp4.log`) **[probado]**; en una covariable numérica, "future_covariates may contain NaN, but not infinity" **[verificado en código]**.
- Contexto máximo: 16.384 pasos; una historia más larga se recorta a los últimos sin avisar (`exp5.log`) **[probado]**. No hay límite de horizonte: se predice entero en una pasada (`autoregressive=False`, el valor de los dos checkpoints, que el adapter deja) **[verificado en código]**.

### Salida

- **Cualquier nivel de cuantil en (0, 1).** El modelo produce 9 cuantiles entrenados (0.1 a 0.9, paso 0.1), ordenados para que no se crucen. Los niveles intermedios se interpolan linealmente; los de fuera de [0.1, 0.9] se extrapolan con una cola gaussiana anclada en la mediana y en el cuantil extremo **[verificado en código]**. Pedir el 0.5 devuelve exactamente la mediana del modelo **[probado]**.
- Un nivel repetido, 0 o 1 lanzan `ValueError` en el backend **[probado]**. `FoundationModel` devuelve una sola columna por nivel repetido (`[0.5, 0.1, 0.5]` da `q_0.5` y `q_0.1`) **[probado]**.
- Arrays de NumPy en CPU, float32, con la forma `(horizon, n_niveles)` para una serie 1-D **[probado]**.

### Covariables

- **Solo futuras.** Los dos checkpoints v1 ignoran las covariables pasadas, con un `UserWarning` del backend **[verificado en código]** **[documentado]**. A través de `FoundationModel`, una columna solo pasada da `IgnoredArgumentWarning` y la misma previsión que sin ella (`exp4.log`) **[probado]**.
- **Tipos.** Una fila con dtype numérico que no sea booleano es numérica (NaN como ausente). Cualquier otra (booleana, texto, `object`, `category`) son etiquetas, que el backend codifica contra la historia del objetivo de esa misma serie (*target encoding*); una categoría que no aparece en la historia recibe la media de la serie **[verificado en código]**. **Las booleanas son categóricas** en el backend **[documentado]**; el adapter las pasa como 0/1 (decisión D8).
- **Una covariable numérica entera a NaN en la historia se descarta**, aunque tenga valores en el horizonte **[verificado en código]**: la previsión es idéntica a la de sin covariable (`exp4.log`) **[probado]**.
- **Covariables distintas en cada serie de un mismo lote**: tres series de 900, 400 y 700 puntos con exog distintas van en una sola llamada, y cada una difiere como mucho 7,6e-6 de la misma serie predicha sola (`exp3.log`) **[probado]**.
- **Con covariables futuras, la previsión depende del horizonte**: los primeros 24 pasos con `horizon=24` y con `horizon=100` difieren desde el primero (hasta 0,38 sobre un nivel de 77) (`exp5.log`) **[probado]**, así que dos backtestings con distinto `steps` no son comparables paso a paso.
- **El tiny ignora las covariables futuras**, con un `UserWarning` del backend ("This checkpoint does not use future covariates; they are validated and ignored."), solo la primera vez para cada modelo cargado **[verificado en código]**. La previsión es idéntica con y sin covariable (`exp4.log`) **[probado]**.
- **Covariables futuras constantes en el contexto (el caso del issue #7 de Timestral)** **[probado]** (`exp4.log`, `exp7.log`):
  - **Qué pasa.** Un precio de 2.50 en todo el contexto que pasa a 2.56 en el horizonte dispara los cuantiles altos: el 0.9 llega a 181.73, frente a 4.29 sin covariable. No pasa si el precio ya se mueve en el contexto (0.9 hasta 4.44).
  - **Mecanismo** **[verificado en código]**. Los valores futuros de la covariable se normalizan con momentos causales acumulados: con un contexto constante, la escala se recorta a 1e-6 y el primer parche del horizonte queda a unas `sqrt(n_contexto / p)` escalas, sea cual sea el tamaño del cambio.
  - **En la guía de usuario** (500 de contexto), `Holiday` vale 0 en todo el contexto y 1 en el horizonte en un fold (el que empieza el 24/12/2014 00:00). Como float, la mediana aprovecha el festivo (MAE 228.94 frente a 275.77 solo con `Temperature`), pero el intervalo del 80 % se triplica (anchura media 1365.3 frente a 479.2). Con 4096 de contexto no hay ningún fold así.
  - **Aviso.** El adapter avisa solo con el contexto exactamente constante, sin umbral (decisión D15; sección 4, Código compartido).

### Hardware

- CPU y CUDA. **No funciona en MPS** (Apple Silicon): `device="auto"` del backend nunca lo elige, y pedirlo lanza `ValueError("device must be 'auto', 'cpu', 'cuda' or 'cuda:N'")` **[verificado en código]**. El adapter pasa a CPU con un aviso (decisión D10). No está probado en un Mac.
- **CUDA probado el 01/12/2026** (`exp10.log`; NVIDIA RTX 2000 Ada de 8 GB, Windows): la previsión coincide con la de CPU salvo redondeo de float32 **[probado]**.
- `batch_size` (256 en el backend; 64 en el adapter, decisión D9) fija el tamaño aproximado de cada pasada, en filas: cambia el tiempo y la memoria, no la previsión **[documentado]** (40 series de 512 pasos dan exactamente lo mismo con 8 y con 256, `exp5.log`) **[probado]**.

### Resultados publicados

Valores de la model card, evaluación zero-shot **[documentado]**. Los publica H2O; las columnas de los demás modelos también vienen de la tarjeta.

| Benchmark | Métrica | TimeH2O-v1 | Timestral-209M | t0-gamma | TimesFM-3 | Chronos-2 |
|:----------|:--------|-----------:|---------------:|---------:|----------:|----------:|
| GIFT-Eval | CRPS (menor es mejor) | **0.441** | 0.446 | 0.452 | 0.456 | 0.485 |
| GIFT-Eval | MASE (menor es mejor) | **0.654** | 0.658 | 0.661 | 0.667 | 0.698 |
| fev-bench | SQL skill (mayor es mejor) | **50.83** | 50.39 | 49.42 | 48.99 | 47.28 |
| fev-bench | MASE skill (mayor es mejor) | **39.95** | 39.49 | 37.99 | 37.82 | 35.50 |

- **GIFT-Eval, comprobado** **[probado]** con los resultados por dataset del leaderboard, que envía cada proveedor (no es una evaluación independiente). **fev-bench, sin comprobar**: sus datos no están entre los archivos del Space.

### Experimento en skforecast [probado]

**Backtesting** (`exp2_backtest.py`, `results_exp2.csv`, `exp2.log`), con la configuración de la tabla de comparación de `docs/user_guides/foundation-forecasting-models.ipynb`:

- `vic_electricity` horario, `Demand` con `Temperature` y `Holiday` como exog (las dos float, como en la guía); test del 01/12/2014 00:00 al 30/12/2014 23:00 (30 folds de 24 pasos, 720 predicciones), `refit=False`.
- MAE de la mediana, cobertura empírica de los intervalos `[0.1, 0.9]`, `[0.05, 0.95]` y `[0.01, 0.99]` (nominal 80 %, 90 % y 98 %), anchura media del intervalo del 80 % y tiempo del backtesting en CPU.

| Modelo | `context_length` | Exog | `patch_ensemble` | MAE | Cob. 80 % | Cob. 90 % | Cob. 98 % | Anchura 80 % | Tiempo (s) |
|:-------|-----:|:----:|:----:|----:|----:|----:|----:|----:|----:|
| Chronos-2-small | 500 | Sí | | 171.27 | 0.731 | 0.847 | 0.967 | 462.5 | 2.2 |
| Chronos-2 (120M) | 4096 | Sí | | 134.05 | 0.721 | 0.829 | 0.942 | 449.9 | 23.0 |
| Timestral-209M | 4096 | Sí | | 96.89 | 0.718 | 0.836 | 0.976 | 280.8 | 68.8 |
| Timestral-209M | 16384 | Sí | | **84.32** | 0.733 | 0.876 | 0.988 | 255.7 | 307.2 |
| TimeH2O-v1 | 500 | Sí | Sí | 103.06 | 0.818 | 0.908 | 0.968 | 398.8 | 59.2 |
| TimeH2O-v1 | 2048 | Sí | Sí | 100.30 | 0.787 | 0.882 | 0.957 | 307.6 | 218.9 |
| TimeH2O-v1 | 4096 | Sí | Sí | 98.30 | 0.810 | 0.893 | 0.969 | 312.9 | 194.6 |
| TimeH2O-v1 | 8192 | Sí | Sí | 103.84 | 0.794 | 0.900 | 0.964 | 330.9 | 166.5 |
| TimeH2O-v1 | 16384 | Sí | Sí | **84.24** | 0.826 | 0.919 | 0.983 | 317.5 | 114.0 |
| TimeH2O-v1 | 500 | Sí | No | 112.35 | 0.787 | 0.865 | 0.940 | 395.5 | 6.5 |
| TimeH2O-v1 | 4096 | Sí | No | 106.20 | 0.760 | 0.867 | 0.964 | 318.5 | 28.5 |
| TimeH2O-v1 | 8192 | Sí | No | 108.75 | 0.754 | 0.860 | 0.958 | 329.5 | 53.2 |
| TimeH2O-v1 | 500 | No | Sí | 155.57 | 0.717 | 0.826 | 0.924 | 436.4 | 27.9 |
| TimeH2O-v1 | 4096 | No | Sí | 150.27 | 0.761 | 0.849 | 0.928 | 443.2 | 75.4 |
| TimeH2O-v1 | 16384 | No | Sí | 142.24 | 0.811 | 0.886 | 0.958 | 486.8 | 51.5 |
| TimeH2O-v1 | 4096 | `Holiday` bool | Sí | 98.35 | 0.804 | 0.893 | 0.969 | 309.1 | 202.5 |
| TimeH2O-v1 | 16384 | `Holiday` bool | Sí | 87.59 | 0.804 | 0.907 | 0.979 | 311.2 | 136.9 |
| TimeH2O-v1-tiny | 500 | No | | 167.41 | 0.672 | 0.778 | 0.900 | 439.9 | 0.9 |
| TimeH2O-v1-tiny | 4096 | No | | 162.26 | 0.704 | 0.786 | 0.899 | 436.3 | 2.7 |
| TimeH2O-v1-tiny | 4096 | Sí (ignorada) | | 162.26 | 0.704 | 0.786 | 0.899 | 436.3 | 2.1 |
| TimeH2O-v1-tiny | 16384 | No | | 143.88 | 0.768 | 0.833 | 0.929 | 432.0 | 12.9 |

- **Con contexto largo, empate con Timestral-209M** (84.24 frente a 84.32 con 16.384, con mejor cobertura del 80 %: 0.826 frente a 0.733); **con contexto corto, mucho mejor** (103.06 frente a 135.67 con 500).
- **Un solo dataset**, y el MAE no baja de forma monótona con el contexto: la mejora con 16.384 viene, probablemente, de ver el diciembre del año anterior (estacionalidad anual) **[inferido]**, y en otro dataset puede no repetirse.
- **El *ensemble* de parches mejora la precisión** (sin él, el MAE sube un 9 % con 500, un 8 % con 4096 y un 5 % con 8192) **y las exog ayudan mucho** (sin ellas sube entre un 51 % y un 69 %).
- **`Holiday` como booleana** (categórica para `h2ofm`) da lo mismo que como float con 4096 (98.35 frente a 98.30) y algo peor con 16384 (87.59 frente a 84.24).
- **Cobertura cercana a la nominal**: con exog y el *ensemble*, la del intervalo del 80 % va de 0.787 a 0.826.
- **El tiny** es mucho peor y casi instantáneo, e ignora las exog.

**Tiempos en CPU** (lo que respalda D6 y D7; las tablas de tiempos y de memoria están en el commit `702c55397` y en los logs):

- **El *ensemble* cuesta mucho con historias cortas** (D7): 100 series de 512 pasos tardan 93,1 s con él y 3,7 s sin él, 25 veces más (`exp1.log`).
- **16.384 es una sola pasada** (D6): solo cabe el parche de 16 pasos, y con el *ensemble* es el más barato de los contextos de 2.048 o más (114.0 s frente a 218.9, 194.6 y 166.5 s); 500 cuesta 59.2 s.

**GPU** (lo que respalda D9; `exp10.log`, 01/12/2026, una sola GPU, de 8 GB):

- **El valor del backend (256) no cabe en 8 GB**: `OutOfMemoryError` con 256 series de 16.384 pasos y con 100 series de 4.096 pasos y dos covariables (con la memoria que puede usar torch limitada al 90 % de la tarjeta), y también con 300 series de 730 pasos sin covariables.
- **64 cabe en esos casos y no es más lento** donde caben los dos valores (1.000 series de 512 pasos: 57,3 s con 64 y 58,1 s con 256).
- **En Windows, el caso que no cabe no falla**: sin limitar la memoria que puede usar torch, la llamada con `batch_size=256` y 256 series de 16.384 pasos no había terminado a los 8 minutos y hubo que matar el proceso. En Linux se espera el `OutOfMemoryError` (sin probar).
- **Mismo MAE y cobertura en noviembre** (Linux, CPU, pandas 2.3.3, skforecast `0.27.x`) **y en diciembre** (Windows, CUDA, pandas 3.1.1, skforecast `0.28.x`), en el backtesting de la guía con 500, 4096 y 16384 de contexto. La previsión en CUDA coincide con la de CPU salvo redondeo de float32, y 16.384 sigue siendo el contexto más rápido con el *ensemble*.

## 3. Tabla de capacidades frente a los adapters existentes

Valores de los atributos de clase de los once adapters de `skforecast/foundation/_adapters.py` y de `_MODEL_LICENSES` en `_utils.py` (rama `0.28.x`, commit `f8356bb9a`), leídos con un script que recorre `_ADAPTER_REGISTRY` **[probado]**. La fila de TimeH2O es la del adapter implementado (commit `7fe0dc180`).

**Capacidades**

| Adapter | `allow_exog` | Solo pasadas | Categóricas | Exog heterogéneas en un lote | Mismo largo | `max_series_per_call` | NaN en la serie | `supported_quantiles` | `context_length` por defecto |
|:--------|:----:|:----:|:----:|:----:|:----:|:----:|:----:|:----|----:|
| Chronos-2 | Sí | Sí | Sí | No | No | `None` | Sí | `None` (cualquiera) | 8192 |
| TimesFM 2.5 | No | No | No | Sí | No | `None` | Sí | 0.1 ... 0.9 | 512 |
| TimesFM 3.0 | Sí | Sí | No | No | No | `None` | Sí | 0.1 ... 0.9 | 2048 |
| TiRex-2 | Sí | Sí | No | Sí | No | 64 | Sí | 0.1 ... 0.9 | 2048 |
| Moirai-2 | No | No | No | Sí | No | `None` | Sí | 0.1 ... 0.9 | 2048 |
| TabICL | Sí | No | No | No | No | `None` | Sí | `None` | 4096 |
| TabPFN-TS | Sí | No | No | Sí | No | `None` | Sí | `None` | 32768 |
| T0 | Sí | No | No | No | Sí | `None` | Sí | `None` | 8192 |
| Nori | Sí | No | No | Sí | No | `None` | Sí | `None` | 4096 |
| TS-ICL | Sí | Sí | No | No | No | `None` | Sí | 0.01 ... 0.99 (paso 0.01) | 4096 |
| Timestral | Sí | Sí | Sí | No | Sí | 50 | Sí | 21 fijos | 4096 |
| **TimeH2O** | **Sí** | **No** (v1 ignora las pasadas) | **Sí** (nativas en el backend) | **Sí** | **No** | **`None`** | **Sí** | **`None`** (fuera de [0.1, 0.9], extrapolados) | **16384** |

**Distribución, pesos y licencia**

| Adapter | `requires_hf_auth` | `requires_provider_auth` | `weights_repo_id` | `weights_in_hf_cache` | `backend_package` | `default_model_id` | Uso comercial restringido |
|:--------|:----:|:----:|:----|:----:|:----|:----|:----:|
| Chronos-2 | No | No | `None` | Sí | `chronos-forecasting` | `autogluon/chronos-2-small` | No |
| TimesFM 2.5 | No | No | `None` | Sí | `timesfm[torch]` | `google/timesfm-2.5-200m-pytorch` | No |
| TimesFM 3.0 | No | No | `None` | Sí | `timesfm[torch]` | `google/timesfm-3.0-pytorch` | Sí |
| TiRex-2 | No | No | `None` | Sí | `tirex-2` | `NX-AI/TiRex-2` | No |
| Moirai-2 | No | No | `None` | Sí | `uni2ts` | `Salesforce/moirai-2.0-R-small` | Sí |
| TabICL | No | No | `jingang/TabICL` | Sí | `tabicl[forecast]` | `soda-inria/tabicl` | No |
| TabPFN-TS | No | Sí | `Prior-Labs/tabpfn_3_5` | No | `tabpfn-time-series>=1.3` | `priorlabs/tabpfn-ts` | Sí |
| T0 | No | No | `None` | Sí | `tfc-t0[torch]>=0.6` | `theforecastingcompany/t0-alpha` | No |
| Nori | No | No | `None` | Sí | `synthefy-nori` | `Synthefy/Nori` | No |
| TS-ICL | No | No | `taharnbl/TS-ICL` | Sí | `tsicl` | `taharnbl/TS-ICL` | Sí |
| Timestral | No | No | `None` | Sí | `timestral @ git+https://github.com/mistralai/timestral.git` | `mistralai/Timestral-28M` | Sí |
| **TimeH2O** | **Sí** (el primero) | **No** | **`None`** | **Sí** | **`h2ofm>=0.43`** | **`h2oai/timeh2o-v1`** | **Sí** (no comercial y no productivo) |

Lo que más se parece:

- **Capacidades:** Chronos-2 y Timestral (covariables categóricas nativas), Chronos-2 (cualquier cuantil) y TabPFN-TS, Nori y TiRex-2 (`supports_heterogeneous_covariates=True`). TimeH2O es el único que combina categóricas nativas con lotes heterogéneos, y el primero con `requires_hf_auth=True`. T0 declara `supports_heterogeneous_covariates=False` desde su paso a `tfc-t0` 0.6 (commit `08fb9c771`); el 05/11/2026 era `True`.
- **Constructor y carga:** TimesFM 3.0, Timestral y TiRex-2, que comparten la firma `(model_id, *, model, context_length, device, predict_kwargs)`: `device` como texto, `predict_kwargs` con claves reservadas, `model` inyectable y `_model_id_prefix`.
- **Construcción de las covariables:** T0 y Timestral (histórico seguido del futuro), pero sin relleno ni unión de columnas: cada serie lleva las suyas.
- **Cuantiles:** T0 (pide los niveles distintos y ordenados y reordena las columnas).

Con `supported_quantiles = None`, TimeH2O da intervalos de cualquier nivel. Los del 80 % (`[0.1, 0.9]`, el valor por defecto de `predict_interval`) salen de cuantiles entrenados; los del 90 % y el 98 %, de la cola gaussiana extrapolada (sección 2, Experimento).

## 4. Propuesta de diseño

El diseño de esta sección está implementado (parte 1, commit `7fe0dc180`). El código completo que traía (la clase con sus docstrings) se ha quitado: está en el paquete y, como texto de este documento, en el commit `702c55397`.

### Dónde está el código

- **Clase `TimeH2OAdapter`:** en `skforecast/foundation/_adapters.py`, después de `TiRex2Adapter` y antes de `_ADAPTER_REGISTRY`. Su entrada en el registro, `"h2oai/timeh2o"`, va al final (el orden del registro es el de `list_adapters()`); cubre los dos checkpoints y no captura otros modelos de H2O.ai (`h2oai/h2ogpt-*`, `h2oai/tabh2o-*`).
- **Licencia:** entrada `"h2oai/timeh2o"` de `_MODEL_LICENSES`, en `skforecast/foundation/_utils.py` (decisión D2): el `license_name` de la tarjeta (`h2o-model-non-commercial-licence-v1.0`), que es lo que compara `tools/check_foundation_models_metadata.py`; el URL fijo `https://huggingface.co/h2oai/timeh2o-v1/blob/main/LICENSE`; `True`; y el nombre que sale en el `LicenseWarning`, "H2O Model Non-Commercial Licence v1.0 (non-commercial and non-production use only)".
- **Objeto falso:** `FakeTimeH2O`, en `skforecast/foundation/tests/tests_foundation_models/fixtures_adapters.py` (sección 8).
- **Adapters que sigue:** `TimesFM3Adapter` (como `TimestralAdapter` y `TiRex2Adapter`) para el constructor y la carga, y `T0Adapter` para `predict`, sin su relleno ni su unión de columnas.

### Atributos de capacidad

| Atributo | Valor | Justificación |
|:---------|:------|:--------------|
| `supported_quantiles` | `None` | Cualquier nivel en (0, 1); el adapter quita los repetidos y el backend rechaza 0 y 1 **[probado]**. |
| `allow_exog` | `True` | Covariables futuras. Se declara por adapter: el tiny las ignora con un aviso del backend (decisión D12). |
| `supports_past_only_covariates` | `False` | Los checkpoints v1 no las usan **[verificado en código]**; `FoundationModel` avisa y las quita antes de llamar al adapter. |
| `supports_categorical_covariates` | `True` | El backend codifica las columnas de texto y `category` **[verificado en código]**; las booleanas van como 0/1 (decisión D8). |
| `supports_heterogeneous_covariates` | `True` | Cada serie lleva sus covariables **[verificado en código]**: una sola llamada al adapter. |
| `requires_equal_length_context` | `False` | El relleno de `FoundationModel` cambiaría la previsión (hasta 0,25 en `exp1.log`) **[probado]**. |
| `supports_nan_in_series` | `True` | NaN marca un valor ausente **[verificado en código]** **[probado]**. |
| `requires_hf_auth` | `True` | Repositorios gated **[probado]**. Es el primer adapter con `True`: cambia la documentación que dice "currently none of the supported models" (sección 9). |
| `requires_provider_auth` | `False` | No hace falta cuenta de H2O ni nada fuera del Hub. |
| `weights_repo_id` | `None` | Los pesos se descargan de `model_id`. |
| `weights_in_hf_cache` | `True` | `snapshot_download` con la caché estándar del Hub **[verificado en código]**. |
| `backend_package` | `"h2ofm>=0.43"` | 0.42.0 no carga v1 **[probado]** (decisión D4). |
| `default_model_id` | `"h2oai/timeh2o-v1"` | El tiny no admite covariables (decisión D5). |

### Parámetros del constructor

| Parámetro | Por defecto | Comentario |
|:----------|:------------|:-----------|
| `model_id` | | Comprobado con `_validate_model_id_prefix`, como TimesFM 3.0. |
| `model` | `None` | `h2ofm.TimeH2O` ya cargado. Para los tests. |
| `context_length` | `16384` (decisión D6) | El máximo del modelo: una sola pasada con el *ensemble* de parches. |
| `device` | `"auto"` | CUDA > CPU; MPS pasa a CPU con aviso (decisión D10). |
| `batch_size` | `64` (decisión D9) | El backend usa 256. Es argumento de `from_pretrained`: al cambiarlo se recarga el modelo. No cambia la previsión **[probado]**. |
| `predict_kwargs` | `None` | Van a `forecast_many`: `patch_ensemble`, `clip_nonnegative`, `snap_integer`, `autoregressive` y `flip_equivariant`. Reservadas: `contexts`, `horizon`, `past_covariates`, `future_covariates`, `quantile_levels` y `context_length`. |

Las opciones de descarga de `from_pretrained` (`revision`, `token`, `cache_dir`, `local_files_only`) no se exponen, como en los demás adapters: el token se toma de `hf auth login` o de `HF_TOKEN`.

### Código compartido: sin cambios en este PR

Ninguno (decisión D15): el adapter no añade ninguna función a `_utils.py` ni toca otros adapters. Usa `_resolve_torch_device(..., mps_fallback_message=..., stacklevel=6)`, como Timestral.

**El aviso de covariables constantes es un método del adapter**, `_warn_if_constant_known_covariates` (classmethod), con el mismo nombre y la misma regla que el de `TimestralAdapter`. Las secciones que no describen la regla lo llaman "aviso de covariables planas":

- **Qué columnas mira.** Para cada serie, las columnas de su `exog` futura que también están en su `context_exog`, y solo si las dos partes son numéricas después de pasar por `_bool_to_float`: las que el adapter envía al backend como números (numéricas, booleanas y `object` con solo booleanos y ausentes). Una columna de texto o `category`, o con texto en el contexto y números en el futuro, no se comprueba.
- **Cuándo avisa.** Si la columna tiene un único valor en el contexto y algún valor futuro es distinto, sin umbral. Compara en float32, como el backend (un contexto en float32 y el mismo valor en float64 en el futuro no avisan). Los valores ausentes y los infinitos no entran en la comprobación.
- **Qué dice.** Un `FeatureOutOfRangeWarning` con la lista de `(serie, columna)` afectadas y el remedio: un `context_length` que incluya cambios anteriores de la columna o, si no, valorar quitarla. `stacklevel=5`, como el de Timestral.

**Se aparta de `.claude/rules/foundation.md`, a sabiendas (decisión D15).** La regla pide no añadir bucles propios a los adapters y recomendar la opción centralizada en `FoundationModel`. No se centraliza por tres motivos: `FoundationModel` no sabe antes de cargar los pesos que el tiny ignora las covariables (D12) y daría falsas alarmas; el remedio del mensaje es propio de cada backend; y el daño solo está medido en TimeH2O y en Timestral. Unificar los dos avisos queda para un PR posterior (sección 7, Después de este PR).

### Decisiones de diseño y su justificación

1. **Sin relleno ni agrupado:** `FoundationModel` llama al adapter una sola vez con todas las series, cada una con su longitud y sus columnas.
2. **Sin troceado en skforecast:** `max_series_per_call = None`. El backend trocea por `batch_size` filas, que es también el control de la memoria en GPU (decisión D9).
3. **Cuantiles:** sin validación en el adapter. Solo se quitan los niveles repetidos (como T0), porque el backend los rechaza y `ForecasterFoundation.predict_quantiles` puede pedirlos; 0 y 1 llegan al backend, que lanza un `ValueError` claro.
4. **Previsión puntual:** se pide el nivel 0.5, que es exactamente `forecast.point`.
5. **Covariables con su dtype, salvo las booleanas:** cada fila es una `pandas.Series` con el dtype de la columna, y el backend aplica su propia semántica. Solo las booleanas se convierten, a 0/1 (decisión D8). Los infinitos no se tocan (decisión D11).
6. **Covariables pasadas:** no llegan al adapter (`FoundationModel` las quita antes), y `_build_future_covariates` solo recorre las columnas futuras.
7. **Acceso gated:** no hay código propio; el token lo gestiona `huggingface_hub` (`hf auth login` o `HF_TOKEN`) y el error del Hub se propaga (decisión D3).
8. **MPS:** `_resolve_torch_device` con `mps_fallback_message`, con el mismo comportamiento que Moirai y Timestral (decisión D10).
9. **Covariables constantes en el contexto:** el aviso se lanza antes de `forecast_many`, solo si el checkpoint usa covariables (`self._model.config.variate_attention`, `False` en el tiny). Su `stacklevel=5` apunta a la llamada del usuario a `ForecasterFoundation.predict` o `predict_quantiles`; desde `predict_interval`, `backtesting_foundation` o `FoundationModel.predict` llamado directamente, no apunta a la línea del usuario **[probado]**.
10. **`_validate_predict_kwargs`:** cuarta copia (tras `TimesFM3Adapter`, `TimestralAdapter` y `TiRex2Adapter`). Decidido por Joaquín el 01/12/2026: no se unifican en este PR, porque la copia de TiRex-2 tiene otro mensaje de error y unificarlas cambia el mensaje de un adapter publicado y su test **[verificado en código]**. Va en el PR posterior (sección 7, Después de este PR).

Cada serie va como un objetivo independiente; el modo multivariante de `h2ofm` (`multivariate()`), el equivalente de `cross_learning`, queda fuera de la primera versión. `_AdapterBase` no cambia.

## 5. Alineación con los adapters existentes

El adapter se comparó, aspecto por aspecto, con `TimesFM3Adapter`, `ChronosAdapter` y `T0Adapter` (05/11/2026; repasado el 01/12/2026 contra `f8356bb9a`) **[verificado en código]**; `TimestralAdapter` y `TiRex2Adapter` siguen la estructura de `TimesFM3Adapter`. La tabla está en la versión completa (commit `702c55397`). El adapter se aparta a propósito en esto:

- **`context_length` por defecto:** 16384 (TimesFM3, Chronos y T0: 2048, 8192 y 8192). Medido (decisión D6).
- **Parámetro `batch_size`** en el constructor, tras `device` (decisión D9). Sin `torch_dtype`, porque `h2ofm` siempre usa float32.
- **Comillas dobles en `get_params`** (TimesFM3 usa comillas simples): las pide el repositorio (`tools/ai/ai_context_header.md`).
- **Texto del `ImportError`:** como el de TimesFM, más la versión de Python: "h2ofm is required for TimeH2OAdapter. Install it with `pip install "h2ofm>=0.43"` (h2ofm requires Python >= 3.12)."
- **Sin relleno:** `requires_equal_length_context = False`, a diferencia de T0 y Timestral, que declaran `True`.

## 6. Decisiones (tomadas el 01/12/2026)

Las quince decisiones se tomaron el 01/12/2026 y el adapter implementado las aplica. Aquí queda solo la decisión final de cada una. El contexto, las opciones, la recomendación y lo que cambiaba con cada respuesta están en la versión completa (commit `702c55397`).

### D1. Encaje de la licencia en skforecast

Integrarlo con `LicenseWarning`, como el resto de adapters, sin parámetro de aceptación explícita al estilo de sktime (`license_accepted`); el aviso y la documentación dicen "non-commercial and non-production use". Joaquín ya ha contactado con H2O; la release no espera su respuesta.

### D2. Entrada de licencia y `LicenseWarning`

URL fijo al `LICENSE` de v1 y nombre "H2O Model Non-Commercial Licence v1.0 (non-commercial and non-production use only)" (sección 4). La página del `LICENSE` es pública sin autenticarse (comprobado el 01/12/2026).

### D3. Acceso gated: mensajes de error

Se propaga el error del backend: sin credenciales, `GatedRepoError` en los dos checkpoints; el `FileNotFoundError` solo sale con un `model_id` inexistente (comprobado el 01/12/2026). El docstring y la guía explican los pasos (aceptar las condiciones y `hf auth login` o `HF_TOKEN`). Sin probar: un token que no ha aceptado las condiciones.

### D4. `backend_package`

`"h2ofm>=0.43"`. Sin cota superior, como el resto de adapters; las roturas las vigila el check semanal de `tools/foundation_compat`.

### D5. `default_model_id`

`"h2oai/timeh2o-v1"`. El tiny ignora las covariables y es mucho menos preciso (162.26 frente a 98.30 con 4096); a diferencia de los checkpoints pequeños que otros adapters usan por defecto, no es equivalente en funciones.

### D6. `context_length` por defecto

16384, condicionado a D7. Con v1 y el *ensemble* no es más lento ni menos preciso que 4096 en ningún caso medido; la ganancia de precisión es de un solo dataset. Para la documentación: decir junto a `patch_ensemble` que sin el *ensemble* o con el tiny un contexto más corto ahorra tiempo.

### D7. `patch_ensemble`

Se mantiene el valor del backend (`True`). El docstring y la guía explican de forma visible cuándo usar `predict_kwargs={"patch_ensemble": False}`: muchas series cortas en CPU (hasta 25 veces más rápido; con el *ensemble* el MAE baja entre un 4,5 % y un 8,3 %), y que entonces un `context_length` más corto también ahorra tiempo (D6).

### D8. Covariables booleanas

El adapter convierte las booleanas a float (también `boolean`, con NaN en los NA), como el resto de adapters con covariables numéricas; condicionado a que D15 mantenga un aviso. Notes explica que para la codificación categórica del backend se pasa la columna como `category` o texto.

### D9. `batch_size` como parámetro

`batch_size` va en el constructor, con 64 por defecto en lugar del 256 del backend, y con recarga del modelo al cambiarlo: es argumento de `from_pretrained`, no puede ir en `predict_kwargs` y es el único control de memoria. Con 256, una GPU de 8 GB se queda sin memoria también con series de longitud corriente, y en Windows la llamada no falla, se queda sin terminar; con 64 caben, y tarda lo mismo (sección 2, GPU). Sin medir en una GPU mayor, donde 256 podría ser más rápido: quien la tenga puede subirlo.

### D10. MPS y `device`

`_resolve_torch_device` con `mps_fallback_message`: si sale MPS, avisa y usa CPU, como Moirai y Timestral. Sin probar en un Mac.

### D11. Valores infinitos

El adapter no convierte los infinitos: el backend lanza un `ValueError` explícito.

### D12. Checkpoint tiny y `allow_exog`

Un solo adapter con `allow_exog=True`. El docstring y la documentación dicen que el tiny ignora las covariables, con el `UserWarning` del backend (una vez por carga), y que `get_model_info` devuelve `allow_exog=True` también para él.

### D13. Modelo del smoke test de `tools/foundation_compat`

`"h2oai/timeh2o-v1"`. El smoke test con exog pasa por las covariables de verdad; el tiny las ignoraría. Pendiente: la cuenta de `HF_TOKEN` acepta las condiciones de v1.

### D14. Orden respecto al PR del adapter de Timestral

Resuelta por los hechos. El adapter de Timestral ya está fusionado (PR #1454); este PR parte de él. Timestral conserva su método `_warn_if_constant_known_covariates` (D15).

### D15. Covariables futuras planas en el contexto

**Regla vigente** (tercera revisión, 01/12/2026). El aviso (`FeatureOutOfRangeWarning`, desde el método `_warn_if_constant_known_covariates` del adapter; sección 4, Código compartido) sale solo con el contexto exactamente constante: la columna tiene un único valor en el contexto y algún valor futuro es distinto, como en Timestral. Es una excepción consciente a `.claude/rules/foundation.md`, y este PR no toca `TimestralAdapter` ni las funciones de `_utils.py`.

- **Por qué.** Que los intervalos se ensanchen con valores que el modelo no ha visto es comportamiento del modelo, y vigilar si los datos nuevos se salen de lo visto es tarea del módulo `drift_detection` (`RangeDriftDetector`), no de un adapter. El contexto constante es otra cosa: una entrada degenerada, que se detecta sin umbral ni falsas alarmas, que es el caso medido más dañino, y que `RangeDriftDetector` ajustado con todo el histórico no ve (en la guía, `Holiday` vale 1 otros años aunque no aparezca en un contexto de 500; razonado, no probado).
- **Quedan sin aviso, a sabiendas** (`calibrate_range_rule.log`): el contexto casi constante (precio con un ruido de 1e-4: intervalos de 13 a 77 veces más anchos, caso sintético), los desplazamientos fuera del rango del contexto (4 a 12 veces) y las variables de calendario con menos de un año de contexto (8 a 30 veces).
- **Para la guía (parte 3).** Dirá que las covariables conocidas necesitan un contexto con valores como los futuros y que `RangeDriftDetector`, ajustado sobre la ventana de contexto, sirve para vigilarlo.
- **Historia** (todo el 01/12/2026). Primero, un helper compartido en `_utils.py` con un umbral de 20 desviaciones típicas; después, la misma regla como método propio del adapter; después, una regla de rango, sustituida por la vigente. El detalle está en el commit `702c55397`.

## 7. Plan de implementación

La implementación se divide en **tres partes**, pensadas para revisarlas una a una: la siguiente no empieza hasta que la anterior está revisada. Van en orden en una sola rama, `feature/timeh2o-adapter`, y en un solo PR contra la rama de release, nunca contra `main`, con un commit (o varios) por parte. Lo que el adapter tenga en común con otros se unifica después, en otro PR (Después de este PR, al final de esta sección).

Para traer cambios posteriores de la rama de release, `git merge origin/X.Y.x` y un push normal: nunca rebase, porque una rama publicada necesitaría un force push, que `push_guard.py` bloquea.

| Parte | Qué se revisa | Archivos | Estado |
|:------|:--------------|:---------|:-------|
| 1. Adapter | La clase `TimeH2OAdapter` (con su aviso de covariables planas), su registro y su licencia, comprobados con el backend real | `_adapters.py`, `_utils.py` (solo `_MODEL_LICENSES`), `fixtures_adapters.py`, `test_list_adapters.py`, `tools/foundation_compat/`, el workflow y `check_foundation_models_metadata.py` | **Hecha** (commit `7fe0dc180`) |
| 2. Tests | Los tests unitarios del adapter y sus filas en los tests que enumeran los adapters | `test_TimeH2OAdapter.py` (nuevo) y los tests de la sección 8 | **Hecha** (commit `44a60047c`) |
| 3. Documentación | Docstrings de `FoundationModel`, API, guías, notebooks ejecutados, contexto de IA y release note | Sección 9 | **Hecha**, sin commit, pendiente de revisión |

### Antes de empezar

- Preguntar el entorno (sección 0, paso 1) y repasar upstream (sección 10).
- **Acción de los mantenedores (D13).** El secreto `HF_TOKEN` del repositorio (cuenta dedicada, de solo lectura) debe aceptar las condiciones de `h2oai/timeh2o-v1` en Hugging Face antes de ejecutar el workflow `foundation-backends.yml` con `timeh2o`; si no, el smoke test falla al descargar los pesos. Las pruebas automáticas son un "Non-Commercial Purpose" según la cláusula 1.4 de la licencia **[inferido]**.
- El contacto con H2O (D1) ya está hecho y no bloquea nada.

### Parte 1. Adapter

Hecha: commit `7fe0dc180`, con las comprobaciones de la sección 0. El skill `verify` sigue señalando que falta la release note y que el contexto de IA no nombra el adapter: las dos cosas son de la parte 3.

### Parte 2. Tests

Hecha: commit `44a60047c`, con las comprobaciones de la sección 0. Se aparta de la sección 8 en esto:

- **Test 37, caso sin ninguna fecha del contexto en `context_exog`**: por la vía pública no llega al adapter, porque `FoundationModel` rechaza con un `ValueError` un `context_exog` vacío o sin fechas comunes con el contexto. El caso se construye con el único valor de la columna booleana antes del contexto y otra columna en las fechas del contexto; la booleana llega al adapter como `object` solo con NaN, que es lo que comprueba la rama `"empty"` de `_bool_to_float`.
- **Casos añadidos en la revisión** (sin cambiar el número de tests): el test 16, con un contexto `object` con `pd.NA` (comprueba la conversión a float64 y su `na_value`); el test 24, con una columna booleana `object` con `pd.NA`; el test 38, con dos columnas y dos series afectadas; y el test 40, con un futuro igual al contexto salvo NaN o infinitos y con un contexto numérico y un futuro de texto.
- **Orden**: el test 37 está después del 24, con los demás tests de tipos de covariables.

### Parte 3. Documentación, contexto de IA y release note

Hecha el 02/12/2026, sin commit, con las comprobaciones de la sección 0. Se aparta del plan en esto:

- **Paso 3.5, primer notebook: opción (b).** `skforecast_28_pd3` no tiene `uni2ts`, `tabpfn-time-series` ni `tirex-2`, y su `tfc-t0` es el 0.3.2, así que el notebook no se puede ejecutar entero. Se ejecutaron con papermill, en una copia reducida y con los mismos pasos posteriores del runner (barras de progreso estáticas, avisos conocidos y rutas locales), las celdas de librerías, datos y partición, `list_adapters(as_frame=True)`, la sección nueva de TimeH2O y la comparación, con los `metrics_*` de los otros once modelos reconstruidos con los valores guardados en el notebook (las once filas de la comparación salen idénticas a las guardadas). El resto de salidas son las de la ejecución del 11/11/2026 (skforecast 0.27.0, CPU). La sección de TimeH2O se ejecutó en GPU con `HF_HUB_DISABLE_PROGRESS_BARS=1`, para no publicar las barras vacías de la descarga, y lo dice su texto, junto a la versión, la fecha y la metodología. Hay que decirlo en el PR.
- **Segundo notebook**: editado y ejecutado entero con el runner (Chronos-2 en GPU); las salidas no cambian salvo fechas y tiempos. Comprobado aparte con el backend real que su ejemplo funciona igual con `h2oai/timeh2o-v1`: una sola llamada con las cinco series y diferencias relativas de 2e-7 respecto a predecir cada serie sola.
- **Diagrama de la celda 9**: tenía nueve cajas y no cabían más en una fila; ahora son dos filas, con TiRex-2 (que faltaba) y TimeH2O.
- **Covariables booleanas como `category`**: el consejo de D8 no funciona con `.astype("category")`. `pd.api.types.is_bool_dtype` es `True` para una categórica con categorías booleanas, así que `_bool_to_float` también la convierte a 0/1 **[probado]**. La documentación dice `.astype(str)`. Decidido por Joaquín el 02/12/2026: el adapter se queda como está, igual que `ChronosAdapter` y `TimestralAdapter`, que usan la misma comprobación.
- **Opcionales sin tocar**: el docstring de `bayesian_search_foundation`, `skills/hyperparameter-optimization/references/search-parameters.md` y las listas "such as ..." de `README.md` y de las páginas de introducción (decidido el 02/12/2026: se quedan así).
- **Celda 8 de la guía**: nombraba solo seis modelos desde antes; se le ha quitado la enumeración, porque la tabla de modelos está dos celdas más abajo.
- **Release note sin enlace al PR**, que no existe todavía.
- **Revisión independiente (02/12/2026, agente con Opus 5.5)**: ningún dato erróneo; reprodujo en GPU los tres MAE, el aviso de `Holiday` y la igualdad entre lote y serie sola. Hallazgos de coherencia y longitud, validados y aplicados: fuera de la release note y de la guía "series con distintas exógenas en una llamada" (todos los adapters las admiten; solo cambia el agrupado interno); viñeta de `llms-base.txt` de 187 a 141 palabras; en el skill, fuera el error común 13 (acceso gated, repetido) y la licencia de la tabla de modelos, y el 11 dice que los primeros pasos también dependen de `steps` con TimeH2O; el consejo de `RangeDriftDetector` se queda en la guía, en `llms-base.txt` y en el error común 11 (sale de `adapter-parameters.md`); la razón del contexto por defecto, explícita ("un contexto más largo necesita menos pasadas"); una raya en la tabla de parámetros nueva. No aplicado: acortar la sección de la guía.

| Paso | Archivos | Cambio |
|:-----|:---------|:-------|
| 3.1 | `skforecast/foundation/_foundation_model.py`: docstrings de `FoundationModel` y de sus propiedades | Sección 9, Paquete |
| 3.2 | `docs/api/FoundationModel.md`, `docs/quick-start/ai-assisted-forecasting.md`, `docs/overrides/home.html` y las listas opcionales | Sección 9, Documentación |
| 3.3 | Fuentes del contexto de IA (`tools/ai/llms-base.txt`, `llms.txt`, `skills/`, `tools/ai/README.md`) y regeneración con `python tools/ai/generate_ai_context_files.py` (skill `ai-context-sync`) | Sección 9, Contexto de IA |
| 3.4 | `docs/releases/releases.md` | Entrada en la versión en desarrollo (skill `release-note`, sección 9) |
| 3.5 | `docs/user_guides/foundation-forecasting-models.ipynb` y `docs/user_guides/foundation-forecasting-with-heterogeneous-series.ipynb` | Sección 9. Es el último paso porque necesita el adapter terminado y el backend real |

Sobre el paso 3.5:

- Los dos notebooks están en `EXCLUDE_NOTEBOOKS` de `tools/docs/execute_notebooks/execute_notebooks.py` (entorno específico): hay que pasarlos de forma explícita, uno por llamada.
- El primero ejecuta todos los modelos de la guía y necesita todos sus backends (uni2ts con sus overrides, `TABPFN_TOKEN`, `timestral` desde git, `tirex-2`) más `h2ofm`, Python >= 3.12 y un token de Hugging Face con las condiciones de TimeH2O aceptadas. Dos opciones: (a) un entorno con todos los backends y `python tools/docs/execute_notebooks/execute_notebooks.py user_guides/foundation-forecasting-models.ipynb`; (b) ejecutar en un kernel las celdas de preparación, las nuevas de TimeH2O y las de código cuya salida cambia (14, `list_adapters(as_frame=True)`, y 115, la comparación; índices de la sección 9), conservando el resto de salidas y reconstruyendo `metrics_*` con los valores guardados, y decirlo en el PR.
- Los notebooks con modelos de deep learning se ejecutan en GPU, y la salida debe decirlo. Las métricas de TimeH2O no dependen del dispositivo (diferencias de 1e-5 entre CPU y CUDA, `exp10.log`), pero los tiempos sí.
- Junto a los resultados de TimeH2O van la versión evaluada (revisión del Hub y de `h2ofm`), la fecha y la metodología (cláusula 4 de la licencia, decisión D1).

Comprobaciones: checks de docs del skill `verify`, `python tools/ai/generate_ai_context_files.py --check`, `python tools/docs/execute_notebooks/execute_notebooks.py --check` y, al final, el `verify` completo.

### Commits, borrado de esta carpeta y PR

Plan de Joaquín (01/12/2026):

- Los commits los hace él, en la rama `feature/timeh2o-adapter`, a medida que cada parte queda revisada. Al entregar una parte se le da la lista exacta de sus archivos; nunca `git add -A` ni `git add .`, que arrastrarían cambios ajenos.
- Esta carpeta se añade con las instrucciones de la sección 0 (los logs, con `git add -f`): tiene que estar en algún commit de la rama antes de borrarla, o `exp10.log`, la evidencia de D9, se pierde.
- **Último commit, después de la verificación final** (`run_checks.py --package` vive aquí y hace falta hasta entonces): borrar `dev/timeh2o_adapter/`, y en `dev/ROADMAP.md` quitar su fila de la tabla "Carpetas de `dev/`" y pasar FOUND-timeh2o a la sección 13 con el número de la PR. Si hay que citar esta carpeta después, se cita por el commit anterior al borrado.
- PR contra `0.28.x` (o la rama de release vigente), fusionada con merge commit, no con squash: así la especificación y los experimentos quedan en la historia aunque la PR termine borrándolos.

### Antes de fusionar

`git merge origin/X.Y.x` en la rama y repetir `verify` (un atributo obligatorio nuevo o una fila de test de otro adapter no dan conflicto en git, pero rompen los tests). Lanzar a mano `foundation-backends.yml` sobre la rama (`workflow_dispatch`) y poner el resultado en la sección de verificación del PR. El contador de `docs/overrides/home.html` (`+7` en `f8356bb9a`) sube uno por cada adapter.

### Después de este PR: partes comunes con otros adapters

No forma parte de este PR. Con el adapter fusionado, se decide qué partes comunes con otros adapters se unifican, en un PR propio (por ejemplo, `chore/foundation-adapters-shared-helpers`) que no cambia la API pública. Candidatos conocidos:

- **Aviso de covariables planas**, repetido en `TimestralAdapter._warn_if_constant_known_covariates` y `TimeH2OAdapter._warn_if_constant_known_covariates`: decidir si compensa un helper ahora que la regla es la misma (cambian las columnas que se miran, la comparación en float32 y el mensaje) o centralizarlo en `FoundationModel` (sección 4, Código compartido). El helper probado, con sus tests, está en el commit `d37bfe084` de este documento.
- **`_validate_predict_kwargs`**, repetido en `TimesFM3Adapter`, `TimestralAdapter`, `TiRex2Adapter` y `TimeH2OAdapter` (sección 4, decisión de diseño 10).
- **Ramas para un exog `pd.Series`**: `FoundationModel` convierte siempre una `Series` en `DataFrame` antes de llamar al adapter, pero el contrato de `_AdapterBase` sigue aceptándola y ocho adapters, TimeH2O incluido, conservan ramas `to_frame()` sin test. Salió de la revisión de la parte 2; propuesta: dejar el contrato en `pd.DataFrame | None` y quitar las ramas.
- Lo que salga de revisar el adapter junto a los demás (sección 5).

Como este documento se borra en el último commit de este PR, los candidatos están también en `dev/ROADMAP.md`, en la fila FOUND-adapter-helpers (detalle en `dev/roadmap_detalle/FOUND-adapter-helpers.md`).

## 8. Plan de tests

Basado en cómo están escritos los tests de los adapters actuales **[verificado en código]**. Ningún test descarga pesos: todos usan objetos falsos de `fixtures_adapters.py`, inyectados con `model=` o asignando `adapter._model` (`ForecasterFoundation.__init__` clona el estimador y pierde el `model=` inyectado, así que en los tests a través del forecaster hay que asignar `forecaster.estimator.adapter._model = fake` después de crearlo, como hace `make_forecaster` en `fixtures_forecaster_foundation.py`). Los tests nunca importan `h2ofm`, así que corren también en Python 3.11.

### Objeto falso: `FakeTimeH2O` (en `fixtures_adapters.py`)

Ya está en `fixtures_adapters.py` desde la parte 1. Sigue a `FakeT0Forecaster` (salida cuyo último eje son los niveles) y a `FakeTimesFM3Forecaster` (registro de la última llamada y de todas en `calls`, comprobación de formas):

- `_FakeTimeH2OForecast(horizon, quantile_levels)`: `quantiles` de forma `(horizon, Q)` con la columna `i` igual a `quantile_levels[i]`, `quantile_levels` como `tuple`, `point` y `mean` a 0.5.
- `FakeTimeH2O(batch_size=256, device="cpu", variate_attention=True)` (256 es el valor del backend, que el objeto falso imita; el adapter le pasa 64 por defecto):
  - `config`: un `types.SimpleNamespace(variate_attention=...)`, porque el adapter lee `self._model.config.variate_attention` para saltarse el aviso de D15 con checkpoints que ignoran las covariables (el tiny).
  - `@classmethod from_pretrained(cls, pretrained_model_name_or_path, *, device="auto", revision=None, token=None, cache_dir=None, local_files_only=False, batch_size=256)`: la firma del backend; devuelve `cls(batch_size=batch_size, device=device)`. Los tests de device lo subclasifican para registrar `device`, como `_RecordingForecaster` en `test_TimesFM3Adapter.py`.
  - `forecast_many(self, contexts, horizon, *, past_covariates=None, future_covariates=None, quantile_levels=(0.1, ..., 0.9), flip_equivariant=True, clip_nonnegative=False, snap_integer=False, context_length=None, autoregressive=None, patch_ensemble=True)`: la firma del backend sin `**kwargs`, para que una clave desconocida de `predict_kwargs` dé `TypeError` como con el backend real.
  - Como el backend: `ValueError` si los niveles no son distintos o no están en (0, 1), si una serie no es 1-D numérica o tiene infinitos, si `future_covariates` no tiene una entrada por serie o si una fila no mide `historia + horizonte`.
  - Registra `last_contexts`, `last_horizon`, `last_future_covariates`, `last_past_covariates`, `last_quantile_levels`, `last_kwargs` y `calls`.

### `test_TimeH2OAdapter.py` (nuevo)

Misma estructura que `test_TimesFM3Adapter.py`. Imports: `re`, `sys`, `types`, `warnings`, `pytest`, `numpy` y `pandas`; `TimeH2OAdapter` de `skforecast.foundation._adapters`; `FoundationModel` (tests 27, 28, 34, 35 y 37) y `ForecasterFoundation` (tests 34 y 35) de `skforecast.foundation`; `LicenseWarning`, `IgnoredArgumentWarning` (test 28) y `FeatureOutOfRangeWarning` (tests 35, 36 y 38 a 40) de `skforecast.exceptions`; `FakeTimeH2O` y los fixtures de `fixtures_adapters.py`; si el torch del test 32 se simula como en `test_device_handling.py`, también `MagicMock` y `patch` de `unittest.mock`. Helper `make_adapter(**kwargs)` con `model=FakeTimeH2O()`.

| # | Test | Qué comprueba |
|--:|:-----|:--------------|
| 1 | `test_TimeH2OAdapter_init_default_params` | `context_length == 16384`, `device == "auto"`, `batch_size == 64`, `predict_kwargs == {}`, `_model`, `context_` y `context_exog_` a `None`, `is_fitted` `False`; atributos de clase (exog, categóricas, heterogéneas, NaN y `requires_hf_auth` `True`; solo pasadas y `requires_equal_length_context` `False`; `max_series_per_call is None`; `supported_quantiles is None`; `backend_package == "h2ofm>=0.43"`) |
| 2 | `test_TimeH2OAdapter_init_ValueError_when_invalid_context_length` | `[0, -1, None, "a"]` |
| 3 | `test_TimeH2OAdapter_init_ValueError_when_invalid_batch_size` | `[0, -1, None, 2.5]` |
| 4 | `test_TimeH2OAdapter_init_ValueError_when_model_id_not_timeh2o` | `"h2oai/h2ogpt-4096-llama2-7b"`, `"autogluon/chronos-2-small"`, `"mistralai/Timestral-28M"`, con el mensaje exacto de `_validate_model_id_prefix` |
| 5 | `test_TimeH2OAdapter_init_TypeError_when_loader_only_kwargs` | `revision`, `token`, `cache_dir`, `torch_dtype`: "unexpected keyword argument" |
| 6 | `test_TimeH2OAdapter_init_ValueError_when_predict_kwargs_has_reserved_key` | Parametrizado con las 6 claves reservadas |
| 7 | `test_TimeH2OAdapter_init_predict_kwargs_stored_by_reference` | `{"patch_ensemble": False}` es el mismo objeto |
| 8 | `test_TimeH2OAdapter_get_params_returns_expected_keys_and_values` | Claves `{model_id, context_length, device, batch_size, predict_kwargs}`; `predict_kwargs` `None` cuando está vacío |
| 9 | `test_TimeH2OAdapter_set_params_ValueError_when_invalid` | `context_length=-1`, `batch_size=0`, parámetros desconocidos (`revision`) |
| 10 | `test_TimeH2OAdapter_set_params_ValueError_when_model_id_not_timeh2o` | El adapter queda intacto |
| 11 | `test_TimeH2OAdapter_set_params_ValueError_when_predict_kwargs_has_reserved_key` | `predict_kwargs={"future_covariates": ...}` |
| 12 | `test_TimeH2OAdapter_set_params_updates_and_resets_model` | `model_id`, `device` y `batch_size`: el mismo valor no reinicia; uno nuevo pone `_model` a `None` y devuelve `self` |
| 13 | `test_TimeH2OAdapter_set_params_no_reset_for_non_reload_keys` | `context_length` y `predict_kwargs` conservan `_model` |
| 14, 15 | `test_TimeH2OAdapter_fit_output_single_series`, `..._multi_series` | Copiados de TimesFM3 |
| 16 | `test_TimeH2OAdapter_predict_point_forecast_single_series` | Forma `(12, 1)` con valor 0.5; `last_quantile_levels == [0.5]`; `last_contexts[0]` es float64 1-D de la longitud del contexto; `future_covariates is None` |
| 17 | `test_TimeH2OAdapter_predict_quantile_forecast_single_series` | `[0.9, 0.01, 0.5]` devuelve las columnas en ese orden; el backend recibe `[0.01, 0.5, 0.9]` |
| 18 | `test_TimeH2OAdapter_predict_duplicated_quantiles` | `[0.5, 0.1, 0.5]`: el backend recibe `[0.1, 0.5]`; columnas 1 y 3 iguales |
| 19 | `test_TimeH2OAdapter_predict_point_and_quantile_multi_series` | Un array por serie, en el orden de `context`; una sola llamada |
| 20 | `test_TimeH2OAdapter_predict_no_horizon_ceiling` | `steps=2000` da `(2000, 1)` |
| 21 | `test_TimeH2OAdapter_predict_forwards_predict_kwargs` | `last_kwargs["patch_ensemble"] is False` y `clip_nonnegative is True` |
| 22 | `test_TimeH2OAdapter_predict_future_covariates_history_then_future` | Una fila por columna futura, en el orden de `get_exog_signature`; cada fila es una `pandas.Series` de `ctx + steps` valores, histórico seguido del futuro |
| 23 | `test_TimeH2OAdapter_predict_past_only_columns_not_forwarded` | Llamando al adapter directamente con una columna solo en `context_exog` (a través de `FoundationModel` ya no llega): no aparece en las filas y `past_covariates is None` |
| 24 | `test_TimeH2OAdapter_predict_covariate_dtypes` | float, int, `Int64` con NA, bool, `boolean` con NA, `category` y texto: las booleanas (también `boolean`, con NaN en los NA) llegan como float 0/1; el resto conserva su dtype, que decide en `h2ofm` si la fila es numérica o de etiquetas |
| 25 | `test_TimeH2OAdapter_predict_series_without_exog_get_None` | `exog={"a": df, "b": None}`: la entrada de `b` es `None`; con todas `None`, `future_covariates is None` |
| 26 | `test_TimeH2OAdapter_predict_series_without_exog_key` | `context_exog={}` y `exog={}` (camino del backtesting): `future_covariates is None`, sin `KeyError` |
| 27 | `test_FoundationModel_TimeH2O_predict_heterogeneous_series_in_one_call` | A través de `FoundationModel(..., model=fake)` con series de distinta longitud y columnas distintas (como `_make_heterogeneous_inputs` de `test_predict.py`): una sola llamada, sin relleno (cada contexto con su longitud), filas por serie `[2, 1, None]` |
| 28 | `test_FoundationModel_TimeH2O_past_only_columns_IgnoredArgumentWarning` | El aviso de `FoundationModel` y ninguna fila pasada |
| 29 | `test_TimeH2OAdapter_predict_ValueError_when_quantile_out_of_range` | `[0.0]` y `[1.0]`: el `ValueError` del backend (fake) se propaga |
| 30 | `test_TimeH2OAdapter_load_model_LicenseWarning_and_forwards_device_and_batch_size` | Módulo `h2ofm` falso con `types.ModuleType` y `monkeypatch.setitem(sys.modules, ...)`; `pytest.warns(LicenseWarning, match="H2O Model Non-Commercial Licence")` con el URL del `LICENSE`; `from_pretrained` recibe `device="cpu"` y `batch_size=8` (y `batch_size=64` si no se indica); una segunda llamada no avisa |
| 31 | `test_TimeH2OAdapter_load_model_ImportError_when_h2ofm_not_installed_no_LicenseWarning` | `monkeypatch.setitem(sys.modules, "h2ofm", None)`: `ImportError` con `re.escape('pip install "h2ofm>=0.43"')` y "Python >= 3.12", sin `LicenseWarning` |
| 32 | `test_TimeH2OAdapter_load_model_mps_falls_back_to_cpu_with_warning` | Torch simulado (cuda `False`, mps `True`): con `"auto"`, `"mps"` y `"mps:0"`, `from_pretrained` recibe `"cpu"` y sale el `UserWarning` "MPS device is not supported by TimeH2O" |
| 33 | `test_TimeH2OAdapter_load_model_noop_when_already_set` | `_model is fake` tras `_load_model()` |
| 34 | `test_ForecasterFoundation_TimeH2O_predict_interval_any_level` | Parametrizado con `[0.1, 0.9]`, `[0.05, 0.95]`, `[0.01, 0.99]`, `interval=0.9` y `interval=0.98` (desde la 0.23.0, `interval` va en cuantiles) |
| 35 | `test_ForecasterFoundation_TimeH2O_predict_FeatureOutOfRangeWarning_when_known_covariate_constant_in_context` | Precio constante en el contexto que cambia en el horizonte: un aviso que nombra `(serie, columna)` y cuyo `filename` es el del test (`stacklevel=5`); sin aviso si el futuro no cambia, si la columna varía o si es de texto |
| 36 | `test_TimeH2OAdapter_predict_no_FeatureOutOfRangeWarning_when_checkpoint_ignores_covariates` | Con `FakeTimeH2O(variate_attention=False)` y la misma covariable plana: ningún `FeatureOutOfRangeWarning` |
| 37 | `test_FoundationModel_TimeH2O_predict_bool_column_with_missing_context_timestamp` | Columna `bool` con una fecha del contexto que falta en `context_exog`: `FoundationModel` la rellena y llega como `object` (`False`, `True` y NaN); la fila llega al backend como float 0/1 con un NaN. Segundo caso (revisión de la parte 1): ninguna fecha del contexto está en `context_exog`, la columna llega como `object` solo con NaN y la fila sigue siendo float (NaN en la historia, 0/1 en el futuro), no `object` |
| 38 | `test_TimeH2OAdapter_warn_if_constant_known_covariates_message` | Llamando al método directamente con una columna constante en el contexto que cambia en el horizonte, otra que varía, una solo pasada y una solo futura: un `FeatureOutOfRangeWarning` cuyo texto empieza por "Known covariates that are constant over the context and change over the forecast horizon, as (series, column): [('y', 'p')]. TimeH2O can return very wide prediction intervals in this case. A `context_length` that includes earlier changes of these columns avoids it; otherwise, consider removing them." (la clase del aviso añade después la línea de cómo silenciarlo) |
| 39 | `test_TimeH2OAdapter_warn_if_constant_known_covariates_warns` | Parametrizado, llamando al método: booleana a `False` en todo el contexto y `True` en dos pasos del horizonte; columna `object` con `False` y un valor ausente en el contexto y `True` en el horizonte (se comprueba como 0/1); contexto constante con valores ausentes intercalados; un infinito en un contexto por lo demás constante (avisa, y numpy no lanza ningún `RuntimeWarning`) |
| 40 | `test_TimeH2OAdapter_warn_if_constant_known_covariates_no_warning` | Parametrizado, llamando al método: covariable que varía; contexto casi constante (ruido de 1e-4 y salto de 0.06); salto a 6 desviaciones de la media con un ruido de 0.01; `month` con 120 días de contexto y un horizonte que cruza el fin de año; indicador con 50 unos en 500 pasos; indicador visto dos veces en 900 pasos; futuro igual al contexto (también con el contexto en float32 y el futuro en float64, con un valor como 0.1); historia entera a NaN; columna de texto o `category`; columna de texto en el contexto y numérica en el futuro; columna solo futura o solo pasada; `context_exog` o `exog` `None` (también el de una serie) |

Los tests 38 a 40 cubren, sobre el método del adapter, los casos que en la versión anterior de este documento (commit `d37bfe084`) cubrían los tests del helper en `test_utils.py`, menos los de sus parámetros (`max_deviation`, `is_numeric`, `message`), que ya no existen. Sus casos están en `run_checks.py`, bloque 5b, a través del adapter o llamando al método directamente.

`test_TimestralAdapter.py` y `TimestralAdapter` no se tocan en este PR.

### Tests existentes que enumeran los adapters

| Archivo | Símbolo y cambio |
|:--------|:-----------------|
| `test_resolve_adapter.py` | Importar `TimeH2OAdapter`; `"h2oai/timeh2o-v1"` y `"h2oai/timeh2o-v1-tiny"` en `test_resolve_adapter_returns_correct_class`; `"h2oai/timeh2o": TimeH2OAdapter` al `expected` de `test_ADAPTER_REGISTRY_contains_all_expected_entries` y, como para TimesFM, `assert _ADAPTER_REGISTRY[TimeH2OAdapter._model_id_prefix] is TimeH2OAdapter` (el test comprueba un subconjunto: no falla si falta una entrada). Opcional: `"h2oai/h2ogpt-4096-llama2-7b"` en `test_resolve_adapter_ValueError_when_unknown_prefix` |
| `test_list_adapters.py` | **Hecho en la parte 1**: `("TimeH2OAdapter", "h2oai/timeh2o-v1")` al final del `expected` de `test_list_adapters_output`. Los otros dos tests recorren el registro |
| `test_get_model_info.py` | Filas en `test_get_model_info_output_for_each_adapter` (`("TimeH2OAdapter", 16384, "h2ofm>=0.43", True, True, True)`: es la primera fila con `requires_hf_auth` a `True`), `test_get_model_info_supported_quantiles` (`None`), `test_get_model_info_license_fields_match_LicenseWarning_registry` (grupo `True`), `test_get_model_info_license_url` (URL fijo del `LICENSE` de v1, también para el tiny) y `test_get_model_info_weights_location_for_each_adapter` (`(model_id, True, False)`); `"h2ofm"` en `backends` de `test_get_model_info_does_not_import_backend_libraries`. Recomendado: `test_get_model_info_output_TimeH2O` como `test_get_model_info_output_TimesFM3`, con el tiny, que cubre a la vez el URL fijo del `LICENSE` de v1 y `weights_repo_id == model_id` (`get_model_info` resuelve el `None` de la clase al `model_id`) |
| `test_check_exog_columns.py` | Importar; `"h2oai/timeh2o-v1"` en `_EXOG_ADAPTERS` y `_FUTURE_ONLY_ADAPTERS` (no en `_PAST_ONLY_ADAPTERS`); `(TimeH2OAdapter, False)` en `test_adapters_declare_supports_past_only_covariates` |
| `test_clone.py` | `"h2oai/timeh2o-v1"` en `test_clone_round_trip_every_adapter_default_params` y `("h2oai/timeh2o-v1", {"predict_kwargs": {"patch_ensemble": False}})` en `test_clone_round_trip_with_non_empty_config_dict`, con el id `"timeh2o"` en las dos listas `ids=[...]` |
| `test_utils.py` | `"h2oai/timeh2o-v1"` (id `"timeh2o"`) en `test_warn_if_non_commercial_warns_for_registered_prefixes` |
| `test_set_params.py` | Opcional: `("h2oai/timeh2o-v1", "is served by TimeH2OAdapter")` en `test_set_params_ValueError_when_model_id_served_by_other_adapter`, con su id |
| `test_predict.py` | `("h2oai/timeh2o-v1", ["k"])` en `test_predict_adapter_receives_past_only_exog_only_when_it_supports_it`, junto a los demás adapters con `supports_past_only_covariates=False` (comprobado el 01/12/2026 **[probado]**). El lote heterogéneo ya lo cubre el test 27 |
| `tests_forecaster_foundation/test_init.py` | `("h2oai/timeh2o-v1", True)` en `test_init_tag_supports_categorical_features_follows_adapter` |
| `test_AdapterBase.py`, `test_backends_compat_config.py` | Sin cambios: recorren el registro, `adapters.toml` y la matriz, y fallan si falta alguna entrada |
| `test_covariate_arrays.py` | Sin cambios: prueba los conversores a array de NumPy de los demás adapters; `_bool_to_float` devuelve una `pandas.Series` y lo cubren los tests 24 y 37 |
| `test_device_handling.py`, `test_fit.py`, `test_get_params.py`, `test_init.py`, `test_repr.py`, `test_prepare_future_exog.py`, tests de `model_selection` | Sin cambios |

### `tools/foundation_compat` y CI

Hecho en la parte 1 (commit `7fe0dc180`): la entrada `[timeh2o]` de `adapters.toml` (con `model_id = "h2oai/timeh2o-v1"`, decisión D13, y `secrets = ["HF_TOKEN"]`), el contrato de `contracts.py`, `timeh2o` en la matriz de `foundation-backends.yml` (sin el paso de la caché: los pesos son de acceso restringido y cada ejecución los descarga), el README y el tiny en `EXTRA_MODEL_IDS` de `tools/check_foundation_models_metadata.py`.

Pendiente: que la cuenta de `HF_TOKEN` acepte las condiciones de `h2oai/timeh2o-v1`, y la primera ejecución del workflow en GitHub (sección 7, Antes de fusionar).

## 9. Puntos que hay que tocar

Lista obtenida el 01/12/2026 con `git grep -il` sobre el árbol de `f8356bb9a` (sin `dev/`) buscando `TiRex2Adapter`, `TiRex-2`, `NX-AI`, `TimestralAdapter` y `Timestral` (los dos últimos adapters añadidos): 40 archivos **[probado]**, contrastados con los archivos que cambiaron los PR #1454 (Timestral) y #1463 (TiRex-2). A esos sitios se suman los puntos propios de TimeH2O (acceso gated, Python 3.12, covariables solo futuras con categóricas nativas, `batch_size`). Los tests y `tools/` están en la sección 8. La columna "Parte" remite al plan de la sección 7. Las dos filas de la parte 1 (`_MODEL_LICENSES` y la clase con su registro) ya están hechas y se han quitado de la tabla del paquete.

### Paquete (a mano)

| Archivo | Dónde | Qué añadir | Parte |
|:--------|:------|:-----------|:-----:|
| `skforecast/foundation/_foundation_model.py` | Docstring de `FoundationModel`: frase inicial ("... Synthefy Nori, EDF Lab TS-ICL, Mistral AI Timestral and NX-AI TiRex-2."), lista de `model_id` por proveedor (`'h2oai/timeh2o-v1'`, `'h2oai/timeh2o-v1-tiny'`, "supports `exog`; the tiny checkpoint ignores it"), "Commonly used kwargs by model" (`- **H2O.ai TimeH2O** (`TimeH2OAdapter`): `context_length` (int, default 16384), `device` (str, default `'auto'`), `batch_size` (int, default 64), `predict_kwargs` (dict, default None).`), viñeta de Notes sobre el device ("`device` string ...: Moirai, TS-ICL, TimesFM 3.0, Timestral, TiRex-2") y References (model card y PyPI, tras la [20]) | TimeH2O en todas | 3 |
| `skforecast/foundation/_foundation_model.py` | Docstrings de las propiedades `supports_past_only_covariates` (lista de `False`: "TabICL, TabPFN-TS, TFC-T0, Nori") y `supports_heterogeneous_covariates` (lista de `True`: "TabPFN-TS, Nori, TiRex-2, ...") | TimeH2O en las dos listas | 3 |
| `skforecast/model_selection/_search.py` | Docstring de `bayesian_search_foundation`, "Tunable parameters per model" y la nota de recarga | Opcional (Timestral y TiRex-2 no se añadieron): `context_length` (sin recarga); `batch_size` no cambia la previsión, no tiene sentido buscarlo. Si se toca, `verify` ejecuta todo `skforecast/model_selection/tests/tests_search` | 3 |

`_adapter_base.py`, `_model_info.py`, `__init__.py` y `pyproject.toml` no cambian: las clases de los adapters no se exportan y ningún backend de foundation es un extra de skforecast. `requires_hf_auth` ya existe y se expone en `get_model_info`.

### Documentación (a mano, parte 3)

| Archivo | Dónde | Qué añadir |
|:--------|:------|:-----------|
| `docs/api/FoundationModel.md` | Bloques mkdocstrings, tras el de `TiRex2Adapter` | `::: skforecast.foundation._adapters.TimeH2OAdapter` con `options: show_bases: false` |
| `docs/user_guides/foundation-forecasting-models.ipynb` | Índices de `nb["cells"]` desde 0 en `f8356bb9a` (118 celdas), antes de insertar la sección nueva. Celda 9 (diagrama HTML con una caja por modelo); celda 11 (tabla "### Supported Foundation Models": modelo, proveedor, `model_id`, covariables, contexto por defecto y máximo, horizonte, previsión puntual, cross learning, backend, instalación con botón de copia, enlaces); celda 14 (código `list_adapters(as_frame=True)`: volver a ejecutarla, sale la fila de `TimeH2OAdapter`); celda 18 (lista de modelos con exog); celda 26 (enlaces a la API de cada adapter); sección nueva "### H2O.ai TimeH2O" tras la de TiRex-2 (celdas 108 a 113) y antes de "### Model comparison" (celda 114), con `metrics_timeh2o`; celda 115 (código `# Comparison of backtesting metrics`: una fila más) | Todo. La sección nueva sigue el patrón de la de Timestral (celdas 102 a 107): `context_length=500`, `backtesting_foundation(..., suppress_warnings = True)` y un recuadro de aviso sobre la covariable constante, que aquí también pasa con `Holiday` en el fold del 24/12/2014 (con `suppress_warnings = True` el aviso no se ve; con 16384 de contexto no salta). La fila de la comparación es la de 500 de contexto (MAE 103.06, reproducido el 01/12/2026 en GPU); el texto puede añadir el resultado con el contexto por defecto, 16384 (84.24). Además: cómo aceptar las condiciones y autenticarse (`hf auth login` o `HF_TOKEN`), Python >= 3.12, que la licencia excluye el uso comercial y el productivo, el coste del ensemble de parches en CPU y cuándo desactivarlo (D7), `batch_size` si la GPU se queda sin memoria (D9) y, junto a la métrica, la versión evaluada (revisión del Hub, `h2ofm`), la fecha y la metodología (cláusula 4 de la licencia). La celda 46 (influencia del contexto) ya no enumera modelos: lee `get_model_info(model_id).allow_exog` |
| `docs/user_guides/foundation-forecasting-with-heterogeneous-series.ipynb` | Índices desde 0 (22 celdas). Celda 2 (tabla "In short", fila sobre el agrupado); celda 11 (lista comentada de `model_id`); celda 13 (modelos con covariables); celda 18 ("## How it works", "Same covariate columns"); celda 21 ("## Reference: requirements and limitations per backend") | TimeH2O no agrupa y acepta categóricas. La frase "Only Chronos-2 and Timestral accept string and categorical columns natively" pasa a incluir TimeH2O |
| `docs/quick-start/ai-assisted-forecasting.md` | Viñeta "Foundation models (zero-shot)" y fila `foundation-forecasting` de la tabla de skills | TimeH2O |
| `docs/overrides/home.html` | Fila `.models` ("Chronos-2 / TimesFM / Moirai-2 / TabPFN-TS / +7") | `+7` pasa a `+8` |
| `README.md`, `docs/introduction-forecasting/introduction-forecasting.md`, `docs/user_guides/global-forecasting-overview.md`, `docs/animations/foundation-models.html`, `tools/docs/hooks/examples.yml`, `tools/docs/hooks/page_meta.yml` | Listas "such as ..." | Opcional (no nombran a Timestral ni a TiRex-2) |
| `mkdocs.yml` | | Nada |

### Release notes (a mano, skill `release-note`, parte 3)

| Archivo | Dónde | Qué añadir |
|:--------|:------|:-----------|
| `docs/releases/releases.md` | Sección de la versión en desarrollo cuando se implemente (el 01/12/2026 es `## 0.28.0 <small>In development</small>`, con sus notas ya consolidadas para publicar; si la 0.28.0 se publica antes, la sección siguiente): destacado en "The main changes in this release are:" y entrada en `**Added**` | Con el formato de la entrada de Timestral de la 0.27.0: ``+ New <code>[TimeH2OAdapter]</code> in the `foundation` module for **H2O.ai TimeH2O** (`'h2oai/timeh2o-*'` ids). It accepts known-future numeric and categorical exogenous variables, series with different exogenous variables in one call and any quantile level. The weights are gated on the Hugging Face Hub and released under a license that excludes commercial and production use, so loading them raises a <code>[LicenseWarning]</code>; the backend (`pip install "h2ofm>=0.43"`) requires Python >= 3.12. [User guide](../user_guides/foundation-forecasting-models.ipynb#h2oai-timeh2o)``, y el destacado con la insignia `<span class="badge text-bg-feature">Feature</span>` y una frase. El enlace al PR se añade cuando exista (skill `release-note`). Solo lo implementado: sin puntos del roadmap ni limitaciones conocidas |
| `docs/releases/releases.md` | Definiciones de enlaces al final, grupo `<!-- foundation -->`, tras `[TiRex2Adapter]` | `[TimeH2OAdapter]: ../api/FoundationModel.md#skforecast.foundation._adapters.TimeH2OAdapter` |

### Contexto de IA, fuentes (a mano, parte 3)

| Archivo | Dónde | Qué añadir |
|:--------|:------|:-----------|
| `tools/ai/llms-base.txt` | Árbol de `## Project Structure` (lista de modelos); `### Module Relationships` (lista de clases de adapter); fila de ForecasterFoundation en `## Core Forecasters`; en `## Foundation Models (Zero-Shot)`: paquetes, fila de "Supported adapters" (tras las de `TimestralAdapter` y `TiRex2Adapter`), viñetas de `LicenseWarning` (añadir TimeH2O a "TimesFM 3.0, Moirai-2, TabPFN-TS, TS-ICL, Timestral" y decir que su licencia excluye también el uso productivo), de covariables solo pasadas (TimeH2O no las usa) y de agrupado; la viñeta "Timestral: with a known covariate that is constant over the context ..." (TimeH2O tiene el mismo aviso; para valores futuros que se salen de lo visto en el contexto sin que este sea constante, remitir a `RangeDriftDetector` ajustado sobre la ventana de contexto); comentario de `info.requires_hf_auth` | Todo |
| `llms.txt` (raíz; fuente de `docs/llms.txt`) | `## Core Forecasters`, `## Foundation Models`, `## API Reference` | TimeH2O |
| `skills/foundation-forecasting/SKILL.md` | `description`; `## Stop Conditions` (filas de exog, de cuantiles, de licencia y una nueva: "weights gated on the Hugging Face Hub, accept the conditions and authenticate"); `## Installation` (`pip install "h2ofm>=0.43"`, Python >= 3.12); `## With Exogenous Variables` (título y párrafo); `## Prediction Intervals and Quantiles` (cualquier nivel, extrapolado fuera de [0.1, 0.9]); tabla y licencias de `## Choosing a Model`; `## Common Mistakes`, puntos 3 (lista de modelos con exog), 6 (lista de librerías: `h2ofm`, con Python >= 3.12), 7 (parámetros que recargan el modelo: `batch_size` en TimeH2O), 8 ("Only Chronos-2 and Timestral accept them natively"), 10 (TimeH2O ignora las columnas solo pasadas) y 11 (covariable constante en el contexto: hoy solo Timestral; añadir TimeH2O, con su remedio: contexto más largo o quitar la columna); `## References` | Todo |
| `skills/foundation-forecasting/references/adapter-parameters.md` | `## Contents`; sección nueva `## TimeH2OAdapter: H2O.ai TimeH2O`, tras la de TiRex-2; fila de `## Tunable Parameters and Model Reload Cost` (`batch_size` recarga); la viñeta "`context_length` is not uniformly cheap" (TimeH2O entre los gratuitos); `## Common Behavior`: la lista de `supports_heterogeneous_covariates` `False` no cambia, pero "`supports_categorical_covariates` is `True` only for Chronos-2 and Timestral" y "`requires_hf_auth` is `True` when the weights are gated on the Hugging Face Hub (currently none of the supported models)" dejan de ser ciertas; listas de `### Exog column validation at predict time`; lista de librerías del párrafo final | Todo |
| `skills/choosing-a-forecaster/SKILL.md` | Filas de ForecasterFoundation en `## Step 2a` y `## Step 2b`; `## Decision Flowchart` | Tres sitios |
| `skills/prediction-intervals/SKILL.md` | Frase de restricción de cuantiles en `## Foundation Model Intervals` | TimeH2O admite cualquier nivel |
| `skills/complete-api-reference/SKILL.md` | Viñeta de ForecasterFoundation en `### Forecaster Constructors` | TimeH2O |
| `skills/complete-api-reference/references/forecaster-constructors.md` | Bloque de `### ForecasterFoundation` | La línea "predict_kwargs (Chronos-2, TimesFM 3.0, Timestral, TiRex-2)" pasa a incluir TimeH2O, y una línea "(TimeH2O uses only context_length, device, batch_size, predict_kwargs)" como las de Timestral y TiRex-2 |
| `skills/hyperparameter-optimization/references/search-parameters.md` | Tabla "Worth searching" de `### Foundation Function` | Opcional |
| `tools/ai/README.md` | Fila `foundation-forecasting` de `## Skills` | TimeH2O |

### Contexto de IA, generados (no se editan)

Se regeneran con `python tools/ai/generate_ai_context_files.py` y se comprueban con `--check` (skill `ai-context-sync`): `AGENTS.md`, `.github/copilot-instructions.md`, `llms-full.txt`, `docs/llms-full.txt` y `docs/llms.txt`. El bloque `SKILLS-LIST` de `CLAUDE.md` no cambia.

## 10. Revisión de upstream antes de empezar

Antes de implementar, revisar esto. Estado a 01/12/2026 **[probado]** salvo donde se indica: nada ha cambiado desde el 05/11/2026.

| Punto | Dónde mirarlo | Estado el 01/12/2026 | Si ha cambiado |
|:------|:--------------|:---------------------|:---------------|
| Versión de `h2ofm` en PyPI | https://pypi.org/pypi/h2ofm/json | 0.43.1 (27/10/2026), sin versiones nuevas ni retiradas; 0.42.0 no carga v1 | Comparar `src/h2ofm/timeh2o/_api.py` del sdist nuevo con 0.43.1 (firmas de `from_pretrained` y `forecast_many`, valores por defecto, `Forecast`); pasar `contracts.py` y `skeleton/run_checks.py --package`; valorar subir el mínimo de `backend_package` |
| `requires_python` y dependencias | Metadatos de PyPI | `>=3.12`, `torch>=2.10,<3` | Si baja a 3.11, quitar la nota de Python de la documentación y del `ImportError` |
| Repositorio del código | Model card ("GitHub (coming soon)"), PyPI (`project_urls`) | Ninguno público: la tarjeta sigue diciendo "GitHub (coming soon)" y PyPI solo enlaza `https://h2oai.com/`; `github.com/h2oai/h2ofm` es el repositorio de TabH2O, sin el código (último commit `da6e042`, 22/09/2026) | Leer el código, los issues y las releases; añadirlo a References y a la documentación |
| Issues | https://github.com/h2oai/h2ofm/issues | 0 issues abiertos o cerrados (solo 8 pull requests, cerrados) | Leer los nuevos que afecten a TimeH2O |
| Licencia de los pesos | https://huggingface.co/h2oai/timeh2o-v1/blob/main/LICENSE (y el del tiny) | H2O Model Non-Commercial Licence v1.0, idéntica en los dos (sha256 `3209e42b...`, recalculado el 01/12/2026); la página sigue siendo pública | Revisar D1 y D2, la entrada de `_MODEL_LICENSES` y los textos de licencia de la documentación |
| `license_name` y gating | https://huggingface.co/api/models/h2oai/timeh2o-v1 (`cardData`, `gated`) | `h2o-model-non-commercial-licence-v1.0`, `gated: auto` | Ajustar el primer campo de `_MODEL_LICENSES` o `requires_hf_auth` (los compara `check_foundation_models_metadata.py`) |
| Revisión de los pesos | API del Hub, campo `sha` | v1 `1310be7...`, tiny `33e4aa2...` (sin cambios desde el 27/10/2026) | Repetir `exp2_backtest.py` (v1) y actualizar las cifras de la documentación con la versión y la fecha (cláusula 4 de la licencia) |
| Checkpoints nuevos | https://huggingface.co/h2oai (buscar `timeh2o`) | Dos | Añadirlos a `EXTRA_MODEL_IDS` y a la lista de `model_id`; si alguno admite covariables pasadas, revisar `supports_past_only_covariates` (es por adapter); si alguno no usa covariables, vale lo dicho del tiny (D12) |
| Informe técnico y blog | Model card ("Paper (coming soon)"), https://h2o.ai/blog/2026/timeh2o-foundation-models | Sin informe; blog no leído (el 01/12/2026 el servidor cortaba la conexión, en dos intentos) | Leerlos: datos de entrenamiento, recomendaciones sobre el ensemble de parches y las covariables |
| Leaderboards | `Salesforce/GIFT-Eval` (`results/TimeH2O-v1`), `autogluon/fev-bench` | GIFT-Eval comprobado el 05/11/2026; fev-bench sin comprobar; no se han vuelto a mirar | Solo afecta al texto sobre los benchmarks |
| Integraciones de terceros | sktime, foundationforecast, TimeCopilot, darts, AutoGluon | Tres integraciones (investigadas por Joaquín en diciembre de 2026; las fechas de fusión de sktime y TimeCopilot, comprobadas en GitHub **[probado]**): sktime (PR #11694, 07/11/2026) pide `license_accepted=True`, fija `h2ofm==0.43.1` y convierte `GatedRepoError` en `ValueError`; foundationforecast (PR #77, 26/10/2026) solo lo documenta, con `h2ofm>=0.43.0`; TimeCopilot (PR #397, 27/10/2026) envuelve foundationforecast. Ninguna menciona que la licencia excluye también el uso productivo. darts y AutoGluon, sin buscar | Si alguna cambia cómo trata la licencia o el acceso gated, revisar D1 y D3 |

## 11. Versiones fijadas y entorno

Qué entorno usar se pregunta al empezar (sección 0, paso 1). Esta sección da las versiones con las que se hicieron los experimentos y cómo añadir `h2ofm` a un entorno que ya tenga skforecast y torch. Las recetas para crear un entorno nuevo con uv o con conda están en la versión completa (commit `702c55397`).

### Versiones

| Componente | `exp1` a `exp9` (05/11/2026) | `run_checks.py` y `exp10` (01/12/2026) |
|:-----------|:-----------------------------|:-----------------------------------------------------------|
| h2ofm | 0.43.1 (PyPI) | 0.43.1 (PyPI) |
| Pesos en HF | Revisiones de la tabla de la sección 2 | Las mismas |
| Python | 3.12.3 | 3.13.18 |
| torch | 2.14.1+cpu | 2.14.1+cu130 (CUDA 13.0) |
| numpy | 2.5.4 | 2.5.5 |
| pandas | 2.3.3 | 3.1.1; los tests de `skforecast/foundation/tests/`, también con 2.3.3 |
| huggingface-hub | 2.4.0 | 2.4.0 (1.33.0 en el entorno de pandas 2.3.3) |
| safetensors | 0.8.0 | 0.8.0 |
| scikit-learn | 1.9.1 | 1.9.1 |
| triton | No instalado | No instalado; `exp10_triton.log`, con `triton-windows` 3.5.1 |
| chronos-forecasting | 2.3.2 (solo referencia en `exp2`) | No se usa |
| timestral | 1.0.0, commit `a534bdbd244d64f3d9d743f46c7bf6fc330ed4ff` (solo referencia en `exp2`) | No se usa |
| skforecast | 0.27.0, commit `924ab7f` de `0.27.x` | 0.28.0, commit `f8356bb9a` de `0.28.x` (por `PYTHONPATH`) |
| Hardware | 4 CPU Intel Xeon (4 hilos de torch), 15 GB de RAM, sin GPU; Linux 6.18 x86_64 | Portátil con 22 CPU lógicas (16 hilos de torch) y GPU NVIDIA RTX 2000 Ada de 8 GB; Windows 11 |

El `uv pip freeze` completo del entorno de noviembre sigue en la historia de git (`git show a1a837b4a^:dev/timeh2o_adapter/experiments/requirements-freeze.txt`). Hay que autenticarse en Hugging Face (`hf auth login` o la variable `HF_TOKEN`) con una cuenta que haya aceptado las condiciones de `h2oai/timeh2o-v1` y `h2oai/timeh2o-v1-tiny`.

### Añadir `h2ofm` a un entorno existente

Si el entorno ya tiene skforecast, torch >= 2.10 y Python >= 3.12, basta instalar el paquete, que es un wheel puro de Python de 77 KB. Con `--no-deps` no toca ninguna otra versión (así se hizo el 01/12/2026: sus dependencias, `numpy`, `pandas`, `torch`, `safetensors`, `huggingface-hub` y `scikit-learn`, ya estaban instaladas):

```bash
python -m pip install --no-deps "h2ofm==0.43.1"
```

## 12. Reproducción de los experimentos

Todo se ejecuta desde `dev/timeh2o_adapter/experiments/`, con el entorno del backend real (sección 0, paso 1). Con los pesos ya en caché, `HF_HUB_OFFLINE=1` evita las consultas al Hub; `exp2`, `exp7`, `exp9` y la parte 4 de `exp10` descargan además `vic_electricity`, así que necesitan red. Cada script se lanza como `HF_HUB_OFFLINE=1 python exp1_smoke.py > exp1.log 2>&1` (`exp2` y `exp7` a `exp10`, con `python -W ignore`), y cada uno deja su log con el mismo número (`exp1.log` a `exp10.log`). Los tiempos y las ediciones de los logs están en el commit `702c55397`.

| Script | Qué mide |
|:-------|:---------|
| `exp1_smoke.py` | Backend directo: salida, lote de longitudes distintas, relleno hecho por quien llama y tiempos por llamada |
| `exp2_backtest.py` | Backtesting de la guía, con Chronos-2 y Timestral-209M de referencia (`results_exp2.csv`) |
| `exp3_multiseries.py` | Por `FoundationModel`: lote heterogéneo, cuantiles y coste con 0, 1 y 2 covariables |
| `exp4_covariates.py` | Covariables: pasadas, booleanas, texto, categóricas, NaN, infinitos, el caso del issue #7 de Timestral y el tiny |
| `exp5_backend_checks.py` | Backend directo: NaN, dtype, determinismo, contexto máximo, horizontes largos, `batch_size` y dispositivos |
| `exp6_large_batches.py` | Relleno interno con longitudes mezcladas, lotes de 100 a 1.000 series y `batch_size` con covariables |
| `exp7_flat_covariates.py` | Covariables planas: mecanismo, remedios y el fold de la guía con `Holiday` plano |
| `exp8_flat_threshold.py` | Umbral: precio con ruido de distinta desviación en el contexto e indicador con 1 a 64 unos |
| `exp9_guide_folds.py` | Folds de la guía en los que `Holiday` se separa del contexto más de 5 desviaciones |
| `exp10_gpu.py` | GPU: igualdad con la CPU, tiempos, memoria por `batch_size` y backtesting de la guía (`exp10.log`, `exp10_triton.log`) |
| `review_part1/flat_rule_cases.py`, `review_part1/calibrate_range_rule.py` | Casos y calibración de la regla del aviso de covariables planas (decisión D15) |

**`skeleton/run_checks.py --package`** comprueba el adapter del paquete contra el backend real, con los pesos reales. Se ejecuta solo así, con `--package`:

```bash
cd skeleton && HF_HUB_OFFLINE=1 python -W ignore run_checks.py --package > run_checks.log 2>&1
```

Resultado esperado: `68/68 checks passed`.

## 13. Definición de terminado de la implementación

Los puntos 1 a 4 se comprueban al terminar cada parte de la sección 7; el resto, al terminar la parte que se indica. Con la parte 1 (commit `7fe0dc180`) quedan cumplidos los puntos 5 a 7, y los puntos 2 y 3 para esa parte (sección 0).

1. Las decisiones de la sección 6 están aplicadas; si alguna parte se aparta de una decisión, está hablado y anotado.
2. Tests de los archivos tocados, de uno en uno y sin `-n`: `pytest skforecast/foundation/tests/tests_foundation_models/test_TimeH2OAdapter.py -x -q` mientras se itera, y al final de cada parte `pytest skforecast/foundation/tests/ -q` y los tests de los llamantes de `FoundationModel.predict`: `pytest skforecast/model_selection/tests/tests_validation/test_backtesting_foundation.py skforecast/model_selection/tests/tests_search/test_bayesian_search_foundation.py -q`. No lanzar la suite completa. Como el cambio toca dtypes de pandas (booleanas, `object`, `category`), los tests de foundation se pasan con pandas 3 y con pandas 2.3.
3. `ruff check` sin errores en los archivos tocados.
4. Skill `verify` en verde antes de cada commit y antes de abrir el PR (lint, tests afectados, AI context y release notes). En las partes 1 y 2 señalará la release note y el contexto de IA pendientes de la parte 3: decirlo.
5. Parte 1 (**cumplido**): el diff de `skforecast/foundation/_adapters.py` solo añade líneas (la clase nueva y su entrada en el registro) y el de `_utils.py`, solo la entrada de `_MODEL_LICENSES`; `TimestralAdapter` no cambia y sus 75 tests siguen en verde.
6. Parte 1 (**cumplido**): `skeleton/run_checks.py --package` en verde (68/68) con el adapter implementado y los pesos reales; `test_contract.py` y `test_smoke.py` de `tools/foundation_compat` con `--backend timeh2o`; `python tools/check_foundation_models_metadata.py` en verde para los dos checkpoints (necesita red). Para un backtesting con cobertura, `backtesting_foundation` no tiene `interval`: pedir `quantiles=[0.1, 0.5, 0.9]`.
7. Parte 1 (**cumplido**, falta anotar la excepción en el PR): D3 repetido a través del adapter sin credenciales: `FoundationModel(...).predict` lanza `GatedRepoError` con los dos checkpoints.
8. Parte 3: release note en `docs/releases/releases.md`, en la sección de la versión en desarrollo (skill `release-note`).
9. Parte 3: AI context sincronizado: fuentes editadas a mano (sección 9), `python tools/ai/generate_ai_context_files.py` y `--check` en verde (skill `ai-context-sync`).
10. Parte 3: los dos notebooks de la sección 9 ejecutados como dice el paso 3.5 de la sección 7 (en GPU), con `python tools/docs/execute_notebooks/execute_notebooks.py --check` en verde, y la versión, la fecha y la metodología junto a los resultados de TimeH2O.
11. Prueba con el backend real en CI: la cuenta de `HF_TOKEN` ha aceptado las condiciones de `h2oai/timeh2o-v1`; `foundation-backends.yml` lanzado a mano sobre la rama, con el resultado en la sección de verificación del PR.
12. Commits y PR a nombre del autor, contra la rama `X.Y.x`.

## 14. Riesgos

- **Licencia.** Solo permite uso no comercial y no productivo: un usuario no puede usar las previsiones para decisiones reales de negocio, ni siquiera internas, aunque no haya ingresos de por medio. Es revocable en cualquier momento (decisión D1). El `LicenseWarning` lo hace visible al cargar, pero no lo impide. Hay que repetirlo en la documentación, porque es fácil leer "non-commercial" y pensar que el uso interno en una empresa está permitido; las otras tres librerías que lo integran no lo dicen (sección 10).
- **Acceso gated.** Primer adapter con `requires_hf_auth=True`: el usuario necesita cuenta en Hugging Face, aceptar las condiciones y un token. El CI necesita que la cuenta de `HF_TOKEN` las acepte, y ejecutar el notebook de la guía, un token también. Sin token, el error es `GatedRepoError`, que nombra el problema pero no dice cómo resolverlo (decisión D3): lo explica la documentación.
- **Python >= 3.12.** skforecast admite 3.11, donde `h2ofm` no se instala. Los tests unitarios no se ven afectados (usan el objeto falso), pero la documentación y el `ImportError` deben decirlo.
- **Backend sin repositorio público del código.** El código (Apache-2.0) solo está en PyPI; `github.com/h2oai/h2ofm` es el repositorio de TabH2O, donde también se reportan los fallos del modelo. Tres versiones en 15 días de octubre, con un valor por defecto que cambió entre versiones menores (`flip_equivariant`), y ninguna desde el 27/10/2026. El check semanal de `tools/foundation_compat` detectaría una rotura de la API, no un cambio de comportamiento.
- **Coste en CPU.** El *ensemble* de parches, activo por defecto, multiplica el coste con historias cortas (100 series de 512 pasos: 93 s frente a 3,7 s sin él, `exp1.log`), y las covariables multiplican además las filas. En backtesting con muchas series hará falta GPU, `patch_ensemble=False` o el checkpoint tiny (sin covariables).
- **Memoria en GPU.** El adapter usa 64 de `batch_size` porque con el valor del backend (256) una GPU de 8 GB se queda sin memoria en casos corrientes (decisión D9; sección 2, GPU). El riesgo queda para quien suba `batch_size` o tenga una GPU más pequeña: en Linux se espera un `OutOfMemoryError`; en Windows la llamada no falla, lo más probable porque el driver de NVIDIA pasa a usar memoria compartida, y se vuelve tan lenta que parece colgada. La documentación debe decirlo. El valor 64 se ha medido en una sola GPU.
- **Benchmarks.** Las cifras de GIFT-Eval son resultados enviados por H2O, no una evaluación independiente; las de fev-bench no las he podido comprobar. Nuestro experimento es un solo dataset, y la mejora con 16.384 de contexto se explica, probablemente, por la estacionalidad anual de `vic_electricity` **[inferido]**.
- **Covariables.** Las pasadas se ignoran (avisa `FoundationModel`); las booleanas van como 0/1 (D8), con lo que pierden la protección de la codificación categórica frente a un indicador que no aparece en el contexto (lo señala el aviso de D15); una covariable con toda la historia a NaN se descarta sin avisar; con covariables futuras, la previsión de los primeros pasos depende de `steps`. Sobre todo, **una covariable futura constante o casi constante en el contexto que cambia en el horizonte dispara los cuantiles altos** (sección 2, Covariables): el aviso (D15) lo hace visible, pero no lo corrige, y solo sale con el contexto exactamente constante. Para lo que queda sin aviso (D15) están la guía y `RangeDriftDetector`.
- **Código repetido entre adapters.** El aviso de covariables planas queda escrito dos veces (Timestral y TimeH2O) y `_validate_predict_kwargs`, cuatro, hasta el PR posterior de unificación (sección 7, Después de este PR). Si ese PR no llega, se queda así: por eso sus candidatos tienen que pasar a `dev/ROADMAP.md` antes de borrar esta carpeta.
- **Contexto entero a NaN.** El backend lo sustituye por ceros y devuelve una previsión en torno a 0 sin avisar. Es un riesgo de todos los adapters con `supports_nan_in_series=True`: la comprobación de `FoundationModel.fit` es anterior al recorte a `context_length` (con `context_length=500` y los últimos 600 valores a NaN, `fit` guarda un contexto entero a NaN sin error ni aviso **[probado]**); el backtesting ya descarta esas ventanas. Propuesta para un issue aparte, no para este PR.
- **MPS no funciona.** En Apple Silicon solo se puede usar la CPU, con el coste anterior. Sin probar en un Mac.
- **Avisos del backend.** Los `UserWarning` de `h2ofm` (covariables ignoradas por el tiny, `context_length` por encima del máximo) apuntan a la línea de `_adapters.py` que llama a `forecast_many`, no al código del usuario (`skip_file_prefixes`) **[inferido]**.
- **Triton en CUDA.** Con Triton instalado, `h2ofm` usa en CUDA un kernel propio para el refinamiento de la escala. Solo se ha probado una previsión (`exp10_triton.log`).

## 15. Fuentes

Consultadas el 05/11/2026 y revisadas el 01/12/2026 (sin cambios en ninguna, salvo donde se indica).

Oficiales:

- Model card de TimeH2O-v1: https://huggingface.co/h2oai/timeh2o-v1 (revisión `1310be7`). `config.json`, `README.md` y `LICENSE` descargados.
- Model card de TimeH2O-v1-tiny: https://huggingface.co/h2oai/timeh2o-v1-tiny (revisión `33e4aa2`).
- Licencia de los pesos: https://huggingface.co/h2oai/timeh2o-v1/blob/main/LICENSE
- Metadatos del Hub (gating, fechas, `license_name`, revisiones, archivos): https://huggingface.co/api/models/h2oai/timeh2o-v1 y https://huggingface.co/api/models/h2oai/timeh2o-v1-tiny
- PyPI: https://pypi.org/project/h2ofm/ (0.42.0, 0.43.0 y 0.43.1; sdists descargados y comparados; código leído de 0.43.1).
- Repositorio de GitHub `h2oai/h2ofm` (repositorio de TabH2O, sin el código de `h2ofm`): https://github.com/h2oai/h2ofm (clonado, commit `da6e042`, que sigue siendo el último); issues: https://github.com/h2oai/h2ofm/issues (ninguno).
- Blog: https://h2o.ai/blog/2026/timeh2o-foundation-models (no leído).
- GIFT-Eval: https://huggingface.co/spaces/Salesforce/GIFT-Eval (`results/TimeH2O-v1`, `results/TimeH2O-v1-tiny`, `results/Timestral-209M`, `results/t0-gamma`, `results/TimesFM-3`, `results/Chronos-2`, `results/Seasonal_Naive`). Sin revisar el 01/12/2026.
- fev-bench: https://huggingface.co/spaces/autogluon/fev-bench (sin los datos de la tabla).
- `huggingface_hub` 2.4.0: `utils/_http.py` y `errors.py` (errores de repositorios gated).

Integraciones de terceros (01/12/2026): sktime, https://github.com/sktime/sktime/pull/11694; TimeCopilot, https://github.com/TimeCopilot/timecopilot/pull/397; foundationforecast, PR #77 (sin comprobar aquí).

skforecast: en noviembre, commits `924ab7f` y `fc7efd0` de `0.27.x`; el 01/12/2026, commit `f8356bb9a` de `0.28.x`.

## 16. Sin hacer o sin probar

Lo que este documento da como no hecho, no probado o no medido, y sigue así después de la parte 2:

- **Parte 3**: revisada (sección 7), sin commit. La versión en la que entra el adapter, sin decidir (sección 1): la release note está en la sección 0.28.0. El primer notebook de la guía no se ha ejecutado entero (sección 7, parte 3). Sin construir el sitio con `mkdocs`.
- **CI**: `foundation-backends.yml` con `timeh2o`, sin ejecutar en GitHub; antes, la cuenta de `HF_TOKEN` tiene que aceptar las condiciones de `h2oai/timeh2o-v1`. Tampoco se ha ejecutado `run.py --adapter timeh2o --level contract`, el comando que propone `verify` (`uv` no está instalado en la máquina).
- **Un token cuya cuenta no ha aceptado las condiciones** (403): sin probar (decisión D3).
- **MPS**: sin probar en un Mac (Apple Silicon).
- **`run_checks.py` con pandas 2.3.3 y el backend real**: sin repetir; solo con pandas 3.1.1.
- **`exp1` a `exp9`**: sin repetir con `0.28.x`.
- **GPU**: una sola, de 8 GB. Sin medir en una mayor, donde 256 podría ser más rápido. El `OutOfMemoryError` que se espera en Linux, sin probar.
- **Triton**: solo una previsión (`exp10_triton.log`), sin comprobar qué camino tomó el código.
- **`RangeDriftDetector`**: que ajustado con todo el histórico no ve el caso del contexto constante está razonado, no probado (decisión D15).
- **fev-bench**: cifras de la model card, sin comprobar.
- **Blog de H2O**: no leído (el 01/12/2026 el servidor cortaba la conexión).
- **Integraciones de terceros**: darts y AutoGluon, sin buscar.
