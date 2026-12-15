# FOUND-timesfm25-user-compile

Detalle de la fila FOUND-timesfm25-user-compile de [`dev/ROADMAP.md`](../ROADMAP.md)
(sección 3). La prioridad, lo que requiere y el orden están en la fila. Este fichero se
borra con la PR que cierre la fila.

## Estado vigente (2026-12-15)

- **Qué es**: con TimesFM 2.5, que el adaptador compile su propia copia del modelo cuando
  el usuario lo pasa en `model` ya compilado con una configuración distinta de la que pide
  el adaptador (`context_length`, `forecast_config_kwargs`). La prioridad P3 es una
  propuesta, por valorar.
- **Qué pasa hoy**: `TimesFM25Adapter._ensure_compiled` usa el modelo tal como está cuando
  `_recompile_pending` es `False`, el modelo tiene `forecast_config` y `steps` no supera su
  `max_horizon`. Un adaptador nuevo empieza con `_recompile_pending=False`, así que la
  compilación del usuario se usa aunque `context_length` del adaptador sea otro. Solo un
  `set_params` posterior de `context_length`, `max_horizon` o `forecast_config_kwargs`
  hace que el adaptador compile su copia.
- **A quién afecta**: a todo lo que crea un adaptador nuevo a partir del modelo del
  usuario.
  - Los clones (`ForecasterFoundation`, `deepcopy_forecaster`, las búsquedas), desde #1601.
  - `set_model` después de cargar un forecaster guardado, desde #1612. Recorrido: modelo
    compilado por el usuario con contexto 512, `set_params(context_length=64)`, `predict`
    (el adaptador compila su copia con contexto 64), guardar, cargar y `set_model(modelo)`.
    El siguiente `predict` usa la compilación del usuario (512), aunque `context_length`
    sigue valiendo 64. Lo fija
    `test_set_model_timesfm25_starts_from_the_compilation_of_the_model_passed`, con el
    modelo falso de los tests; con pesos reales está sin comprobar.
- **Documentado**: `skills/foundation-forecasting/references/adapter-timesfm25.md` dice que
  un clon y `set_model` parten del modelo tal como se pasa, y recomienda pasar el modelo
  sin compilar para fijar o buscar esos parámetros.
- **Propuesta, por valorar**: que `_ensure_compiled` compare `forecast_config` del modelo
  con lo que pide el adaptador y, si no coincide, compile su copia. Sin estudiar: qué
  campos de `forecast_config` se comparan y cuánto cuesta la compilación de más.

## Registro

- 2026-12-15: encontrado al revisar el plan de #1612. Joaquín decidió no cambiar la
  compilación en esa PR y abrir esta fila.
