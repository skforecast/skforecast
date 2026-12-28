# FOUND-timesfm25-user-compile

Detalle de la fila FOUND-timesfm25-user-compile de [`dev/ROADMAP.md`](../ROADMAP.md)
(sección 3). La prioridad, lo que requiere y el orden están en la fila. Este fichero se
borra con la PR que cierre la fila.

## Estado vigente (2026-12-28)

- **Qué es**: con TimesFM 2.5, que el adaptador compile su propia copia del modelo cuando
  el usuario lo pasa en `model` ya compilado con una configuración distinta de la que pide
  el adaptador (`context_length`, `forecast_config_kwargs`).
- **Decidido por Joaquín el 2026-12-28**: el adaptador no reutiliza nunca la compilación del
  usuario. En el primer `predict` compila su copia con sus propios parámetros, así que no
  hay que elegir qué campos de `forecast_config` se comparan. Se hace dentro de
  FOUND-plan-04 y sustituye a su aviso TV-3. Cambia las predicciones de quien pase un modelo
  compilado con otra configuración: línea en "Before upgrading". Cambian con él el test
  `test_set_model_timesfm25_starts_from_the_compilation_of_the_model_passed` y el párrafo de
  `adapter-timesfm25.md`.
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
- **Condición antes de implementarlo**: medir cuánto cuesta compilar la copia cuando el
  usuario cargó el modelo con `torch_compile=True`, y comprobar con pesos reales que, con la
  misma configuración, las predicciones coinciden. En la medición de #1597 (recogida en
  `FOUND-gc-before-load.md`), recompilar el mismo modelo tarda unos 0 ms y da predicciones
  idénticas bit a bit; con `torch_compile=True` está sin medir. Si ese coste es alto, la
  alternativa es comparar `forecast_config` con lo que pide el adaptador y compilar solo
  cuando difiere.

## Registro

- 2026-12-15: encontrado al revisar el plan de #1612. Joaquín decidió no cambiar la
  compilación en esa PR y abrir esta fila.
- 2026-12-28: Joaquín decidió que el adaptador compile siempre su copia, dentro de
  FOUND-plan-04 (ver "Estado vigente").
