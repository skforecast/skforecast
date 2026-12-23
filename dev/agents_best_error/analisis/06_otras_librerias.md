# Qué ofrecen las alternativas y qué dice la evidencia pública (2026-12-23)

Marcas: [V] fuente que vende o mantiene lo que mide; [I] independiente; [G] repositorio personal sin revisión; [M] medido aquí.
Los PDF de arXiv se han leído en su texto, salvo donde se dice "resumen" (página leída por un modelo pequeño).

## 1. Conclusión

- No he encontrado en las alternativas una función de modelado que falte en skforecast y explique un error mejor (leído, no
  medido: no se ha ejecutado ninguna). Lo que tienen AutoGluon y las entradas que
  encabezan EnergyBench es otra cosa: **no eligen un ganador, combinan familias distintas** (árboles, estadísticos y foundation).
- En nuestro problema se confirma [M]: media simple de LightGBM y Chronos-3, 252; el mejor solo, 268; elegir en cada fold el
  modelo con menor error en los folds anteriores, 282; aprender el peso en los folds anteriores, 262.
- La forma de dar el calendario a Chronos importa: una columna con la media del objetivo por hora y día de la semana (festivo
  como domingo) baja Chronos-3 de 269 a 261 y los festivos de 460 a 322. Con LightGBM, 247 [M].
- El material para agentes de la competencia es débil. skforecast ya tiene más que casi todos. El MCP no es un canal de
  adopción hoy: unas 300 a 340 descargas al mes para `skforecast-ai-mcp` y `sktime-mcp`, frente a 97.874 de `skforecast`.

## 2. Alternativa por alternativa

Descargas del último mes en pypistats.org (incluyen espejos y CI: solo sirven como orden de magnitud).

| Librería | Descargas | Material para agentes | Una llamada que da una predicción fuerte | Covariables de futuro desconocido |
|---|---|---|---|---|
| AutoGluon-TS 1.6.4 | 98.376 | `AGENTS.md` y `CLAUDE.md` para contribuir. No encontré skill ni MCP oficial; hay un MCP de terceros | Sí, la más clara: `TimeSeriesPredictor.fit(presets=...)` | Toda columna no declarada en `known_covariates_names` es `past_covariate` |
| statsforecast 2.1.1 | 2.071.413 | `llms.txt` común (nixtlaverse). Sin skill ni MCP en el repo | `AutoARIMA`, `AutoETS`... por separado | No vi página que lo trate |
| mlforecast 1.1.0 | 407.613 | `llms.txt` común | `AutoMLForecast` (búsqueda, no conjunto) | No vi página que lo trate |
| neuralforecast 3.4.1 | 202.333 | `llms.txt` común | Modelos `Auto*` | `hist_exog_list` y `futr_exog_list` separadas (conocimiento previo, no comprobado) |
| TimeGPT (`nixtla`) | no medido | `agents.md`, OpenAPI, `llms.txt`. Un directorio de terceros lista un MCP de documentación; no confirmado en Nixtla. Los skills y MCP de TimeGPT son de terceros | Sí, API de pago | no comprobado |
| sktime 1.3.0 | 709.149 | Un skill de usuario (repo `sktime/skills`, 11 referencias), skills de contribución en el repo y `sktime-mcp` | No. Registro de estimadores, el agente elige | no comprobado |
| Darts 0.48.1 | 202.657 | `AGENTS.md` solo para contribuir | No. Tiene conjuntos y modelos foundation, sin preset | `past_covariates` y `future_covariates` separadas (conocimiento previo) |
| Prophet 1.6.0 | 3.648.010 | Nada en la raíz del repo | Sí, `fit` y `predict`, pero es un solo modelo | Los regresores necesitan futuro (conocimiento previo) |
| GluonTS 0.17.0 | 338.820 | Nada en la raíz del repo | No | no comprobado |
| TimesFM | 839.618 | `AGENTS.md` y `timesfm-forecasting/SKILL.md` en el repo de Google | Un modelo | no comprobado |
| TimeCopilot 0.0.43 | 1.544 | Es un agente | Mediana de Chronos-2, TimesFM y TiRex | no comprobado |

### AutoGluon-TimeSeries, la referencia real

- `medium_quality` ajusta SeasonalNaive, ETS, Theta, RecursiveTabular, DirectTabular, Chronos-2 small y Toto-2 4m.
  `high_quality` y `best_quality` añaden AutoETS, DeepAR, TFT, Chronos-2 y Chronos-2 small ajustado; `best_quality` usa más
  ventanas de validación. Fuente [V]: los ficheros `predictor_presets.py` y `hyperparameter_presets.py` de la rama `master`
  (https://github.com/autogluon/autogluon/tree/master/timeseries/src/autogluon/timeseries/configs).
- Siempre ajusta un `WeightedEnsemble` encima (https://auto.gluon.ai/stable/tutorials/timeseries/forecasting-indepth.html) [V].
- Quitar el conjunto es lo que más daña: rango medio de 2,08 a 3,52 y error reescalado de 0,073 a 0,177 en 29 datasets
  (https://arxiv.org/pdf/2308.05566, tabla 5) [V]. Quitar los modelos profundos: 0,124. Quitar los tabulares: 0,085.
- Limita: por defecto valida con una sola ventana, la última. No resuelve el caso de la temperatura desconocida: la deja como
  covariable pasada. En nuestro problema el agente tendría que hacer lo mismo que ahora.

### sktime y su MCP

- El MCP expone el registro: descubrir, describir, instanciar, ejecutar, `evaluate`, `export_code`
  (https://github.com/sktime/sktime-mcp) [V]. 31 estrellas y 340 descargas al mes. No encontré medidas de que mejore el error.
- El skill (https://github.com/sktime/skills) explica la API, los benchmarks y las dependencias. En la referencia de
  forecasting pide comparar los foundation con el naive estacional. No recomienda un camino corto ni una combinación.

### Prophet

- Es el más descargado de la tabla y aparece como opción conocida, pero no encontré un benchmark independiente reciente donde
  gane. La crítica citada es de Hyndman, vía un blog (https://androsaba.github.io/blog/2024/forecasting_benchmarks_practice).

## 3. Evidencia que puede cambiar decisiones

### 3.1 Conjuntos de árbol y foundation: a favor

- **EnergyBench** [I], en vivo, seis zonas europeas, 15 minutos, un día vista (https://arxiv.org/pdf/2611.07784v1). La mediana
  de cinco foundation con covariables más un LightGBM encabeza la tabla (Elo 1259); la de los cinco sin LightGBM es segunda
  (1223). En los mismos días, 0,240 y 0,247 de error relativo contra 0,251 del mejor modelo solo. Los miembros se fijaron por
  una regla, no por su error. Los autores avisan: 14 días son pocos para ordenarlos con seguridad.
- **Demanda de Alemania** [G]: LightGBM 2,99 %, Chronos-2 3,01 %, media simple 2,70 % en 12 meses. En los nueve meses del otro
  periodo gana Chronos-2 solo, 2,46 contra 2,55 % (https://github.com/hfthefeitong-dev/germany-load-forecast).
- **Metales** [I]: la media simple con foundation gana en muchos casos (https://link.springer.com/article/10.1007/s13563-026-00661-8, solo el resumen del buscador).
- **Aquí** [M]: LightGBM con temperatura 268, Chronos-3 small 269, media 252; diferencia -15,7 con error estándar 9,2, 16 de 26 folds.
  Es coherente con lo publicado, pero no es concluyente con un solo dataset.
- Esto cumple la condición con la que se descartó en 0.27.0 ("podría reevaluarse con ML + foundation").

### 3.2 Media simple o pesos

La evidencia pública está dividida, y la razón es cuántos modelos y cuántas ventanas hay:

| Fuente | Resultado |
|---|---|
| Conjuntos en varias capas, 50 datasets, 11 modelos, 5 ventanas [V, equipo de AutoGluon] https://arxiv.org/pdf/2511.15350 | En MASE, contra la mediana (1,000): selección codiciosa 0,975, varias capas 0,954, **elegir un modelo 1,026** |
| Carteras de modelos preentrenados, ICLR 2026 [V] https://arxiv.org/pdf/2510.06419 | La media simple pierde claramente (+0,24 de MASE) cuando los miembros son especialistas de otros dominios |
| EnergyBench [I] | Mediana con miembros fijos gana a cada uno de sus miembros |
| Aquí, dos modelos y 26 folds [M] | Media 252; peso aprendido con el pasado 262; con el último fold 255; elegir por el último fold 256, por todos 282; mejor peso a posteriori 0,5 |

Lectura: con dos o tres modelos buenos y pocos folds, media simple. Los pesos compensan con muchos modelos desiguales, que no
es el caso de un agente con 20 minutos. Meter un miembro malo estropea la media: con Ridge (342) sube a 263 [M].

### 3.3 Modelos zero-shot con covariables

- En EnergyBench las covariables quitan entre 37 y 51 % del error, pero casi todo en viento y sol. En demanda Chronos-2 pasa de
  0,667 a 0,637 y TimesFM 3 no cambia. Para demanda, el tiempo no es lo que separa a los modelos.
- FETS [I] (https://arxiv.org/html/2604.22328): en 54 series de energía, Chronos-2 con covariables 0,472 de NRMSE mediano, XGBoost
  alrededor de 0,61. Horizontes de 1 a 3 días. Ajustarlo lo empeoró (0,599).
- En contra, a 30, 60 y 90 días [I] (https://arxiv.org/html/2609.06656): Chronos-2 sin ajustar, 6,71 / 10,61 / 15,78 % de MAPE en ISO New
  England; el Transformer entrenado, 4,13 / 5,06 / 5,50. **El zero-shot se queda atrás al alargar el horizonte.** Nuestro caso
  (14 días) está en medio.
- En TransnetBW [I] (https://arxiv.org/html/2607.15705v1) Chronos-2 falla en festivos y puentes, como el nuestro.
- Chronos-3 [V] dice ganar a Chronos-2 (52,6 small contra 47,3 en fev-bench). Las cifras son de Amazon
  (https://www.marktechpost.com/2026/12/05/amazon-chronos-3-time-series-foundation-model/). No encontré medida independiente.

### 3.4 Cómo dar el calendario a un foundation

- Un estudio del KIT [I] (https://arxiv.org/pdf/2610.13676) compara siete formas en cuatro modelos y nueve datasets. Para Chronos-2: sin
  covariables 0,690 de MASE, enteros con marca de festivo 0,676, one-hot 0,710 (peor que nada), media del objetivo por hora y día
  de la semana con festivo como domingo 0,645. En festivos: 2,23, 1,56, 2,02 y 1,25.
- No probaron Chronos-3. Aquí sí [M], Chronos-3 small, contexto 4096, 26 folds, `enc.py` y `pair.py`:

| Entrada | MAE | Festivos | Resto | Media con LightGBM |
|---|---|---|---|---|
| Sin covariables | 275 | 646 | 265 | 254 |
| Ocho columnas de calendario (las del agente) | 269 | 460 | 264 | 252 |
| Una columna: media del objetivo, festivo como domingo | **261** | **322** | 259 | **247** |
| Dos columnas: hora y día, hora y festivo | 263 | 405 | 259 | 248 |
| La primera más temperatura estimada | 261 | 250 | 261 | 253 |

- Diferencia de la columna única contra el calendario: -8,2 con error estándar 5,0, 14 de 26 folds. En la media con LightGBM: -4,8
  con error estándar 2,0, 17 de 26. Los festivos son el 2,7 % de los instantes. Es indicio, no prueba.
- Es una receta de cinco líneas, sin API nueva. Hay que calcular la media solo con datos anteriores al origen de cada fold.

### 3.5 Directo o recursivo a horizonte largo

- No hay ganador general. La teoría dice que depende de los datos y de lo no lineal que sea el modelo (https://arxiv.org/pdf/2511.11461) [I].
- Lluvia [I] (https://journals.plos.org/plosone/article?id=10.1371%2Fjournal.pone.0363219): CatBoost directo 38 mm, recursivo 49.
  Directo, por bloques y salida múltiple no se diferencian entre sí. Es otro dominio y horizontes de 3 pasos.
- AutoGluon no elige: ajusta `RecursiveTabular` y `DirectTabular` y los combina [V].
- Aquí la escalera del brief ya dio la respuesta barata: con lags [336, 672] solo la segunda semana realimenta predicciones, y se gana
  7 MW frente a los lags cortos. 672 modelos de `ForecasterDirect` no se justifican con esta evidencia.

### 3.6 Caminos de temperatura

- Xie y Hong [I] (https://blog.drhongtao.com/2016/07/temperature-scenario-generation-for-probabilistic-load-forecasting.html, solo resumen):
  usar años anteriores y desplazar fechas es práctica establecida. Desplazar compensa tener pocos años, pero la mejora se
  agota y acaba siendo negativa al aumentar los días. El bootstrap no mejora al método de fecha fija.
- Los agentes hicieron justo eso sin ayuda (2 años por 11 desplazamientos). Respalda la receta como guía o skill.
- No encontré una fuente que mida la mediana de las predicciones frente a predecir con la temperatura media.

### 3.7 Cuánto ganan los agentes con herramientas o skills

- **SkillsBench**: +16,6 puntos de tareas resueltas de media con skills escritos por personas. Una auditoría [I] lo deja en 15,3 al quitar
  los casos dudosos, y dice que con tres intentos por condición solo se ven pérdidas de más de 24 a 30 puntos por tarea
  (https://arxiv.org/pdf/2611.33943). **Nuestra sesión única por condición no mide nada fino.**
- **En condiciones reales la mejora casi desaparece** [I] (https://arxiv.org/html/2604.04323v1): 55,4 % con los skills cargados a la fuerza,
  51,2 si elige el agente, 43,5 con skills que distraen, 35,4 sin skills. Solo el 49 % de las sesiones cargó todos los necesarios.
- **Vercel** [V] (https://vercel.com/blog/agents-md-outperforms-skills-in-our-agent-evals): 53 % sin nada, 53 % con skill (no se usó en el 56 % de los
  casos), 79 % con instrucción explícita, 100 % con un índice de 8 KB en `AGENTS.md`. "Debes usar el skill" fue peor que "explora
  primero y luego usa el skill". Un solo marco y proveedor.
- **CastWorld** [I] (https://arxiv.org/pdf/2611.15262): 25 datasets. Su agente con predicciones de cuatro foundation ya calculadas, contexto y
  herramientas logra 0,828 de MASE; Chronos solo, 0,991. TimeCopilot, 1,289, y TimeSeriesScientist, 1,422, quedan **peor que Chronos
  solo**. Los agentes fallan al elegir herramienta y al reconocer cuál de sus versiones es la mejor. El dato propio lo dan los autores.
- **TSFLab** [autores] (https://arxiv.org/pdf/2610.40901): quitar la guía del dominio baja de 12 a 3 tareas de 12. Una librería sola no
  basta: con TFB los agentes completan menos que sin nada, porque sustituyen lo que se les pide.
- **Amplifying** (https://amplifying.ai/research/claude-code-picks/report): Claude Code hace su propia solución en 12 de 20 categorías. No mide
  forecasting. Encaja con lo visto en el piloto: "I'm building my own script".

## 4. Las ideas con mejor evidencia

1. **Media de un modelo entrenado y un foundation como final por defecto** en los skills, en lugar de "elige el de menor error".
   Coste casi nulo.
2. **`compare_forecasters` (FE-05) con una fila de la media** de los candidatos sobre los mismos puntos. Es lo que AutoGluon da y
   skforecast no: una llamada cuyo resultado gana al bucle propio del agente. No hace falta una clase de conjunto.
3. **Receta del calendario para foundation**: una columna con la media del objetivo. Skill primero; ayudante solo si se
   confirma en más datasets.
4. **Contexto pasivo y corto** antes que más skills: un bloque que el usuario copia en su `AGENTS.md`, con el camino completo y la
   respuesta a "la temperatura futura no se conoce".
5. **`compare()` de skforecast-ai con la media** y el script final que la entrega, porque el agente no reconoce solo su mejor versión.

## 5. Lo que no conviene copiar

- **Pesos aprendidos o apilado en capas.** Ganan con 11 modelos y 5 ventanas; aquí pierden contra la media simple.
- **Presets tipo AutoML con redes profundas.** Otro producto, otras dependencias y más tiempo que el del agente.
- **Un MCP que exponga el registro de modelos**, como sktime-mcp. Da más opciones a quien ya falla al elegir.
- **Añadir más skills.** Los que distraen bajan el resultado. Mejor menos y más decisivos.
- **Ajuste fino por defecto.** FETS lo ve peor en 38 de 54 series; ISO New England lo ve mejor a 30 días o más. Chronos-3 no lo admite.
- **Un modelo por paso para 672 pasos**, y **agentes que retocan la predicción con el LLM** (TimeCopilot y similares).

## 6. No comprobado

- `FoundationModel(past_only_exog=[...])`, de skforecast 0.28, con la temperatura observada como covariable solo pasada: es la vía
  directa para el futuro desconocido en Chronos-3 y no se ha medido aquí.
- No se ha ejecutado AutoGluon ni ninguna otra librería sobre `energy_demand` (prohibido instalar). Es la medida que falta: diría
  si hay hueco real de error. Se puede hacer en un entorno aparte o en la nube.
- La codificación del calendario se ha medido aquí en un solo dataset, y Chronos pudo ver estos datos al entrenarse.
- No se han leído enteros: Xie y Hong, el artículo de Springer sobre directo y recursivo (acceso cerrado), Chronos-3 (tarjeta del modelo).
- No se ha comprobado si Nixtla tiene un MCP oficial, ni cómo tratan los demás el futuro desconocido salvo AutoGluon.
- `AutoMLForecast`, Darts, Prophet y GluonTS se describen por su documentación o por conocimiento previo, sin probarlos.
- Versiones de la medida: skforecast 0.28.0, chronos-forecasting 3.0.0, lightgbm 4.7.0, torch 2.15.0, pandas 3.1.2, numpy 2.5.5.
