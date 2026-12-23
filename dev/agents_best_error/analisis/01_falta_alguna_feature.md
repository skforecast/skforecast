# ¿Falta alguna función en skforecast para llegar al mejor error?

Todo está medido el 2026-12-23 con skforecast 0.28.0, sobre los mismos 26 bloques de 672 pasos (n-672*k, k=26..1), reentrenando
en cada uno. MAE en MW. Los 14 días reservados se calcularon al final y no eligieron nada. Código en esta carpeta.

## Respuesta corta

No falta ninguna función para igualar ni para mejorar a los tres agentes. Con API pública:

- LightGBM con media móvil de 28 días y escenarios de temperatura: 251. El mejor agente: 253. Es un empate.
- Chronos-3 small con su contexto por defecto y solo el festivo: 234, sin temperatura y sin entrenar nada.
- La media de los dos: 233. Mejora 20 MW al mejor agente (error estándar 8) y gana en 21 de 26 bloques.

En los 14 días reservados no gana: 233 la mezcla, 223 el agente mcp, 225 alone, 305 Chronos-3 solo. Es una sola ventana.

Sí falta algo que afecta a la adopción: los forecasters de ML rechazan un modelo sin retardos ni ventanas. Dos de los tres modelos
entregados (alone y skills) son exactamente eso, y el tercero (mcp) solo usa un nivel calculado a mano.

## Escalera

| Modelo | Media 26 | Mediana | 14 días reservados | Diferencia con mcp (error estándar) | Bloques ganados a mcp |
|---|---|---|---|---|---|
| Última semana | 364 | 277 | 491 | +111 (27) | 5 |
| Agente skills | 265 | 197 | 266 | +12 (8) | 5 |
| Agente alone | 257 | 188 | 225 | +4 (4) | 11 |
| Agente mcp | 253 | 184 | 223 | 0 | |
| ForecasterDirect, Ridge, 672 pasos | 338 | 274 | 366 | +85 (8) | 1 |
| LightGBM sin retardos (con rodeo) | 263 | 188 | 226 | +10 (6) | 14 |
| LightGBM sin retardos + nivel como exógena (el modelo de mcp) | 253 | 185 | 226 | -1 (1) | 16 |
| LightGBM, retardos [336, 672] | 255 | 182 | 228 | +2 (7) | 11 |
| Lo mismo + nivel | 254 | 180 | 231 | 0 (8) | 9 |
| Lo mismo + nivel + weight_func (vida media un año) | 256 | 181 | 238 | +3 (8) | 8 |
| LightGBM, RollingFeatures de 28 días | 251 | 173 | 235 | -3 (4) | 16 |
| calendar_features en hora local + RollingFeatures + retardos | 262 | 195 | 241 | +8 (8) | 8 |
| 48 Ridge por media hora (con rodeo) | 265 | 192 | 254 | +12 (6) | 8 |
| 48 Ridge + corrección del sesgo reciente | 259 | 193 | 254 | +6 (6) | 11 |
| LightGBM con differentiation=1, solo calendario | 1331 | 647 | 298 | +1078 (369) | 1 |
| Chronos-3 small, contexto 2048, festivo | 267 | 203 | 398 | +14 (19) | 10 |
| Chronos-3 small, contexto 4096, festivo | 269 | 220 | 384 | +15 (19) | 10 |
| Chronos-3 small, contexto 32768 (por defecto), festivo | 234 | 164 | 305 | -20 (13) | 18 |
| Lo mismo + temperatura (camino medio) | 241 | 165 | 269 | -12 (12) | 16 |
| Lo mismo + calendario completo + temperatura | 241 | 170 | 253 | -12 (10) | 16 |
| Chronos-3 base, contexto por defecto, festivo | 234 | 165 | 282 | -20 (13) | 16 |
| Mezcla LightGBM + 48 Ridge | 252 | 179 | 229 | -2 (4) | 16 |
| **Mezcla LightGBM (28 días) + Chronos-3 small (festivo)** | **233** | **168** | **233** | **-20 (8)** | **21** |
| Mezcla modelo de mcp + Chronos-3 | 234 | 169 | 232 | -19 (7) | 20 |
| Mezcla de los tres | 238 | 173 | 229 | -16 (7) | 21 |

Los modelos de LightGBM y Ridge usan temperatura en 22 caminos y la mediana, salvo el de differentiation. Las mezclas son medias simples, sin pesos ajustados.

La cifra anterior de Chronos-3 (269) y de la mezcla (252) usaba context_length=4096. Con el valor por defecto, 234 y 233.

## Ideas de los agentes, una por una

| Idea | ¿Se puede en 0.28? | Líneas de API pública | Dónde se para |
|---|---|---|---|
| Sin retardos | Solo con rodeo | window_features propia constante (5 líneas), o lags=1 y quitar la columna 0 por posición | ValueError en _forecaster_recursive.py:383 y _forecaster_direct.py:576, aunque haya exog o calendar_features |
| Nivel reciente | Sí | RollingFeatures('mean', 1344), o una exógena desplazada 672 | No se para |
| 48 modelos lineales por media hora | Con estimador propio | ForecasterRecursive(PerSlot(Ridge())), 10 líneas | El estimador recibe numpy sin nombres: la columna se indica por posición |
| Escenarios y mediana al predecir | Sí | np.median([f.predict(672, exog=x) for x in caminos], 0) | predict no acepta una lista de exog (TypeError) |
| Escenarios al evaluar | Con estimador propio | backtesting_forecaster(ForecasterRecursive(MedianOfScenarios(lgbm))) , 8 líneas: 256 | backtesting_forecaster acepta una sola exog |
| Festivo y víspera | Sí | exog | CalendarFeatures no tiene festivos (FE-06 del roadmap) |
| Distancia a Navidad | A mano | exog | calculate_distance_from_holiday mide a cualquier festivo y en minutos con datos de media hora |
| Hora local | Sí | y.tz_convert('Australia/Melbourne') + calendar_features | No se para |
| Corrección del sesgo reciente | A mano | create_train_X_y + estimator.predict, 2 líneas | predict no la tiene |
| Mezcla de dos modelos ML | Sí | VotingRegressor como estimador | Elegir columnas por nombre dentro del estimador falla (ValueError) |
| Mezcla ML + foundation | A mano | media de pred de backtesting_forecaster y backtesting_foundation | No hay función; son 2 llamadas y una media |
| Objetivo huber o MAE | Sí | parámetros de LGBMRegressor | No se para |
| Pesos por antigüedad | Sí | weight_func | No mejora aquí |

Comprobación de equivalencia: el modelo de mcp rehecho en skforecast da 253 frente a 253 en los 26 bloques.

## Qué cuesta error y qué cuesta solo líneas

Cuesta error, pero no es una función que falte, es configuración:

- Recortar el contexto de Chronos-3: 35 MW (269 contra 234). El primer ejemplo de skills/foundation-forecasting/SKILL.md:92
  pone context_length=2048 y la búsqueda (línea 278) llega solo a 4096. El valor por defecto es 32768.
- TimeSeriesFold(refit=True) con fixed_train_size=True, su valor por defecto: 16 MW (291 contra 275, medido antes, no por mí).
- No usar la historia reciente: LightGBM sin retardos 263, con la media de 28 días 251.

Cuesta solo líneas, 0 MW:

- El modelo sin retardos, los escenarios, la mezcla, el estimador por grupos y la corrección del sesgo.

No mejora en este problema: ForecasterDirect con Ridge, differentiation=1, weight_func, más variables en Chronos-3, Chronos-3 base.
ForecasterDirect con LightGBM no es viable: unos 117 minutos por bloque, extrapolados de 2 pasos con la máquina cargada.

## Límites

- Una serie y un tipo de horizonte. Unas 20 configuraciones comparadas en los mismos 26 bloques: el mejor número es algo optimista.
- El contexto largo puede servir aquí porque cubre casi dos años. En series cortas no cambia nada.
- La serie es pública: no se puede descartar que el modelo preentrenado la haya visto. No lo he comprobado.
- Los 14 días reservados no confirman la ventaja de la mezcla.
- El calendario propio de skforecast (262) lleva retardos y menos variables que el de 251. No he separado las causas.

## Ficheros

lib.py (datos y folds), agents.py (modelos de los agentes), sk.py, g1.py y g2.py (skforecast), g3.py (escenarios en
backtesting_forecaster), chr_g.py (Chronos-3), api.py (backtesting_foundation), probe1.py y probe2.py (límites de la API), blend.py (tabla).
