# Qué error obtiene hoy quien sigue nuestro material al pie de la letra

Medido el 2026-12-23 en el Mac, skforecast 0.28.0, skforecast-ai 0.7.0 en desarrollo (commit 3355796).
Problema `energy_demand`, 26 folds de 672 pasos (17.472 predicciones), MAE en MW. "ult8" es la media de los 8 últimos folds.
Salvo que se diga otra cosa, se reentrena en cada fold con todos los datos anteriores.

## 1. Resumen

- El suelo depende de qué fila del material se siga. Chronos-3 tal cual, sin variables: 248. LightGBM de la misma skill: 595.
- Chronos-3 con su contexto por defecto (32.768) y la columna de festivos da 234. Es menos que los 252 que teníamos como mejor resultado.
- El 269 de Chronos-3 que manejábamos venía de limitarlo a `context_length=4096` (chr.py y references.py:180).
- El plan de skforecast-ai con LightGBM da 373, igual que repetir la semana pasada (364) dentro del ruido.
- Su `compare` por defecto sí acierta: elige Chronos-3. Pero su baseline repite el día anterior, y hace parecer bueno a un LightGBM que empata con la semana pasada.
- Con la temperatura en el fichero, su backtest anuncia 226 porque usa la temperatura futura observada. No lo avisa como fuga.

## 2. Lo literal (parte a)

| Receta | media | mediana | ult8 | frente a la semana (364) |
|:--|--:|--:|--:|--:|
| Repetir el día anterior (offset 48, la "season" diaria de la skill) | 525 | 399 | 373 | +161 |
| Repetir la semana (offset 336) | 364 | 277 | 252 | 0 |
| choosing-a-forecaster, LightGBM, lags horarios copiados [1,2,3,24,48,168] | 728 | 651 | 551 | +364 |
| Lo mismo con los lags pasados a media hora [1,2,3,48,96,336] | 595 | 530 | 418 | +231 |
| Lo mismo con festivo | 607 | 557 | 430 | +243 |
| forecasting-single-series, RandomForest, lags=24, ventana 24, refit=False | 689 | 648 | 601 | +325 |
| Lo mismo con LightGBM | 648 | 593 | 644 | +284 |
| Lo mismo con LightGBM, lags=48 y ventana 48 | 572 | 415 | 387 | +208 |
| choosing-a-forecaster, Chronos-3 por defecto, sin variables | 248 | 196 | 162 | -116 |
| Chronos-3 por defecto con festivo | 234 | 164 | 155 | -130 |

El 248 se repite con `backtesting_foundation` (247,8).
La skill no tiene fila para datos de menos de una hora. En el selector son "Other", con los ajustes diarios y una nota para editarlos (finder.py:137 y 755).
El script completo de forecasting-single-series no lleva calendario ni un lag semanal.

### Contexto de Chronos-3 (sin variables)

| context_length | 512 | 2048 | 4096 | 8192 | 16384 | 32768 (defecto) |
|:--|--:|--:|--:|--:|--:|--:|
| MAE | 294 | 271 | 275 | 269 | 255 | 248 |

Un año son 17.520 medias horas. Supongo que la mejora final viene de ver el año anterior; no lo he comprobado.
Nuestros ejemplos lo recortan: foundation-forecasting/SKILL.md:92 usa 2048, su búsqueda (línea 278) solo prueba hasta 4096,
adapters-common.md:17 y llms-base.txt:492 usan 2048, y la guía de foundation usa 500 en varias celdas.

### Frente al mejor anterior (mezcla de 252), por folds, intervalo del 90 % por bootstrap

| Modelo | media | diferencia | folds ganados |
|:--|--:|:--|--:|
| Chronos-3 por defecto | 248 | -5 [-20, 13] | 13/26 |
| Chronos-3 por defecto y festivo | 234 | -18 [-31, -8] | 17/26 |
| LightGBM con temperatura y Chronos-3 por defecto, media | 246 | -7 [-14, 1] | 16/26 |
| LightGBM con temperatura y Chronos-3 con festivo, media | 241 | -12 [-21, -3] | 17/26 |

El 248 empata con el 252. El 234 sí es menor. Mezclar con LightGBM ya no mejora al Chronos-3 con festivo.
En los 14 días finales Chronos-3 da 404 sin variables y 305 con festivo; la semana pasada, 491; los agentes, entre 223 y 266.
Es una sola ventana, con Navidad, pero ahí los agentes ganan.
Límite: vic_electricity es público y Chronos-3 pudo verlo al entrenarse. No lo he comprobado.

## 3. skforecast-ai (parte b)

Se importa bien desde su carpeta. Camino: `profile`, `plan(steps=672)`, `create_cv`, `backtest`, `compare`, `forecast`.

Lo que decide para este problema:

- `ForecasterRecursive` con LightGBM por defecto.
- Lags [1, 2, 3, 4, 14, 16, 20, 33 a 36, 39, 40, 42, 47 a 50, 97, 98]. Ninguno semanal.
- Ventanas de 3, 48 y 144. Calendario `hour, minute, day_of_week, weekend`, calculado en UTC.
- CV: 70 % inicial (hasta 2014-01-26), sin reentrenar, 24 folds, el último de 111 pasos.
- `warnings` vacío en el perfil y en el plan. Nada sobre la zona horaria, el horizonte de 14 días ni la semana ausente.

| Camino | su CV por defecto (24 folds) | 26 folds, refit creciente | 14 días finales |
|:--|--:|--:|--:|
| Sin exógenas, LightGBM | 313 | 373 | 542 |
| Con temperatura y festivo (fuga) | 226 | 327 | bloqueado |
| Solo festivo | 288 | 385 | bloqueado sin `exog` futura |
| `compare`: Chronos-3 | 206 | 248 | 404 |
| `compare`: baseline diario | 694 | 525 | no medido |
| Semana pasada, mismos puntos | 313 | 364 | 491 |

Las dos columnas de la izquierda no son comparables entre sí: la CV por defecto empieza después de los primeros folds de 2014, que son de los más difíciles.

Avisos y bloqueos vistos:

- `forecast` con exógenas: `InvalidInputError`, pide los valores futuros. Correcto.
- `compare`: `LongTrainingWarning`, deja fuera `ForecasterDirect` (672 ajustes). Correcto.
- Fuga de la temperatura: ningún aviso en la API de Python. El MCP tiene `FutureExogNotice` (server.py:411), que habla de lo que necesita `forecast`, no de que el error del backtest sea optimista.
- La explicación dice que los dos modelos baten al baseline. Es cierto contra el día (694). Contra la semana, LightGBM empata (312,8 frente a 313).

Causas en el código:

- `_seasonal_cycles` devuelve solo los dos ciclos más cortos (`seasons[:2]`, autoregressive.py). Con 30min son la hora y el día, así que la semana desaparece: la PACF llega a 144 lags. Con datos horarios sí entra (día y semana).
- `FREQUENCY_TO_SEASONAL_PERIOD` da 48 al baseline para 30min. `subhourly_periods.py` comparó la hora con el día, a horizontes de una hora y un día. No midió la semana ni horizontes largos.
- `OBS_PER_YEAR` (calendar.py:44) cuenta minutos para todo lo que acaba en "min". Con 30min exige 1.051.200 filas, 60 años, para añadir `month`. Con 2h exige cuatro años. Comprobado llamando a `select_calendar_features`. Es un fallo, pero arreglarlo solo no mejora aquí la media (véase la sección 4).

## 4. Qué explica la distancia

Un cambio cada vez. La diferencia es contra su punto de partida, con el intervalo del 90 %.

| Cambio | media | diferencia | folds |
|:--|--:|:--|--:|
| Script de la skill | 595 | | |
| más calendario en UTC | 380 | -215 [-281, -153] | 23/26 |
| solo lags [336, 672], sin calendario | 338 | -256 [-312, -203] | 26/26 |
| Plan de skforecast-ai | 373 | | |
| más lags 336 y 672 | 371 | -2 [-40, 35] | 11/26 |
| hora local | 502 | +129 [-1, 316] | 11/26 |
| más `month` | 460 | +86 [-25, 279] | 17/26 |
| más `day_of_year` | 417 | +44 [-24, 159] | 15/26 |
| LightGBM de 600 árboles con MAE | 357 | -16 [-82, 33] | 15/26 |
| solo lags [336, 672], con ventanas | 378 | +5 [-65, 60] | 9/26 |
| solo lags [336, 672], sin ventanas | 324 | -49 [-114, 1] | 15/26 |

Receta desde lags [336, 672] sin ventanas:

| Paso | media | mediana | ult8 |
|:--|--:|--:|--:|
| Calendario local | 320 | 250 | 233 |
| más festivo | 313 | 249 | 239 |
| más `day_of_year` | 290 | 205 | 177 |
| lo mismo en UTC | 302 | 206 | 187 |
| 600 árboles con MAE | 278 | 195 | 168 |

Lectura:

- Los lags cortos son lo que más pesa en la skill. A 672 pasos el modelo se alimenta casi solo de sus propias predicciones.
- El plan de skforecast-ai es inestable: un fold llega a 1.687. Mientras tenga lags cortos y ventanas, añadirle variables buenas sube la media, aunque `month` y `day_of_year` ganen más de la mitad de los folds.
- La hora local vale 12 MW [5, 21] cuando la receta ya es estable. No explica la distancia.
- LightGBM bien puesto con lo que trae skforecast llega a 278 sin temperatura. No alcanza a Chronos-3.

## 5. Defectos de TimeSeriesFold (parte c)

La firma tiene `refit=False` y `fixed_train_size=True`.

| Forecaster | refit=False (defecto) | refit=True, tamaño fijo (defecto) | refit=True, creciente |
|:--|--:|--:|--:|
| Script de la skill | 620 | 603 | 595 |
| Plan de skforecast-ai | 358 | 398 | 373 |
| Receta (lags semanales, calendario local, festivo, `day_of_year`) | 298 | 299 | 290 |

- El tamaño fijo es peor que el creciente en los tres: 8, 25 y 9 MW. Con el plan, +25 [5, 44].
- `refit=False` cuesta 8 MW [2, 15] con la receta y es entre 5 y 15 veces más rápido. No es el problema.
- La skill choosing-a-forecaster ya recomienda `refit=True, fixed_train_size=False`.

## 6. Es malo en general o solo aquí

MAE dividido por el de repetir la semana. Sin exógenas, refit creciente. bike y ETT: 16 folds; Madrid: 6.

| Receta | bike, h, 336 | ETTm1 HUFL, 15min, 672 | ETTm2 OT, 15min, 672 | metro Madrid, D, 56 |
|:--|--:|--:|--:|--:|
| Repetir el día | 1,47 | 0,91 | 1,01 | igual a la semana |
| LightGBM de la skill | 1,55 | 1,24 | 0,99 | 1,35 |
| LightGBM de la skill con calendario | 1,01 | 0,90 | 1,70 | 1,35 |
| Plan de skforecast-ai | 0,92 | 1,01 | 1,21 | 1,12 |
| Lags de una y dos semanas | 0,94 | 0,85 | 0,88 | 1,13 |
| Lags de una y dos semanas y calendario | 0,93 | 0,82 | 0,86 | 0,65 |
| Chronos-3 por defecto | 0,73 | 0,72 | 0,72 | 0,30 |
| Chronos-3 con contexto 4096 | 0,78 | 0,74 | 0,78 | no aplica |

- Los lags cortos son malos con horizonte largo en general, no solo aquí.
- Lags semanales y calendario batieron a la semana en las 4 series y en el problema (324, 0,89).
- Chronos-3 por defecto fue el mejor en las 4. El contexto por defecto ganó a 4096 en las 3 series donde se puede comparar.
- `refit` y tamaño fijo: con lags semanales, los tres modos difieren como mucho 0,05 en cada serie. El tamaño fijo no perjudica en estas series con esa receta; con el plan perjudica en 3 de 4.

### Desde qué horizonte

Últimos 84 días, plan / plan con lags semanales añadidos / lags semanales y calendario, relativo a la semana.

| Serie | 1 día | 3 días | 7 días | 14 días |
|:--|:--|:--|:--|:--|
| vic (UTC) | 0,72 / 0,76 / 0,96 | 0,92 / 0,85 / 0,96 | 1,02 / 0,94 / 0,96 | 0,86 / 1,01 / 0,92 |
| bike | 0,70 / 0,74 / 0,83 | 0,77 / 0,81 / 0,83 | 0,84 / 0,85 / 0,83 | 0,89 / 0,89 / 0,86 |
| ETTm1 | 0,85 / 0,83 / 0,83 | 0,95 / 0,88 / 0,82 | 1,00 / 0,93 / 0,83 | 1,03 / 0,97 / 0,86 |
| ETTm2 | 0,65 / 0,63 / 0,90 | 0,94 / 0,95 / 0,91 | 1,31 / 1,12 / 0,90 | 1,58 / 1,43 / 0,98 |

A un día gana el plan en 3 de 4. A 7 días gana la receta semanal en las 4 (en bike por 0,01). A 14 días, en 3 de 4.
Por eso no propongo cambiar los lags siempre: propongo añadir un candidato a `compare` cuando el horizonte es largo.

## 7. No comprobado

- Si Chronos-3 vio estos datasets al entrenarse. Todos son públicos.
- Chronos-3 con todo el calendario y el contexto por defecto, y con la temperatura como `past_only_exog`.
- El camino por el servidor MCP: usé la API de Python y leí el código del servidor.
- Si un agente que lea la skill corregida la sigue.
- Tamaños mayores de Chronos-3 y otros modelos fundacionales.
- El tiempo de Chronos-3 en máquinas sin GPU: aquí tardó de 48 a 169 s para 26 folds sin variables, y unos 250 s con festivo, con la máquina compartida.

## 8. Ficheros

base.py (datos y folds), a_literal.py, a_chr.py, a_chr2.py, a_chr3.py, a_chr4.py (parte a), b_ai.py, b_compare.py (parte b),
d_decomp.py (partes c y descomposición), e_other.py, e_chr.py (otras series), f_horizon.py (horizontes). ai_script.py es el script que genera skforecast-ai.
Los CSV de dl/ se bajaron con curl porque `fetch_dataset` falló con el error de certificado.
