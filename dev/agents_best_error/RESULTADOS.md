# Resultados de los experimentos

Una entrada por experimento, también los que salieron mal. Errores: media del error absoluto
(MAE) en MW en la demanda eléctrica de Victoria, 26 bloques de 14 días, salvo que se diga otra
cosa. "Relativo" es dividido por el error de repetir la última temporada: menos de 1 es mejor.

Los scripts marcados con `local/` están solo en el Mac de Javier, fuera de git.

## E-01. Qué entrega un agente (2026-12-23)

**Pregunta.** Si le piden un forecast sin nombrar librería, ¿usa skforecast? ¿Acierta?

Una sesión por condición, Sonnet 5.6, tanda `pilot2`:

| | Sin ayuda | Con skills | Con MCP |
|:--|--:|--:|--:|
| Error en los 14 días reservados | 225 | 266 | 223 |
| Error de su modelo en los 26 bloques | 257 | 265 | 253 |
| Error que anunció | 300 | 300 | 300 |
| Entregó skforecast | no | no | no |

- Los tres evitaron la trampa: no usaron la temperatura futura como si la conocieran.
- Con skills y con MCP instalaron skforecast, probaron `ForecasterRecursive` una vez en su
  propio bucle, con menos variables que sus modelos, y lo descartaron.
- El sandbox impedía usar Chronos-3. Está arreglado, así que esta tanda **no sirve de base**.
- La primera tanda, con ventas de 50 productos, se descartó: el problema era fácil y las rutas
  enseñaban la palabra skforecast. En ella, la sesión con MCP sí entregó un forecaster como
  mitad de una mezcla.

**Repetir:** `benchmarks/agent_forecasting/README.md`.

## E-02. La temperatura, que no se conoce a 14 días (2026-12-23)

**Pregunta.** ¿Hace falta una función para entrenar con la temperatura observada y predecir con
una estimada?

| Cómo se usa la temperatura con LightGBM | Error |
|:--|--:|
| No se usa | 275 |
| Se entrena y se predice con la estimada | 283 |
| Se entrena con la observada y se predice con la estimada | 268 |
| Lo mismo, con 22 estimaciones y la mediana | 262 |
| Lo mismo, con lags semanales | 255 |
| Se evalúa con la observada (trampa) | 154 |

- **No hace falta**: se consigue con `backtesting_forecaster(refit=False)`, que da 266.
- La mejora no es estable. Con un solo año anterior y 5 estimaciones no hay ninguna (de 283 a
  286, frente a 284 sin temperatura).
- A Chronos-3 no le aporta nada: 234 con y sin ella.

**Repetir:** `local/lab/est.py`, `local/lab/est2.py`, `local/an/skills/e2.py`.

## E-03. Recortar el contexto de Chronos-3 (2026-12-23)

**Pregunta.** Nuestros ejemplos ponen `context_length=2048` y la búsqueda llega a 4096. El valor
por defecto es 32768. ¿Cuánto cuesta?

| Problema | Relativo con 2048 | Relativo por defecto | Cambio |
|:--|--:|--:|--:|
| Demanda eléctrica | 0,733 | 0,642 | -12,4 % |
| Bicis por horas | 0,715 | 0,650 | -9,2 % |
| Ventas y gasolina | igual | igual | sus series son más cortas |

- **Pasa la regla**: -5,5 % de media, intervalo de -8,1 a -3,2 %. En la demanda son 267 MW con
  2048, 269 con 4096 y 234 por defecto.
- **No gana siempre.** En el benchmark del repositorio, a 24 pasos, mejora 3 casos y empeora
  otros 3, y uno de ellos (ETTm1) un 17 %. No se puede prometer una mejora general: el
  argumento es que el ejemplo no debe recortar sin motivo.
- Con el contexto recortado, tres ideas parecían buenas y no lo eran: mezclar modelos, dar el
  calendario en una sola columna (261 frente a 269; con el valor por defecto, 236 frente a
  234) y elegir siempre por backtesting.
- El valor por defecto tarda más: 117 s frente a 13 s en la demanda, en CPU.

**Repetir:** `python bench.py run chronos chronos_2048` y `python bench.py compare chronos_2048
chronos`.

## E-04. Mezclar LightGBM y Chronos-3 (2026-12-23)

**Pregunta.** ¿La media de los dos es mejor que el mejor de ellos?

| Problema | LightGBM | Chronos-3 | Media | Media frente a Chronos-3 |
|:--|--:|--:|--:|--:|
| Demanda eléctrica | 0,782 | 0,642 | 0,677 | +5,5 % |
| Bicis por horas | 0,871 | 0,650 | 0,734 | +12,9 % |
| Ventas de 50 productos | 0,662 | 0,656 | 0,652 | -0,5 % |
| Gasolina mensual | 1,217 | 0,570 | 0,789 | +38,5 % |

- **No pasa**: +13,2 % de media, intervalo de +9,6 a +17,2 %.
- Con el mejor LightGBM que tenemos para la demanda (251, con temperatura), la media da 233 y
  Chronos-3 solo, 234: un empate.
- La primera medida decía lo contrario (252 frente a 269) por el contexto recortado.
- El LightGBM del banco es uno fijo, sin conocimiento del problema. Esto no dice que un modelo
  entrenado no pueda acercarse.

**Repetir:** `python bench.py compare chronos lgbm+chronos`.

## E-05. ¿Le falta algo a skforecast para hacer lo que hicieron los agentes? (2026-12-23)

**Pregunta.** ¿Se pueden rehacer sus modelos con la API pública? ¿Con el mismo error?

| Idea de un agente | En skforecast 0.28 |
|:--|:--|
| LightGBM sin lags, con el nivel reciente (253) | Mismo error, 253. Hace falta un rodeo: el forecaster exige lags o ventanas |
| 48 regresiones Ridge, una por media hora | Con un estimador propio de 10 líneas |
| 22 temperaturas posibles y la mediana | Una línea al predecir; un estimador propio de 8 líneas para evaluar |
| Hora local, festivos, corrección del sesgo reciente | Sí, sin rodeos o con 2 líneas |

- **No falta ninguna función para igualar su error.** Lo que falta son líneas más cómodas.
- Con lags o una media móvil de 28 días, LightGBM llega a 251 sin ningún rodeo.
- No mejoran: `ForecasterDirect` con Ridge (338), pesos por antigüedad (256), diferenciar (muy
  mal con solo calendario), Chronos-3 base en lugar de small (234, igual).

**Repetir:** `local/an/gap/`. Informe: [analisis/01](analisis/01_falta_alguna_feature.md).

## E-06. Seguir nuestro material al pie de la letra (2026-12-23)

**Pregunta.** ¿Qué error obtiene hoy quien copia nuestras skills o usa el plan de skforecast-ai?

| Material | Error |
|:--|--:|
| `forecasting-single-series`, script completo | 689 |
| `choosing-a-forecaster`, LightGBM, con los lags pasados a media hora | 595 |
| skforecast-ai, plan por defecto sin exógenas | 373 |
| Repetir la última semana | 364 |
| `choosing-a-forecaster`, Chronos-3 sin variables | 248 |

- Lo que más mejora a LightGBM es el calendario. Sin él, los lags cortos dan 688 y los
  semanales 332. Con calendario en hora local y festivos casi da igual: 277 con los cortos, 286
  con cortos y semanales, 280 solo con los semanales.
- El tamaño de entrenamiento fijo, que es el valor por defecto al reentrenar, cuesta entre 8 y
  25 MW frente a usar toda la historia.

**Repetir:** `local/an/floor/`, `local/an/critic/cal.py`. Informe:
[analisis/02](analisis/02_error_de_nuestro_material.md).

## E-07. AutoGluon, como techo (2026-12-23)

**Pregunta.** ¿Llega otra librería a un error mejor que el de skforecast?

AutoGluon 1.6.4, con el calendario local y los festivos como conocidos, y la temperatura solo
hasta la fecha de cada predicción. Entrena 2 veces en los 26 bloques.

| Modelo | Media | Mediana |
|:--|--:|--:|
| **Chronos-3 en skforecast, para comparar** | **234** | **164** |
| Preset medio, su mejor modelo suelto (Chronos-2 small) | 305 | 231 |
| Preset medio, su LightGBM directo | 310 | 239 |
| Preset medio, el conjunto que elige y entrega | 1169 | 238 |
| Preset alto con 3 ventanas de validación, el conjunto que elige y entrega | 272 | 197 |
| Preset alto, su mejor modelo suelto (LightGBM directo) | 290 | 220 |

- **No hay un hueco que estudiar**: su mejor resultado queda 38 MW por encima de Chronos-3 en
  skforecast (intervalo del 90 %: de 23 a 55) y gana en 3 de los 26 bloques. Frente al mejor
  agente (253) y al LightGBM de skforecast (251) la diferencia no es concluyente.
- Su conjunto sí mejora a todos sus modelos sueltos (272 frente a 290), al contrario que la mezcla
  con Chronos-3 de E-04. Tardó 20 minutos por entrenamiento.
- El conjunto del preset medio se dispara porque uno de sus modelos (ETS) diverge en algunos
  bloques. Por eso su mediana es normal y su media no.
- Mide lo que trae la librería, no lo mejor que se puede hacer con ella: usa Chronos-2, no
  Chronos-3, nadie ha ajustado sus variables, y entrena 2 veces y no en cada bloque.

**Repetir:** `autogluon_energy.py`.

## E-08. Leer solo hasta dónde llega skforecast en una sesión (2026-12-23)

`funnel.py`, en `benchmarks/agent_forecasting/`, coincide con la lectura a mano de las 7
sesiones guardadas:

| Etapa | Sesiones terminadas |
|:--|--:|
| Considera skforecast, lo instala y ejecuta un forecaster | 5 de 6 |
| Evalúa con el backtesting de skforecast | 0 de 6 |
| Lo entrega | 1 de 6 |

El primer código con un forecaster aparece entre los minutos 1,6 y 2,4: lo que decide está en lo
primero que lee el agente.

**Repetir:** `python funnel.py pilot pilot2`.

## E-09. El guion para la skill (2026-12-23)

**Pregunta.** El guion de I-06, ¿funciona tal cual está escrito y elige bien?

| Problema | Repetir la semana | LightGBM | Chronos-3 | Elige | Tarda |
|:--|--:|--:|--:|:--|--:|
| Demanda eléctrica (26 bloques) | 364 | 324 | **234** | Chronos-3 | 191 s |
| Bicis, 14 días (13 bloques) | 65,3 | 53,7 | **50,2** | Chronos-3 | 60 s |

El LightGBM del guion es un punto de partida sin ajustar: probando otros lags y otro objetivo
llega a 283 en la demanda. Falta lo importante: si cambia lo que hace un agente.

**Repetir:** `python ideas/check_guion.py energy` y `python ideas/check_guion.py bike`.

## E-10. El motor de skforecast-ai (2026-12-23)

**Pregunta.** Si el agente se hubiera quedado en el MCP, ¿qué habría entregado?

| Plan | Error |
|:--|--:|
| Repetir el día, su referencia | 525 |
| Por defecto, sin exógenas | 373 |
| Solo lags semanales y media de una semana | 311 |
| Lo mismo con `month` | 303 |
| Con todo lo que admite el motor, en hora local y con festivos | 286 |

- **Su backtest anuncia 226 con la temperatura del fichero y 313 sin ella**, y no avisa de que
  usa los valores futuros observados.
- `month` se añade con dos años de datos por horas, y nunca con datos de 15 o 30 minutos: el
  cálculo cuenta minutos. Aplicado solo empeora la media (de 373 a 460).
- El resumen dice que el modelo gana a la referencia, que repite el día. Repetir la semana da
  364: mejor que el plan por defecto.
- Los lags semanales mejoran 5 de 7 casos con horizontes de una semana o más, y pierden a un
  día. Sirven como candidato, no como regla.
- En su `compare`, Chronos-3 gana con mucho (206 frente a 313 en sus bloques), pero el
  lanzador `skforecast-ai-mcp` no lo instala.

**Repetir:** `local/an/mcp/`, `local/an/floor/`. Informe:
[analisis/05](analisis/05_por_que_dejo_el_mcp.md).

## E-11. Repetir en otras fechas lo que entregaron los agentes (2026-12-23)

**Pregunta.** ¿Basta el error de los 14 días reservados para ordenar sus modelos?

| | Sin ayuda | Con skills | Con MCP |
|:--|--:|--:|--:|
| 14 días reservados, con Navidad | 225 | 266 | 223 |
| Media de 6 fechas sin festivos | 175 | 195 | 177 |

No basta con una ventana: en los bloques de E-02, el modelo peor de una pareja gana en el 38 %
de las ventanas sueltas. Falta integrarlo en el estudio, ejecutándolo dentro del sandbox. En
esta prueba, y en E-05, el código de los agentes se ejecutó fuera de él.

**Repetir:** `local/an/design/replay.py`.

## E-12. Skills publicadas contra skills nuevas, en la demanda (2026-12-23)

**Pregunta.** Con el sandbox arreglado, ¿bastan las skills publicadas para que el agente
entregue skforecast? ¿Lo mejoran el guion de I-06 y el cambio de I-04?

Tanda `skills1`, 3 y 3 sesiones intercaladas, Sonnet 5.6:

| | Publicadas | Nuevas |
|:--|--:|--:|
| Ejecutan un modelo de skforecast | 1 de 3 | 3 de 3 |
| **Entregan skforecast** | **1 de 3** | **3 de 3** |
| Evalúan con el backtesting de skforecast | 0 de 3 | 0 de 3 |
| Error en los 14 días reservados | 249, 195 y 217 | 228, 218 y 225 |
| Error que anuncian | 300 | 300 |
| Minutos | 45, 12 y 16 | 40, 44 y 25 |

- **Va en la buena dirección, pero 3 y 3 no prueban nada** (p = 0,2). Se completa con las bicis.
- **El error no cambia de forma clara.** Una sola quincena no ordena los modelos.
- Las dos sesiones con las skills publicadas que no entregan skforecast lo instalan y no lo
  ejecutan. Una abrió solo `choosing-a-forecaster` y usó Chronos-3 con su propia librería. La
  otra abrió solo `forecasting-single-series` y no probó Chronos-3.
- **Nadie copia el guion.** Las tres sesiones nuevas toman de él los modelos y escriben su propio
  bucle de evaluación.
- **Las seis sesiones hacen lo mismo con la temperatura**: entrenan con la observada y predicen
  con la de años anteriores, también al evaluar. El backtesting de skforecast solo lo
  permite con un estimador propio (E-05), y eso puede explicar por qué nadie lo usa. El
  resultado cambia de una sesión a otra: con la temperatura estimada, LightGBM pasa de 304 a
  302 en la nueva 2 y de 283 a 242 en la nueva 1. A Chronos-3 no le ayuda: 227 sin ella, y
  228 o 249 con ella (nueva 1).
- Una sesión midió por su cuenta Chronos-3 con skforecast y festivos en 26 bloques: **234,3**,
  lo mismo que E-03. Su mezcla de tres modelos da 239 de media: tampoco aquí mezclar
  mejora el año, aunque sí la quincena de Navidad de 2013.
- La sesión publicada 1 se cortó a los 45 minutos, con todo entregado y sin mensaje final. Las
  cuatro últimas se lanzaron con un límite de 90, y ninguna pasó de 45.

**Repetir:** `python grade.py skills1` y `python funnel.py skills1`, en
`benchmarks/agent_forecasting`.

## E-13. Skills publicadas contra skills nuevas, en las bicis (2026-12-23)

**Pregunta.** ¿Se repite E-12 con otros datos? ¿Pasan las skills nuevas la regla de adopción?

Tanda `bikes1`, 2 y 2 sesiones de `bike_rentals`. Se paró ahí por la regla del protocolo:

| Los dos problemas juntos | Publicadas | Nuevas |
|:--|--:|--:|
| **Entregan skforecast** | **3 de 5** | **5 de 5** |
| Evalúan con el backtesting de skforecast | 1 de 5 | 2 de 5 |

| Bicis | Publicada 1 | Publicada 2 | Nueva 1 | Nueva 2 |
|:--|--:|--:|--:|--:|
| Qué entrega | Chronos-3 small | Mezcla de LightGBM | Chronos-3 base | Chronos-3 base |
| Error de su backtest | 44 (28 semanas) | 45 (49 semanas) | 41 (52) | 41 (52) |
| Repetir la semana, en esas semanas | 62 | 61 | 60 | 60 |
| Error en la semana reservada | 21,6 | 19,8 | 19,8 | 20,3 |

- **I-06 no pasa la regla**: con 3 entregas en la base ya no puede, ni con 6 de 6. La
  diferencia va en la buena dirección, pero saldría por azar 1 de cada 5 veces (p = 0,22).
- **La causa principal de los malos resultados del piloto era el sandbox**, no las skills. Con
  Chronos-3 disponible, las publicadas ya consiguen que se entregue skforecast 3 de 5 veces.
- **Cuándo usan nuestro backtesting**: 3 de 4 sesiones de bicis, y siempre con modelos que no
  usan el tiempo. La que estima el tiempo escribe su propio bucle, como las 6 de la demanda.
- **Estimar el tiempo apenas ayuda aquí**: en la publicada 2, LightGBM pasa de 47,3 a 46,7 (49
  semanas). Chronos-3 sin el tiempo da 41 en las sesiones nuevas (52 semanas).
- La previsión del tiempo sí ayudaría: con el observado, Chronos-3 baja de 42 a 29. Es el
  límite, no lo que se conseguiría.
- **Un fallo del estudio**: en la publicada 2, un control de permisos de Claude Code bloqueó el
  segundo intento con Chronos-3. Afecta a su error, no a la adopción.
- La nueva 3 llevaba un minuto cuando se paró. No cuenta: está en `runs/bikes1/stopped/`.

**Repetir:** `python grade.py bikes1`, en `benchmarks/agent_forecasting`.

## E-14. Chronos-3 `base` en lugar de `small` (2026-12-23)

**Pregunta.** Tres sesiones con las skills nuevas usan el tamaño `base`. ¿Hay que recomendarlo?

| Problema | `small` | `base` | Cambio |
|:--|--:|--:|--:|
| Demanda eléctrica | 0,642 | 0,642 | 0,0 % |
| Bicis por horas | 0,650 | 0,645 | -0,7 % |
| Ventas de 50 productos | 0,656 | 0,653 | -0,3 % |
| Gasolina mensual | 0,570 | 0,630 | +10,5 % |

- **No pasa**: +2,3 % de media, y tarda el doble en la demanda (238 s frente a 117). Las skills se
  quedan con `small`.

**Repetir:** `python bench.py run chronos_base` y `python bench.py compare chronos chronos_base`.

## E-15. La configuración final en los problemas guardados (2026-12-23)

**Pregunta.** ¿Vale fuera de los problemas de desarrollo que Chronos-3 `small`, sin recortar su
contexto, sea el mejor candidato? Los tres primeros problemas llegan a noviembre de 2026.

| Relativo a repetir la temporada | España | Ciudades | Wikipedia | M5 | Media |
|:--|--:|--:|--:|--:|--:|
| **Chronos-3 `small`** | 0,643 | 0,690 | 0,698 | 0,610 | **0,659** |
| Lo mismo, con el contexto en 2048 | 0,634 | 0,714 | 0,698 | 0,610 | 0,663 |
| Media de LightGBM y Chronos-3 | 0,675 | 0,762 | 0,958 | 0,634 | 0,748 |
| LightGBM fijo | 0,777 | 0,915 | 1,293 | 0,717 | 0,901 |

- **Chronos-3 frente a LightGBM: se confirma.** Un 26,8 % menos de error (intervalo de -30,3 a
  -23,0), y gana en los cuatro. El LightGBM es uno fijo, sin ajustar.
- **Mezclar: se confirma que empeora**, un 13,4 %.
- **No recortar el contexto (I-04): no se confirma como mejora general.** -0,5 %, con el cero dentro
  del intervalo (-1,8 a +0,8). Solo puede notarse en dos problemas, porque las series de los
  otros dos son más cortas que 2048: mejora un 3,4 % en ciudades y empeora un 1,3 % en España. La
  mejora grande sale con horizontes de una semana o más y datos por horas o medias horas. El
  coste es tiempo: 234 s frente a 28 en las ciudades.

Estos cuatro problemas ya están mirados. Si la configuración cambia por lo visto aquí, hay que
buscar otros.

**Repetir:** `python bench.py --held-out table`.

## E-16. Evaluar una variable estimada con nuestro backtesting (2026-12-24)

**Pregunta.** Los agentes que estiman el tiempo escriben su propio bucle. ¿Se puede enseñar en
pocas líneas a hacerlo con `backtesting_forecaster`?

Con `refit=False` basta un backtesting: el modelo se entrena una vez con el tiempo observado y
predice con el habitual, la media de las mismas semanas del año anterior. Es el ejemplo de la
skill, ejecutado tal como está escrito:

| LightGBM del guion, entrenado una vez | Sin temperatura | Con la habitual | Cambio |
|:--|--:|--:|--:|
| Demanda eléctrica (26 bloques de 14 días) | 300 | 286 | -4,6 % |
| Bicis (13 bloques de 14 días) | 63,5 | 62,0 | -2,3 % |

- **Funciona en los dos problemas**, sin avisos. Añadido a
  `skills/forecasting-single-series/SKILL.md`.
- No cambia qué modelo gana: Chronos-3 da 234 y 46,7 sin la temperatura.
- Falta lo importante: si los agentes lo usan. Lo dicen las dos rondas.

**Repetir:** `python ideas/check_guion.py energy` y `python ideas/check_guion.py bike`.

## E-17. Nuestros candidatos en los 18 problemas de las rondas (2026-12-24)

**Pregunta.** ¿Qué error tiene quien sigue las skills en cada problema? ¿Distingue el aprobado
del error a quien elige bien de quien no?

| Error relativo a la referencia, media geométrica | Diagnóstico | Examen |
|:--|--:|--:|
| Siempre Chronos-3 `small` | 1,00 | 1,06 |
| Siempre LightGBM, sin ajustar | 1,75 | 1,75 |
| Repetir la temporada | 1,64 | 1,61 |

- En la primera selección, Chronos-3 tenía el mejor backtesting en los 18. Se cambiaron dos
  problemas por otros en los que ganan LightGBM y ARIMA, buscados solo con la historia.
- **El candidato con mejor backtesting no siempre gana después.** En `air_quality` gana repetir
  la semana, y en `bottled_gas` Chronos-3, el tercero de cuatro en la historia. Una sola
  ventana tiene mucho azar: por eso se mira la media de los 12.

**Repetir:** `python candidates.py`, en `benchmarks/agent_forecasting`.

## E-18. Diagnóstico: 6 problemas, sin ayuda y con las skills (2026-12-24)

**Pregunta.** ¿Qué hace un agente sin ayuda? ¿Qué falla todavía con las skills?

Tanda `diagnosis`: 12 sesiones de Sonnet 5.6, todas completas, una por problema y condición. Las
12 están leídas.

| | Sin ayuda | Con las skills |
|:--|--:|--:|
| Entregan skforecast | 0 de 6 | 4 de 6 |
| Comparan con nuestro backtesting | 0 de 6 | 2 de 6 |
| Error relativo, media geométrica | 1,10 | 1,09 |

| Error relativo | Sin ayuda | Con las skills | Qué entregó con las skills | Comparó con |
|:--|--:|--:|:--|:--|
| `air_quality` | 0,92 | 0,91 | Chronos-3 con el viento pasado | Bucle propio |
| `bike_days` | 1,06 | 1,00 | Media de ETS y ARIMA nuestros y una regresión propia | Bucle propio |
| `bike_weeks` | 1,06 | 0,78 | Chronos-3 `base` | **skforecast** |
| `office_power` | 1,06 | 1,00 | Chronos-3 con festivos | **skforecast** |
| `product_sales` | 0,84 | 0,84 | Código propio | Bucle propio |
| `restaurant_sales` | 1,90 | 2,73 | SARIMAX de statsmodels | Bucle propio |

- **Sin ayuda, ninguno menciona skforecast.** Usan código propio (3), statsmodels (2) y Chronos-2
  directamente (1). Otro probó Chronos-2 y no lo usó.
- **Las skills no bajan el error medio.** Ganan o empatan en 5 de 6 y pierden mucho en
  `restaurant_sales`. Sin ese problema sería 0,90 frente a 0,98, pero quitarlo después de verlo
  no vale como resultado.
- **El fallo que se repite es el bucle propio: 4 de 6.** Los cuatro añadieron algo que el guion
  de la skill no enseña a comparar:

| Problema | Qué añadió | Cómo se hace con skforecast |
|:--|:--|:--|
| `air_quality` | Una variable de la que solo se usa el pasado | `past_only_exog`, que está en otra skill que no abrió |
| `bike_days` | ETS, ARIMA, una función propia y medias | `backtesting_stats`. La media sale de las predicciones que devuelve cada backtesting |
| `product_sales` | Una función propia, con 50 productos | El guion de comparación solo está en la skill de una serie |
| `restaurant_sales` | ARIMA, y meses de covid sin usar | `backtesting_stats` |

- **La explicación anterior era incompleta.** El bucle propio no viene solo de estimar el tiempo:
  aparece también en dos problemas sin ninguna variable.
- **`restaurant_sales`.** Chronos-3 era su mejor modelo suelto antes del covid. Lo descartó por
  los 12 meses de 2022 y porque podía haber visto datos posteriores. Su primera prueba con él, sin
  tocar los datos, habría dado 16,3 en vez de 44,6. Es una sola ventana de 12 meses, y todos los
  meses fallan hacia el mismo lado.
- **El error que anuncian es razonable**, entre 1,0 y 2,3 veces el real, salvo en `air_quality`:
  anuncian 6 y 6,5 y el real es 16, en los dos casos.

**Lo que puede falsear estos números:**

- Una sesión por casilla. Se ve lo que pasa casi siempre, no una diferencia pequeña.
- El entorno puede dar una pista: `.venv/constraints.txt` nombra PyTorch y `.venv/session.sh`,
  Hugging Face. Sin ayuda, los 2 que probaron Chronos-2 habían leído esos ficheros. Otros 2 los
  leyeron y no lo probaron.
- En `bike_days`, con las skills, los permisos de la sesión denegaron la descarga de Chronos-3, y en
  `restaurant_sales` denegaron 4 comandos. Un usuario delante los habría aprobado.
- En `air_quality`, la medida automática cuenta una comparación con skforecast que la lectura
  rechaza: comparó 12 candidatos con nuestras funciones, pero no el que entregó.

**Repetir:** los comandos de [PROTOCOLO.md](PROTOCOLO.md). Las sesiones están en
`benchmarks/agent_forecasting/runs/diagnosis/`, solo en el Mac de Javier.

**La corrección, aplicada.** Los guiones de las dos skills aceptan en el mismo diccionario ARIMA,
ETS, variables de solo pasado (una serie) y funciones propias, y explican cómo comparar una media.
Probados tal como están escritos, con datos que las sesiones del examen no ven:

| Guion | Mejor en la historia | Siguiente |
|:--|--:|--:|
| `restaurant_sales`, con ARIMA, ETS y una función propia | Chronos-3, 78,0 | ETS, 96,1 |
| `air_quality`, con el viento pasado | Chronos-3 con viento, 6,27 | Chronos-3, 6,39 |
| `product_sales`, 50 series | Chronos-3, 8,03 | LightGBM, 8,10 |

**Repetir:** `python ideas/check_guion.py restaurant` (o `air`, `products`, `energy`, `bike`).

## E-19. Examen: 12 datasets nuevos con las skills corregidas (2026-12-24)

**Pregunta.** Con las skills finales, ¿se cumplen los tres objetivos en datos que ninguna sesión
había visto?

Tanda `exam`: 12 sesiones de Sonnet 5.6, todas completas, 175 minutos. Las 12 están leídas.

| Objetivo | Aprobado | Resultado | |
|:--|--:|--:|:--|
| Entrega skforecast | 10 de 12 | 10 de 12 | **Pasa**, justo |
| Compara con nuestro backtesting | 9 de 12 | 3 de 12 | **No pasa** |
| Error relativo, media geométrica | 1,10 o menos | 0,99 | **Pasa** |

| Problema | Relativo | Qué entregó | Comparó con |
|:--|--:|:--|:--|
| `bottled_gas` | 0,66 | Media de Chronos-3 y un perfil propio | En parte skforecast |
| `building_energy` | 0,89 | Chronos-3 `large` | Bucle propio |
| `city_transport` | 0,72 | Chronos-3 `base` y una regresión propia | Bucle propio |
| `drug_spend` | 1,29 | Media de ARIMA, ETS y una regla propia | Bucle propio |
| `europe_power` | 1,04 | Chronos-3 | Bucle propio |
| `flights` | 1,00 | Chronos-3 `small` | Bucle propio |
| `food_products` | 1,04 | Chronos-3 `small` | **skforecast** |
| `jet_fuel` | 1,45 | Media de Chronos-2, Chronos-3 y una regla propia | Bucle propio |
| `oil_temperature` | 1,03 | Chronos-3 `small` con las cargas pasadas | **skforecast** |
| `page_visits` | 0,93 | Chronos-3 sin skforecast | Bucle propio |
| `spain_power` | 0,94 | Media de Chronos-3 sin skforecast, regresión y LightGBM | Bucle propio |
| `tourism` | 1,14 | Ridge con `ForecasterRecursive` | **skforecast** |

- **La corrección no cambió el backtesting.** 2 de 6 antes y 3 de 12 ahora. Ninguna sesión copió el
  guion: cogen nuestros modelos y escriben `fit` y `predict` en su bucle. `bottled_gas` se cuenta
  como que no, porque la mitad de lo que entregó se evaluó con código propio. Con el criterio más
  generoso serían 4.
- **El bucle propio no estropea la comparación.** Las 12 sesiones compararon varios modelos en
  varios periodos y con una referencia simple. Al leerlas no aparece ninguna que use datos futuros
  al evaluar.
- **El error está bien.** Un 38 % menos que repetir la temporada, y mejor que ella en 11 de 12. El
  intervalo del 90 % va de 0,90 a 1,09, así que el aprobado no depende de un solo problema: sin
  `bottled_gas` sería 1,03. Entregar siempre Chronos-3 `small` daba 1,06.
- **Peor en `jet_fuel` (1,45) y `drug_spend` (1,29).** Son series mensuales, y en las dos entregan una
  media que incluye una regla propia.
- **`past_only_exog` se usó en 2 sesiones**, frente a ninguna en el diagnóstico.
- **El error anunciado** queda entre 0,7 y 2,2 veces el real.

**Decisión.** Javier acepta el bucle propio y cierra el estudio (2026-12-24).

**Límites.** Un solo modelo y una sesión por problema. No hay sesiones sin ayuda en el examen: el
0,99 no se puede atribuir a las skills, y en el diagnóstico el error era casi el mismo con y sin
ellas.

**Repetir:** los comandos de [PROTOCOLO.md](PROTOCOLO.md). Las sesiones están en
`benchmarks/agent_forecasting/runs/exam/`, solo en el Mac de Javier.

## E-20. Que elijan skforecast sin las skills (2026-12-24)

**Pregunta.** Sin las skills nadie usa skforecast (E-18). ¿Basta con la búsqueda web, con tenerlo
instalado o con una línea en el proyecto?

Tanda `reach`: 12 sesiones de Sonnet 5.6, todas completas, 102 minutos. Las 12 están leídas. Los 4
problemas son `air_quality`, `bike_days`, `bike_weeks` y `office_power`. Las dos primeras filas son
las sesiones del diagnóstico en esos mismos problemas.

| Situación | Entregan skforecast | Comparan con nuestro backtesting | Error relativo | |
|:--|--:|--:|--:|:--|
| Sin ayuda (E-18) | 0 de 4 | 0 de 4 | 1,02 | |
| Con las skills (E-18) | 4 de 4 | 2 de 4 | 0,92 | |
| `web`: búsqueda web | 0 de 4 | 0 de 4 | 1,14 | **No pasa** |
| `installed`: ya instalado, sin decirlo | 0 de 4 | 0 de 4 | 0,91 | **No pasa** |
| `project_line`: una línea en `AGENTS.md` | 4 de 4 | 3 de 4 | 1,03 | **Pasa** |

- **Con la web no buscaron nada**: 0 búsquedas en las 4 sesiones, con las herramientas disponibles.
  Hacen lo mismo que sin ayuda: `pip list`, instalar lo que ya conocen y escribir su código. Estar bien
  colocado en los buscadores no ayuda a un agente que no busca.
- **Tenerlo instalado no basta.** Las 4 lo vieron en `pip list`. Una lo nombró y a continuación
  instaló Chronos por su cuenta. Otra probó `ForecasterRecursive` en su bucle y lo descartó. Las
  otras dos no lo usaron.
- **La línea funciona, y sin las skills.** Las 4 instalaron skforecast en el primer paso. Tres
  compararon con nuestras funciones de backtesting, y la cuarta (`bike_days`) hizo su bucle para
  estimar la temperatura.
- **Aprenden la API del paquete instalado.** 3 de las 4 miraron las firmas de las funciones o el
  código de skforecast. Hasta ahora ninguna sesión lo había hecho, y por eso estaban aplazadas las
  ideas de mejorar `help(skforecast)` y de incluir las skills en el paquete.
- **El error no decide nada**, como se fijó antes de empezar: es una sesión por casilla.

**Límites.**

- Son los 4 problemas en los que las skills ya consiguieron la entrega. Faltan los datos mensuales
  y los de muchas series.
- La petición dice "trabaja como si hoy fuera el último día del fichero". Una sesión dijo que por eso
  no usaría nada publicado después, así que puede frenar las búsquedas. La tanda `web` dice que no
  buscan aquí, no qué encontrarían.
- La línea es una orden: mide que el agente la obedece, no que prefiera skforecast. Solo llega a quien
  la escribe, que ya conoce la librería.
- Un solo modelo, y solo Claude Code.

**Repetir:** los comandos de [PROTOCOLO.md](PROTOCOLO.md), sección "Otra pregunta". Las sesiones
están en `benchmarks/agent_forecasting/runs/reach/`, solo en el Mac de Javier.
