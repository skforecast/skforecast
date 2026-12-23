# Cómo probar ideas deprisa y sin engañarnos

23 de diciembre de 2026. Todo lo medido sale de los scripts de esta carpeta. No se ha tocado ningún repositorio.

## Resumen

1. Nivel 1, sin agentes: 4 problemas de desarrollo y 4 guardados. Tres de los de desarrollo tardan 7 minutos con 4 recetas, con el Mac cargado.
2. Una receta pasa si mejora un 3 % o más en la media geométrica de los problemas, con el intervalo del 90 % por debajo de cero, y no empeora ninguno más de un 5 %. Después se comprueba una sola vez en los guardados.
3. Un solo dataset engaña. La mezcla de LightGBM y Chronos-3 mejora a Chronos-3 un 4,5 % en energía y lo empeora un 13 % y un 38 % en otros dos problemas.
4. Nivel 2, con agentes: criba de 3 sesiones y, si alguna avanza, hasta 6. La medida principal es el embudo, que ya se lee solo de la traza.
5. El error de una sesión no se juzga con una ventana. Repetir el `forecast.py` entregado en 6 fechas cuesta unos 3 minutos para 3 sesiones.

## 1. El ruido entre folds (`noise.py`)

Energía, 26 folds de 672 pasos, bootstrap emparejado (20000 muestras). El cambio es sobre el MAE medio.

| Base y candidato | Cambio | Intervalo del 90 % | Error típico | Detectable |
|:--|--:|:--|--:|--:|
| LightGBM con temperatura, mezcla con Chronos-3 | -5,9 % | -10,9 a -0,7 | 3,4 % | 8,6 % |
| LightGBM con calendario, mezcla con Chronos-3 | -6,6 % | -10,7 a -1,7 | 3,4 % | 8,4 % |
| LightGBM con temperatura, Chronos-3 | +0,5 % | -9,3 a 11,7 | 6,5 % | 16,1 % |
| Calendario, 22 temperaturas (lags semanales) | -7,4 % | -13,3 a -1,8 | 4,2 % | 10,4 % |
| Lags cortos, lags semanales (calendario) | -4,6 % | -10,9 a 2,2 | 4,1 % | 10,2 % |
| LightGBM con calendario, mezcla con Ridge | +6,9 % | 2,5 a 12,9 | 2,8 % | 6,9 % |

"Detectable" es la mejora que se vería el 80 % de las veces (2,49 errores típicos, una cola al 5 %).

- Con el problema de energía solo se distinguen mejoras de un 7 a un 16 %, según la pareja. Muchas ideas valen menos.
- Los 5 peores folds de 26 son el 41 % del error total.
- Los folds seguidos se parecen algo (autocorrelación de -0,23 a 0,48). Con bloques de 3 folds los intervalos cambian poco.
- Con una ventana de 14 días, la receta peor en los 26 folds gana el 38 % de las veces (LightGBM contra la mezcla). Con 4 folds, el 26 %. Con 6, el 19 %. Con 13 ya no ocurre en esa pareja.

Conclusión: la ventana del 17 al 30 de diciembre no sirve para ordenar modelos, y los 4 folds de `references.py` tampoco.

## 2. Nivel 1: sin agentes

### Prueba hecha (`bench.py`, `agg.py`)

Chronos-3 small, un LightGBM fijo de 300 árboles con lags y calendario, y la media de los dos. En energía son las predicciones ya guardadas.
Error dividido por el de repetir la última temporada:

| Problema | Folds | LightGBM | Chronos-3 | Mezcla |
|:--|--:|--:|--:|--:|
| Ventas, 50 series diarias, 28 pasos | 13 | 0,657 | 0,651 | 0,647 |
| Bicicletas, horaria, 168 pasos | 20 | 0,871 | 0,650 | 0,734 |
| Gasolina, mensual, 12 pasos | 20 | 1,217 | 0,570 | 0,789 |
| Energía, media hora, 672 pasos | 26 | 0,756 | 0,739 | 0,706 |

- Mezcla contra LightGBM: -15,8 % de media geométrica (intervalo de -17,9 a -13,6). Pasa la regla.
- Mezcla contra Chronos-3: +10,3 % (6,8 a 14,0). No la pasa. Solo mirando energía habríamos escrito lo contrario.
- Elegir en cada fold el candidato con menos error en los anteriores (`seleccion.py`, desde el quinto fold), en relación con LightGBM: elegido 0,739, Chronos-3 0,751, mezcla 0,837. Ganar viene de comparar, no de mezclar siempre.
- Diferenciar LightGBM: +10,6 % en los 3 problemas donde se midió. Descartado como receta general.

Límites: son datasets públicos que Chronos-3 puede haber visto, y un LightGBM sin conocimiento del problema, sobre todo en bicicletas y gasolina. No prueba que LightGBM no pueda bajar ahí.

### Qué se reutiliza tal cual

| Pieza | Para qué |
|:--|:--|
| `agent_forecasting/problems.py` | `energy_demand` y `shop_orders`: datos, futuro reservado y petición |
| `forecaster_finder/cases.py` y `cases_d4.py` | 35 casos con cargador, horizonte, lags y calendario |
| `foundation_models/data/static` | Los mismos datos ya en CSV: evita los fallos de red de `fetch_dataset` |
| `foundation_models/fresh_data.py` | Series descargadas hasta el 30 de noviembre de 2026, que no están en `skforecast.datasets` |
| `scratchpad/why.py`, `est2.py`, `ens.py` | Recetas de energía con temperatura estimada |

No sirven tal cual:
- `references.py`: tiene 4 folds y solo guarda la media. Hay que guardar el error de cada fold.
- `study.py`: hace pocos folds por caso (6 en casi todos los diarios), y sus errores por fold no están en git.

Lo nuevo es un `bench.py` de unas 60 líneas: problemas, recetas y un fichero de predicciones por pareja. Con las predicciones guardadas, probar otra mezcla cuesta segundos.

### Los 8 problemas

Desarrollo, se usan todas las veces que haga falta:

| Problema | Frecuencia y horizonte | Series | Exógenas y trampa |
|:--|:--|:--|:--|
| `energy_demand` | 30 min, 672 | 1 | Festivos conocidos. Temperatura futura desconocida, UTC, Navidad |
| `shop_orders` | diaria, 28 | 50 | Visitas del mismo día, desconocidas en el futuro |
| `bike_sharing_hourly` | horaria, 168 | 1 | Tiempo observado, que hay que tratar como desconocido. Un año de historia |
| `fuel_gasoline_monthly` | mensual, 12 | 1 | Ninguna. Cambio de tendencia, que los árboles no extrapolan |

Guardados, se miran una vez por versión candidata:

| Problema | Frecuencia y horizonte | Series | Exógenas y trampa |
|:--|:--|:--|:--|
| Demanda de España con temperatura de Madrid | diaria, 14 | 1 | Temperatura desconocida, festivos por construir, datos de 2026 |
| Temperatura de 10 ciudades | horaria, 24 | 10 | Ninguna: poco que ganar, premia no complicarse |
| Wikipedia agregada por meses | mensual, 12 | 40 | Ninguna. Historia corta (125 meses) y saltos de nivel |
| `m5_10_stores` | diaria, 28 | 10 | Eventos conocidos de antemano |

- Los tres primeros no han servido para escribir las skills. Las reglas de `choosing-a-forecaster` salen de los 35 casos del estudio, así que esos ya no son prueba limpia. `m5_10_stores` es uno de ellos: se acepta porque faltan problemas con variables conocidas.
- Del benchmark de foundation ya se conoce el resultado de Chronos-3 en España, Wikipedia y temperatura, pero no el de LightGBM ni el de las recetas.
- He comprobado que los ficheros existen, sin huecos. No he medido ninguna receta en ellos, a propósito.
- Si se mira un problema guardado y después se cambia la receta por lo visto, pasa a desarrollo y hay que buscar otro.

### Métrica y umbral

Métrica: log del cociente entre el MAE medio del candidato y el de la base en los mismos folds, y media de esos logaritmos entre problemas. En los de varias series, dividir antes cada serie por su error estacional (el prototipo no lo hace).

Pasa si se cumplen las tres:
1. Mejora media de un 3 % o más.
2. El extremo superior del intervalo del 90 % está por debajo de cero.
3. Ningún problema empeora más de un 5 %.

Por qué: con 4 problemas el error típico agregado va de 1,6 a 3,0 % con las recetas probadas, salvo la diferenciación (4,4 %, solo 3 problemas). Se detectan mejoras de un 4 a un 8 %.
De 20 ideas sin efecto, 1 pasaría por azar la regla del intervalo. Por eso existe la comprobación en los guardados: mismo signo y al menos un 2 %.

El bootstrap dice si la mejora es real en esos problemas, no si vale para otros. Entre los 26 datasets del estudio, el efecto de ajustar LightGBM tiene una desviación de 0,27 en logaritmos: con 4 problemas el error típico es de 0,14.
Antes de escribir en una skill que algo "mejora" en general, hay que pasarlo por los 35 casos.

## 3. Nivel 2: con agentes

### El embudo, ya leído de las trazas (`funnel.py`)

| Sesión | Considera | Instala | Escribe | Ejecuta | Backtesting de skforecast | Entrega |
|:--|:-:|:-:|:-:|:-:|:-:|:-:|
| `pilot` alone, tienda | sí | sí | sí | sí | no | no |
| `pilot` skills, tienda | sí | sí | sí | sí | no | no |
| `pilot` mcp, tienda | sí | sí | sí | sí | no | **sí** |
| `pilot` skills r2, tienda (cortada a los 0,6 min) | sí | no | no | no | no | no |
| `pilot2` alone, energía | no | no | no | no | no | no |
| `pilot2` skills, energía | sí | sí | sí | sí | no | no |
| `pilot2` mcp, energía | sí | sí | sí | sí | no | no |

- **La fuga está en dos sitios:** 0 de 6 sesiones acabadas usan `backtesting_*`, y 5 de 6 ejecutan un forecaster pero solo 1 lo entrega.
- "Nadie entregó skforecast" es cierto en `pilot2`, no en el primer piloto. Allí `mcp` entregó `ForecasterRecursiveMultiSeries` como mitad de una mezcla con `PoissonRegressor`. Esas sesiones habían leído la palabra skforecast en las rutas, así que no cuentan como prueba, pero apuntan a que con varias series es más fácil que lo entreguen.
- El primer código con skforecast se escribe entre los minutos 1,6 y 2,4. Lo que decide si se usa está en los primeros textos que lee el agente.

Definiciones:
- Considera: el agente nombra skforecast en su texto o en una orden. Nombrar solo skforecast-ai, o leer una skill, no cuenta.
- Instala: pip lo confirma, o está en `packages.txt`.
- Escribe: crea un forecaster en su código. Importarlo no basta.
- Ejecuta: lanza ese código, también a través de un módulo propio, y no acaba en error.
- Backtesting de skforecast: lo mismo con `backtesting_*`, las búsquedas, o `backtest` y `compare` del MCP.
- Entrega: `forecast.py` crea un forecaster.

Se lee la traza y no la carpeta, porque la sesión `skills` borró su `experiment.py`.
Integrarlo son 6 líneas en `grade.py` (`grade.patch`) y el fichero nuevo. Lo he pasado sobre una copia de `pilot2` y el informe sale con las seis filas. `test_funnel.py` comprueba con trazas inventadas las etapas que nadie ha alcanzado todavía.

Fallos posibles: código en un notebook, un forecaster creado con un nombre indirecto, o un error escondido por `2>/dev/null`. No distingue si lo entregado es todo skforecast o la mitad de una mezcla: eso sigue en `review.csv`.

### Repeticiones (`power.py`)

- 0 de 1 no dice casi nada: la tasa real puede llegar al 95 %. Con 0 de 3, al 63 %. Con 0 de 6, al 39 %.
- Con 3 y 3 sesiones ningún resultado es concluyente. Con 6 y 6, hace falta 4 de 6 contra 0 de 6 (p de 0,03).

| Sesiones por condición | Potencia si pasa de 5 % a 60 % | a 80 % | a 90 % |
|--:|--:|--:|--:|
| 4 | 0,11 | 0,33 | 0,53 |
| 5 | 0,28 | 0,64 | 0,83 |
| 6 | 0,46 | 0,82 | 0,95 |
| 8 | 0,64 | 0,91 | 0,98 |

Procedimiento: 3 sesiones del candidato. Si ninguna llega a la etapa buscada, se descarta (solo se pierde el 1 % de los candidatos con una tasa real del 80 %, y el 6 % de los del 60 %). Si alguna llega, se completan 6. La base (skills de la 0.28.0) se mide una vez con 6 y se reutiliza mientras no cambien el modelo, Claude Code ni el sandbox. `pilot2` no sirve de base, porque después se corrigió el sandbox.

### El error de lo entregado (`replay.py`)

He repetido los tres `forecast.py` de `pilot2` con la historia cortada en 6 fechas sin festivos en la ventana (llevan escritos los de 2014):

| | alone | skills | mcp |
|:--|--:|--:|--:|
| MAE en los 14 días reservados | 225 | 266 | 223 |
| MAE medio en 6 fechas | 175 | 195 | 177 |

`skills` es peor que `alone` en las 6: 11,4 %, con un error típico de 2,6 %. `mcp` y `alone` empatan. Tarda entre 9 y 31 segundos por fecha.
Es una comparación entre tres programas, no entre condiciones: hay una sesión de cada una. Además los agentes eligieron su modelo mirando fechas parecidas.
Dentro del estudio hay que ejecutarlo en el sandbox, antes de borrar la carpeta de la sesión: el README promete que no se ejecuta nada de lo que escriben.

### Coste y tiempo (datos de `pilot2`)

| | alone | skills | mcp |
|:--|--:|--:|--:|
| Minutos | 19,9 | 16,3 | 11,5 |
| USD equivalentes | 0,31 | 0,53 | 0,49 |
| Parte del tiempo que es el modelo | 8 % | 15 % | 18 % |

- Criba de 3 sesiones con skills en energía: unos 49 minutos y 1,6 USD. Completar 6: 98 minutos y 3,2 USD. Base y candidato: 3,3 horas y 6,3 USD, uno detrás de otro.
- En la tienda, las sesiones acabadas duraron entre 4,9 y 9,1 minutos. Conviene cribar ahí y confirmar en energía.
- El límite es el reloj, no la cuota: las 7 sesiones movieron el uso semanal del 23 al 24 %.

### Dónde

- **Este Mac, de 1 en 1 o de 2 en 2.** Más del 80 % del tiempo son los programas del agente usando todos los núcleos, así que 3 a la vez ganarían poco y acercarían el corte de 45 minutos. No lo he medido. Dos a la vez son dos `run.py` con nombres distintos, cada uno con todas las condiciones.
- **Claude Code en la web:** útil para el nivel 1 y para escribir. Para el nivel 2 habría que rehacer el aislamiento, porque la sesión ve el repositorio. No comprobado.
- **GitHub Actions:** bien para el nivel 1, que no necesita credenciales. Para el nivel 2 habría que guardar una credencial de la cuenta en un repositorio público. No lo haría.

### Modelos y esfuerzo

- Iterar con Sonnet 5.6. Hoy `run.py` no fija ni guarda el esfuerzo: hay que pasar `--effort` y apuntarlo.
- Un segundo modelo solo para la versión final de una skill, con 3 sesiones. Haiku, porque el check de skforecast-ai ya vio que enseña antes los textos ambiguos. Opus, si queremos afirmar algo sobre "los agentes".
- No barrer niveles de esfuerzo: no cambia ninguna decisión sobre las skills.

### Skills sin publicar

`run.patch` añade `skills_ref` a cada condición (etiqueta, rama o commit), guarda en `run.json` el commit y pasa `--effort`. Así la versión vieja y la nueva van en la misma tanda, mezcladas. Basta un commit local, sin push.
Comprobado con `v0.28.0` y `HEAD`: 17 skills en los dos y 4 con texto distinto. No he lanzado ninguna sesión.

Para el MCP sin publicar, cambiar la orden `uvx` por la ruta local (corre fuera del sandbox). Para una función nueva de skforecast, un wheel local y `PIP_FIND_LINKS`. No he probado ninguna de las dos.

## 4. Sesgos

| Sesgo | Qué invalida | Qué hacer |
|:--|:--|:--|
| Correo de la cuenta, y nombre del autor en las rutas `/Users/...` que el agente ve | La tasa absoluta de uso, sobre todo en `alone`. No la comparación entre dos versiones de una skill | Repetir `alone` y la skill final con otra cuenta y otro usuario del Mac antes de publicar cifras |
| Dataset público | El modelo puede saberse Victoria 2014, y Chronos-3 también | Confirmar con los datos de 2026 |
| Una sola ventana | Cualquier orden entre modelos | `replay.py` con 6 fechas |
| Una sola petición | Que la skill funcione solo con esa frase | Otra redacción en el problema guardado |
| Ajustar las skills a energía | Que la mejora no valga fuera | Los 4 problemas guardados. No escribir en una skill nada propio de Victoria |
| Los autores hacen el estudio y la revisión | La parte manual de `review.csv` | El embudo es automático. Publicar las trazas |

## 5. Lo que no he comprobado

- El nivel 1 en los problemas guardados: solo que los datos existen.
- Cuánto varía el error entre sesiones de la misma condición. Hace falta la primera tanda de 6.
- Dos sesiones a la vez en el Mac, las sesiones en la web y GitHub Actions.
- `run.patch` con una sesión real. El `--probe` hay que pasarlo de nuevo si cambia Claude Code.
- El MCP y skforecast sin publicar dentro del sandbox.
- Los tiempos del nivel 1 con el Mac libre: la carga estaba entre 15 y 33.

## Ficheros

`noise.py`, `agg.py`, `seleccion.py`, `bench.py`, `power.py`, `replay.py`, `funnel.py`, `test_funnel.py`, `grade.patch`, `run.patch`. Resultados en `noise.csv`, `funnel.csv`, `replay.csv` y `preds/`.
