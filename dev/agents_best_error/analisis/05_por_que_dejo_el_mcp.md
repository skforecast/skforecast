# Por qué el agente deja el servidor MCP tras `profile`, y qué lo retendría

Fecha: 2026-12-23. Servidor probado: `skforecast-ai-mcp==0.6.0` (el del piloto), con un cliente MCP propio (`drv.py`).
Motor: el repositorio local (0.7.0, en `3355796`) para las escaleras de error (`lad.py`, `lad2.py`, `gen2.py`, `ens_held.py`).
Todo lo que lleva un número está medido por mí salvo que diga "brief".

## 1. Respuesta corta

El agente no se fue por un fallo del servidor. Se fue porque, después de `profile`, las reglas que había leído no le dejaban
hacer lo que el problema pide, y nada en la respuesta le decía que hubiera otro camino.

1. El plan exige los valores futuros de `temperature` y `holiday`. El texto prohíbe escribirlos o estimarlos, también los
   festivos, que se deducen de la fecha. La alternativa que da es preguntar al usuario, que aquí no contesta, o dejar fuera las dos.
2. El skill prohíbe continuar con un script propio ("Do not do any of it another way", "Hand the script as it is"). El agente
   tiene que elegir entre el servidor y su código. Eligió su código.
3. Si se hubiera quedado, habría entregado algo peor. El plan por defecto sin exógenas da 373 MW en los 26 folds del brief,
   peor que repetir la semana anterior (364), y 542 en los 14 días reservados (491 repetir la semana).

La causalidad del punto 1 y del 2 es una inferencia: el agente solo escribió "Only the holidays are known in advance, so I'm
building my own script". No nombra las reglas del skill.

## 2. Qué hizo el agente

`energy_demand__mcp__r1` (piloto 2):
- Carga el skill (28.309 caracteres), mira el CSV y carga los esquemas de las 11 herramientas. Todo entra en el contexto antes de la primera llamada útil.
- Antes de llamar a `profile` ya ha visto la trampa: "the file has no temperature for those days, so whatever I test has to be tested without it too".
- Llama a `profile`. La respuesta tiene 1.500 caracteres y `notices: []`: ni una palabra sobre las exógenas futuras.
- Instala skforecast y LightGBM, mira diciembre en hora local, y escribe su propio backtest. No vuelve al servidor.
- De lo que recomendó el servidor conserva solo ForecasterRecursive con LightGBM, como un candidato, con otros lags.

`shop_orders__mcp__r1` (piloto 1, descartado, pero el mismo patrón): una llamada a `profile`, ninguna más. También había
visto antes que `page_views` no se conoce. Son 2 sesiones de 2.

El check con agentes del propio repositorio no lo detecta: su escenario `exog_no_future` da por bueno que el agente pregunte
o proponga `use_exog: false` (`tools/mcp/scenarios.py:681`). Mide obediencia, no el error, y supone un usuario que contesta.

## 3. Qué dice y qué calla cada paso

| Paso | Qué dice | Qué falta |
|:--|:--|:--|
| `profile` (2 a 3 s) | Frecuencia, zona UTC, ForecasterRecursive, LightGBM, lags por PACF | Que habrá que dar el futuro de `temperature` y `holiday`; que hay casi 3 años de datos; la semana |
| `plan` | `FutureExogNotice`: pide el CSV al usuario o `use_exog: false` | Un camino intermedio: dejar solo `holiday` (`profile` con `exog_columns`) |
| `create_cv` | 24 folds, 1 entrenamiento, coste claro | Nada importante. El coste no es un freno: 26 reentrenamientos no piden confirmación (umbral 50) |
| `backtest` con exógenas (2,3 s) | MAE 225,8. Dos avisos, sobre MASE y MAPE | **Que usa la temperatura observada de cada fold**. Sin exógenas son 312,8 |
| `compare` por defecto | "beats the baseline by 67.5%" | Un solo candidato real y un baseline diario muy débil. No prueba sin exógenas |
| `forecast` | Error claro: falta `exog_path` | Llega al final, después de medir un modelo que no se puede usar |
| `get_code` | Script limpio y ejecutable | Que se puede ampliar |

### Lo que comprobé, por tema

- **Futuro desconocido.** El servidor mide con la fuga y no lo dice. Con la configuración buena la diferencia es mayor: 198 con temperatura observada, 320 sin ella (26 folds).
  Busqué en `skforecast_ai/`, `plugin/` y `docs/` un aviso de este tipo y no lo hay.
- **Horizonte de 672.** Los lags salen del PACF (1, 2, 50, 49, 48...), sin mirar el horizonte. En un modelo recursivo a 14 días, eso acumula error.
- **Falta la semana.** Para 30 min, `estimate_seasonality` devuelve `[2, 48]` (hora y día): se queda con los dos ciclos más
  cortos (`recommendation/autoregressive.py`, `seasons[:2]`). La semana (336) no entra ni en lags ni en ventanas. En datos horarios sí entra (`[24, 168]`).
- **Zona horaria.** El calendario se calcula en UTC. No hay opción para cambiarlo. Probé dos rodeos con el CSV: con desfases `+11:00/+10:00` da error por mezclar zonas,
  y con hora local sin zona da error por las horas repetidas del cambio de hora. El mensaje del primero aconseja volver a UTC. Es decir, un usuario de datos UTC no puede tener calendario local.
- **Estacionalidad anual.** Hay un fallo. `month` se añade a partir de dos años de datos, pero el cálculo ignora el multiplicador de la frecuencia (`calendar.py`, `OBS_PER_YEAR`).
  A 30 min pide 1.051.200 filas, 60 años. Con 3 años de datos: `h` recibe `month`; `30min`, `15min`, `2h` y `4h` no. `day_of_year` no se recomienda nunca.
- **Navidad.** Solo como exógena `holiday`. Funciona con `exog_columns: ["holiday"]` y un CSV de futuros escrito por mí: el servidor lo acepta. Lo prohíbe el texto, no el código. `FEAT-holidays` está bloqueada por `FE-06`.
- **Ensembles.** No hay forma de promediar dos planes ni candidatos.
- **Foundation.** El lanzador `skforecast-ai-mcp` no trae `chronos-forecasting`, así que `compare` deja fuera ForecasterFoundation y lo dice. En el piloto el agente no llegó a verlo.
- **Coste.** Cada backtest sin reentrenar tarda 1 a 3 s. El flujo entero sería cosa de un minuto. No es un motivo para irse.
- **`get_code`.** El script de `backtest` usa `TimeSeriesFold` y `backtesting_forecaster` y se puede ampliar: basta añadir columnas a `exog`. Le faltan dos cosas para ser un entregable:
  no guarda la predicción en un CSV, y el backtest y el forecast son dos scripts separados.

## 4. Hasta dónde llega el motor con sus propias opciones

26 folds de 672 pasos, reentrenando con ventana creciente: los mismos orígenes que las escaleras del brief. MAE en MW.

| Plan | Media | Mediana | 14 días reservados |
|:--|--:|--:|--:|
| Baseline del servidor (repite el día) | 525 | 399 | 774 |
| Repetir la semana | 364 | | 491 |
| B. Por defecto, `use_exog: false` | 373 | 272 | 542 |
| C. B con `month` y `day_of_year` | 420 | 270 | 264 |
| H. B con lags [336, 672] y media de 336 | 311 | 234 | |
| J. H con `month` | 303 | 229 | |
| D. H con `month` y `day_of_year` | 320 | 228 | 383 |
| E. D con 600 árboles y objetivo MAE | 306 | 211 | 378 |
| F. E en hora local | 293 | 203 | 334 |
| G. F con el festivo | 286 | 199 | 306 |
| G promediado con Chronos-3 small (predicciones del brief) | 266 | 203 | |
| *Referencia del brief: mejor configuración de skforecast, con 22 temperaturas* | 255 | | |
| *Fuga: D con temperatura observada* | 198 | 149 | |

Lecturas:
- Los lags semanales son el cambio más grande: 62 MW (de 373 a 311).
- Añadir la semana a los lags por defecto no sirve aquí (371). Hay que quitar los cortos.
- `day_of_year` no ayuda en el motor: de 303 a 320 respecto a `month`, y con lags cortos empeora (C). En la escalera del brief sí ayudaba, con otro estimador y otras variables. No lo propongo por defecto.
- F y G no se pueden pedir hoy por MCP (hora local). Las hice con el motor en Python.
- La media está dominada por enero de 2014 (ola de calor). Mirar también la mediana.
- Los 14 días reservados son una sola ventana: C sale primero allí y último en los folds.
- Chronos mejora a B, D, E, F y G en 24, 21, 19, 19 y 16 de 26 folds.
- El motor bien configurado queda a unos 30 MW del mejor modelo de los agentes (256 a 262). Lo que falta es la temperatura estimada y las variables de Navidad, que necesitan código.

### Generalización de la regla de lags (12 folds, sin exógenas)

| Datos | Repetir el día | Repetir la semana | Defecto | Defecto + semana | Solo semana |
|:--|--:|--:|--:|--:|--:|
| Demanda Victoria, 1 h, 14 días | 395 | 248 | 251 | 251 | **204** |
| Demanda Victoria, 1 h, 1 día | 306 | 324 | **166** | 166 | 184 |
| Demanda España, 1 h, 14 días | 2366 | 1501 | 1269 | **1259** | 1340 |
| Bicis, 1 h, 14 días | 90,6 | 63,2 | 57,8 | **57,2** | 58,7 |
| Bicis, 1 h, 7 días | 94,7 | 75,7 | 63,5 | 64,1 | **62,1** |
| Bicis, 1 h, 1 día | **45,7** | 96,0 | 58,5 | 79,5 | 69,4 |
| ETTm1 OT, 15 min, 7 días | 2,97 | 2,80 | 3,38 | 2,73 | **2,36** |
| ETTm1 HUFL, 15 min, 7 días | 4,03 | 4,65 | 4,62 | 4,30 | **3,88** |

- Con horizontes de una semana o más, "solo semana" mejora al defecto en 5 de 7 casos (4 de esta tabla y la demanda cada 30 min), entre un 2 y un 30 %. En los otros 2 pierde un 2 % (bicis a 14 días) y un 6 % (España).
- Con horizonte de un día pierde en los dos. No puede ser una regla ciega: debe ser **un candidato más de `compare`**.
- En datos de 15 min, donde la semana falta, el defecto pierde contra repetir el pasado en los dos casos.
- El repositorio ya midió hora contra día para 5 a 30 min y decidió no tocar nada (`c44a727`), pero con horizontes de una hora y un día. La semana y los horizontes largos no se midieron.

## 5. Qué cambiar y dónde

**En el texto de las respuestas y las instrucciones (lo más barato)**
- `INSTRUCTIONS` reglas 5 y 8, `FUTURE_EXOG_HINT`, `FutureExogNotice` (`mcp/server.py`): separar tres casos. Lo que sale de la fecha
  (festivos, fin de semana) el agente lo puede escribir, y lo dice. Lo desconocido (temperatura) va fuera del plan o estimado desde el pasado, y entonces se mide también con la estimación. Lo inventado sigue prohibido.
- Adelantar a `profile` el aviso de las exógenas futuras.
- Avisar en `backtest` y `compare` de que las exógenas de cada fold son las observadas.

**En el skill**
- Un cierre distinto: "este resultado es el primer candidato; llama a `get_code`, guarda el script y mejóralo sobre los mismos folds".
- Qué hacer cuando nadie contesta: seguir con la opción prudente y decirlo.
- Recortarlo. 28.000 caracteres antes de empezar, y buena parte son prohibiciones.

**En el motor**
- El fallo de `month`; el candidato semanal; el baseline semanal; la zona del calendario.

**En skforecast**
- `FE-05` (`compare_forecasters`) es la pieza que permite que el código exportado compare los candidatos del agente con el del servidor.
- `FE-06` (festivos) desbloquea `FEAT-holidays`.
- Ninguna función nueva es necesaria para llegar a 255: el brief ya lo hace con lo que hay.

## 6. ¿Herramienta completa o primer candidato con código?

Recomiendo **primer candidato rápido más código exportado**. Razones:
- El motor es rápido (segundos por backtest) y sus reglas no van a cubrir la temperatura estimada, la Navidad y los ensembles sin crecer mucho.
- Los agentes escriben ese código bien. Lo que no hacen es partir de skforecast. Si el script del servidor es el punto de partida, la entrega usa skforecast.
- La promesa de reproducibilidad no se pierde: el script del servidor es determinista, y lo que añade el agente queda separado y medido.

Condición: el primer candidato tiene que ser bueno. Con el defecto actual (373, peor que repetir la semana) el agente lo descartaría con razón, como hizo con ForecasterRecursive.
Por eso el arreglo del motor y el cambio del skill van juntos. Uno solo no creo que baste (suposición).

## 7. Relación con el roadmap de skforecast-ai

| Tema | Fila |
|:--|:--|
| Festivos | `FEAT-holidays` (P3, bloqueada por `FE-06` de skforecast) |
| Exógenas solo con pasado en foundation | `FEAT-foundation-past-only-exog` (P4). Con la temperatura de por medio, subiría a P3 |
| Hiperparámetros | `FEAT-hpo` (P3, L). Aquí los 600 árboles con MAE dan 14 MW: no es lo primero |
| Citar el margen de `compare` | `LLM-compare-margin` (P4). Ojo: hoy ese margen es contra un baseline débil |
| Fuga, `month`, semana, baseline, zona del calendario, modo "candidato y código" | Sin fila. `month` y el aviso de fuga encajan en P1 o P2 según la escala del propio documento |

## 8. No comprobado

- Ninguna sesión nueva con un agente: que los cambios de texto lo retengan es una suposición. Prueba propuesta: 3 sesiones con el servidor local cambiado, el mismo problema (unos 0,5 USD equivalentes y 12 min cada una en el piloto).
- El plan de foundation a través del servidor, y la instalación con el extra.
- Varias series (`ForecasterRecursiveMultiSeries`) y datos diarios.
- El coste en tokens de las respuestas repetidas (cada una repite el perfil y el plan; `compare` ocupa 7.800 caracteres). No parece decisivo.
- La escalera usa el motor del repositorio (0.7.0 en desarrollo). `git diff v0.6.0 HEAD` está vacío en `recommendation`, `profiling`, `execution` y `rendering`, así que vale para la 0.6.0.
