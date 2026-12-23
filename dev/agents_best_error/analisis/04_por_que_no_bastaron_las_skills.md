# Por qué las 17 skills no hicieron que el agente usara skforecast

Fecha: 2026-12-23. Texto de los cambios: `edits.md`. Comprobación de sus bloques: `check_edits.py`.
"Medido" es de este informe o del brief; "leído" sale de una traza o de una skill; "supuesto" no tiene prueba.

## 1. Respuesta corta

- El agente abrió 2 skills de 17 y ninguna le dio un guion que fuera del CSV a `forecast.csv`.
- La que abrió primero tiene código, pero de otro caso: datos por hora, 10 pasos, bosque aleatorio y sin
  comparación. No entrena con todos los datos ni guarda el resultado.
- La segunda decide qué comparar, pero no tiene ningún bloque de código. El guion está en una página web, a la que
  el agente no llega.
- Con eso escribió su propio bucle. Dentro probó `ForecasterRecursive` una vez, con menos columnas que sus modelos.
- El cambio más pequeño: poner ese guion al principio de `forecasting-single-series` y quitar el actual.
  No hace falta una skill nueva de entrada.
- Falta probarlo con agentes. Aquí solo se ha comprobado que el código funciona y qué error da.

## 2. Qué hizo el agente, paso a paso (leído)

Traza `runs/pilot2/sessions/energy_demand__skills__r1/trace.jsonl`; el número es el evento del fichero.

| Evento | Qué pasa |
|---:|:--|
| 3 | Abre `forecasting-single-series` a la vez que mira el CSV. La elige solo por la descripción |
| 14 | Abre `choosing-a-forecaster`, a la que la primera skill le envía en una frase |
| 17 a 19 | Instala skforecast y LightGBM |
| 20 a 47 | Intenta bajar Chronos-3; falla por el sandbox (ya arreglado) y lo descarta |
| 84 | "Since the next fortnight's temperature is unknown, I'll test several methods on past 14-day periods" |
| 85 | Escribe `experiment.py`: importa `ForecasterRecursive`, no `backtesting_forecaster` ni `TimeSeriesFold` |
| 98 | Resultado: `recursive` 305, su LightGBM entre 282 y 298, su Ridge entre 266 y 285, la mezcla 265 |
| 128 | Se queda con la mezcla. skforecast ya no aparece en lo que entrega |

El momento exacto es el evento 85, antes de tener ningún número. El 98 solo lo confirma.

La comparación del evento 98 no era igual para todos:

| | `ForecasterRecursive` | Sus modelos |
|:--|:--|:--|
| Columnas de temperatura | 2 | 5 |
| Temperaturas futuras | una, la media de 14 ventanas | 14 predicciones, luego la media |
| Corrección con los últimos 28 días | no | probada con 0, 0,5 y 1 |
| Variantes probadas | 1 | 9 |
| Entra en la mezcla | no | sí |

Sin la corrección, su LightGBM dio 298: a 7 MW del forecaster, con más columnas.

### Los otros pilotos (primer piloto, contaminado)

- `shop_orders__skills__r1`: abre `forecasting-multiple-series`. Después no abre la de modelos fundacionales, la
  busca con `grep` (evento 119). Usa `ForecasterRecursiveMultiSeries` y `ForecasterFoundation` dentro de un bucle
  propio y entrega una regresión lineal sin skforecast.
- `shop_orders__skills__r2`: abre `forecasting-multiple-series` y `choosing-a-forecaster`. Se cortó ahí.
- Las 3 sesiones abren primero la skill con la forma de los datos (una serie o varias). 2 de 3 abren la segunda.
  Ninguna abre `backtesting-configuration`, `feature-engineering`, `baseline-forecasting` ni
  `foundation-forecasting`, aunque las dos primeras skills las citan.
- En las dos sesiones completas la forma de trabajar es la misma: una función `f(historia, fechas)` por modelo y
  un bucle sobre fechas pasadas. Las funciones de backtesting de skforecast no aceptan esas funciones.

## 3. Por qué no abrió las otras skills (supuesto, a partir de las descripciones)

- `backtesting-configuration`: "Use when the user describes how they plan to deploy or evaluate a model". La
  petición pide el error esperado, pero no describe un despliegue.
- `feature-engineering`: "Use when the user wants to improve model accuracy through feature engineering".
- `foundation-forecasting`: la descripción encaja, pero la descarga había fallado.
- La lista "Related skills" de la primera skill tiene 7 nombres. El agente siguió la frase que decía qué hacer,
  no la lista.

## 4. Consejos equivocados, contradictorios o ausentes

| Dónde | Problema | Prueba |
|:--|:--|:--|
| `forecasting-single-series`, "Complete Workflow" | `y_train` y `y_test` comparten el día del corte | 24 filas repetidas con datos por hora |
| El mismo | Bosque aleatorio como ejemplo | 55 s por entrenamiento con estos datos; LightGBM, menos de 1 s |
| El mismo | `refit=False`; `choosing-a-forecaster` pide `refit=True` para comparar | Leído |
| El mismo | No entrena con todos los datos antes de predecir ni guarda nada | Leído; `to_csv` no sale en ninguna skill |
| `choosing-a-forecaster` | 4.707 tokens y ningún bloque de código | Contado |
| El mismo, "Next Steps" 4 | "use only variables known in advance", sin salida para las demás | Leído |
| El mismo, tabla de frecuencias | Empieza en una hora; `steps` de 24 | Leído |
| `feature-engineering`, demanda eléctrica por hora | La receta va mal a 14 días | 353 a 361 contra 280 |
| `backtesting-configuration` | No avisa de que `refit=True` solo deja fijo el tamaño del entrenamiento | 297 contra 280 |
| Todas | Mezclar un modelo entrenado y uno fundacional no se menciona | Buscado |
| Todas | Pasar a hora local para el calendario no se menciona, solo los errores de zona horaria | Buscado |
| Todas | Por qué usar un forecaster y no un bucle propio no se explica | Leído |

## 5. Lo medido

### 5a. Consejos de las skills en el problema de la demanda

26 periodos de 14 días, error medio en MW, solo funciones públicas, mismo LightGBM (`e1.py`).

| Configuración | Error |
|:--|--:|
| Receta de `feature-engineering` adaptada a medias horas, en UTC | 361 |
| La misma, en hora local | 353 |
| Retardos de la fila "Hour" de `choosing-a-forecaster`, en hora local | 295 |
| Retardos de una y dos semanas | 289 |
| Más día del año y minuto | 287 |
| Más festivos | **280** |
| Esta última, en UTC | 288 |
| Esta última, con el tamaño de entrenamiento fijo (por defecto) | 297 |

### 5b. "A 14 días, usa solo retardos de una y dos semanas" no es una regla general

Era uno de los huecos ya encontrados. Con 5 series por hora (`e3.py`), a 14 días esos retardos dan entre un 3 %
menos y un 20 % más de error que los de la skill; son peores en 3 de las 5 series. A 24 horas son peores en
las 5 (del 11 % al 106 %). `[1, 2, 3, 24, 168, 336]` queda siempre entre -7 % y +3 %. El consejo correcto es probar los dos grupos.

### 5c. `objective="mae"` tampoco es una regla

En la demanda baja el error de 297 a 283. En las otras 5 series, con dos horizontes, es peor en 7 de 10 casos
(`e5.py`). En el guion es un candidato más.

### 5d. Temperatura desconocida (`e2.py`, `refit=False`)

| Qué se hace | Error |
|:--|--:|
| Dejarla fuera | 284 |
| Una ventana del año anterior | 323 a 332 |
| Cinco ventanas y media de las predicciones | 283 a 286 |
| Media de once ventanas como una sola columna | 281 |
| La observada (trampa) | 184 |

Con las funciones públicas y un solo año anterior, estimarla casi no aporta. El brief midió más ganancia (de 275 a 255) con
22 ventanas de dos años, más columnas y reentrenando. Por eso el texto propone dejarla fuera primero y
quedarse con la estimación solo si gana. Usar una sola ventana empeora.

### 5e. El guion propuesto, en dos problemas

| Modelo | Demanda (MW) | Bicis (usuarios) |
|:--|--:|--:|
| Repetir la última semana | 364 | 62 |
| `ForecasterRecursive`, el mejor de los tres | 283 | 56 |
| Regresión propia (LightGBM), mismas columnas, sin retardos | 294 | 100 |
| Media del mejor y Chronos-3 | **259** | **49** |

- La mezcla baja el error un 8 % y un 12 % sobre el mejor forecaster. Son dos series, no una regla.
- La regresión propia se reentrena en cada periodo y el forecaster cada cuatro, así que no parte en desventaja.
- La regresión propia falla en las bicis; lo más probable es que sea porque la demanda crece y ella no ve el nivel reciente.
- En los 14 días reservados, lo que entrega el guion (sin la mezcla) da 270. Los agentes dieron 225, 266 y 223.
  Seguir el guion al pie de la letra no mejora ese periodo: es el punto de partida, no el final.
- Chronos-3 con su contexto por defecto (32.768 valores) no había terminado a los 8 minutos, aproximadamente, y lo paré (la
  máquina estaba cargada). Con 4.096 tardó de 26 a 39 s. El guion lo fija en 4.096.

## 6. Una skill de entrada o editar las que hay

| | Editar las dos primeras | Skill nueva que dirige a las demás |
|:--|:--|:--|
| ¿La abrirá el agente? | Sí: 3 de 3 sesiones abren una de ellas primero | No se sabe: compite con ellas |
| Pasos hasta el guion | 1 | 1 si acierta; 2 si no |
| Tokens | La de una serie pasa de 1.670 a unos 2.600 | Otra descripción siempre cargada y otro fichero |
| Mantenimiento | Ninguna pieza más | Repite lo que dicen dos skills |

Recomendación: editar. La skill de entrada solo si la prueba falla porque el agente no abre estas dos.

## 7. Orden propuesto

1. `forecasting-single-series`: descripción y guion, en lugar de "Complete Workflow" (cambio 1 de `edits.md`).
2. `forecasting-multiple-series`: lo mismo, más corto (cambio 2).
3. `choosing-a-forecaster`: enviar al guion y corregir el punto 4 (cambio 3).
4. `feature-engineering` y `backtesting-configuration`: tres correcciones de una línea (cambios 4 y 5).

Prueba: 3 sesiones con las skills actuales y 3 con las editadas, con el sandbox ya arreglado, unos 0,5 USD cada
una. Hay que repetir las actuales porque las del piloto no pudieron usar Chronos-3.
Sirve si al menos 2 de 3 entregan un `forecast.py` que predice con skforecast y el error en los 26 periodos no
empeora respecto a las actuales. Se descarta si 0 o 1 de 3 lo hacen.

El ejemplo del guion no usa los datos del estudio. Si los usara, la skill daría la respuesta al agente evaluado.

## 8. No comprobado

- Ninguna sesión de agente con las skills editadas. Que el guion cambie la elección es una suposición.
- Por qué el agente no usó `backtesting_forecaster`: el texto de su razonamiento está vacío en el evento 67.
- Si la cuenta con la que se ejecutan las sesiones influye en la librería elegida.
- El cambio 2 se ejecutó con 3 series diarias de consumo eléctrico, sin comparar su error con nada.
- La mezcla con Chronos-3, solo en dos series. Los tiempos, con la máquina muy cargada por otros procesos.
- Los límites de `generate_ai_context_files.py --check` con los cambios puestos: los tokens son una estimación.
