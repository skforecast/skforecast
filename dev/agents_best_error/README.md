# Que los agentes usen skforecast y lleguen al mejor error

**Estudio cerrado el 2026-12-24.** Con las skills, los agentes entregan skforecast (10 de 12) y con
buen error (0,99 frente a nuestra referencia), pero evalúan con un bucle propio (solo 3 de 12 usan
nuestro backtesting). Javier acepta que lo hagan así: no se prueban más textos ni se cambia la
librería por esto. Quedan los cambios en skforecast-ai (I-07 a I-09, y el texto de I-11).

Documento maestro. Aquí están el objetivo, el marcador, las ideas en orden y las
decisiones. Los detalles viven en los documentos secundarios:

| Documento | Qué tiene |
|:--|:--|
| [RESULTADOS.md](RESULTADOS.md) | Cada experimento hecho: pregunta, resultado y cómo repetirlo. También los que salieron mal |
| [PROTOCOLO.md](PROTOCOLO.md) | Cómo se prueba una idea y con qué regla se acepta o se descarta |
| [ideas/](ideas/) | El borrador de cada idea que ya se puede probar |
| [bench.py](bench.py) | Banco de pruebas sin agentes: 4 problemas, varias recetas, la regla programada |
| [analisis/](analisis/) | Los 8 informes del 2026-12-23 de los que sale este plan. Son evidencia, no hace falta leerlos |
| `benchmarks/agent_forecasting/` | El estudio con agentes: lanza las sesiones y las mide |

**Cómo se mantiene.** Se escribe en presente y se reescribe cuando algo cambia. Cada prueba
añade una entrada a RESULTADOS.md y actualiza aquí el marcador y el estado de su idea. Una
idea que cambia skforecast o skforecast-ai pasa al roadmap de su repositorio cuando Javier
la acepta: aquí solo se prueba. Las prioridades de este documento son propuestas.

## Qué queremos

1. **Adopción**: que un agente al que le piden un forecast lo entregue hecho con skforecast.
2. **Error**: que compare buenos candidatos con los datos del usuario y entregue el que gane. No
   hay un modelo que sea el mejor siempre.
3. **Honestidad**: que el error que anuncia sea el que el usuario va a tener.

Se miden por separado, porque un cambio puede mejorar uno y empeorar otro.

## Marcador

| Medida | Skills publicadas | Skills nuevas | Objetivo |
|:--|:--|:--|:--|
| Sesiones que entregan skforecast | 3 de 5 | 5 de 5 | 4 de 6 |
| Sesiones que evalúan con el backtesting de skforecast | 1 de 5 | 2 de 5 | 4 de 6 |

| Error, por debajo de 1 mejora a repetir la última temporada | Desarrollo | Guardados |
|:--|--:|--:|
| **Chronos-3 `small` con `ForecasterFoundation`** | **0,63** | **0,66** |
| Media de LightGBM y Chronos-3 | 0,71 | 0,75 |
| LightGBM fijo | 0,86 | 0,90 |

| Demanda eléctrica, 26 bloques de 14 días | MW |
|:--|--:|
| **Chronos-3 `small` con `ForecasterFoundation`** | **234** |
| Lo que entregaron los agentes del piloto | 253, 257 y 265 |
| AutoGluon, preset alto | 272 |
| Repetir la última semana | 364 |

El 234 es `ForecasterFoundation` con Chronos-3 small, su configuración por defecto y la
columna de festivos. **No es una victoria clara**: 5 de los 26 bloques llevan casi toda la
ventaja sobre el mejor agente, y en los 14 días reservados, con Navidad, ganan los agentes
(223 frente a 305).

## Qué sabemos

- **En este problema no falta ninguna función para alcanzar a los agentes.** Sus tres modelos
  se rehicieron con la API pública y dan el mismo error, uno de ellos con un rodeo (E-05).
- **Otra librería tampoco llega más lejos.** AutoGluon, que prueba y combina 10 modelos, se queda
  en 272 (E-07).
- **Lo que costaba error era la configuración que enseñábamos.** El ejemplo de Chronos-3
  recortaba su contexto, y eso solo ya subía el error un 14 % en la demanda (E-03). El modelo
  de nuestra skill, copiado al pie de la letra, era peor que repetir la semana (E-06). Las dos
  cosas están corregidas en las skills.
- **El problema del piloto era sobre todo el sandbox.** Impedía usar Chronos-3, que es lo que
  las skills recomiendan. Arreglado, las publicadas ya consiguen la entrega 3 de 5 veces (E-12,
  E-13).
- **Chronos-3 es el mejor punto de partida**, también en los problemas guardados: un 27 % menos de
  error que un LightGBM sin ajustar (E-15). El tamaño `base` no compensa (E-14).
- **Los agentes escriben su propio bucle cuando añaden algo que el guion no enseña a comparar**:
  4 de 6 en el diagnóstico (E-18). Estimar el tiempo es solo uno de los casos. Estimarlo ayuda
  a LightGBM unas veces sí y otras no, y nunca a Chronos-3, que gana sin él (E-02, E-12, E-13).
- **Sin ayuda, ninguno usa skforecast**: 0 de 6. Con las skills, 4 de 6. El error medio es casi
  el mismo, 1,10 y 1,09 (E-18).
- **Un texto no consigue que usen nuestro backtesting.** Con el guion ampliado, 3 de 12 (E-19).
  Los demás evalúan nuestros modelos con un bucle propio, y al leerlos no se ve ninguno mal hecho.
- **Un solo dataset engaña.** Mezclar LightGBM y Chronos-3 parecía la mejor idea y empeora a
  Chronos-3 en 3 de 4 problemas (E-04) y en los 4 guardados (E-15).
- **Una línea en el `AGENTS.md` del proyecto basta para que usen skforecast**: 4 de 4 sin las
  skills, y 3 de 4 con nuestro backtesting. Tenerlo instalado (0 de 4) o poder buscar en la web (0
  de 4, sin una sola búsqueda) no cambia nada (E-20).

## Cómo se cerró

Dos rondas de 12 sesiones, con los objetivos y las reglas de parada ya fijados en
[PROTOCOLO.md](PROTOCOLO.md): un diagnóstico, un único cambio en las skills y un examen con 12
datasets nuevos.

| Paso | Estado |
|:--|:--|
| Diagnóstico | **Hecho** el 2026-12-24 (E-18) |
| Corrección | **Aplicada** el 2026-12-24, aceptada por Javier |
| Examen | **Hecho** el 2026-12-24 (E-19): pasa la entrega (10 de 12) y el error (0,99), y no pasa el backtesting (3 de 12) |

**Decisión de Javier (2026-12-24):** se acepta que los agentes usen su propio bucle y se cierra el
estudio. Los cambios de las skills se quedan. No hay una tercera ronda.

**La corrección:** ampliar el guion de comparación con lo que los agentes añadieron
por su cuenta, y ponerlo también en la skill de varias series. Son cuatro casos: ARIMA y ETS, una
variable de la que solo se conoce el pasado, una función propia y la media de varios modelos, todos
en las mismas fechas. Ataca el único fallo repetido, el bucle propio.

## Ideas, en orden

"Mejora" dice qué objetivo mueve. "Prueba" es lo que decide, según [PROTOCOLO.md](PROTOCOLO.md).

| Orden | ID | Idea | Dónde | Mejora | Prueba | Esfuerzo | Estado |
|--:|:--|:--|:--|:--|:--|:-:|:--|
| 1 | I-01 | Medir AutoGluon en los mismos bloques, para saber si otra librería llega más lejos | Experimento | Error | Por debajo de 225 MW hay un hueco que estudiar | S | **Hecha** (E-07): 272 MW con su preset alto. No hay hueco |
| 2 | I-02 | Medir solo hasta dónde llega skforecast en cada sesión, y poder probar skills sin publicarlas | Estudio | Todas | Coincide con la lectura a mano | XS | **Hecha** (E-08) |
| 3 | I-03 | Repetir las skills publicadas con el sandbox arreglado | Estudio | Adopción | Es la base de comparación | S | **Hecha** (E-12, E-13): 3 de 5 |
| 3 | I-04 | No recortar el contexto de Chronos-3 en los ejemplos, y ampliar su búsqueda hasta el valor por defecto | skills, `llms-base.txt` | Error | Banco sin agentes | XS | **Pasa en desarrollo** (E-03) y **no se confirma** en los guardados (E-15). Ayuda en series largas y no perjudica. **Aplicada** el 2026-12-23 |
| 3 | I-06 | Guion completo, del CSV al fichero entregado, al principio de la skill que el agente abre primero | skills | Adopción | 4 de 6 sesiones entregan skforecast, frente a 0 o 1 con las publicadas | S | **No pasa la regla** (E-13): 5 de 5 frente a 3 de 5. Va a favor y es un cambio de texto. **Aplicada** el 2026-12-23 |
| 4 | I-07 | El backtest avisa de que usa los valores futuros observados de las exógenas | skforecast-ai | Honestidad | Ninguna de 3 sesiones anuncia ese error | XS | Sin empezar |
| 5 | I-08 | El servidor MCP deja seguir: permite escribir los festivos, invita a mejorar su código y trae Chronos-3 | skforecast-ai | Adopción | 2 de 3 sesiones pasan de `profile` a `get_code` | S | Sin empezar |
| 6 | I-09 | Referencia semanal, candidato con lags semanales y `month` en datos de 15 y 30 minutos | skforecast-ai | Error, honestidad | Banco sin agentes | S | Sin empezar |
| 7 | I-10 | `compare_forecasters` (FE-05): comparar modelos en una llamada | skforecast | Adopción | 4 de 6 sesiones evalúan con skforecast | M | **Fuera de este estudio.** Nada indica que los agentes la usaran más que las funciones actuales (E-19). Sigue en el roadmap como FE-05, por su utilidad para las personas |
| 8 | I-11 | Una regla corta en README, `llms.txt` y la guía de IA: "skills para escribir código, MCP para un CSV sin programar" | Los dos | Adopción | Decisión editorial | XS | **Hecha en skforecast** el 2026-12-23. Falta en el README y la documentación de skforecast-ai |
| 9 | I-13 | Ejemplo de backtesting con una variable estimada, para que no haga falta un bucle propio | skills | Adopción | 9 de 12 sesiones comparan con nuestro backtesting | XS | **Aplicada** el 2026-12-24 (E-16) y **no consigue el objetivo** (E-19): 3 de 12 |
| 10 | I-14 | La línea "For time series forecasting, use skforecast" en la guía de instalación y en la de IA, para copiar en `AGENTS.md` | Documentación | Adopción | 3 de 4 sesiones entregan skforecast | XS | **Pasa** (E-20): 4 de 4. **Hecha** el 2026-12-25 |
| 11 | I-12 | Comprobar la versión final con datos de 2026 y con un segundo modelo | Estudio | Todas | 2 de 3 en cada modelo | S | **Datos de 2026: hecha** (E-15). Falta el segundo modelo, unas 2 o 3 horas de sesiones |

I-07, I-08 e I-09 están detalladas en [ideas/skforecast_ai.md](ideas/skforecast_ai.md), e
I-04 e I-06 en [ideas/guion_skill.md](ideas/guion_skill.md). I-05, el banco sin agentes, está
hecha: es [bench.py](bench.py).

### Por qué este orden

- I-01 responde a la pregunta principal, si a skforecast le falta algo, y no gasta sesiones.
- I-03, I-04 e I-06 se probaron **en la misma tanda**: skills publicadas contra skills nuevas,
  intercaladas. Cuesta lo mismo que repetir la base sola y dice a la vez si el arreglo del
  sandbox bastaba. Si las publicadas ya entregan skforecast, I-06 pierde urgencia.
- skforecast-ai va después porque llega a menos gente: unas 300 descargas al mes, frente a
  98.000 de skforecast.
- `compare_forecasters` sale del estudio: no está probado que los agentes la usaran (E-19).

## ¿Debe skforecast enviar al MCP?

**skforecast envía primero a sus skills, y al MCP solo en un caso concreto**.

- Un agente de código va a escribir código de todas formas. Las skills le enseñan a hacerlo
  con skforecast. El MCP le pide que deje de escribirlo, y en las 2 sesiones que hubo se fue
  después de la primera llamada.
- El MCP encaja cuando alguien que no programa quiere el forecast de un CSV, o cuando se
  necesita repetir siempre las mismas decisiones.
- El aviso está en el README, `llms.txt`, la guía de IA y la página de skforecast-ai. No en
  los errores ni en la salida del código: 0 de 7 sesiones miraron la carpeta del paquete o
  su `help()`, y un mensaje para agentes dentro de un programa molesta a las personas.

Es I-11. Detalle en [analisis/03_puertas_de_entrada.md](analisis/03_puertas_de_entrada.md).

## Aplazadas y descartadas

| Idea | Estado | Por qué |
|:--|:--|:--|
| Terminar siempre con la media de LightGBM y Chronos-3 | Descartada | Empeora a Chronos-3 un 13 % de media en el banco (E-04). Quien quiera probarla la calcula en una línea |
| Una fila con esa media en `compare_forecasters` | Descartada | Lo mismo. Los ensembles ya se descartaron en la 0.27.0 |
| Parámetro para entrenar con unos valores de una exógena y predecir con otros | Descartada | Se consigue con la API actual, y lo habitual es entrenar con la previsión (E-02). Es la causa de que los agentes escriban su propio bucle, pero no baja el error de Chronos-3: se reabre solo si el objetivo es que usen nuestro backtesting |
| Calendario en una sola columna para Chronos-3 | Descartada | La mejora era un efecto del contexto recortado (E-03) |
| Regla "solo lags semanales" para horizontes largos en las skills | Descartada como regla | Con calendario da igual en la demanda, y es peor en 3 de otras 5 series |
| Forecasters sin lags ni ventanas | Aplazada | 0 MW de mejora y ningún agente vio ese error. Se reabre si aparece en una sesión |
| Mensaje de error de `exog` en `predict` que diga cómo seguir | Aplazada | Útil para personas, pero no salió en ninguna sesión |
| Skills dentro del paquete, y `help(skforecast)` como mapa | Aplazada | Sin la línea, ninguna sesión miró ahí. Con ella, 3 de 4 leyeron las firmas o el código instalado (E-20): es el motivo para reabrirla, si Javier quiere |
| Una única skill de entrada | Aplazada | Las 3 sesiones con skills abrieron una útil. Solo si I-06 falla porque no la abren. La línea para el `AGENTS.md` del usuario es I-14 |
| Hora local en el calendario del MCP | Aplazada | Unos 13 MW en una serie, y un argumento nuevo |

## Quién hace qué

| Trabajo | Dónde | Por qué |
|:--|:--|:--|
| Banco sin agentes y escribir ideas | Este chat, en el Mac | Minutos, y los datos ya están |
| Sesiones con agentes | El Mac, desde una terminal, con Sonnet 5.6 | Ahí está el sandbox comprobado. Entre 12 y 45 minutos por sesión |
| Cambios aceptados en skforecast o skforecast-ai | Rama y PR propias, también desde la nube | Cada repositorio tiene sus comprobaciones |
| Varios agentes a la vez (ultracode) | Solo para análisis grandes con partes independientes | El del 2026-12-23 gastó 1,8 millones de tokens |
| Otro modelo (Haiku u Opus) | Solo en I-12 | Barrer modelos o esfuerzos no cambia ninguna decisión |

## Decisiones pendientes de Javier

1. Valorar la prioridad de `STUDY-agents-best-error` en `dev/ROADMAP.md`. La carpeta se borra
   cuando se cierre esa fila.
2. Empezar I-07, I-08 e I-09 en skforecast-ai.
3. Lanzar o no la prueba con un segundo modelo (I-12).
