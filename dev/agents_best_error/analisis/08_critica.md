# Revisión crítica de los siete informes

23 de diciembre de 2026. MAE en MW en los 26 bloques de `energy_demand`, salvo que se diga otra cosa. "Comprobado" es lo que he
ejecutado o contado yo; lo demás se atribuye a su informe. Scripts en esta carpeta.

## 1. Conclusión

1. **No parece faltar ninguna función para igualar a los agentes en este problema.** El mejor agente da 253; Chronos-3 con su contexto por defecto
   y el festivo, 234, con `ForecasterFoundation` tal cual. Lo que no sabemos es si otra librería baja de ahí: nadie ha ejecutado ninguna.
2. **La base del estudio está anulada y nadie la pone como primer paso.** El sandbox impidió usar Chronos-3, que es justo lo que las skills
   recomiendan y lo que da el menor error. Antes de reescribir skills hay que repetir las sesiones con las actuales.
3. **La mezcla con Chronos-3 no debe ser el consejo por defecto.** Su mejora salía de un Chronos-3 recortado a 4096. Con el contexto por defecto
   no gana a Chronos-3 solo (233 frente a 234), y en bicicletas y gasolina lo empeora. Es un candidato más.
4. **Los lags cortos no son la causa.** Con calendario local y festivo, los tres grupos de lags dan 277, 286 y 280. La palanca es el calendario.
5. **Dos propuestas se apoyan en errores que ningún agente vio**: el de `exog` en `predict` y el de "sin retardos" salen 0 veces en las 7 trazas.

## 2. Lo que he comprobado

| Qué | Resultado | Script |
|:--|:--|:--|
| Contexto de Chronos-3, 4096 a 32768 | -34,9 (error estándar 11,2), 19 de 26 bloques. Se mantiene sin los 5 bloques peores (-35,1) | `sel.py` |
| Agente mcp a Chronos-3 por defecto | -19,5 (13,2), intervalo del 90 % de -42,0 a 0,6. Sin los 5 bloques peores, solo -3,9 | `sel.py` |
| Agente mcp a mezcla | -20,2 (8,0), 21 de 26 | `sel.py` |
| Chronos-3 por defecto a mezcla | -0,7 (6,5), 15 de 26: empate | `sel.py` |
| Temperatura con `past_only_exog`, que nadie había medido | 234 frente a 234 (+0,3, error estándar 4,8). No aporta | `chr.py` |
| Calendario en una columna, con contexto por defecto | 236 frente a 234 con el festivo (+2,3, error estándar 3,4). La mejora de 269 a 261 desaparece | `chr.py` |
| Tiempo de Chronos-3 small por defecto con festivo | 107 s para 27 predicciones, con 4 hilos | `chr.py` |
| Bicicletas, 14 días, 13 bloques: mejor forecaster / Chronos-3 / media | Con 4096: 55,5 / 49,1 / 49,4. Por defecto y festivo: 55,5 / 43,2 / 47,4 | `ck/bike_chr.py` |
| Contexto 2048 o por defecto, benchmark del repositorio, Chronos-3 small | Solo cambia en 6 de 32 casos: mejora en 3 y empeora en 3. Media geométrica de los 6, -0,4 %. Bicicletas -16 %, ETTm1 **+17 %**, con 24 pasos | `ctx.py` |
| Lags cortos / cortos y semana / solo semana, sin calendario | 688 / 607 / 332 | `cal.py` |
| Los mismos, con calendario local y festivo | 277 / 286 / 280 | `cal.py` |
| Elegir por backtesting en 4 problemas, relativo a LightGBM | Elegida 0,723, Chronos-3 siempre 0,719, mezcla siempre 0,823 | `sel.py` |
| Embudo de las 7 trazas | Se confirma: 0 de 6 usan `backtesting_*`; 1 de 6 entrega skforecast | `funnel.py` de design |
| Fallo de `month` en skforecast-ai | Se confirma: con 3 años, `h` y `min` lo reciben; `30min`, `15min` y `2h` no | llamada directa |
| Lanzador `skforecast-ai-mcp` | Instala `skforecast-ai[mcp]`, sin el extra de foundation | su `pyproject.toml` |

En los 14 días reservados el orden es otro: mcp 223, alone 225, mezcla 233, Chronos-3 305. Es una ventana con Navidad.

## 3. Contradicciones entre informes

1. **Mezcla.** gap, skills, others y mcp la recomiendan; design dice que empeora a Chronos-3 en bicicletas y gasolina. Tiene razón design. skills compara la media
   con el mejor forecaster y no enseña Chronos-3 solo: en bicicletas la media (49,4) ya no ganaba (49,1).
2. **"Elegir por backtesting gana a cualquier receta fija"** (design). Usaba Chronos-3 con 4096 en energía. Con el contexto por defecto es un empate con usar siempre Chronos-3.
   others dice lo contrario en energía (elegir 282, media 252), también con 4096.
3. **Contexto.** gap y floor piden quitar el recorte; el guion de skills lo fija en 4096 porque lo vio tardar más de 8 minutos. Lo lento es pasarle muchas columnas
   (855 s con calendario completo en gap). Con solo el festivo son 107 s y menos error. El guion debe usar el valor por defecto y solo el festivo.
4. **Lags semanales.** floor los propone como regla; skills mide que son peores en 3 de 5 series a 14 días; mcp, mejores en 5 de 7. Con calendario dan igual aquí. No hay regla.
5. **Prueba con agentes.** skills acepta con 2 de 3, entry con 2 de 5, others con 3 de 5. design calcula que hace falta 4 de 6 contra 0 de 6. Usar solo la de design.
6. **Problema de criba.** design propone la tienda porque es más corta. Pero la tienda abre `forecasting-multiple-series`, no la skill que se edita primero, y el README la
   descartó por fácil: los tres agentes dieron 5,0, 5,0 y 5,1. Sirve para mirar la adopción en varias series, no el error ni el guion de una serie.
7. **"Nadie entregó skforecast"** (brief) es cierto en `pilot2`. En el primer piloto, contaminado, mcp sí lo entregó en media mezcla.
8. **Umbral de AutoGluon.** others pone 240 y 247 sobre la cifra vieja de 252. Con 233 y 234 ya medidos hay que bajarlo a 225.

## 4. Orden recomendado

| # | Qué | Por qué ahí | Qué lo decide |
|--:|:--|:--|:--|
| 1 | Integrar embudo, `skills_ref` y `--effort`; una sola regla de decisión | Sin esto cada prueba se juzga a mano | El embudo coincide con la lectura en la tanda siguiente |
| 2 | Repetir `skills` con las skills actuales y el sandbox arreglado, 6 sesiones en energía | Es la base. Puede que el agente ya entregue `ForecasterFoundation` | 4 o más de 6 entregan: el guion pierde urgencia. 0 o 1: se sigue |
| 3 | Quitar el recorte de contexto de los ejemplos y ampliar la búsqueda | Una hora; 35 MW en este problema | Decisión editorial: aceptar que no siempre gana (ETTm1) |
| 4 | Guion del CSV al fichero, con calendario, Chronos-3 por defecto y la media como un candidato | Es la skill que se abre primero | 3 sesiones; si alguna avanza, 6. 4 de 6 contra la base |
| 5 | AutoGluon en los mismos 26 bloques, en un entorno aparte | Responde a la duda principal | Por debajo de 225 hay hueco; entre 225 y 245, no |
| 6 | skforecast-ai: aviso de exógenas observadas, textos y Chronos-3 disponible | Sin buen candidato, el agente se va con razón | 3 sesiones: al menos 2 pasan de `profile` a `get_code` |
| 7 | skforecast-ai: `month`, baseline semanal y candidato semanal, en ese orden | Arreglos pequeños del motor | Banco sin agentes: 3 % de media, ningún problema peor de un 5 % |
| 8 | Prototipo de `compare_forecasters` dentro de la skill | Solo si tras el 4 siguen con su bucle | 4 de 6 usan el backtesting de skforecast |
| 9 | Validar la skill final en la demanda de España de 2026, con otro modelo | Evita ajustar todo a Victoria | 2 de 3 en cada modelo |
| 10 | Regla "skills para código, MCP para un CSV" en README y `llms.txt` | Barato, sin efecto medido | Decisión editorial |

El 3 y el 5 no usan agentes y pueden ir en paralelo con el 2.

## 5. Lo descartado o aplazado, y por qué

- **Calendario en una columna para Chronos-3:** la mejora no aparece con el contexto por defecto.
- **Regla de lags semanales en las skills:** no aporta cuando hay calendario, y es peor en 3 de 5 series.
- **Fila de la media en `compare_forecasters` y en `compare()`:** los ensembles se descartaron en la 0.27.0 (R27 §7). La condición para reabrirlo era ML con foundation, y medido así no gana a Chronos-3 solo.
- **Forecaster sin retardos:** 0 MW, esfuerzo M y ningún agente chocó con ese error.
- **Skills en la wheel, `help()` y skill de entrada:** 0 de 7 sesiones miran el disco, y las 3 con skills abrieron una útil. Esperar.
- **AGENTS.md para el usuario:** solo si el guion falla. La prueba publicada es de un proveedor.
- **`FEAT-foundation-past-only-exog`:** mcp sugiere subirla a P3. La medida (+0,3) no lo apoya: dejarla en P4.

## 6. Lo que nadie ha mirado

- El techo: ninguna alternativa se ha ejecutado.
- `named`, el usuario que ya pide skforecast. Es probablemente nuestro caso más común y ya existe en `run.py`.
- `alone` con el sandbox arreglado: puede encontrar Chronos-3 por su cuenta y usarlo sin skforecast.
- Chronos-3 dentro del MCP. En floor, `compare` lo elige con 206 frente a 313 de LightGBM, pero el lanzador no lo instala. Pesa más que los arreglos de lags.
- Varias series y datos diarios con error real: la tienda es simulada y ya no distingue.
- Los intervalos de predicción: nadie los evalúa.
- Preguntar al agente al final por qué no entregó skforecast. Es una justificación a posteriori, pero hoy su razonamiento está vacío en la traza.

## 7. Trampas

- Victoria ya está muy usada: decenas de configuraciones en los mismos 26 bloques. Es un problema de desarrollo, no una prueba.
- Los 14 días reservados, con Navidad, ordenan al revés que los bloques. No elegir ni descartar nada con ellos.
- Cinco bloques, cuatro de ellos seguidos, llevan casi toda la ventaja de Chronos-3 sobre el agente mcp (-19,5 pasa a -3,9 sin ellos).
- Contar como éxito que el agente copie el guion. El guion da 270 en los días reservados y los agentes 223 a 266: hay que medir también el error.
- Chronos-3 puede haber visto datos públicos. El repositorio tiene una prueba con datos de 2022 y 2026 que no muestra ventaja clara (1,2 %, intervalo de -0,8 a 3,1),
  con 4 casos que no incluyen Victoria.
- Si gana Chronos-3, skforecast es una capa fina: el agente puede llamar a `chronos-forecasting` directamente. El motivo para usar skforecast es comparar y entregar con el mismo código.

## 8. No comprobado

- Ninguna sesión de agente nueva. Todo lo de adopción sigue siendo suposición.
- Las fuentes externas de others y entry, los tamaños de la wheel y las descargas.
- La escalera de mcp, las series ETT y Madrid de floor, y la potencia de design salvo el caso de 6 y 6 (p 0,03, repetido).
- El conflicto del contexto largo en ETTm1: +17 % a 24 pasos en el benchmark; mejor a 672 pasos en floor. No sé si depende del horizonte.
- Al ejecutar `funnel.py` sin argumentos vacié `design/funnel.csv`. Lo regeneré con las mismas trazas y tiene el mismo tamaño (954 bytes).
