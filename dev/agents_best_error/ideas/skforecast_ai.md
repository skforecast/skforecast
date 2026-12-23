# Propuestas para skforecast-ai

Ideas I-07, I-08 e I-09 del [README](../README.md). Las medidas están en E-10 de
[RESULTADOS.md](../RESULTADOS.md). Los cambios se harían en el repositorio `skforecast-ai`, con
su fila en su roadmap si Javier las acepta.

## Por qué se fue el agente

En las 2 sesiones con MCP hizo una sola llamada, `profile`, y siguió por su cuenta. Los textos
que había leído no le dejaban seguir:

- Prohíben escribir valores futuros, también los festivos, que se deducen de la fecha.
- Mandan preguntar al usuario, que en un encargo automático no contesta.
- Piden entregar el script tal como está y no hacer nada "de otra manera".

Que esa sea la causa es una inferencia: el agente solo escribió "Only the holidays are known in
advance, so I'm building my own script". Quedarse tampoco le convenía: el plan por defecto da
373 MW, peor que repetir la semana.

**Propuesta de papel para el MCP**: dar deprisa un primer modelo bueno y su código, y animar al
agente a mejorarlo sobre las mismas fechas. No intentar ser la herramienta completa.

## I-07. Avisar de que el backtest usa los valores observados

- **Qué**: cuando el plan lleva exógenas, `backtest` y `compare` dicen que el error se ha medido
  con sus valores reales, y que solo vale si se conocerán al predecir. En forma de condición,
  porque a veces sí se conocen.
- **Dónde**: `FutureExogNotice` en `skforecast_ai/mcp/server.py` habla hoy de lo que necesita
  `forecast`, no del error. En la API de Python no hay aviso.
- **Prioridad propuesta**: P1 o P2 según la escala de su roadmap (error engañoso sin aviso en un
  uso habitual).

## I-08. Que el servidor deje seguir

1. Separar tres casos en las reglas 5 y 8 de las instrucciones y en el `SKILL.md`: lo que sale
   de la fecha se puede escribir; lo desconocido se deja fuera, o se estima y se mide también
   estimado; lo inventado sigue prohibido.
2. Cerrar con "este es el primer candidato: llama a `get_code` y mejóralo sobre las mismas
   fechas", en lugar de "entrega el script como está".
3. Decir qué hacer si nadie contesta: seguir con la opción prudente y contarlo.
4. Que el lanzador `skforecast-ai-mcp` pueda usar Chronos-3, o que diga cómo añadirlo. Pesa más
   que cualquier ajuste de lags. Decisión pendiente: el extra trae
   PyTorch, y la descarga crece.

**Riesgo**: relajar la prohibición puede traer valores inventados. Hay que repetir su check con
agentes, sobre todo el escenario `exog_no_future`.

## I-09. El motor con datos de menos de una hora y horizontes largos

En este orden, porque arreglar `month` solo empeora la media:

1. **Referencia semanal** junto a la diaria. Las dos, porque en alguna serie gana la diaria.
2. **Candidato con lags semanales** en `compare` cuando el horizonte es de una semana o más.
   Hoy la semana no existe con datos de 15 y 30 minutos: `_seasonal_cycles` se queda con los dos
   ciclos más cortos (`recommendation/autoregressive.py`).
3. **`month`** con frecuencias múltiples: dividir `OBS_PER_YEAR` por el multiplicador
   (`recommendation/calendar.py`). Con 3 años de datos lo reciben `h` y `min`; no lo reciben
   `15min`, `30min` ni `2h`.
