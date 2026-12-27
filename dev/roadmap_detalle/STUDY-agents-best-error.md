# STUDY-agents-best-error

Detalle de la fila STUDY-agents-best-error de [`dev/ROADMAP.md`](../ROADMAP.md)
(sección 8). La prioridad, lo que requiere y el orden están en la fila. Este fichero se
borra con la PR que cierre la fila.

Pregunta del estudio (2026-12-23 y 24): si a un agente de código le piden un forecast sin
nombrar librería, ¿qué hace que lo entregue con skforecast, con buen error y diciendo la
verdad sobre él?

## Estado vigente (2026-12-27)

- **El estudio está cerrado** y sus cambios, aplicados en la PR #1638: los guiones de
  `forecasting-single-series` y `forecasting-multiple-series`, Chronos-3 sin recortar su
  contexto, la regla "skills para escribir código, MCP para un CSV sin programar" y la línea
  para el `AGENTS.md` del usuario en las guías de instalación y de IA.
- **Queda por decidir**, sin empezar:
  1. Repetir la prueba con un segundo modelo. Todo lo medido es de un solo agente (Claude
     Code con Sonnet 5.6), con una sesión por problema. Son unas 2 o 3 horas de sesiones.
  2. Que `help(skforecast)` sirva de mapa, o incluir las skills en el paquete. Con la línea
     en `AGENTS.md`, 3 de 4 sesiones leyeron las firmas o el código instalado para aprender
     la API. Sin ella, ninguna miró ahí.
- **Los cambios en skforecast-ai** se siguen en su repositorio (`dev/handoff_agents.md`).

## Qué sabemos

| Situación | Problemas | Entregan skforecast | Comparan con nuestro backtesting |
|:--|--:|--:|--:|
| Sin ayuda | 6 | 0 | 0 |
| Con las skills nuevas | 6 | 4 | 2 |
| Con las skills finales, datasets nuevos | 12 | 10 | 3 |
| Sin skills, con búsqueda web | 4 | 0 | 0 |
| Sin skills, con skforecast instalado | 4 | 0 | 0 |
| Sin skills, con la línea en `AGENTS.md` | 4 | 4 | 3 |

- **Las skills cambian la librería, no el error medio.** Relativo al candidato de las skills con
  mejor backtesting: 1,09 con ellas y 1,10 sin ellas en los 6 primeros problemas; 0,99 en los
  12 nuevos, donde no hubo sesiones sin ayuda.
- **Los agentes evalúan con un bucle propio**, aunque la skill traiga el guion. Al
  principio parecía que solo cuando añadían algo que el guion no comparaba, pero siguió pasando
  después de ampliarlo. Al leer las 12 sesiones finales no aparece ninguna que use datos futuros
  al evaluar. Javier lo acepta (2026-12-24): no se
  prueban más textos ni se cambia la librería por esto.
- **La línea en `AGENTS.md` es una orden**: mide que el agente la obedece, no que prefiera
  skforecast. Los 4 problemas son de los que ya salían bien con las skills. La línea y las
  skills juntas no se han medido.
- **Con la web disponible no buscaron ni una vez.** La petición dice que se trabaje como si hoy
  fuera el último día del fichero, y eso pudo frenarlos.
- **No falta ninguna función para igualar a los agentes** en la demanda eléctrica de Victoria (26
  bloques de 14 días, MAE en MW): Chronos-3 `small` con `ForecasterFoundation`, 234; los agentes,
  de 253 a 265; AutoGluon con su preset alto, 272; repetir la semana, 364. No es una victoria
  clara: 5 de los 26 bloques llevan casi toda la ventaja, y en la quincena de Navidad ganaron
  los agentes.
- **Chronos-3 es el mejor punto de partida**: un 27 % menos de error que un LightGBM fijo, sin
  ajustar, en 4 problemas guardados. El tamaño `base` no compensa: +2,3 % de error de media y
  el doble de tiempo en la demanda.
- **Recortar el contexto de Chronos-3 a 2048** subía el error un 14 % en la demanda y un 10 % en
  bicis por horas. En los 4 problemas guardados la diferencia no es concluyente.

## Descartado o aplazado (para no repetir trabajo)

| Idea | Estado | Por qué |
|:--|:--|:--|
| Entregar siempre la media de LightGBM y Chronos-3 | Descartada | Empeora a Chronos-3 un 13 % de media, en los problemas de desarrollo y en los guardados |
| Parámetro para entrenar con unos valores de una exógena y predecir con otros | Descartada | Se consigue con `backtesting_forecaster(refit=False)`; está explicado en la skill. A LightGBM le baja el error un 2 y un 5 %, y a Chronos-3 no le ayuda |
| Calendario en una sola columna para Chronos-3 | Descartada | La mejora era un efecto del contexto recortado |
| Regla "solo lags semanales" en horizontes largos | Descartada como regla | Con calendario da igual en la demanda, y es peor en 3 de otras 5 series |
| `compare_forecasters` (FE-05) para que los agentes usen nuestro backtesting | Fuera del estudio | Nada indica que la usaran más que las funciones actuales. FE-05 sigue por su utilidad para las personas |
| Forecasters sin lags ni ventanas | Aplazada | Con una media móvil larga se obtiene el mismo error |
| Mensajes para agentes en los errores o al importar | Descartada | Ninguna sesión sin la línea miró el paquete, y molestan a las personas |

## Cómo consultarlo o repetirlo

Todo se borró después del commit `7d82b85b4` (PR #1638). Se lee con
`git show 7d82b85b4:<ruta>` y se recupera con `git restore --source 7d82b85b4 -- <ruta>`:

| Ruta | Qué es |
|:--|:--|
| `benchmarks/agent_forecasting/` | Lanza las sesiones en un sandbox, las mide y tiene los 21 problemas. `README.md` explica cómo usarlo |
| `dev/agents_best_error/RESULTADOS.md` | Los 20 experimentos (E-01 a E-20), con sus límites |
| `dev/agents_best_error/PROTOCOLO.md` | Las reglas fijadas antes de cada ronda |
| `dev/agents_best_error/bench.py` | Banco de pruebas sin agentes |
| `dev/agents_best_error/ideas/check_guion.py` | Ejecuta los guiones de las skills con datos reales. Necesita `benchmarks/agent_forecasting/`. Conviene recuperarlo si cambian esos guiones |

Las sesiones completas y las predicciones no están en git: las guarda Javier en su Mac, fuera
del repositorio.
