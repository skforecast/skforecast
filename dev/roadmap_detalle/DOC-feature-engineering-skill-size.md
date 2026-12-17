# DOC-feature-engineering-skill-size

Detalle de la fila DOC-feature-engineering-skill-size de [`dev/ROADMAP.md`](../ROADMAP.md)
(sección 8). La prioridad, lo que requiere y el orden están en la fila. Este fichero se
borra con la PR que cierre la fila.

## Estado vigente (2026-12-09)

- **Qué es**: reducir el tamaño de `skills/feature-engineering/SKILL.md` moviendo el
  detalle de su sección "Rolling Features (Window Statistics)" a
  `skills/feature-engineering/references/rolling-stats-reference.md`, que ya existe y que
  el `SKILL.md` ya enlaza. Sin empezar. La fila, su prioridad (P3) y su alcance son una
  propuesta, por valorar (pedida por Javier el 2026-12-09).
- **Por qué**: `--check` falla cuando un `SKILL.md` pasa de 6.500 tokens (límite
  `SKILL_MAX_TOKENS` de `tools/ai/generate_ai_context_files.py`, que entra con #1586), y la
  CI lo ejecuta en cada PR a `main` y a las ramas de release. El fichero está a 256 tokens
  del límite y su última edición sumó 274, así que la próxima PR que lo toque, aunque sea
  de otro tema, puede fallar por el tamaño.
- **Medidas** (tokens = caracteres // 4, con
  `python tools/ai/generate_ai_context_files.py --tokens`, sobre la rama de #1586 en
  `81f8ed319`):
  - `SKILL.md`: 6.244 tokens (96 % del límite), en 461 líneas.
  - Sus secciones mayores: "Rolling Features (Window Statistics)", 1.918 tokens en 120
    líneas; "Categorical Exogenous Variables", 916; "Calendar Features", 868; "Common
    Mistakes", 669; "Combining Features", 561.
  - `references/rolling-stats-reference.md`: 2.726 tokens, de un límite de 5.500 para una
    referencia. Con la sección entera quedaría en unos 4.650, dentro del límite.
- **Crecimiento**: unos 150 tokens al mes desde junio (dato de Javier, 2026-12-09; sin
  comprobar en la sesión que escribió este fichero, cuyo clon solo tenía historial desde
  el 2026-11-16). Comprobado en ese clon: 5.903 tokens el 2026-11-16, 5.970 el 2026-11-25
  (`2d9d8b6`, +67) y 6.244 el 2026-11-27 (`9d83b56`, +274).
- **Cómo**: es un traslado, como el del skill `foundation-forecasting` en #1586. En el
  `SKILL.md` se queda lo que hace falta para usar `RollingFeatures` sin abrir la
  referencia (qué es, un ejemplo mínimo y el enlace); el resto del texto pasa a la
  referencia sin reescribirlo, y lo que la referencia ya dice se borra en vez de
  duplicarlo. No se recorta orientación útil para llegar a una cifra. Después se regenera
  el contexto IA (skill `ai-context-sync`).
- **Sin decidir**: cuánto de la sección se queda en el `SKILL.md`, y si hace falta mover
  algo más (la siguiente sección por tamaño es "Categorical Exogenous Variables", que no
  tiene referencia propia).
- **Esfuerzo**: XS si la referencia ya cubre casi todo el detalle; S si hay que
  reorganizarla. En una PR propia, sin mezclar con otros cambios del skill.
