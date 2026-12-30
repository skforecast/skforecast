# Distribución de las skills de skforecast y del MCP de skforecast-ai

Estado a 2026-12-30 y acciones recomendadas para que lleguen a más usuarios. Las prioridades
son una propuesta, por valorar.

## Resumen

- **MCP**: está en los canales principales con la última versión (0.6.0). El problema es el
  directorio de plugins de Anthropic, que según el roadmap de skforecast-ai sigue en la 0.4.2.
  Esa versión falla con pandas 3 en algunos casos.
- **Skills**: se instalan bien, pero solo quien ya conoce el repositorio llega a ellas. No hay
  rastro de que se hayan enviado a ningún directorio de plugins.
- **Lo primero**: preparar el plugin de skills para los directorios y decidir D48.

Cómo leer la columna "Fuente":

- **Comprobado**: ejecutado o consultado directamente el 2026-12-30.
- **Roadmap**: lo dice la documentación interna de skforecast-ai; no se ha podido ver la ficha.
- **Buscador**: visto solo en resultados de búsqueda, sin abrir la página.

## Estado del MCP (skforecast-ai)

| Canal | Estado | Fuente |
|:--|:--|:--|
| PyPI (`skforecast-ai` y `skforecast-ai-mcp`) | 0.6.0, la última | Comprobado |
| Registro oficial de MCP | 0.6.0, marcada como última y activa | Comprobado |
| Marketplace propio de Claude Code | 0.6.0 en `main` | Comprobado |
| Glama | Ficha oficial; 4,1 de 5 (A) en la calidad de las descripciones de las herramientas | Comprobado |
| mcp.so | No está: 0 resultados | Comprobado |
| mcpmarket.com | Tiene ficha | Buscador |
| Directorio de plugins de Anthropic | Sirve la 0.4.2; la 0.5.0 fue rechazada. Una búsqueda de "skforecast" en el directorio no devolvió la ficha | Roadmap |
| awesome-mcp-servers | PR [punkpeye/awesome-mcp-servers#16493](https://github.com/punkpeye/awesome-mcp-servers/pull/16493), abierta el 2026-11-11 y aún abierta el 2026-12-27 | Roadmap |
| cursor.directory | Pendiente de las pruebas a mano con Cursor (DIST-manual-checks) | Roadmap |
| Catálogo MCP de Docker | Sin rastro: no hay `Dockerfile` en el repositorio, que el catálogo pide | Comprobado el repositorio, no el catálogo |
| PulseMCP | Envíos en pausa desde septiembre de 2026; dice que al reabrir leerá el registro oficial | Buscador |
| Smithery | Cerró sus servicios el 2026-10-31. Queda un directorio, ahora de Arcade | Buscador |

### Qué recibe quien instala la 0.4.2

Se probó `skforecast-ai-mcp==0.4.2` en un entorno nuevo, que hoy recibe skforecast 0.28.0 y
pandas 3.1.2, con la 0.6.0 como control. La 0.4.2 no está rota del todo:

| Caso | 0.4.2 | 0.6.0 |
|:--|:--|:--|
| Previsión mensual, diaria, horaria, diaria con exógenas y de varias series | Funciona | Funciona |
| Flujo mensual completo por el servidor (`profile`, `plan`, `forecast`, `create_cv`, `backtest`, `compare`) | Funciona | Funciona |
| Exógena de texto con el estimador `Ridge` | **Falla**: `could not convert string to float` | Funciona |
| Varias series con exógenas futuras | **Falla**: `output array is read-only` | Funciona |

Además, la 0.4.2 no marca como categórica una exógena de texto en su perfil.

## Estado de las skills (skforecast)

| Canal | Estado | Fuente |
|:--|:--|:--|
| Marketplace propio de Claude Code | 0.28.0 en `main`, con las 17 skills | Comprobado |
| CLI `npx skills` | Detecta las 17 con la ruta `/skills` | Comprobado en local |
| skills.sh | Las 17, con entre 12 y 17 instalaciones cada una. También salen 7 skills internas | Comprobado |
| Context7 | Indexado; la última petición de actualización, del 2026-12-22, terminó bien | Comprobado el workflow, no la ficha |
| SkillsMP | Tiene ficha, pero el resultado del buscador habla de 13 skills, no de 17 | Buscador |
| Directorios de Anthropic, OpenAI (ChatGPT y Codex), Cursor y awesome-copilot | Sin rastro de envío: ni manifiesto en el repositorio ni resultados en las búsquedas | Comprobado el repositorio |

Las 7 skills internas publicadas en skills.sh son `ai-context-sync`, `handoff`, `open-pr`,
`release-bump`, `release-note`, `review-user-guide` y `verify`. Salen porque
`npx skills add skforecast/skforecast`, sin `/skills`, lee también `.claude/skills/`.

### Tamaño de la audiencia

| Producto | Uso |
|:--|--:|
| `skforecast` en PyPI, último mes | 99.332 descargas |
| `skforecast-ai` en PyPI, último mes | 405 descargas |
| `skforecast-ai-mcp` en PyPI, último mes | 364 descargas |
| Cada skill de skforecast en skills.sh | 12 a 17 instalaciones |

Las descargas de PyPI incluyen máquinas de CI, y skills.sh solo cuenta lo instalado con su CLI,
no con el plugin de Claude Code. Aun así, la mayor audiencia disponible es la propia: los
usuarios actuales de skforecast.

## Acciones recomendadas

| Orden | Acción | Quién | Por qué |
|:-:|:--|:--|:--|
| 1 | Preparar el plugin de skills para los directorios (detalle abajo) | PR en skforecast | Requisito de los envíos 3 y 4 |
| 2 | Decidir D48. Recomendada la opción A: pedir la verificación de la organización y fijar las versiones con un `uv.lock` | Joaquín | La ficha de Anthropic instala una versión que falla en casos reales |
| 3 | Enviar el plugin de skills al directorio de Anthropic | Joaquín o Javier, desde su cuenta | No lleva servidor local, que es lo que bloqueó al MCP |
| 4 | Enviarlo a OpenAI como plugin solo de skills | Joaquín o Javier, desde su cuenta | Un mismo directorio para ChatGPT y Codex |
| 5 | Enviarlo a awesome-copilot | Joaquín o Javier | Es el marketplace de serie de VS Code y Copilot CLI |
| 6 | Dar de alta el MCP en mcp.so | Joaquín o Javier | No está, y tiene un botón de envío |
| 7 | Proponer una skill de skforecast en K-Dense | Joaquín o Javier | Colección científica muy instalada, sin skforecast en las búsquedas |
| 8 | Añadir los topics `agent-skills` y `claude-code` al repositorio | Joaquín o Javier | No tiene ninguno sobre agentes |
| 9 | Cursor: manifiesto propio y envío | PR y envío | Revisión manual; hay quejas en su foro por la espera |
| 10 | Catálogo MCP de Docker | PR en skforecast-ai y PR externa | Pide un `Dockerfile`: más trabajo y mantenimiento |

No se recomienda ahora:

- **Smithery y PulseMCP**: el primero cerró sus servicios y el segundo no acepta envíos.
- **Galería de Gemini CLI**: Google está sustituyendo Gemini CLI por Antigravity CLI. Conviene
  mirar antes cómo se publican los plugins de Antigravity.

### 1. Preparar el plugin de skills

Probado en una copia del repositorio con el validador de Claude Code
(`claude plugin validate skills --profile directory`) y con una instalación real: se instalan
las 17 skills.

1. Crear `skills/.claude-plugin/plugin.json` con nombre, versión, descripción, autor, licencia y
   `"skills": "./"`.
2. **En la misma PR**, quitar `"strict": false` y `"skills": "."` de la entrada de
   `.claude-plugin/marketplace.json`. Si se quedan, Claude Code deja de cargar el plugin que ya
   usan los usuarios.
3. Añadir un icono PNG cuadrado de 512 a 2048 píxeles en `skills/.claude-plugin/icon.png`.
   `docs/img/logo-skforecast.png` no llega (500 x 500); el del plugin de skforecast-ai mide
   1024 x 1024. El icono de la ficha se toma en el primer envío, así que debe estar antes.
4. Ocultar las skills internas con `metadata.internal: true` en `.claude/skills/*/SKILL.md`. En la
   copia, el CLI pasó de mostrar 25 a mostrar las 17. skills.sh puede seguir enseñando las que ya
   indexó.
5. Corregir la cabecera de `.claude/skills/run-docs-notebooks/SKILL.md`: su descripción lleva
   dos puntos sin comillas y el CLI la descarta por YAML no válido.
6. Actualizar `tools/ai/README.md`, que describe el diseño con `strict: false`, y la comprobación
   de versiones de `tools/ai/generate_ai_context_files.py`, para que cubra también `plugin.json`.

El plugin y el CLI leen `main`, así que el cambio llega a los usuarios al publicar la 0.29.0.
El directorio de Anthropic hace además un análisis de seguridad y una revisión de políticas que
no se pueden ejecutar en local.

### 2. Ficha del MCP en Anthropic (D48)

- La documentación de Anthropic confirma uno de los dos bloqueos: fijar solo una versión de PyPI
  no se acepta, y pide `uv run --locked` con un `uv.lock` incluido en el plugin.
- El otro, que solo se admiten servidores locales de organizaciones verificadas, consta en el
  rechazo que recoge el roadmap. No se ha encontrado documentado cómo pedir la verificación:
  hay que preguntarlo desde el portal.
- El directorio no acepta extensiones `.mcpb`. La de la 0.7.0 se distribuye desde las releases de
  GitHub.

### 4. OpenAI

- Pide verificar la identidad de la persona o la empresa y publicar una política de privacidad.
- El nombre y la descripción corta tienen un máximo de 30 caracteres cada uno.
- El ZIP debe tener las skills en `skills/<nombre>/SKILL.md`, con el manifiesto en
  `.claude-plugin/plugin.json` en la raíz. No coincide con la estructura del punto 1, donde el
  manifiesto está dentro de `skills/`, así que hay que montar el ZIP aparte.
- El MCP no entra por esta vía: los servidores locales están limitados a socios aprobados.

### 5. awesome-copilot

Los plugins externos no se añaden con una PR directa a `plugins/external.json`: hay que seguir el
proceso de revisión de su `CONTRIBUTING.md`.

### 7. K-Dense

Sus skills de `statsmodels`, `aeon` y `timesfm-forecasting` tienen 2.695, 2.528 y 2.458
instalaciones. No son comparables con las de skforecast una a una: muchas skills de esa colección
rondan la misma cifra, señal de que se instala entera. Lo que se gana es entrar en esa instalación
conjunta. Han invitado a mantenedores de paquetes a participar.

## Avisos

- **Skills repetidas**: el plugin de skforecast-ai 0.7.0 traerá también las 17 skills. Quien
  instale los dos plugins las verá dos veces (35 en total). Conviene que cada ficha diga cuál
  elegir.
- **`npx skills add skforecast/skforecast-ai`** ofrece también 7 skills internas de ese
  repositorio. La solución es la misma que en el punto 1.4.

## Sin comprobar

- Las fichas reales de Anthropic, SkillsMP, mcpmarket.com, Context7 y Cursor, y el estado de hoy
  de la PR de awesome-mcp-servers. Ninguna se pudo abrir desde la sesión.
- Los requisitos de OpenAI, Cursor, awesome-copilot y Docker salen de extractos de su
  documentación en el buscador: hay que releer la página de cada uno antes de enviar.

## Fuentes

- Anthropic: [lista previa al envío](https://claude.com/docs/plugins/pre-submission-checklist) y
  [envío de plugins](https://claude.com/docs/plugins/submit)
- OpenAI: [enviar un plugin de Claude Code](https://developers.openai.com/plugins/guides/submit-claude-plugin)
  y [plugins solo de escritorio](https://developers.openai.com/plugins/deploy/desktop-only)
- GitHub: [plugins de Copilot](https://docs.github.com/en/copilot/concepts/customizations/plugins) y
  [CONTRIBUTING de awesome-copilot](https://raw.githubusercontent.com/github/awesome-copilot/main/CONTRIBUTING.md)
- Cursor: [plugins](https://cursor.com/docs/plugins)
- Docker: [CONTRIBUTING de mcp-registry](https://github.com/docker/mcp-registry/blob/main/CONTRIBUTING.md)
- K-Dense: [CONTRIBUTING](https://raw.githubusercontent.com/K-Dense-AI/scientific-agent-skills/main/CONTRIBUTING.md)
  e [invitación a mantenedores](https://discourse.scverse.org/t/invitation-to-maintain-your-package-in-claude-scientific-skills/3914)
- Gemini CLI: [transición a Antigravity CLI](https://developers.googleblog.com/an-important-update-transitioning-gemini-cli-to-antigravity-cli/)
- Smithery: [cierre de servicios](https://aitoolgraveyard.com/tools/smithery-shutdown/)
- skforecast-ai: `dev/ROADMAP.md` (REL-anthropic-directory, DIST-directories, D41 y D48) y
  `packages/README.md`, en la rama `0.7.x`
