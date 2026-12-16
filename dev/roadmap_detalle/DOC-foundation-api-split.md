# DOC-foundation-api-split

Detalle de la fila DOC-foundation-api-split de [`dev/ROADMAP.md`](../ROADMAP.md) (sección 8).
La prioridad, lo que requiere y el orden están en la fila. Este fichero se borra con la PR
que cierre la fila.

## Estado vigente (2026-12-16)

- **Hecho** en la rama `docs/foundation-user-guides-restructure`, sin PR: 14 páginas
  `docs/api/adapters/<nombre>.md`, la tabla de adaptadores de `api/FoundationModel.md`
  (generada por `tools/docs/hooks/foundation_catalog.py`, que también comprueba que cada
  adaptador registrado tiene su página y su entrada en el `nav`) y los 14 enlaces de
  `docs/releases/releases.md`. `api/FoundationModel.html` pasa de 1.862 KB a 344 KB y cada
  página de adaptador pesa de 189 a 220 KB. Falta que Javier apruebe los títulos y
  descripciones de `page_meta.yml`. Lo que sigue es la propuesta tal como se escribió antes
  de hacerlo.
- **Qué es**: la página `docs/api/FoundationModel.md` documenta `FoundationModel`, los 14
  adaptadores, `get_model_info`, `list_adapters` y `FoundationModelInfo`. Se divide en una
  página por adaptador, como hacen scikit-learn y pandas con cada clase, para que ninguna
  página crezca al añadir un adaptador.
- **Por qué**: Googlebot solo descarga los primeros 2 MB del HTML de una página, y lo que
  queda detrás no se indexa (documentación de Googlebot, cambiada a principios de 2026; antes
  eran 15 MB). El hook `tools/docs/hooks/page_weight.py` (rama `docs/page-size-2mb`) avisa en
  cada build de las páginas de más de 1,8 MB, y esta es la única que queda.
- **Decidido** (Javier, 2026-12-11): se hace antes de publicar la 0.28.0, en la rama
  `docs/foundation-user-guides-restructure` y en la misma PR que DOC-foundation-guides, que
  toca las mismas páginas. El orden y lo que esa rama cambia respecto a esta propuesta
  (enlaces del catálogo, nombres de los modelos, títulos de las páginas) están en las
  secciones 7.2 y 7.3 de [`dev/foundation_docs/PLAN.md`](../foundation_docs/PLAN.md).
- **Medido** el 2026-12-11 sobre `0.28.x` (`8fe71fc8e`), con `mkdocs build` (mkdocs 1.6.1,
  mkdocs-material 9.7.7, mkdocstrings 1.0.7, mkdocstrings-python 2.0.9):

  | Parte de `api/FoundationModel.html` | Tamaño |
  |---|---|
  | Página entera | 1,82 MB (1.861 KB) |
  | Cabecera y menú, antes del primer objeto | 191 KB |
  | `FoundationModel` | 179 KB, de ellos 92 KB de código fuente desplegable |
  | Cada adaptador | de 85 a 116 KB, de ellos de 26 a 48 KB de código fuente |
  | `get_model_info`, `list_adapters` y `FoundationModelInfo` | 51 KB |

  Con dos adaptadores más la página pasa de 2 MB. Sin el código fuente
  (`show_source: false`) quedaría en unos 1,2 MB y volvería a pasar con unos once
  adaptadores más: aplaza el problema, no lo resuelve.
- **Chronos-3** (#1613): `Chronos3Adapter` no tiene entrada en `api/FoundationModel.md`.
  Medido el 2026-12-15 con `mkdocs build` (mkdocs 1.6.1, mkdocstrings 1.0.7,
  mkdocstrings-python 2.0.9), la página pesa 2.057.015 bytes (1,96 MiB) con 14 adaptadores,
  2.117.918 (2,02 MiB) con la entrada de `Chronos3Adapter` y 2.169.356 (2,07 MiB) si además
  muestra los métodos heredados; el límite son 2.097.152 bytes. En la rama
  `docs/foundation-user-guides-restructure`, al fusionar `0.28.x`, faltan
  `docs/api/adapters/chronos3.md` y su entrada en `mkdocs.yml`, la entrada del catálogo de
  modelos (`model_ids` con los cinco tamaños), su título en `page_meta.yml`, un resultado o
  una línea de no medido en el benchmark de foundation, y decidir si la página muestra los
  métodos heredados (`inherited_members`): `Chronos3Adapter` hereda `fit`, `predict`,
  `get_params` y `set_params` de `ChronosAdapter`. Hasta entonces el enlace
  `[Chronos3Adapter]` de `docs/releases/releases.md` apunta a `api/FoundationModel.md` sin
  ancla.
- **Propuesta, por valorar**:
  - `api/FoundationModel.md` conserva su URL, con `FoundationModel`, las dos funciones,
    `FoundationModelInfo` y una tabla con el enlace a la página de cada adaptador. La URL no
    se puede cambiar: el paquete la enlaza desde la vista HTML de `FoundationModel`
    (`_foundation_model.py`) y desde un docstring de `ForecasterFoundation`
    (`_forecaster_foundation.py`).
  - Un fichero por adaptador, por ejemplo `docs/api/adapters/ChronosAdapter.md`, con su
    entrada en el `nav` de `mkdocs.yml` (en un subgrupo de `foundation`, para no alargar el
    menú) y su título y descripción en `tools/docs/hooks/page_meta.yml`.
  - Actualizar los enlaces con ancla a los adaptadores: 18 en `docs/releases/releases.md` y
    2 en `docs/user_guides/foundation-forecasting-models.ipynb` (contados con `grep` en
    `8fe71fc8e`; la reestructuración de las guías puede cambiarlos).
  - Una comprobación de que cada adaptador de `_ADAPTER_REGISTRY` tiene su página, como la
    que ya hace `tools/ai/generate_ai_context_files.py --check` con los ficheros de
    referencia del skill.
- **Sin comprobar**: el nombre de la carpeta y de los ficheros; si alguna página de fuera
  del repositorio enlaza a las anclas de los adaptadores (un enlace así no daría 404:
  llegaría al principio de `api/FoundationModel`, donde estaría la tabla); y si
  skforecast-ai usa esas URL.
