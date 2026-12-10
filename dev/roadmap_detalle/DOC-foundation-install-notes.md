# DOC-foundation-install-notes

Detalle de la fila DOC-foundation-install-notes de [`dev/ROADMAP.md`](../ROADMAP.md)
(sección 8). La prioridad, lo que requiere y el orden están en la fila. Este fichero se
borra con la PR que cierre la fila.

## Estado vigente (2026-12-09)

- **Qué queda**: quitar las notas "tirex-2 requires Python >= 3.11". El texto es cierto,
  solo redundante: la 0.28 exige Python 3.11, así que se cumple siempre (la nota
  equivalente de T0 ya se quitó).
- **Dónde están** (comprobado el 2026-12-09 sobre la rama de #1586 en `81f8ed319`, que
  incluye #1585):
  - `skforecast/foundation/_adapters/_tirex2.py`: dos docstrings y el mensaje del
    `ImportError` de `TiRex2Adapter` (3 sitios).
  - `skforecast/foundation/tests/tests_foundation_models/test_TiRex2Adapter.py`: el
    mensaje esperado.
  - `skills/foundation-forecasting/SKILL.md`: el comentario de la línea
    `pip install tirex-2` del bloque de instalación.
  - `skills/foundation-forecasting/references/adapter-tirex2.md`: la línea "Backend".
  - `tools/ai/llms-base.txt`: el párrafo de foundation.
  - `docs/user_guides/foundation-forecasting-models.ipynb`: una celda de markdown.
- **Sin bloqueo**: las dos PR externas que cambiaban las mismas líneas están
  fusionadas, #1561 (ChakraTS, en #1581) y #1532 (ci-proto, en #1582).
- **Al hacerlo**: cambia un mensaje de error y su test; hay que regenerar el contexto IA;
  la celda del notebook se edita sin reejecutar.
- **Ya hecho**: el punto (2) de la fila original, la entrada de Added de pandas 3 (#1501)
  de las notas de la 0.28.0. Desde `022d7cf90` (2026-12-01) dice que instalar los
  backends baja pandas a la 2.3 "for Moirai, with the command of the foundation models
  guide", como la FAQ.
- **Documentos que citaba la fila**: REV28 §7, puntos 14 (estas notas) y 11 (el punto
  (2), ya hecho).

## Registro literal

Texto que tenía la fila el 2026-12-06, sin cambios, partido en párrafos. Es un registro
acumulado: lo posterior corrige a lo anterior y, si difiere de "Estado vigente", vale
"Estado vigente".

### Qué

Restos de DOC-028-review en líneas que cambia la PR #1532 (externa, abierta: un adaptador
de foundation nuevo).

(1) Notas "tirex-2 requires Python >= 3.11", que se cumple siempre desde que la 0.28 exige
Python 3.11 (la de T0 ya se quitó): los docstrings y el mensaje del `ImportError` de
`TiRex2Adapter` en `foundation/_adapters.py` (3 sitios) y el mensaje esperado en
`test_TiRex2Adapter.py`, `skills/foundation-forecasting/SKILL.md` (bloque de instalación y
"Common mistakes"), `skills/foundation-forecasting/references/adapter-parameters.md`
[nota del 2026-12-09: ese fichero ya no existe; desde #1586 la nota está en
`references/adapter-tirex2.md`], el párrafo de foundation de `tools/ai/llms-base.txt` y
una celda de markdown de `foundation-forecasting-models.ipynb`.

(2) La entrada de Added de pandas 3 (#1501) de las notas dice que instalar los backends de
`MoiraiAdapter` y `TabPFNAdapter` "downgrades pandas to 2.3": con Moirai solo es así con
el comando de la guía (`pip install uni2ts` a secas instala pandas 2.1); usar el texto que
ya tiene la FAQ

### Estado

Bloqueado: después de #1532 (si se cierra sin fusionar, se puede hacer ya). El texto de (1)
es cierto, solo redundante.

(2) es una nota de la 0.28.0: conviene corregirla antes de publicar, sin bloquear ("Before
upgrading" ya lo dice bien en su línea de `MoiraiAdapter`).

Cambia un mensaje de error y su test; regenerar el contexto IA; la celda del notebook, sin
reejecutar

### Detalle

REV28 §7 (puntos 11 y 14)
