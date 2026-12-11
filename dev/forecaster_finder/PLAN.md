# Selector de forecaster ("Which forecaster should I use?"): lo que queda del plan

## 1. Estado

- **Hecho (fases 0, 1 y 2):** estudio de referencia, página y selector, en la PR
  [#1550](https://github.com/skforecast/skforecast/pull/1550) contra `0.28.x` (2026-11-28).
- **Pendiente:** lo de la sección 5 al publicar, la fase 3 (medición, sección 6) y la fase 4
  (fila de incertidumbre, sección 7), que depende de la 3.
- Lo construido se describe en `tools/docs/forecaster_finder/README.md` (selector) y en
  `benchmarks/forecaster_finder/README.md` (estudio). Donde difieran de este fichero, valen
  ellos.
- Este fichero se recortó el 2026-11-28 a lo que sigue vivo. El plan completo (estudio,
  diseño, estado de la implementación y las tres revisiones como usuario, 997 líneas) está en
  `1446a64:dev/forecaster_finder/PLAN.md`; las citas `FINDER §N` del roadmap se refieren a
  las secciones de esa versión. La revisión independiente del estudio está en
  `58e09f9:dev/forecaster_finder/REVISION.md`.
- Filas del roadmap: `FEAT-forecaster-finder` (fase 3 pendiente) y
  `FEAT-finder-probabilistic` (fase 4). Esta carpeta se borra al cerrar la última.

## 2. Alcance

La página es una prueba rápida que atrae y encamina: con cuatro respuestas en inglés
cotidiano da los forecasters que probar primero, el baseline con el que compararlos y un
script que funciona tal cual.

- Decide qué forecasters probar y contra qué baseline. No decide la configuración: lags,
  hiperparámetros y variables siguen en las guías y en las skills.
- No es una guía de usuario ni una librería como skforecast-ai. Conectar el script a los
  datos propios es cosa del lector, con las guías a las que enlaza. El lector sigue
  descubriendo la librería desde ahí: la página no tiene que dar todas las respuestas.
- Cada regla lleva su respaldo ("How we chose these rules"). Una pregunta se queda solo si
  su respuesta cambia lo que se recomienda o el código.

## 3. Decisiones cerradas

1. Dos candidatos con papeles distintos, no un ranking: LightGBM ("You train it") y
   Chronos-2 small ("No training"), siempre contra un baseline estacional. Para categorías,
   un clasificador y una regla sencilla.
2. ARIMA como referencia, solo con una serie mensual o trimestral. Recibe las variables
   conocidas de antemano igual que LightGBM y Chronos-2 (decidido el 2026-12-10; antes se
   ejecutaba sin ellas, sin una razón escrita).
3. Hasta seis preguntas en una pantalla (tres para una categoría, cinco para una serie),
   nada elegido al llegar. Sin preguntas de historia, horizonte ni prioridad. Solo se añade
   una pregunta si cambia los forecasters por capacidad, no por preferencia (en prueba desde
   el 2026-12-10, apartado 9: antes eran cuatro).
4. El resultado no enseña cifras: una frase por caso, comprobada contra el estudio al
   generar la página.
5. Script con datos de ejemplo, en el orden baseline, LightGBM, ARIMA y Chronos-2 al final,
   con cada resultado impreso al obtenerlo. Error en las unidades de los datos (MAE);
   acierto (accuracy) para categorías.
6. Página propia en la pestaña *Quick start*, que funciona sin JavaScript. Sin barra de
   anuncios.
7. Fuente única (`finder.py`) y ficheros generados; el CI se ejecuta solo en las PR que
   tocan el selector o su estudio, sin ejecución semanal.
8. Analítica: GA4 con el consentimiento que ya existe.
9. De los cambios de la librería que salieron del estudio, el de `Arima` viaja en la misma
   PR (QW-arima-partial-auto). El de `Ets` se retiró de la rama el 2026-12-10 y sigue
   abierto en el roadmap (BUG-ets-freeze-params y QW-ets-m-over-24-silent).

## 4. Lo que enseñaron las tres revisiones como usuario

Leer antes de cambiar las preguntas, el bloque de datos o los textos.

- Lo que se ve, lo que copia el botón y lo que ejecuta el CI tienen que ser el mismo texto:
  la primera revisión encontró que el script copiado no traía datos y fallaba.
- El recuento de preguntas tiene que cuadrar con lo que se ve, y las respuestas tienen que
  sobrevivir a recargar, al aviso de cookies y a los enlaces de sección.
- Las líneas de instalación van en el orden en que se ejecutan: PyTorch para CPU primero
  (34 s y 1,4 GB frente a 457 s y 5,8 GB en Linux sin GPU, medido por el revisor).
- Para categorías hay una sola prueba, y la página lo dice con sus cifras.
- Descartado a propósito, por alcance: más ayuda para cargar datos reales, líneas para
  predecir con el baseline y notas sobre casos muy concretos de la librería.
- Conocido y sin tocar: la búsqueda no encuentra la página con "choose a forecaster" (sí con
  "choose forecaster" y con "which forecaster should I use"); en móvil el nombre
  `ForecasterRecursiveMultiSeries` se parte en dos líneas; "Start over" no se puede deshacer.

## 5. Al publicar

- Revisar el cambio de `Arima` como cambio de la librería (su evaluación, en
  `dev/roadmap_detalle/QW-arima-partial-auto.md`).
- Fusionar la PR con squash: los commits antiguos de la rama llevan unos 6 MB de ficheros de
  trabajo borrados después.
- Construir el sitio con el plugin `privacy` (en la sesión de desarrollo no pudo descargar
  los recursos externos).
- Probar "Open in Colab" cuando la rama llegue a `main`: abrir el enlace, ejecutar
  la primera celda, pegar el script y ejecutarlo. El enlace apunta a `main`.
- Exportar de GA4 las visitas de las 4 semanas anteriores de *Introduction to forecasting*,
  *Quick start* y *Comparing forecasting models*, como referencia para la fase 3.

## 6. Fase 3: medición y decisión (`FEAT-forecaster-finder`)

A las 8 semanas de publicar, una nota con las cuatro señales y la decisión: mantener,
simplificar a la página estática o ampliar. Termina cuando la decisión está en el roadmap.

Eventos, solo con consentimiento y con identificadores cerrados: `finder_change`,
`finder_copy`, `finder_open`, `finder_cta`, `finder_feedback` y `finder_reset`.

| Pregunta | Señal | Criterio a las 8 semanas |
|:--|:--|:--|
| ¿Llegan? | Visitas de la página | Al menos las de la tabla de la introducción a la que sustituye como destino |
| ¿Les sirve? | Copias de script o de prompt por visita | 1 de cada 5 visitas |
| ¿Convierte? | Clics a skforecast-ai, Studio y consultoría | Más que los mismos enlaces en la portada, por visita |
| ¿Acierta? | "Was this useful?" | Mayoría de respuestas positivas; revisar los comentarios |

## 7. Fase 4: fila de incertidumbre (`FEAT-finder-probabilistic`)

Solo si la fase 3 termina con la decisión de mantener. Una quinta pregunta opcional, "Do you
also need the uncertainty of the forecast?": **No** (por defecto, nada cambia), **A range**,
**Several percentiles** o **Totals or the chance of an event**. Las tres últimas añaden al
script el método de cada candidato y el backtest con cobertura y anchura.

Reglas, como hipótesis por capacidad; el estudio las confirma o las cambia:

| Opción | Chronos-2 | LightGBM | ARIMA | Baseline |
|:--|:--|:--|:--|:--|
| A range | Cuantiles nativos | Conformal con residuos out-of-sample | Paramétrico | Conformal |
| Several percentiles | Cuantiles nativos | Bootstrapping con residuos out-of-sample | No aplica | No aplica |
| Totals or the chance of an event | No puede (sin trayectorias): el resultado lo dice | `predict_bootstrapping` | No aplica | No aplica |

El nivel (80 %) es una constante editable; los residuos out-of-sample van en el código por
defecto, sin preguntar.

Estudio que la habilita, con los mismos casos y el mismo protocolo que el de referencia:

- Métricas: cobertura empírica del 80 %, anchura, WIS, cobertura por paso y tiempo. Para
  totales, cobertura de la suma del horizonte.
- Criterio fijado antes de medir: un método vale si su cobertura queda a menos de 5 puntos
  de la nominal en la mayoría de los datasets; entre los que valen, el de menor WIS.
- En baja frecuencia hacen falta más bloques (36 predicciones mensuales dan un error típico
  de unos 7 puntos en una cobertura del 80 %): usar orígenes solapados.
- Qué debe contestar: ¿conformal o bootstrapping para "A range" con LightGBM? ¿Los cuantiles
  nativos de Chronos-2 están calibrados sin ajuste? ¿El coste de bootstrapping con muchas
  series obliga a otra regla para varias series?

Se activa cuando: la fase 3 está cerrada con la decisión de mantener; el estudio está hecho
y las reglas lo reflejan; los scripts nuevos se ejecutan en el CI; y están corregidas
`skills/prediction-intervals/SKILL.md` (su tabla no incluye los cuantiles nativos) y
`references/interval-compatibility.md` (no incluye `ForecasterFoundation`). Lo que ofrece
cada forecaster, verificado en el código el 2026-11-27, está en la sección 8.2 del plan
completo.

## 8. Revisión de la interfaz (2026-12-10)

Revisión de Javier de la página ya construida: demasiada carga cognitiva, no se sabe dónde
mirar. Objetivo: la misma página con menos texto a la vista y una interfaz más limpia. No
cambian las reglas, las preguntas ni los scripts.

Medido en el navegador (1440 px, tema claro, respuestas `number-one-daily-yes`):

| Qué | Medida |
|:--|:--|
| Texto antes del primer botón | 72 palabras en dos párrafos (el de la página y el del selector) |
| Columna de preguntas | 136 palabras: cada opción lleva su ejemplo dentro del botón y tres preguntas llevan una frase de ayuda |
| Caja del resultado | 111 palabras: rótulo, titular, dos tarjetas de 7 líneas, baseline, frase y enlace |
| Script | 66 líneas visibles, 25 de comentario; 108 palabras de texto alrededor |
| Tamaño del código | 13,5 px (13 px en los bloques plegados); en la portada, 15 y 15,5 px |
| Pregunta 1 | 0 px entre el círculo del número y el primer botón, los dos naranjas |
| Columna izquierda | Vacía durante unos 1.500 px: las preguntas acaban y el script sigue |
| Botón de Colab | El cuaderno no está en `main` (404); sí en la rama de la PR |

Cambios (`[x]` hecho, `[ ]` pendiente):

- [x] Un solo párrafo de entrada, corto (21 palabras); se quita el párrafo de dentro del
  selector (lo que dice está en "How we chose these rules").
- [x] Opciones de una línea. El ejemplo sale fuera del botón, en una línea gris y pequeña
  bajo las opciones: el de la opción sobre la que está el ratón o el foco, si no el de la
  elegida y, si no hay ninguna, la ayuda corta de la pregunta. La línea está siempre
  reservada, para que nada se mueva al pasar el ratón.
- [x] Separación entre el título de la pregunta y sus opciones; el círculo de una pregunta
  contestada deja de ser naranja (azul oscuro), para que el naranja sea solo la opción
  elegida.
- [x] Preguntas más cortas y columna fija al desplazarse (pantallas anchas), para cambiar
  una respuesta con el script a la vista.
- [x] Tarjetas del resultado de 4 líneas cortas: clase, modelo, una frase y el enlace a la
  guía en su propia línea (igual con dos tarjetas, con tres y en móvil). Sin rótulo de
  papel, sin etiqueta "uses your known variables". Mientras la clase no está decidida
  (una serie o varias), la tarjeta no lleva enlaces.
- [x] Baseline en una línea con la clase como enlace; frase del porqué más corta, con el
  enlace a cómo se probó en la misma línea. "n of 4 answered" solo mientras falten
  respuestas. Titular con ARIMA más corto (cabe en una línea).
- [x] Código a 15 px (14 px en los bloques plegados), como en la portada; 13 px en móvil.
- [x] El bloque de datos de ejemplo se muestra plegado, como los imports. Lo que se copia y
  lo que prueba el CI sigue siendo el script entero (comprobado en el navegador: el botón
  copia el script completo).
- [x] Textos alrededor del script más cortos (entrada, pie, títulos y textos de las
  secciones plegadas). Botón "Open in Colab".
- [x] Comprobado en 1440 px y 390 px, en tema claro y oscuro, con ratón y con foco de
  teclado, y en los estados vacío, a medias, con tres tarjetas y de categoría.

Resultado, con las mismas respuestas: columna de preguntas, de 136 a 55 palabras; caja del
resultado, de 111 a 61; líneas del script a la vista, de 66 a 41; texto antes del primer
botón, de 72 a 21 palabras.

Segunda ronda, el mismo día, sobre la página ya simplificada (Javier: "los tamaños no se
ven proporcionados", y siete puntos más):

- [x] **Tamaños**. Causa medida: 14 tamaños distintos en `rem` y 4 en `px`. En pantallas
  de 1.600 px o más el tema sube el tamaño base de 20 a 22 px: todo crecía menos el código,
  fijo a 15 px (16,3 px las opciones, 17,6 px el texto de la página). Ahora hay una escala
  de cinco tamaños (`--t-xs` a `--t-xl`, cada uno 1,125 veces el anterior) más el del
  código, todos en `rem`. Pregunta y opciones, el mismo tamaño (el del texto de la
  página): la pregunta se distingue por el peso, no por el tamaño.
- [x] **Tarjetas**: tres niveles (clase, modelo, frase y enlace) y dos colores de texto,
  blanco y gris. El azul del modelo se quita: el naranja queda para lo que se puede
  pulsar o está elegido.
- [x] **Gris de los ejemplos** más apagado: `--ink-3` (#6b7689, contraste 4,6:1; el mínimo
  de WCAG AA es 4,5:1). Antes, 7,2:1.
- [x] **Las opciones no se mueven al elegir una**: la negrita de la elegida cambiaba el
  ancho del botón y, con él, el salto de línea de las demás.
- [x] **Pregunta 4**: "Variables known in advance?" (antes "Anything known in advance?").
- [x] **"Start over"** lleva al principio de la página, no al principio del selector.
- [x] **Volver a Quick start**: la plantilla de la página pinta la ruta "Home > Quick
  start" con el marcado de `navigation.path` del tema. El sitio no activa esa opción y,
  aunque la activara, no saldría: la portada está dentro de una sección de `nav`.
- [x] **Copiar en las secciones plegadas**: botón pequeño "Copy" en la esquina de cada
  bloque de código, como en el script, e icono de copiar en el mensaje para el asistente y
  en el prompt. Fuera los botones "Copy lines", "Copy message" y "Copy script as a prompt";
  el enlace a la documentación de skforecast-ai pasa al texto.
- [x] **Secciones bajo el selector**: el texto de "How we chose these rules" pasa de 197 a
  155 palabras sin quitar ninguna cifra ni salvedad. La tabla de reglas y "Next steps" no se
  tocan: son lo que ve quien no tiene JavaScript y los enlaces de salida de la página.
- **Enlaces cruzados** (como en DOC-search-landing-links): ya enlazan al selector la
  portada, la introducción, el quick start, la guía de comparación de modelos, los índices
  de guías y de FAQ, las páginas de ejemplos y el README; el selector enlaza a la guía de
  cada forecaster, al baseline y, en "Next steps", a datos de entrada, exógenas, búsqueda de
  hiperparámetros, comparación de modelos y quick start. Propuesta, por valorar cuando las
  dos ramas estén en `0.28.x`: enlazar al selector desde las guías de foundation, ARIMA y ETS
  junto al enlace a la comparación de modelos que añade esa rama (tocan los mismos
  cuadernos, por eso no se hace aquí).

Tercera ronda, solo colores, en claro y en oscuro (Javier: "visual y no demasiado plano,
por ejemplo todo blanco"). Tokens en `docs/stylesheets/finder.css`:

- [x] **Neutros**: las preguntas van en un panel con fondo (`--panel`, #eef2f8 en claro y
  #272c38 en oscuro) y los controles son blancos encima (`--surface`), con borde más
  marcado y una sombra mínima. Se quita el marco exterior: el panel y la caja del
  resultado son las dos cajas. Las secciones plegadas pasan de líneas a tarjetas con el
  mismo fondo.
- [x] **Naranja**: lo elegido, el botón principal y los enlaces. Nuevo: el número de la
  pregunta que toca contestar (el único naranja de la columna) y el fondo de una opción al
  pasar el ratón (`--orange-soft`).
- [x] **Azul marino**: caja del resultado con degradado (`--stage-top` a `--stage`) y
  sombra, como la de la portada; ventana del script con la misma sombra. En oscuro, un
  borde de 1 px en lugar de sombra.
- [x] **Un color por modelo**, los tonos de la portada (`--m-lgbm` azul, `--m-chronos`
  naranja, `--m-arima` morado, `--m-base` gris): barra a la izquierda de la tarjeta, nombre
  del modelo y enlace de la tarjeta, nombre en el titular y título de su sección en el
  script. El baseline lleva su barra gris bajo las tarjetas.
- [x] **Contraste medido en el navegador** (todos los pares de texto y fondo del selector,
  tres estados, claro y oscuro, tomando el punto más claro del degradado): el mínimo es
  4,57:1 (el gris de los ejemplos sobre el panel); WCAG AA pide 4,5:1. Dos pares no
  llegaban y se han corregido (enlaces del texto sobre el panel, 4,13; "with ARIMA", 4,36).

ARIMA con las variables conocidas (decisión de Javier, 2026-12-10):

- [x] Los dos scripts con ARIMA y variables conocidas (una serie mensual o trimestral)
  pasan `exog` a `backtesting_stats` y, en las líneas de predicción, a `arima.fit` y
  `arima.predict`. Antes ARIMA se ejecutaba sin ellas y la página lo decía ("ARIMA is run
  without them"), sin que ninguna decisión lo justificara.
- Lo medido: el estudio tiene ARIMA con `exog` en 5 casos (`arima_exog` de
  `rules_runs.csv`): mejor en 2 (h2o mensual, 1,01 a 0,78; bike_sharing diario, 0,81 a
  0,71), igual en 1 y peor en 2 (m5, 0,77 a 0,98; vic_electricity, 0,92 a 1,56). Solo uno
  es mensual o trimestral, que es donde el selector enseña ARIMA. Con los datos de ejemplo
  de los dos scripts: mensual, MAE 1,892 sin `exog` (peor que el baseline, 1,818) y 1,581
  con `exog`; trimestral, 1,771 y 1,787.
- [x] Frases: la sección de reglas dice que las variables se pasan a los forecasters que se
  comparan y que el baseline no las usa. El recuento de ARIMA de "How we chose these
  rules", del skill y del README del estudio usa ARIMA con `exog` en el único dataset
  mensual que las tiene (`build.py` toma `arima_exog` donde existe): 7 de 8 frente a
  LightGBM y 4 de 8 frente a Chronos-2 (antes 6 y 3), y la página dice que uno de los 8
  tiene variables conocidas.

Por decidir:

- **Colab**: el botón abre `first_comparison.ipynb` de `main`, que no existe hasta publicar.
  Alternativa a valorar: un cuaderno por script, generado por `build.py`, que se abre con el
  script ya puesto (sin copiar y pegar). Cambia la decisión de un único cuaderno.

## 9. De test a generador de la primera comparación (2026-12-10, en prueba)

Motivo: con cuatro preguntas el resultado era casi siempre el mismo (LightGBM y Chronos-2) y
no aparecían `ForecasterDirect` ni `ForecasterDirectMultiVariate`. Cambios, sin commit hasta
que se vean en el navegador:

1. **Encuadre**: la página se presenta como el generador del script de la primera
   comparación, no como un test. Cambian la introducción, la portada y los textos de entrada
   (README, introducción, ejemplos, release notes); el título se mantiene.
2. **Dos preguntas que cambian la respuesta por capacidad**:
   - Con varias series, "Which ones do you forecast?": todas
     (`ForecasterRecursiveMultiSeries`) o solo una usando las otras como predictores
     (`ForecasterDirectMultiVariate`). En este caso el baseline, ARIMA y Chronos-2 predicen
     la serie objetivo sola: `backtesting_foundation` pasa los valores de `exog` del periodo
     de test, así que dar las otras series como `exog` filtraría su futuro (comprobado: el
     error de Chronos-2 baja de 1.76 a 1.25 con datos de ejemplo). El estudio no cubre este
     caso y la frase del resultado lo dice.
   - "Pre-trained model allowed?": sin él, el script no lleva Chronos-2 ni PyTorch (LightGBM
     frente al baseline, y ARIMA con una serie mensual o trimestral).
   De 36 a 84 combinaciones de respuestas, cada una con su script.
3. **`ForecasterDirect` no es una pregunta**: va en la sección "After the first comparison",
   una tabla de qué probar según lo que imprima el script (búsqueda de lags e
   hiperparámetros, Direct, otros modelos fundacionales, ETS y ARAR, intervalos, más
   familias). Sustituye a "Next steps".
4. **"All the forecasters"** sustituye a "The rules at a glance": una tabla generada con los
   nueve forecasters, cuándo usar cada uno y si el script de la página lo incluye. La tabla
   de reglas queda para quien no tiene JavaScript y en el skill.

Otros cambios técnicos: preguntas condicionales (`show_if` además de `hide_if`), la clave de
la URL tiene una parte por pregunta y admite dejar fuera las últimas (`#answers=number`), la
caja de respuesta se guarda una vez por combinación de las preguntas que la cambian
(`BOX_ROWS`) y las notas de "Good to know" van con cada resultado.

Guía de la primera pasada (2026-12-11): se descartó bloquear las preguntas hasta contestar
la anterior (formulario corto, respuestas casi independientes, coste de los controles
apagados). En su lugar, con todas las preguntas a la vista (60em o más), la primera sin
contestar va en una caja con el tinte naranja y una barra a la izquierda, y las contestadas
muestran un check en lugar del número. Todas siguen siendo pulsables en cualquier orden.
Todas las filas tienen el hueco de la caja, así que nada se mueve al avanzar. La leyenda va
con `float` para que sea un elemento flex más: sin él, la caja del `fieldset` empieza a
mitad de la leyenda. En pantallas estrechas no hay caja: solo hay una pregunta abierta.

Revisión final como usuario (2026-12-11), cuatro cambios:

- El panel de preguntas, fijo junto al script, no cabía en ventanas de portátil con 5 o 6
  preguntas (a 1440 x 790 la última quedaba cortada; a 1366 x 650, las dos últimas). Ahora
  tiene altura máxima igual a la ventana y scroll propio, como las barras laterales de la
  documentación, y sigue a la pregunta resaltada.
- El script dice que `steps` es el ajuste a cambiar ("Set `steps` to how far ahead you need
  to forecast"); el de la frecuencia "Other" ya marcaba sus líneas.
- La pista de la pregunta del modelo preentrenado orienta a quien duda ("Not sure? Yes:
  Chronos-2 runs on a laptop").
- La sección del estudio se llama "How we tested", como el enlace que lleva a ella.

Se descartó dar scroll propio al script: es el contenido principal de la página, cabe en
unas 45 líneas con los imports y los datos plegados, y tiene botón de copiar.

Sin comprobar o pendiente:

- Las líneas de skforecast-ai y el mensaje para el agente no se muestran en los dos casos
  nuevos (una serie usando las otras, sin modelo preentrenado): no se han podido ejecutar
  con ese paquete.
- El caso multivariante no tiene evidencia en el estudio.
