# DOC-intro-forecasting-review

Detalle de la fila DOC-intro-forecasting-review de [`dev/ROADMAP.md`](../ROADMAP.md)
(sección 8). La prioridad, lo que requiere y el orden están en la fila. Este fichero se
borra con la PR que cierre la fila.

## Estado vigente (2026-12-09)

- **Qué es**: la revisión de `docs/introduction-forecasting/introduction-forecasting.md`
  ("Introduction to forecasting"), hecha el 2026-12-04 y el 2026-12-05 sobre `0.28.x`, y el
  plan para mejorarla.
- **Aplicado** en la rama `docs/intro-forecasting-review`, por decisión de Javier del
  2026-12-05: la fase 1 (sección 7) y los cambios de estructura E1 a E5 (sección 8). La
  sección "Aplicado" de este fichero dice qué se hizo, con las diferencias respecto a lo
  propuesto y lo que se comprobó.
- **Las imágenes de lags y de las estrategias recursiva y directa** (lo que quedaba de la
  fase 2) se sustituyen por cuatro animaciones en DOC-forecasting-animations (decisión de
  Javier, 2026-12-06; hecho en la rama `docs/forecasting-animations`, que borra esos
  archivos). Los GIF de backtesting están hechos (sección "Aplicado").
- **Queda en esta fila**: el seguimiento a tres meses de publicar la documentación
  (sección 7). Los tres diagramas PNG de backtesting se quitan de la guía y se borran en
  DOC-forecasting-animations (Javier, 2026-12-09).
- **Riesgo para el tráfico, bajo** (datos verificados, sección 2): la página es la segunda
  más vista del sitio en Google Analytics (4.708 vistas de 76.829 en 2026), pero el
  buscador le trae 200 clics en 6 meses, de los que solo 48 llegan a la URL de `latest`.
  Los otros 152 van a versiones antiguas (DOC-old-versions-canonical, hecho en #1575; lo
  que queda, en DOC-old-versions-followup).
- **No se ha tocado ni se toca**: la URL, el título y la descripción de `page_meta.yml`, el
  H1 y los ids de los encabezados con impresiones en Search Console o con enlaces
  entrantes (sección 3). DOC-forecasting-animations cambia dos cosas de las que esta
  revisión dejó como estaban (Javier, 2026-12-09): el texto de uno de los seis
  encabezados con impresiones, "Exogenous variables (features)", que pasa a "Exogenous
  variables" con el mismo id (46 impresiones en 6 meses, ninguna en `latest`), y la
  sección "Single-step forecasting", que desaparece con su id (sin impresiones ni enlaces
  entrantes). También reduce la sección de backtesting a dos estrategias con GIF, una
  lista de las demás y las conclusiones de "Which strategy should I use?", con enlace a
  la guía: esta revisión lo había descartado a falta de datos de scroll (sección 8). Hay
  que tenerlo en cuenta en el seguimiento a tres meses.
- **Sin comprobar**: la búsqueda de imágenes, la página de destino y el scroll (no están en
  las exportaciones); el build completo de la documentación con `validation` (se renderizó
  solo esta página); y si existen fuera del repositorio las fuentes de los diagramas
  (sección 9).
- **Las secciones 1 a 10 son el informe de la revisión**, anterior a los cambios: sus
  números de línea (`L199`) son los de la página en `511f0ef`, de 328 líneas.

## Aplicado (2026-12-05, rama `docs/intro-forecasting-review`)

Cambian `docs/introduction-forecasting/introduction-forecasting.md` (de 328 a 318 líneas) y
`docs/stylesheets/extra.css` y las celdas de texto de `docs/user_guides/backtesting.ipynb`, y
`tools/docs/figures/table_backtesting_refit.py` sustituye al cuaderno
`plot_backtesting_execution_time.ipynb`.

- **Hallazgos aplicados**: H1, H2, H3, H4 (solo los atributos), H5, H6, H7, H8, H9, H10,
  H11, H12, H13, H15, H16, H17, H18, H19, H20 y H21. Quedan H14 y la parte de H4 que
  recodifica los GIF (fase 2).
- **Estructura**: E1 a E5 tal como están en la sección 8. Los diez encabezados de la tabla
  "Cómo se conserva cada ancla" llevan el id fijado. El HTML generado tiene los mismos 24
  ids que antes, más `#next-steps`.
- **Figuras**: los 14 bloques `<p><img><br><font>` son ahora
  `<figure markdown="span" class="skf-figure">`, con `alt`, `width` y `height` (el tamaño
  real del archivo), `loading="lazy"` (salvo la primera imagen) y `<figcaption>`. La clase
  nueva `.skf-figure`, en `extra.css`, pone la imagen sobre una tarjeta blanca con las
  esquinas redondeadas, igual en el tema claro y en el oscuro. La página pasa de 18 a 14
  imágenes: salen los tres PNG de backtesting y el uso repetido de la matriz con exógenas.
- **Diferencias con los textos de la sección 5**:
  - T2, introducción de backtesting: se escribió "In backtesting, the point from which
    forecasts are made (the forecast origin) moves forward in time, which is why it is also
    known as rolling origin evaluation, time series cross-validation or walk-forward
    validation. The strategies below differ in whether, and how, the model is retrained as
    the origin advances." El texto propuesto decía que el origen avanza "cuando el modelo
    se reentrena", y también avanza sin reentrenar.
  - H16: además de T4, la frase de L27 con "*p+1*" pasa a "the values of the lags are the
    predictors and the value of the series that follows them is the target".
  - En "Forecasters", el párrafo nombra "foundation models and deep learning", en ese
    orden.
  - El enlace al ejemplo de cienciadedatos.net va sin `www` (la URL con `www` redirige), y
    el enlace de la página a sí misma es `#recursive-multi-step-forecasting`.
- **Comparación de estrategias de `refit` (H5)**. La tabla de 2023 (una serie, segundos y
  MAE) se sustituye por dos tablas, una por serie, con el número de folds y de
  entrenamientos, el tiempo (mediana de 3 ejecuciones y múltiplo respecto a no
  reentrenar), el MAE y su cambio respecto a `refit=False` con un intervalo aproximado del
  95 %. Las genera `python tools/docs/figures/table_backtesting_refit.py` (unos 7 minutos),
  que imprime las tablas y el entorno. El cuaderno anterior se ha borrado: sus salidas
  eran de 2023 y de otra máquina.
  - **Configuración**: `ForecasterRecursive` con `LGBMRegressor(random_state=123)` y 24
    lags; `TimeSeriesFold(steps=24, fixed_train_size=False)`; `refit` en `False`, 30, 7 y
    `True`. Series por horas de `skforecast.datasets`: `vic_electricity` (26.304
    observaciones, 368 folds, primer entrenamiento con 17.482) y `bike_sharing` (17.544
    observaciones, 366 folds, primer entrenamiento con 8.760).
  - **Intervalo**: bootstrap por bloques de 7 folds consecutivos, emparejado (los mismos
    folds en las dos estrategias), 5.000 remuestreos, del cociente de MAE menos 1. Dice si
    la diferencia entre dos estrategias supera lo que daría otra elección de folds; no
    cubre otras fuentes de variación (otra semilla, otra serie).
  - **Medido el 2026-12-05** en un contenedor Linux de 4 núcleos (Intel Xeon a 2,1 GHz),
    con Python 3.12.3, skforecast 0.28.0, numpy 2.5.5, pandas 3.1.2, scikit-learn 1.9.1 y
    LightGBM 4.7.0, con la máquina libre:

    | Serie | `refit` | Entrenamientos | Segundos (mediana) | MAE | Cambio de MAE (intervalo) |
    |---|---|---|---|---|---|
    | `vic_electricity` | `False` | 1 | 0,6 | 262,5 | referencia |
    | `vic_electricity` | 30 | 13 | 2,7 | 263,4 | +0,4 % (de -2,2 a +3,3) |
    | `vic_electricity` | 7 | 53 | 9,1 | 261,4 | -0,4 % (de -2,6 a +2,1) |
    | `vic_electricity` | `True` | 368 | 59,6 | 258,7 | -1,4 % (de -4,2 a +1,5) |
    | `bike_sharing` | `False` | 1 | 0,6 | 93,4 | referencia |
    | `bike_sharing` | 30 | 13 | 2,0 | 71,1 | -23,9 % (de -28,3 a -19,5) |
    | `bike_sharing` | 7 | 53 | 6,8 | 70,2 | -24,9 % (de -29,3 a -20,4) |
    | `bike_sharing` | `True` | 366 | 45,0 | 70,7 | -24,4 % (de -29,1 a -19,6) |

    Una segunda ejecución completa dio los mismos MAE e intervalos y tiempos parecidos
    (59,4 y 43,0 s con `refit=True`). El múltiplo de tiempo de `refit=True` sale entre 70 y
    93 según la ejecución, porque la referencia dura menos de un segundo y oscila entre
    0,6 y 0,9 s: la página dice "70 to 90 times".
  - **Lo que muestra**: en `vic_electricity` ninguna estrategia se distingue de no
    reentrenar (todos los intervalos contienen el 0), así que las diferencias de MAE de la
    tabla de 2023 eran ruido. En `bike_sharing`, cuyo nivel crece durante los dos años,
    reentrenar baja el MAE un 24 %, y reentrenar cada 30 días consigue lo mismo que cada
    día con 13 entrenamientos en lugar de 366.
  - **Depende del modelo** (una ejecución, con `Ridge` y `StandardScaler` sobre los mismos
    lags): en `bike_sharing` el cambio con `refit=True` es del +0,0 % (de -0,1 a +0,2) y
    en `vic_electricity` del -0,9 % (de -1,1 a -0,7), con tiempos de 2 a 6 s. La página lo
    resume en una frase. La explicación de la página (los modelos de árboles no extrapolan
    fuera de los valores vistos al entrenar) es la interpretación habitual, no una medida.
  - **Otras series probadas y no incluidas** (LightGBM, `steps=7`, una ejecución):
    `uk_daily_flights` (1.118 días, 108 folds, con la caída de 2020): -89,6 % con
    `refit=True` (de -93,5 a -84,9), un caso extremo de cambio de régimen;
    `bicimad` (3.022 días, 276 folds): -6,4 % (de -11,4 a -1,8). Se eligieron dos series
    por horas con el mismo horizonte para que las dos tablas sean comparables.
  - **Sin comprobar**: otros horizontes, la ventana de tamaño fijo
    (`fixed_train_size=True`) y más de una semilla de LightGBM (el MAE fue idéntico en
    todas las repeticiones).
- **Guía de backtesting** (`docs/user_guides/backtesting.ipynb`, solo celdas de texto; las
  salidas no cambian y `execute_notebooks.py --check` pasa sin avisos). Sus primeras
  secciones repetían el texto de la introducción, con la misma tabla de 2023, así que
  reciben las mismas mejoras:
  - **Tablas de `refit`**: las mismas dos tablas y las cuatro conclusiones, con el mismo
    texto que en la introducción. Están en las dos páginas por decisión de Javier
    (2026-12-06); el docstring del script lo dice y pide actualizar las dos.
  - **Texto**: H2 (ventana creciente y ventana fija, y los pies "(fixed origin)" y la
    celda de `TimeSeriesFold`), los párrafos genéricos del inicio condensados, el ejemplo
    del gap con `steps=24` y `gap=12`, una nota con la frase partida y las dos rayas
    largas del consejo "Best practice".
  - **Figuras**: las 9 imágenes pasan a `<figure class="skf-figure">` en HTML directo
    (las celdas de un cuaderno no admiten `attr_list`), con `alt`, dimensiones y
    `loading="lazy"`. Antes se publicaban con el `alt` genérico que pone nbconvert ("No
    description has been provided for this image").
  - **No se toca**: los encabezados (en un cuaderno no se puede fijar el id, y cinco de
    sus anclas tienen entre 500 y 1.500 impresiones en 6 meses), los tres diagramas PNG
    (aquí sí aportan: muestran todos los folds de un vistazo) y la raya larga del
    `title_template` de `backtesting_gif_creator`, que Javier da por buena (2026-12-06),
    con lo que H14 se cierra sin cambios.
  - **Tráfico de la guía** (mismas exportaciones que la sección 2): 3.663 vistas en
    Analytics en 2026 y 354 clics de búsqueda en 6 meses, 155 de ellos a `latest`.
- **GIF de backtesting** (2026-12-06). Los siete `time-series-backtesting-forecasting-*.gif`
  de `docs/img/` (seis de estas dos páginas y el de la guía de foundation) se generan de
  nuevo con `python tools/docs/figures/gif_backtesting_user_guide.py`, que sustituye al
  cuaderno del mismo nombre y escribe directamente en `docs/img/`.
  - **Mismo contenido**: la configuración, los títulos, el tamaño (1080 x 480), el número
    de fotogramas y la duración son los de antes. La diferencia media por píxel con los
    anteriores es de 1 a 3 niveles sobre 255.
  - **Más ligeros**: 2.506 KB en total pasan a poco más de 1.000 KB. El script guarda cada GIF con
    una sola paleta de 64 colores para todos los fotogramas (matplotlib escribe una de
    256 por fotograma) y deja el fondo en blanco puro. Con 32 colores el texto se tiñe;
    con 64 no se distingue del original.
  - **No se redujo el tamaño en píxeles**: se muestran a 650 píxeles de ancho, y con 1080
    siguen nítidos en pantallas de alta densidad.
  - **Generados con la función corregida**: `backtesting_gif_creator` dibujaba la franja
    de test un periodo más corta (con `steps=1` no se veía) y devolvía una ruta que no
    existía si `filename` no acababa en `.gif`. Los dos fallos se arreglaron en #1572, ya
    fusionada en `0.28.x`. Con el arreglo la franja de test es un periodo más ancha y
    llega al final de la serie en el último fold; el total queda en 1.044 KB. El script
    reproduce los siete archivos byte a byte (comprobado el 2026-12-07).
  - **Visto y sin cambiar**: el fondo blanco sale en (252, 252, 252) por la paleta que
    escribe matplotlib, y la paleta compartida reduce el peso un 60 %. Las dos cosas se
    resuelven en el script y no en la función, donde 64 colores podrían no bastar con
    muchas series o con otros estilos.
- **Comprobado en el render** (solo esta página, como en la sección 10; claro y oscuro, a
  1440 y a 390 píxeles): las figuras y los pies se ven bien en los dos temas; el peso total
  baja de 6,35 a 6,28 MB, porque los GIF son los mismos; con la red limitada a 1,6 Mbps en
  móvil, el evento de carga pasa de 30,6 a 9,7 s, porque las imágenes fuera de pantalla ya
  no la bloquean.
- **Corrección del informe**: el CLS de 0,159 no venía de las imágenes. Con las
  dimensiones declaradas sigue en 0,155, y el único desplazamiento registrado es el del
  texto cuando llega la fuente web (Open Sans), que afecta a todo el sitio. En el render de
  prueba la fuente se pide a Google Fonts, porque no lleva el plugin `privacy`; en el sitio
  publicado se sirve desde el propio sitio y no se ha medido.

## 1. Método y alcance

- **Versión revisada**: `0.28.x` en `c62e903` (2026-12-05). El último commit que cambia la
  página es `9876a5d2` (2026-10-13). Los números de línea (`L199`) son de esa versión del
  archivo, de 328 líneas. El texto del artículo publicado en
  `https://skforecast.org/latest/introduction-forecasting/introduction-forecasting.html` es
  idéntico al de la rama (comparado el 2026-12-04: 2.762 palabras en los dos).
- **Contenido**: cada afirmación sobre la librería se contrastó con el código: el
  diccionario `__skforecast_tags__` de cada forecaster, `list_adapters()` de
  `skforecast.foundation`, la firma de `TimeSeriesFold` y `docs/releases/releases.md`.
- **Imágenes**: se abrieron las 17 (los GIF, por fotogramas) y se midieron peso, tamaño,
  fotogramas y canal alfa con Pillow. La antigüedad sale de
  `gh api repos/skforecast/skforecast/commits?path=...`, que no sigue los renombrados.
- **Render**: MkDocs con una configuración reducida a esta página (sin `mkdocstrings`,
  `mkdocs-jupyter`, `mike` ni `privacy`), capturada con Playwright en claro y oscuro, a
  1440 y a 390 píxeles de ancho. La sección 10 explica cómo repetirlo.
- **Tráfico**: tres exportaciones que adjuntó Javier el 2026-12-05 (sección 2).
- **Contraste externo**: solo con "Forecasting: Principles and Practice" (fpp3, capítulo de
  validación cruzada de series temporales), para la terminología de H2. No se comparó con
  las introducciones de otras librerías.

## 2. Datos de tráfico de la página (verificados el 2026-12-05)

Recalculados con los tres archivos. Alcance de cada uno:

- **Google Analytics 4**, "Páginas y pantallas", del 2026-01-01 al 2026-12-05, todos los
  usuarios, todo el sitio: 2.490 rutas, exportación completa (76.829 vistas). Solo cuenta a
  quien acepta las cookies. No trae página de destino, fuente, scroll ni clics salientes.
- **Search Console**, Rendimiento, búsqueda web: últimos 6 meses (del 2026-06-04 al
  2026-12-03, 183 días) y últimos 3 (del 2026-09-04 al 2026-12-03, 91 días), todo el sitio.
  Las tablas de consultas y de páginas están cortadas en 1.000 filas, y no hay cruce de
  consulta por página: de una consulta no se sabe a qué página llega. La tabla de consultas
  cubre 2.234 de los 7.570 clics del semestre (el resto son consultas que Google no
  muestra o que quedan fuera de las 1.000 filas). No trae la búsqueda de imágenes.

| Dato | Valor |
|---|---|
| Vistas en Analytics, sumando versiones | 4.708 en 43 rutas con versión (6,1 % del sitio); segunda página tras la portada (13.292) |
| Vistas en `latest` | 1.919 (1.678 sin `.html` y 241 con `.html`) |
| Tiempo medio de interacción | 109 s ponderado por usuarios; 134 s en la ruta principal de `latest`. La portada, 40 s |
| Clics de búsqueda, 6 meses | 200, con 74.674 impresiones y posición media ponderada 7,9, en 12 URL sin ancla de 11 versiones; séptima página del sitio por clics |
| Clics de búsqueda a `latest`, 6 meses | 48 (18.805 impresiones, posición 6,2): unos 8 al mes |
| Clics de búsqueda a versiones antiguas, 6 meses | 152: 0.18.0 (49), 0.19.0 (31), 0.14.0 (22), 0.20.0 (17), 0.12.0 (17), 0.13.0 (9) y otras (7) |
| Clics de búsqueda, 3 meses | 74 (20.971 impresiones, posición 9,4), 23 de ellos a `latest`; novena página por clics |

Impresiones de las URL con ancla (los enlaces de salto que Google muestra bajo el
resultado). Ninguna tiene clics:

| Ancla | 6 meses, todas las versiones | 6 meses, solo `latest` | 3 meses, todas |
|---|---|---|---|
| `#global-forecasting-models` | 1.593 | 406 | 179 |
| `#backtesting-forecasting-models` | 1.590 | 379 | 159 |
| `#multi-step-forecasting` | 1.587 | 405 | 181 |
| `#machine-learning-for-forecasting` | 278 | 27 | 64 |
| `#forecasters` | 195 | sin fila | 38 |
| `#exogenous-variables-features` | 46 | sin fila | 23 |

Consultas de todo el sitio relacionadas con el contenido de la página, 6 meses (sin cruce
con la página):

| Consulta | Clics | Impresiones | Posición |
|---|---|---|---|
| recursive forecasting | 32 | 348 | 2,1 |
| global forecasting models | 14 | 99 | 1,9 |
| global forecasting | 9 | 176 | 8,6 |
| introduction to forecasting | 7 | 85 | 4,5 |
| multi step forecasting | 6 | 83 | 4,5 |
| direct multi-step forecasting | 5 | 30 | 4,5 |
| time series backtesting | 5 | 61 | 3,0 |
| direct multi step forecasting | 4 | 41 | 11,0 |
| direct forecasting | 4 | 93 | 3,6 |
| rolling-origin backtesting | 4 | 23 | 1,0 |
| rolling origin backtesting | 3 | 99 | 1,2 |

No hay ninguna consulta con "fixed origin" ni con "expanding". Con "walk forward" hay una,
de 7 impresiones y sin clics, en los últimos 3 meses. Sobre clasificación de forecasting
hay una, también en los últimos 3 meses ("classification of forecasting", 9 impresiones,
sin clics, posición 19,9). El
término "rolling origin" está en esta página y en `docs/user_guides/backtesting.ipynb`, así
que no se sabe a cuál de las dos llegan esos clics.

Lectura: el buscador explica una parte pequeña de las vistas, y el lector habitual llega
navegando por la documentación. Con unos 8 clics de búsqueda al mes en `latest`, comparar
28 días antes y después de un cambio no detecta nada: el efecto se sigue a tres meses con
las impresiones de las seis anclas y las consultas de la tabla, y con las vistas y el
tiempo de interacción de Analytics.

## 3. Activos que se protegen

| Activo | Valor actual | Por qué |
|---|---|---|
| URL | `introduction-forecasting/introduction-forecasting.html` | Enlazada desde `README.md:158`, `llms.txt:123`, `docs/overrides/home.html:189` y `:291`, y seis páginas de la documentación |
| Título y descripción | "Introduction to time series forecasting" y la descripción de 142 caracteres de `tools/docs/hooks/page_meta.yml:23-27` | Son lo que muestra el buscador; la descripción sigue siendo cierta con la estructura propuesta |
| H1 | "Introduction to forecasting" | Coincide con el `nav` de `mkdocs.yml` y con los enlaces de la portada |
| Anclas con impresiones | Las seis de la sección 2 | Google las muestra como enlaces de salto; su texto no cambia y su id se fija |
| Anclas con enlaces internos | `#forecasters` (portada y `migrate-from-prophet.ipynb`), `#recursive-multi-step-forecasting` (`independent-multi-time-series-forecasting.ipynb` y la propia página), `#direct-multi-step-forecasting` (`dependent-multi-series-multivariate-forecasting.ipynb` y `forecaster-parameters.md`), `#machine-learning-for-forecasting` (`forecaster-parameters.md`), `#global-forecasting-models` (`probabilistic-forecasting-global-models.ipynb`) y `#backtesting-forecasting-models` (`forecasting-statistical-models.ipynb`) | Un cambio de texto del encabezado las rompe salvo que el id esté fijado |
| Términos con clics | "recursive forecasting", "global forecasting models", "direct multi-step forecasting", "multi step forecasting", "rolling origin" | Se conservan en los encabezados donde están |
| Nombres de archivo de imagen | Los 17 de la sección 6, incluida la errata `diagram-recursive-mutistep-forecasting.png` | No hay datos de búsqueda de imágenes, y otras seis páginas usan los mismos archivos (`backtesting.ipynb`, nueve veces) |
| Partes recientes | La animación de modelos globales (2026-09), la tabla de forecasters (2026-08) y la sección de foundation (2026-04) | Correctas y coherentes con `global-forecasting-overview.md` |

Dos sospechas iniciales que no son problemas:

- **Foundation y deep learning dentro de "Global forecasting models"**: es coherente con la
  animación (cuatro enfoques: Independent, Dependent, Foundation, Deep learning) y con
  `docs/user_guides/global-forecasting-overview.md`. Se deja.
- **La tabla de forecasters**: es una matriz de capacidades, que `.claude/rules/docs.md`
  desaconseja en las páginas de introducción, pero la portada la enlaza como "Compare all
  forecasters". Se mantiene sin añadir columnas. Sus nueve filas coinciden con los
  `__skforecast_tags__` del código.

## 4. Hallazgos

Ordenados por severidad. "Riesgo" es el riesgo para el tráfico, ya ajustado con los datos de
la sección 2. Los textos nuevos, en inglés, están en la sección 5.

| # | Sección de la página | Tipo | Severidad | Problema y evidencia | Propuesta | Riesgo | Esfuerzo |
|---|---|---|---|---|---|---|---|
| H1 | Exogenous variables | error | mayor | L199 dice "in all forecasting models". `ForecasterEquivalentDate` tiene `supports_exog: False`; `Ets` las ignora (`fit(..., exog: None)`, con aviso en `ForecasterStats`); los adaptadores de Moirai y de TimesFM 2.5 tienen `allow_exog=False` | Texto T1 | Bajo | XS |
| H2 | Backtesting | error | mayor | L234 llama "fixed origin" a la ventana creciente; L253 reserva "time series cross-validation or walk-forward validation" para la ventana de tamaño fijo y la recomienda con "limited amount of data"; L270 arrastra el mismo uso. En fpp3, "rolling forecasting origin" describe la evaluación con ventana creciente: las dos variantes con `refit` son de origen móvil | Textos T2. Encabezados: se quita "(fixed origin)" con el id fijado y se conserva "(rolling origin)" (sección 8) | Bajo | S |
| H3 | Toda la página | accesibilidad | mayor | Las 18 imágenes de contenido no tienen `alt` (HTML publicado: 20 `<img>`, dos con `alt`, que son los logos) | Textos alternativos de la sección 5 | Bajo | S |
| H4 | Toda la página | imagen | mayor | 6,35 MB y 46 peticiones; los GIF suman 4,9 MB y ninguno lleva `loading="lazy"`. En laboratorio, con la red limitada a 1,6 Mbps en móvil, la carga dura 30,6 s. El CLS de 0,159 medido entonces no viene de las imágenes (ver "Aplicado"). El móvil es el 11 % de los clics de búsqueda del sitio | Fase 1: `width`, `height` y `loading="lazy"` (salvo la primera imagen). Fase 2: recodificar los GIF | Bajo | S y M |
| H5 | Which strategy should I use? | desactualizado | mayor | La tabla de tiempos (L315-321) es idéntica desde `01ed4c99` (2023-07-06) y no dice versión ni máquina; la 0.28 cambia el rendimiento del backtesting (#1503, #1516) | Medir de nuevo con la 0.28 e indicar versión y máquina | Bajo | S |
| H6 | Multiple output forecasting | desactualizado | menor | L86 solo nombra `ForecasterRnn`, sin enlace; la tabla (L174) marca también `ForecasterFoundation` como multi-output, y la regla de la casa es Foundation antes que RNN | Texto T3 | Bajo | XS |
| H7 | Statistical models y tabla | enlace | menor | `ForecasterStats` enlaza a `forecasting-statistical-models.ipynb` en L122 y a `forecasting-sarimax-arima.ipynb` en L185; el `nav` llama "ForecasterStats" a la primera | En L185, enlazar a `forecasting-statistical-models.ipynb` | Bajo | XS |
| H8 | Toda la página | imagen | menor | Las 17 imágenes son opacas con fondo blanco: en el tema oscuro son cajas blancas, y solo dos GIF llevan `padding` y `border-radius` (L62, L78) | Una clase CSS común para las figuras (tarjeta blanca con radio) | Bajo | S |
| H9 | Pies de figura | accesibilidad | menor | 15 etiquetas `<font size="2.5">` (HTML obsoleto, valor no válido) y tres diagramas sin pie (L223, L240, L255) | `<figure>` y `<figcaption>` (sección 5) | Bajo | S |
| H10 | Backtesting | estructura | menor | L208-327 son 120 de las 328 líneas y repiten los siete encabezados y nueve imágenes de `user_guides/backtesting.ipynb`; L210-216 son cuatro párrafos genéricos | Condensar sin quitar subsecciones (sección 8, cambio E4) | Bajo | S |
| H11 | Final de la página | estructura | menor | No enlaza al quick start ni a la guía de predicción probabilística (L166 la nombra en negrita, sin enlace) | Enlace en L166 y lista "Next steps" (texto T6) | Bajo | XS |
| H12 | Machine learning y Exogenous | imagen | menor | `matrix_transformation_with_exog_variable.png` aparece dos veces (L22 y L202) | Una sola vez, en la sección de exógenas (sección 8, cambio E1) | Bajo | XS |
| H13 | Backtesting | imagen | menor | Tres subsecciones muestran un diagrama PNG de 2021 y 2022 y un GIF de la misma idea; las leyendas de los PNG no coinciden ("Unseen set" y "Unseen data") | Quitar de esta página los tres PNG (sección 8, cambio E4) | Bajo | XS |
| H14 | GIF de backtesting | estilo | menor | Los seis títulos llevan raya larga ("Backtesting no refit — Fold 1"), por `title_template` en `tools/docs/figures/gif_backtesting_user_guide.ipynb` | Regenerar con dos puntos | Bajo | S |
| H15 | Encabezados | estilo | menor | Mayúsculas mezcladas ("Independent Multi-Series Forecasting", "Forecasting with Deep Learning", "Forecasting with foundation models") y "Forecasting Classification", que no coincide con la guía ("Classification forecasting") | Unificar a minúsculas (no cambia el ancla) y renombrar con el id fijado (sección 8, cambio E3) | Bajo | XS |
| H16 | Recursive y Machine learning | estilo | menor | Notación mezclada: "t(n-1)" (L54), "t+1, ..., t+n" (L49), "p+1" (L27) y "T-1, T+1" en las imágenes | Texto T4. Es la sección de la consulta con más clics: cambio mínimo | Bajo | XS |
| H17 | Exogenous variables | estilo | menor | L197: "predictors that are independent of the model being used" es una definición confusa | Texto T5 | Bajo | XS |
| H18 | Tabla de forecasters | desactualizado | sugerencia | "scikit-learn regressor" deja fuera a LightGBM o XGBoost, que son compatibles; `ForecasterStats` acepta además estimadores de aeon y sktime | Solo "scikit-learn compatible regressor" (y "classifier"); nada más | Bajo | XS |
| H19 | Backtesting including gap | sugerencia | sugerencia | El ejemplo de las 36 horas no dice los argumentos | Añadir "(`steps=24`, `gap=12`)" | Bajo | XS |
| H20 | Orden de secciones | estructura | menor | Las exógenas se definen después de la tabla que las usa, y clasificación va antes que los modelos estadísticos y globales | Sección 8, cambios E1 y E2 | Bajo | S |
| H21 | Lenguaje | estilo | menor | Dos rayas largas en L325; "allows to include" (L19); coma sobrante en L54 ("each new prediction, is based"); "Is also known as", sin sujeto (L253); "re-fitting" junto a "refit"; "Skforecast" y "skforecast"; viñetas `+` y `-` mezcladas; frases de relleno en L199 y L212-216 | Una pasada de estilo | Bajo | S |

## 5. Textos propuestos

En inglés, como la página. Son propuestas: se pueden ajustar al aplicarlas.

**T1 (H1, sustituye a L199)**

> In skforecast, [exogenous variables](../user_guides/exogenous-variables.ipynb) can be
> included as predictors in most forecasters (see the [table of forecasters](#forecasters)).
> They must be provided both when training and when predicting.

**T2 (H2)**

- En la introducción de "Backtesting forecasting models", en lugar de L214:

  > When the model is retrained during backtesting, the point from which forecasts are made
  > moves forward in time. This is known as rolling origin evaluation, time series
  > cross-validation or walk-forward validation, and the training set can either grow
  > (expanding window) or keep a fixed size (rolling window).

- Al final de L236, en la subsección de la ventana creciente:

  > This scheme is also known as backtesting with an expanding window.

- En lugar de L253:

  > In this approach, the model is trained with a fixed-size window of the most recent
  > observations, which moves forward with each fold (rolling or sliding window). It is
  > useful when old data is no longer representative of the series, and it keeps the cost
  > of each training constant.

- En L270, en lugar de "It can be applied with either a fixed or rolling origin":

  > It can be combined with either an expanding or a fixed-size training window.

**T3 (H6, sustituye a L86)**

> Some models, such as foundation models and recurrent neural networks, **predict the whole
> horizon in a single pass**. This is how
> [`ForecasterFoundation`](../user_guides/foundation-forecasting-models.ipynb) and
> [`ForecasterRnn`](../user_guides/forecasting-with-deep-learning-rnn-lstm.ipynb) work.

**T4 (H16, primera frase de L54)**

> Since the value at *t+n-1* is needed to predict *t+n* and it is not yet known, a
> recursive process is applied in which **each new prediction is based on the previous
> one**.

**T5 (H17, sustituye a L197)**

> Exogenous variables are predictors other than the series itself, such as calendar,
> weather or price variables, and **their future values must be known** for the forecast
> horizon. Including them can **enhance the accuracy of forecasts**.

**T6 (H11)**: en L166, enlazar "probabilistic forecasting" a
`../user_guides/probabilistic-forecasting-overview.md`. Al final de la página, en lugar de
L327:

> ## Next steps
>
> - [Quick start](../quick-start/quick-start-skforecast.ipynb): train a forecaster and
>   predict in a few lines.
> - [Backtesting](../user_guides/backtesting.ipynb): the strategies above, with code.
> - [Probabilistic forecasting](../user_guides/probabilistic-forecasting-overview.md):
>   prediction intervals and distributions.

**Figuras (H3, H4 y H9)**. Cada bloque `<p><img><br><font>` pasa a esta forma, que
`md_in_html` y `attr_list` (activos en `mkdocs.yml`) permiten. `width` y `height` llevan el
tamaño real del archivo (sección 6), para que el navegador reserve el hueco, y el ancho en
pantalla se mantiene con el estilo actual:

```html
<figure markdown="span">
  ![Texto alternativo](../img/archivo.png){ width="1428" height="768" loading="lazy" style="width: 500px;" }
  <figcaption>Pie de figura</figcaption>
</figure>
```

Textos alternativos:

| Archivo | `alt` |
|---|---|
| `transform_timeseries.gif` | Animation of a time series of 10 values being transformed into a matrix of 5 lags and a target vector |
| `matrix_transformation_with_exog_variable.png` | Time series and exogenous variable transformed into a training matrix with 5 lags, one exogenous column and a target vector |
| `diagram-training-forecaster.png` | Diagram: the matrix of lags X and the target vector y are used to train a model that predicts the next step |
| `diagram-single-step-forecasting.png` | Diagram of single-step forecasting: the last four observed values are used as lags to predict the next value |
| `diagram-recursive-mutistep-forecasting.png` | Diagram of recursive multi-step forecasting: each prediction is added to the lags used to predict the next step |
| `recursive-forecasting-gif.gif` | Animation of recursive forecasting: a single model predicts five steps, using its own previous predictions as lags |
| `diagram-direct-multi-step-forecasting.png` | Diagram of direct multi-step forecasting: a different model predicts each step from the same lags |
| `direct-forecasting-gif.gif` | Animation of direct forecasting: a different model predicts each of the five steps from the same observed lags |
| `diagram-backtesting-no-refit.png` | Diagram of backtesting without refit: the training set is fixed and the test set moves forward |
| `time-series-backtesting-forecasting-no-refit.gif` | Animation of backtesting without refit: the model is trained once and the test window moves forward fold by fold |
| `diagram-backtesting-refit.png` | Diagram of backtesting with refit: the training set grows with each fold |
| `time-series-backtesting-forecasting-with-refit.gif` | Animation of backtesting with refit and an expanding training window |
| `diagram-backtesting-refit-fixed-train-size.png` | Diagram of backtesting with refit and fixed training size: the training window slides forward with each fold |
| `time-series-backtesting-forecasting-refit-fixed-train-size.gif` | Animation of backtesting with refit and a fixed-size training window that slides forward |
| `time-series-backtesting-forecasting-intermittent-refit.gif` | Animation of backtesting with intermittent refit: the model is retrained every four folds |
| `time-series-backtesting-forecasting-with-gap.gif` | Animation of backtesting with a gap between the end of the training set and the start of the test set |
| `time-series-backtesting-forecasting-fold-stride.gif` | Animation of backtesting with fold stride: the test windows overlap because the stride is shorter than the forecast horizon |

## 6. Inventario de imágenes y animaciones

Ninguna imagen tiene `alt` ni dimensiones, y todas tienen fondo blanco opaco. Solo los GIF
de backtesting tienen su fuente en el repositorio
(`tools/docs/figures/gif_backtesting_user_guide.ipynb`, con `backtesting_gif_creator`).
"Alta" es el primer commit del archivo y "cambio" el último.

| Recurso | Qué muestra | Alta y cambio | Peso y tamaño | Veredicto | Coste |
|---|---|---|---|---|---|
| `transform_timeseries.gif` | Una serie de 1 a 10 convertida en una matriz de 5 lags; rojo y negro, sin rótulos | 2021-08 | 115 KB, 759x194, 7 fotogramas | Regenerar con el mismo nombre, con el estilo actual y los rótulos X e y | M, sin fuente |
| `matrix_transformation_with_exog_variable.png` | La matriz con una columna exógena | 2021-08 | 27 KB, 783x297 | Mantener; regenerar junto con el anterior | M, sin fuente |
| `diagram-training-forecaster.png` | Matriz y vector hacia el modelo, con iconos genéricos | 2025-03 | 85 KB, 1386x440 | Mantener | |
| `diagram-single-step-forecasting.png` | Los lags T-4 a T-1 predicen T+1; lleva el logo | 2022-03 y 2024-12 | 88 KB, 1428x768 | Mantener | |
| `diagram-recursive-mutistep-forecasting.png` | Tres pasos recursivos; correcto | 2022-03 y 2024-12 | 115 KB, 1996x978 | Mantener, sin renombrar | |
| `recursive-forecasting-gif.gif` | Predicción recursiva de t+1 a t+5; correcto. El primer fotograma está casi vacío y el bucle dura 37 s | 2025-08 | 1.278 KB, 600x338, 371 fotogramas | Regenerar con el mismo nombre: menos fotogramas y sin el arranque vacío. Es la sección de la consulta con más clics: o se regenera igual, o no se toca | M si existe la fuente; L si no |
| `diagram-direct-multi-step-forecasting.png` | Un modelo por paso; correcto | 2022-03 y 2024-12 | 151 KB, 2179x1039 | Mantener | |
| `direct-forecasting-gif.gif` | Un modelo por paso con los mismos lags; correcto | 2025-08 | 1.141 KB, 600x338, 372 fotogramas | Igual que el recursivo | M o L |
| `diagram-backtesting-no-refit.png` | Rejilla de folds, con estilo de hoja de cálculo | 2021-12 y 2022-03 | 29 KB, 1104x320 | Quitar de esta página (H13); el archivo sigue en `backtesting.ipynb` | XS |
| `diagram-backtesting-refit.png` | Igual; la leyenda dice "Unseen set" | 2021-12 y 2022-03 | 19 KB, 1106x327 | Quitar de esta página | XS |
| `diagram-backtesting-refit-fixed-train-size.png` | Igual, con ventana fija | 2022-03 | 31 KB, 1108x329 | Quitar de esta página | XS |
| `time-series-backtesting-forecasting-no-refit.gif` | Folds sobre la serie h2o; correcto; título con raya larga | 2025-09 | 318 KB, 1080x480, 11 fotogramas | Regenerar con el mismo nombre | S, hay cuaderno |
| `time-series-backtesting-forecasting-with-refit.gif` | Ventana creciente; correcto | 2025-09 | 303 KB, 1080x480 | Regenerar | S |
| `time-series-backtesting-forecasting-refit-fixed-train-size.gif` | Ventana fija; correcto | 2025-09 | 339 KB, 1080x480 | Regenerar | S |
| `time-series-backtesting-forecasting-intermittent-refit.gif` | `refit=4`; coherente con el cuaderno | 2025-09 | 348 KB, 1080x480 | Regenerar | S |
| `time-series-backtesting-forecasting-with-gap.gif` | `gap=5`, rayado; correcto | 2025-09 | 358 KB, 1080x480 | Regenerar | S |
| `time-series-backtesting-forecasting-fold-stride.gif` | `fold_stride=5` con `steps=10`; correcto | 2025-09 | 538 KB, 1080x480, 22 fotogramas | Regenerar | S |
| `animations/global-forecasting.html` | Modelos locales frente a globales y los cuatro enfoques, con sus clases | 2026-09 | 22 KB, más el motor de 18 KB | Mantener: sigue el tema claro u oscuro de la página, tiene `title` y `loading="lazy"`, y reserva su altura | |

Notas sobre el coste:

- **GIF de backtesting**: basta cambiar `title_template`, `dpi` y el estilo en el cuaderno.
  Escribe en `img/` relativo a su carpeta, así que hay que copiar el resultado a
  `docs/img/`. Se muestran a 650 píxeles y miden 1080: se pueden generar más pequeños. El
  cambio afecta también a `backtesting.ipynb`, que usa los mismos archivos.
- **Sistema de `docs/animations/`**: convertir a ese formato las animaciones recursiva y
  directa sería una animación nueva por cada una (esfuerzo L), y el contenido de un
  `iframe` no cuenta como imagen de la página. Para esas dos se propone optimizar el GIF y
  conservar el nombre.
- **`tools/docs/animations_to_video/`**: exporta a MP4 para presentaciones, no a GIF.

## 7. Plan por fases

La fase 1 y la estructura están aplicadas (sección "Aplicado"); la fase 2 y el
seguimiento siguen como propuesta, por valorar. Nada cambia la URL, el título, el H1 ni los
nombres de archivo.

- **Fase 1, correcciones (esfuerzo S)**: H1, H2 (textos), H5, H6, H7, H16, H17, H18 y H19;
  accesibilidad y carga sin regenerar imágenes (H3, H4 con atributos, H8 y H9); enlaces
  (H11); y estilo (H15 con las mayúsculas, y H21).
- **Fase 2, imágenes (esfuerzo M)**: regenerar los seis GIF de backtesting con el mismo
  nombre (H14) y más pequeños; optimizar los GIF recursivo y directo con el mismo nombre
  (H4); y rehacer `transform_timeseries.gif` y la matriz con exógenas en el estilo actual.
  Depende de si existen las fuentes (sección 9).
- **Estructura (esfuerzo S)**: los cambios E1 a E5 de la sección 8. Se pueden aplicar con
  la fase 1, en la misma PR, porque no cambian ningún ancla.
- **Seguimiento**: a tres meses de publicarse, comparar las impresiones de las seis anclas
  y las consultas de la sección 2, y las vistas y el tiempo de interacción de Analytics.
  Los cambios de `0.28.x` solo llegan a `/latest/` al publicar la documentación.

## 8. Estructura (aceptada por Javier el 2026-12-05 y aplicada)

Es el texto de la propuesta, sin cambios. Criterio: el beneficio para el lector, que sobre todo llega navegando por la documentación.
El coste en tráfico de mover secciones es bajo (sección 2), y se da por hecho que la
canónica de las versiones antiguas se corregirá, así que las anclas con impresiones y los
términos con clics se conservan. La página no crece: los cambios la acortan unas 15 líneas
y cuatro imágenes.

### Índice actual y propuesto

| Pos. | Actual | Propuesto | Cambio |
|---|---|---|---|
| 1 | Time series and forecasting | Time series and forecasting | |
| 2 | Machine learning for forecasting | Machine learning for forecasting | E1: la frase y la imagen de exógenas (L19-25) pasan a ser una frase con enlace |
| 3 | Single-step forecasting | Single-step forecasting | |
| 4 | Multi-step forecasting: Recursive, Direct, Multiple output | Multi-step forecasting: Recursive, Direct, Multiple output | |
| 5 | Forecasting Classification | Exogenous variables (features) | E1: sube desde la posición 9 |
| 6 | Forecasting with statistical models | Forecasting with statistical models | |
| 7 | Global forecasting models: Independent, Dependent, foundation, Deep Learning | Global forecasting models: los mismos cuatro | E3: mayúsculas unificadas |
| 8 | Forecasters | Classification forecasting | E2: baja desde la posición 5. E3: renombrada, con el id antiguo |
| 9 | Exogenous variables (features) | Forecasters | |
| 10 | Backtesting forecasting models, con siete subsecciones | Backtesting forecasting models, con las mismas siete | E4: condensada. E3: "(fixed origin)" pasa a "(expanding window)" |
| 11 | | Next steps | E5: lista de tres enlaces, en lugar de L327 |

### Cambios que se proponen

- **E1. "Exogenous variables (features)" sube a después de "Multi-step forecasting".**
  Problema: hoy las exógenas aparecen de pasada en la sección 2, con una imagen; la tabla
  de forecasters tiene una columna "Exog" (L168); y solo después se definen (L195), con la
  misma imagen otra vez. Con el cambio se definen una vez, después de explicar el horizonte
  de predicción (del que depende "their future values must be known") y antes de las
  familias de modelos y de la tabla. La imagen queda solo en esa sección, lo que resuelve
  H12. En "Machine learning for forecasting", L19-25 pasan a ser una frase: "This
  transformation also allows including
  [exogenous variables](#exogenous-variables-features)." Se pierde: nada; el ancla y el
  texto del encabezado no cambian.
- **E2. La sección de clasificación baja a después de "Global forecasting models".**
  Problema: es una variante con un solo forecaster y sin demanda de búsqueda, y hoy separa
  "Multi-step forecasting" de "Forecasting with statistical models", cuya primera frase
  ("While machine learning models require transforming the time series into a matrix of
  lags...") contrasta con lo que el lector acaba de leer. Con el cambio, el recorrido es:
  machine learning con una serie, modelos estadísticos, muchas series, y al final la
  variante con objetivo categórico, justo antes de la tabla, donde
  `ForecasterRecursiveClassifier` también va entre los últimos. Se pierde: nada.
- **E3. Encabezados.** "Forecasting Classification" pasa a "Classification forecasting",
  como la guía. "(fixed origin)" pasa a "(expanding window)", que es el término correcto
  (H2) y no tiene consultas; "(rolling origin)" se conserva, porque tiene clics. Las
  mayúsculas se unifican ("Independent multi-series forecasting", "Dependent multi-series
  forecasting (multivariate time series)", "Forecasting with deep learning"), lo que no
  cambia el ancla. Se pierde: el texto antiguo de dos encabezados; sus anclas se conservan
  con el id fijado.
- **E4. "Backtesting forecasting models" se condensa sin quitar subsecciones.** Problema:
  es el 37 % de la página y repite la guía de backtesting. Se funden los cuatro párrafos
  genéricos de L210-216 en uno, más el texto T2; se quitan de esta página los tres
  diagramas PNG, que repiten lo que muestra el GIF de su subsección (H13); y la tabla de
  tiempos se mide de nuevo (H5). Las siete subsecciones, sus anclas y sus seis GIF se
  quedan. Se pierde: tres imágenes de 2021 y 2022, que siguen publicadas en la guía de
  backtesting, y texto de relleno.
- **E5. "Next steps" al final** (texto T6): la página acaba hoy en un enlace a la guía de
  backtesting, sin llevar al quick start. Son tres enlaces en lugar de una línea.

### Cambios que no merecen la pena

- **Fundir "Single-step forecasting" en otra sección.** Es una frase y un diagrama, pero
  forma con "Multi-step forecasting" una pareja clara en la tabla de contenidos, y su
  diagrama presenta la notación de los dos siguientes. Fundirla ahorra un encabezado y nada
  más. Se deja.
- **Sacar foundation y deep learning de "Global forecasting models".** Es coherente con la
  animación y con `global-forecasting-overview.md`, y `#global-forecasting-models` es el
  ancla con más impresiones. Se deja; el texto T3 ya enlaza a `ForecasterFoundation` desde
  "Multiple output forecasting".
- **Reducir backtesting a un resumen con un enlace a la guía.** Es lo que pediría la regla
  de las páginas de introducción, pero el recorrido por las estrategias es contenido
  conceptual, no de la librería, sus GIF son el mejor material didáctico de la página
  después de la animación, y no hay datos de scroll que digan si los lectores llegan hasta
  ahí. Se descarta mientras no los haya (DOC-analytics-review los tiene pendientes); E4
  quita lo redundante dentro de la sección.
- **Mover la tabla de forecasters** al final o al principio: resume las familias que la
  preceden y la portada la enlaza. Se deja donde está, ahora con clasificación justo antes.
- **Añadir secciones** (predicción probabilística, ajuste de hiperparámetros, ingeniería de
  variables): la página crecería; bastan los enlaces de T6.

### Cómo se conserva cada ancla

Se fija el id de cada encabezado con impresiones o con enlaces entrantes, aunque su texto
no cambie, para que una edición futura no lo rompa. `attr_list` está activo en
`mkdocs.yml`.

| Encabezado | Marcado propuesto |
|---|---|
| Machine learning for forecasting | `## Machine learning for forecasting { #machine-learning-for-forecasting }` |
| Multi-step forecasting | `## Multi-step forecasting { #multi-step-forecasting }` |
| Recursive multi-step forecasting | `### Recursive multi-step forecasting { #recursive-multi-step-forecasting }` |
| Direct multi-step forecasting | `### Direct multi-step forecasting { #direct-multi-step-forecasting }` |
| Exogenous variables (features) | `## Exogenous variables (features) { #exogenous-variables-features }` |
| Global forecasting models | `## Global forecasting models { #global-forecasting-models }` |
| Forecasters | `## Forecasters { #forecasters }` |
| Backtesting forecasting models | `## Backtesting forecasting models { #backtesting-forecasting-models }` |
| Classification forecasting (antes Forecasting Classification) | `## Classification forecasting { #forecasting-classification }` |
| Backtesting with refit and increasing training size (expanding window) | `### Backtesting with refit and increasing training size (expanding window) { #backtesting-with-refit-and-increasing-training-size-fixed-origin }` |

**Enlaces internos que hay que actualizar: ninguno.** Los ocho enlaces entrantes con ancla
(sección 3) apuntan a ids que no cambian, y el enlace de la propia página en L139
(`#recursive-multi-step-forecasting`) tampoco. Comprobación al aplicar:
`grep -rn "introduction-forecasting" docs README.md llms.txt` y un build con
`validation: anchors: warn`, que ya está en `mkdocs.yml`.

### Lo que sigue sin tocarse

- **URL y nombre del archivo**: la enlazan el README, `llms.txt`, la portada y seis
  páginas, y es la URL que acumula las impresiones.
- **Título y descripción** de `page_meta.yml`: la descripción ("lags, recursive and direct
  strategies, global models and backtesting") sigue siendo cierta con el índice propuesto.
- **H1** y la etiqueta "Intro to Forecasting" del `nav`.
- **El texto de los seis encabezados con impresiones** y los términos con clics.
- **Los nombres de archivo de las imágenes**: no hay datos de búsqueda de imágenes y otras
  páginas los comparten. Las imágenes se regeneran sobre el mismo nombre.
- **La animación, la tabla de forecasters y las secciones "Recursive multi-step
  forecasting" y "Global forecasting models"**, salvo los cambios mínimos de H16 y E3: son
  las que tienen las consultas con más clics.

## 9. Preguntas abiertas y sin comprobar

- **Fuentes de las imágenes**: en el repositorio no está la fuente de los ocho PNG ni la de
  `transform_timeseries.gif`, `recursive-forecasting-gif.gif` y
  `direct-forecasting-gif.gif`. De que existan fuera depende el coste de la fase 2.
- **Terminología de H2**: "rolling forecasting origin" se contrastó con fpp3 el 2026-12-04.
  La distinción clásica entre origen fijo y origen móvil (Tashman, 2000) se cita de
  memoria, sin verificar.
- **Antigüedad por sección**: las fechas de los commits están comprobadas; atribuir cada
  commit a una sección es en parte una inferencia por su mensaje, salvo la tabla de `refit`,
  que se comprobó en tres commits.
- **Sin datos**: búsqueda de imágenes, página de destino con fuente y medio, scroll y clics
  salientes. Sirven para decidir sobre los nombres de archivo y sobre el resumen de
  backtesting descartado en la sección 8.
- **Sin comprobar**: el build completo con `validation` (cada destino y cada ancla se
  comprobaron a mano), la vista previa en redes sociales y los lectores de pantalla.
- **Visto de paso, fuera de esta fila**: `tools/docs/check_published_links.ipynb` lista
  dos URL antiguas (`introduction-forecasting/forecaster-parameters` y
  `introduction-forecasting/forecaster-attributes`);
  `tools/docs/figures/gif_backtesting_user_guide.ipynb` tiene comentarios en español; y
  `TimeSeriesFold` tiene `fixed_train_size=True` por defecto, mientras que la página
  presenta primero la ventana creciente (no es un error).

## 10. Cómo repetir las comprobaciones

- **Capacidades de los forecasters**: instanciar cada uno y leer `__skforecast_tags__`
  (`supports_exog`, `supports_window_features`, `supports_differentiation`,
  `forecasting_strategy`); para foundation, `skforecast.foundation.list_adapters()` y su
  campo `allow_exog`.
- **Render de solo esta página**: en un entorno aparte con `mkdocs==1.6.1`,
  `mkdocs-material==9.7.7` y `pymdown-extensions==12.2`, copiar `mkdocs.yml` a una carpeta
  temporal dejando en `nav` solo esta página, en `plugins` solo `search` y en `hooks` solo
  `page_meta.py`, con rutas absolutas en `custom_dir` y `base_path`; y un `docs/` de
  enlaces simbólicos a `introduction-forecasting`, `img`, `animations`, `stylesheets`,
  `javascripts`, `vendor` y `overrides`. `mkdocs build` tarda segundos.
- **Capturas y medidas**: Playwright con `colorScheme` claro y oscuro a 1440x900 y 390x844;
  el CLS, con un `PerformanceObserver` de `layout-shift` y la red limitada por CDP
  (`Network.emulateNetworkConditions`, 1,6 Mbps y 150 ms).
- **Tráfico**: las exportaciones de la sección 2, sumando las filas cuya ruta contiene
  `introduction-forecasting/introduction-forecasting`, con y sin `.html`, y separando las
  que llevan ancla.
