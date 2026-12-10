# DOC-search-landing-links

Detalle de la fila DOC-search-landing-links de [`dev/ROADMAP.md`](../ROADMAP.md)
(sección 8). La prioridad, lo que requiere y el orden están en la fila. Este fichero se
borra con la PR que cierre la fila.

## Estado vigente (2026-12-09)

- **Qué es**: revisar adónde mandan al lector las páginas de la documentación a las que
  más se llega desde el buscador, y añadir los enlaces que falten hacia las guías
  relacionadas y hacia la introducción. Quien llega desde una búsqueda no pasa por la
  portada ni por el índice de guías.
- **Hecho en la rama `docs/search-landing-links`**, la misma que DOC-notebook-img-alt
  (el 2026-12-09 la rama es local: sin publicar en GitHub y sin pull request): 13 enlaces
  en 7 de las 10 páginas, los de la tabla "Enlaces de salida y enlaces añadidos", más
  abajo. Javier decidió el 2026-12-09 cuáles se aplicaban. La fila se cierra cuando se
  abra la pull request.
- **Páginas revisadas**: las diez de `latest` a las que más se llega desde el buscador
  (exportación de Search Console de los 6 meses hasta el 2026-12-05), de más a menos:
  `user_guides/backtesting`, `user_guides/forecasting-ets`,
  `faq/probabilistic-forecasting-crps-score`, `user_guides/foundation-forecasting-models`,
  `user_guides/forecasting-sarimax-arima`, `user_guides/drift-detection`,
  `faq/cyclical-features-time-series`, `introduction-forecasting/introduction-forecasting`,
  `user_guides/direct-multi-step-forecasting` y `quick-start/ai-assisted-forecasting`.
  Las cifras no se copian aquí: están en las exportaciones, que son privadas.
- **Ya hecho en DOC-forecasting-animations** (#1584): la
  introducción acaba cada sección con un enlace "User guide:"; 17 páginas de la API
  enlazan a su guía; y el quick start, el índice de guías y las guías recursiva, directa
  y de exógenas enlazan a la introducción.
- **Leído en las exportaciones el 2026-12-09** (Search Console y Analytics, hasta el
  2026-12-05): sumando todas las versiones publicadas, y no solo `latest`, la FAQ de CRPS
  es la página a la que más se llega desde el buscador después de la portada, seguida de
  las guías de ARIMA, backtesting y ETS. Las consultas que más visitas traen son de
  definición (qué es el CRPS, SARIMAX, ETS), no de uso de skforecast. Que quien llega a
  estas páginas busca entender el concepto es una inferencia: la exportación no cruza
  consultas con páginas.
- **Enlaces de salida y enlaces añadidos** (enlaces internos que tenía cada página, sin
  contar los de la API ni los externos, y lo que se añade en esta rama):

  | Página | Enlaces a otras guías que tenía | Añadido |
  |---|---|---|
  | `user_guides/backtesting` | Paralelización, probabilístico, exógenas, matrices de entrenamiento | "User guide:" a la búsqueda de hiperparámetros tras `TimeSeriesFold`; "commonly used metrics" enlaza a la guía de métricas; una frase en "Backtest" enlaza al backtesting de multiserie, de modelos estadísticos y de foundation |
  | `user_guides/forecasting-ets` | Backtesting y `ForecasterStats`, solo en la última sección | "User guides:" a la guía de ARIMA y a la comparación de modelos, tras la tabla "ETS vs. ARIMA" |
  | `faq/probabilistic-forecasting-crps-score` | Ninguno: el único enlace interno apuntaba a la propia página | Ese enlace apunta ahora a la guía de métricas probabilísticas; "probabilistic forecasting" enlaza a la guía general |
  | `user_guides/foundation-forecasting-models` | Backtesting, búsqueda de hiperparámetros | "User guide:" a la comparación de modelos; enlace a "Machine learning for forecasting" de la introducción donde se comparan contexto y lags; enlace a la guía de series de distinta longitud en "Multiple series" |
  | `user_guides/forecasting-sarimax-arima` | Búsqueda de hiperparámetros, exógenas, backtesting, `ForecasterStats` (al final), paralelización; "Arima" enlazaba a la propia página | "User guides:" a la guía de modelos estadísticos y a ETS tras "ARIMA implementations"; "Arima" enlaza a la API |
  | `user_guides/drift-detection` | Variables de calendario, forecaster en producción | "backtesting" enlaza a su guía en el párrafo sobre concept drift |
  | `faq/cyclical-features-time-series` | Ninguno | "User guide:" a "Cyclical encoding" de la guía de variables de calendario |
  | `introduction-forecasting/introduction-forecasting` | Un "User guide:" por sección y "Next steps" | Nada: ya orienta |
  | `user_guides/direct-multi-step-forecasting` | FAQ de matrices, introducción, paralelización, guía de matrices | Nada: ya orienta |
  | `quick-start/ai-assisted-forecasting` | skforecast-ai, `llms-full.txt`, `llms.txt` | Nada |

- **Propuestos y no aplicados** (Javier, 2026-12-09): enlace de `crps_from_predictions`
  a la API en la FAQ de CRPS; una frase sobre la frecuencia de reentrenamiento en la
  guía de drift; y "backtesting" enlazado en el último consejo de
  `ai-assisted-forecasting`.
- **Introducción**: solo la guía de foundation enlaza a ella. En backtesting, ETS, ARIMA
  y CRPS no se añade: quien llega buscando el concepto ya está en la página que lo
  explica.
- **Comprobado el 2026-12-09**: `mkdocs build` sin avisos; los 13 enlaces resuelven a una
  página y a un ancla que existen en el sitio construido (MkDocs no valida los enlaces
  de las celdas de los cuadernos, se ha comprobado aparte); guías de backtesting, ETS y
  ARIMA y FAQ de CRPS vistas en Chrome, en claro y en oscuro.
- **Sin datos**: la exportación no cruza consultas con páginas ni dice qué enlaces se
  pulsan; no hay datos de scroll (DOC-analytics-review).
- **Visto al leer las páginas** (no es parte de esta fila; Javier decidió el 2026-12-09
  qué se corregía en esta rama):
  - Corregido en esta rama, FAQ de CRPS (4 celdas de texto, sin ejecutar el cuaderno):
    decía que el CRPS "measures the area between the two CDFs", cuando la fórmula que da
    es la integral del cuadrado de la diferencia, y lo mismo en los pasos de cálculo;
    ahora dice lo que dice la fórmula. Y terminaba con "The skforecast team is working
    on validating the implementation of the CRPS function", sin fecha: ahora explica de
    dónde sale la diferencia con `properscoring` (un 0,15 %), que es la integración
    numérica de `crps_from_quantiles`. Las medidas y la propuesta de hacerla exacta
    están en MAINT-crps-quantiles-exact. La leyenda del GIF de esa página sigue diciendo
    "Area between step functions" (DOC-notebook-img-redo).
  - Corregido en esta rama: `quick-start/ai-assisted-forecasting.md` usaba rayas largas
    en 15 líneas, contra la regla de estilo de la documentación; ahora llevan dos puntos
    o coma. No cambia ninguna otra palabra.
  - Corregido en esta rama, en las cuatro guías que tienen la nota (ETS, ARIMA, ARAR y
    modelos estadísticos; una celda de texto en cada una, sin ejecutar los
    cuadernos): la nota de backtesting decía que el reajuste es obligatorio
    ("Because refitting is mandatory") y, dos frases antes, que `refit=True` es
    "typically required". Lo cierto es lo primero: `backtesting_stats` sustituye
    cualquier otro `refit` por `True` con un `IgnoredArgumentWarning`, salvo con
    `skforecast.stats.Sarimax` (probado el 2026-12-09 con `Ets`, `Arima` y `Sarimax` y
    `refit=False`). La nota dice ahora eso, y la excepción de las guías de ARIMA y de
    modelos estadísticos añade que `Sarimax` es el único modelo que admite
    `refit=False`. En las de ETS, ARAR y modelos estadísticos, además, una raya larga
    pasa a punto y coma.
