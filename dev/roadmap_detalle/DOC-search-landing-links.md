# DOC-search-landing-links

Detalle de la fila DOC-search-landing-links de [`dev/ROADMAP.md`](../ROADMAP.md)
(sección 8). La prioridad, lo que requiere y el orden están en la fila. Este fichero se
borra con la PR que cierre la fila.

## Estado vigente (2026-12-09)

- **Qué es**: revisar adónde mandan al lector las páginas de la documentación a las que
  más se llega desde el buscador, y añadir los enlaces que falten hacia las guías
  relacionadas y hacia la introducción. Quien llega desde una búsqueda no pasa por la
  portada ni por el índice de guías.
- **Propuesta de enlaces hecha el 2026-12-09, por valorar por Javier**: está en la tabla
  "Enlaces de salida y propuesta", más abajo. No se ha aplicado ningún enlace. Se hace en
  la rama `docs/search-landing-links`, la misma que DOC-notebook-img-alt (el 2026-12-09
  la rama es local: sin publicar en GitHub y sin pull request).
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
- **Enlaces de salida y propuesta** (enlaces internos de cada página, sin contar los de
  la API ni los externos; leído el 2026-12-09). La columna "Propuesta" está por valorar:

  | Página | Enlaces a otras guías hoy | Propuesta |
  |---|---|---|
  | `user_guides/backtesting` | Paralelización, probabilístico, exógenas, matrices de entrenamiento | Tras `TimeSeriesFold`, "User guide:" a la búsqueda de hiperparámetros; "commonly used metrics" enlaza a la guía de métricas. Opcional: una frase con las funciones de backtesting de multiserie, estadísticos y foundation |
  | `user_guides/forecasting-ets` | Backtesting y `ForecasterStats`, solo en la última sección | Tras la tabla "ETS vs. ARIMA", "User guides:" a la guía de ARIMA y a la comparación de modelos |
  | `faq/probabilistic-forecasting-crps-score` | Ninguno: el único enlace interno apunta a la propia página | Sustituir ese enlace por la guía de métricas probabilísticas; "probabilistic forecasting" enlaza a la guía general. Opcional: enlace de `crps_from_predictions` a la API |
  | `user_guides/foundation-forecasting-models` | Backtesting, búsqueda de hiperparámetros | "User guide:" a la comparación de modelos; enlace a "Machine learning for forecasting" de la introducción donde se comparan contexto y lags; enlace a la guía de series de distinta longitud en "Multiple series" |
  | `user_guides/forecasting-sarimax-arima` | Búsqueda de hiperparámetros, exógenas, backtesting, `ForecasterStats` (al final), paralelización; "Arima" enlaza a la propia página | "User guides:" a la guía de modelos estadísticos y a ETS tras "ARIMA implementations"; el enlace de "Arima" pasa a la API |
  | `user_guides/drift-detection` | Variables de calendario, forecaster en producción | "backtesting" enlaza a su guía en el párrafo sobre concept drift. Opcional: frase sobre la frecuencia de reentrenamiento |
  | `faq/cyclical-features-time-series` | Ninguno | "User guide:" a "Cyclical encoding" de la guía de variables de calendario |
  | `introduction-forecasting/introduction-forecasting` | Un "User guide:" por sección y "Next steps" | Ninguna: ya orienta |
  | `user_guides/direct-multi-step-forecasting` | FAQ de matrices, introducción, paralelización, guía de matrices | Ninguna: ya orienta |
  | `quick-start/ai-assisted-forecasting` | skforecast-ai, `llms-full.txt`, `llms.txt` | Opcional: "backtesting" enlaza a su guía en el último consejo |

- **Sin datos**: la exportación no cruza consultas con páginas ni dice qué enlaces se
  pulsan; no hay datos de scroll (DOC-analytics-review).
- **Visto al leer las páginas y no tocado** (no es parte de esta fila; por valorar):
  - FAQ de CRPS: dice que el CRPS "measures the area between the two CDFs", pero la
    fórmula que da es la integral del cuadrado de la diferencia; y termina con "The
    skforecast team is working on validating the implementation of the CRPS function",
    sin fecha.
  - Guías de ETS y ARIMA: la nota de backtesting dice que el reajuste es obligatorio
    ("Because refitting is mandatory") y, dos frases antes, que `refit=True` es
    "typically required"; la guía de modelos estadísticos tiene una sección sobre
    `freeze_params`.
  - `quick-start/ai-assisted-forecasting.md` usa rayas largas en las listas, contra la
    regla de estilo de la documentación.
