# DOC-search-landing-links

Detalle de la fila DOC-search-landing-links de [`dev/ROADMAP.md`](../ROADMAP.md)
(sección 8). La prioridad, lo que requiere y el orden están en la fila. Este fichero se
borra con la PR que cierre la fila.

## Estado vigente (2026-12-09)

- **Qué es**: revisar adónde mandan al lector las páginas de la documentación a las que
  más se llega desde el buscador, y añadir los enlaces que falten hacia las guías
  relacionadas y hacia la introducción. Quien llega desde una búsqueda no pasa por la
  portada ni por el índice de guías.
- **Decidido por Javier el 2026-12-09**: se hace en una rama aparte, junto con
  DOC-notebook-img-alt (las imágenes sin `alt` de los cuadernos). Sin empezar.
- **Páginas de `latest` con más clics de búsqueda** (Search Console, 6 meses hasta el
  2026-12-05), de más a menos:

  1. `user_guides/backtesting`
  2. `user_guides/forecasting-ets`
  3. `faq/probabilistic-forecasting-crps-score`
  4. `user_guides/foundation-forecasting-models`
  5. `user_guides/forecasting-sarimax-arima`
  6. `user_guides/drift-detection`
  7. `faq/cyclical-features-time-series`
  8. `introduction-forecasting/introduction-forecasting`
  9. `user_guides/direct-multi-step-forecasting`
  10. `quick-start/ai-assisted-forecasting`

  Las cifras no se copian aquí: están en las exportaciones, que son privadas.
- **Ya hecho en DOC-forecasting-animations** (#1584): la
  introducción acaba cada sección con un enlace "User guide:"; 17 páginas de la API
  enlazan a su guía; y el quick start, el índice de guías y las guías recursiva, directa
  y de exógenas enlazan a la introducción.
- **Comprobado el 2026-12-09**: `user_guides/backtesting`, `forecasting-ets`,
  `forecasting-sarimax-arima`, `foundation-forecasting-models` y
  `faq/probabilistic-forecasting-crps-score` no enlazan a la introducción (búsqueda de
  `introduction-forecasting` en cada fichero). No se ha mirado qué otros enlaces de
  salida tienen.
- **Sin datos**: la exportación no cruza consultas con páginas ni dice qué enlaces se
  pulsan; no hay datos de scroll (DOC-analytics-review).
