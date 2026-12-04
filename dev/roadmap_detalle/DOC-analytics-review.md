# DOC-analytics-review

Detalle de la fila DOC-analytics-review de [`dev/ROADMAP.md`](../ROADMAP.md) (sección 8).
La prioridad, lo que requiere y el orden están en la fila. Este fichero se borra con la PR
que cierre la fila.

## Estado vigente (2026-12-04)

- **Qué es**: una sesión con Fable (modelo de Claude) que lee los datos de uso de
  skforecast.org y propone conclusiones para la documentación: qué páginas y qué consultas
  traen el tráfico, qué conviene proteger al cambiar una página y dónde hay margen de
  mejora. El resultado es un informe; los cambios en la documentación se deciden después.
- **Cómo llegan los datos**: como exportaciones CSV que se adjuntan en la sesión. El
  directorio de conectores de claude.ai no tiene uno oficial de Google Analytics ni de
  Search Console (consultado el 2026-12-04); hay conectores de terceros que los leen
  (Windsor.ai, Supermetrics, Adspirer), sin probar.
- **De Search Console** (Rendimiento, Resultados de búsqueda, últimos 12 a 16 meses):
  consultas con clics, impresiones, CTR y posición; páginas (incluye las URL de versiones
  antiguas); y el tipo de búsqueda Web frente a Imagen, para saber si los diagramas y GIFs
  traen tráfico propio.
- **De Google Analytics 4** (últimos 12 meses): "Páginas y pantallas" (vistas, usuarios y
  tiempo medio de interacción por mes), "Página de destino" con fuente y medio, y los
  eventos de scroll y de clics salientes si la medición mejorada está activada.
- **Relación con otros trabajos**: la revisión de
  `docs/introduction-forecasting/introduction-forecasting.md`, en curso el 2026-12-04 y sin
  fila en el roadmap, pide estos mismos datos filtrados por esa página (la más visitada
  según Google Analytics, dato de Javier) para valorar el riesgo de cada cambio.
