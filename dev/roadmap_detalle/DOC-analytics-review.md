# DOC-analytics-review

Detalle de la fila DOC-analytics-review de [`dev/ROADMAP.md`](../ROADMAP.md) (sección 8).
La prioridad, lo que requiere y el orden están en la fila. Este fichero se borra con la PR
que cierre la fila.

## Estado vigente (2026-12-05)

- **Qué es**: una sesión con Fable (modelo de Claude) que lee los datos de uso de
  skforecast.org y propone conclusiones para la documentación: qué páginas y qué consultas
  traen el tráfico, qué conviene proteger al cambiar una página y dónde hay margen de
  mejora. El resultado es un informe; los cambios en la documentación se deciden después.
- **Cómo llegan los datos**: como exportaciones que se adjuntan en la sesión (`.xlsx` de
  Search Console, que se lee con `openpyxl`, y `.csv` de Analytics). El directorio de
  conectores de claude.ai no tiene uno oficial de Google Analytics ni de Search Console
  (consultado el 2026-12-04); hay conectores de terceros que los leen (Windsor.ai,
  Supermetrics, Adspirer), sin probar.
- **Ya analizado**: tres exportaciones de todo el sitio, que Javier adjuntó el 2026-12-05
  en la sesión de DOC-intro-forecasting-review. Lo que dicen del sitio está en la sección
  "Primer análisis"; lo que dicen de la página de introducción, en el detalle de esa fila.
- **Queda para la sesión**: pedir los datos que faltan (sección "Datos que faltan") y
  sacar las conclusiones página por página. Los tres archivos no permiten cruzar consulta
  con página ni dicen por dónde entra el lector, así que hoy solo se puede ordenar las
  páginas por vistas y por clics.
- **Relación con otros trabajos**: DOC-intro-forecasting-review usa estos datos para la
  página de introducción, y DOC-old-versions-canonical recoge el reparto de clics entre
  `latest` y las versiones antiguas, que condiciona cualquier lectura por página.

## Primer análisis (2026-12-05)

Calculado con los tres archivos. Las cifras no se copian aquí: están en las exportaciones, que son privadas (Javier, 2026-12-09).
Este texto resume en palabras el análisis del 2026-12-05, que las incluía.

### Alcance de los archivos

- **Search Console**, Rendimiento, tipo de búsqueda "Web": últimos 6 meses (del 2026-06-04
  al 2026-12-03) y últimos 3 (del 2026-09-04 al 2026-12-03). Cada archivo trae la serie
  diaria, consultas, páginas, países, dispositivos y aparición en búsquedas. Las tablas de
  consultas y de páginas están cortadas en 1.000 filas, y no hay cruce de consulta por
  página. La propiedad incluye los subdominios (`studio.skforecast.org`,
  `ai.skforecast.org`).
- **Google Analytics 4**, "Páginas y pantallas" por ruta, del 2026-01-01 al 2026-12-05,
  todos los usuarios, exportación completa. Solo cuenta a quien acepta las cookies, y la
  columna de usuarios no se puede sumar entre rutas.

### Search Console, todo el sitio

- **Reparto por destino**: más de la mitad de los clics de la tabla de páginas llega a
  versiones numeradas; `latest` y la raíz del sitio reciben, cada una, bastante menos, y
  los otros subdominios, casi nada. La tabla de páginas suma más clics que el total del
  sitio porque Search Console cuenta por URL cuando agrupa por página.
- **Consultas**: la tabla de consultas cubre menos de un tercio de los clics, y cerca de
  la mitad de los que cubre son de consultas con "skforecast" o "sk forecast".
- **Dispositivos**: casi todos los clics son de ordenador. El móvil pesa poco y aparece en
  peor posición media, y la diferencia crece en los últimos 3 meses.
- **Tendencia mensual**: entre junio y noviembre las impresiones caen con fuerza y los
  clics, mucho menos. Sin explicar.
- **Países**: Estados Unidos concentra la mayoría de las impresiones del sitio, con un CTR
  muy bajo. Por clics le siguen Alemania, Reino Unido, España, Francia e India.
- **Páginas con más clics en 6 meses**, sumando versiones y las URL con y sin `.html`, de
  más a menos: la portada, `faq/probabilistic-forecasting-crps-score`,
  `user_guides/forecasting-sarimax-arima`, `user_guides/backtesting`,
  `user_guides/forecasting-ets`,
  `user_guides/independent-multi-time-series-forecasting`,
  `introduction-forecasting/introduction-forecasting`,
  `user_guides/probabilistic-forecasting-quantile-regression`,
  `user_guides/forecasting-xgboost-lightgbm` y `faq/cyclical-features-time-series`.
- **Por carpeta, 6 meses**, de más a menos clics: `user_guides`, portada, `faq`, `api`,
  `introduction-forecasting` y `quick-start`.
- **Versiones con más clics, 6 meses**, de más a menos: `latest`, 0.14.0, 0.18.0, 0.13.0,
  0.12.1, 0.15.1 y 0.15.0.
- **Consultas con más clics, 6 meses**, de más a menos: "skforecast", "continuous ranked
  probability score", "crps metric", "crps score", "sk forecast", "sarimax" (con muchas
  impresiones y una posición media baja), "skforecast studio", "recursive forecasting",
  "crps statistics" y "probabilistic forecasting" (también con muchas impresiones para
  sus clics).
- **URL con ancla**: cerca de un tercio de las filas de páginas del semestre, con
  impresiones y ningún clic.

### Google Analytics, todo el sitio

- **Páginas más vistas**, sumando versiones, de más a menos: la portada,
  `introduction-forecasting/introduction-forecasting`, `user_guides/backtesting`,
  `examples/examples_english`, `faq/probabilistic-forecasting-crps-score`,
  `user_guides/table-of-contents`,
  `user_guides/independent-multi-time-series-forecasting` y
  `user_guides/foundation-forecasting-models`. El tiempo medio de interacción de la
  portada es menos de la mitad que el de las guías y la introducción.
- **Por carpeta**, de más a menos vistas: `user_guides` (cerca de la mitad del sitio),
  portada, `api`, `faq`, `introduction-forecasting`, `examples` y `quick-start`.
- **Por versión**: `latest` reúne menos de la mitad de las vistas; el resto está en
  carpetas de versión, sobre todo 0.19.1, 0.20.1, 0.14.0, 0.18.0 y 0.20.0. Parte de esas
  vistas son de cuando esa versión era la última publicada.

### Lecturas provisionales

- **El buscador no es la entrada principal**: los clics de búsqueda son una parte pequeña
  de las vistas. No se sabe de dónde viene el resto, porque falta la página de destino
  con su fuente.
- **La búsqueda premia páginas distintas de las más vistas**: la FAQ del CRPS es la segunda
  por clics y la quinta por vistas; la introducción es la segunda por vistas y la séptima
  por clics.
- **Más de la mitad de los clics de búsqueda llega a versiones antiguas**
  (DOC-old-versions-canonical). Mientras siga así, los clics por página hay que sumarlos
  entre versiones, y una mejora en `latest` solo llega a una parte de quien busca.
- **El móvil pesa poco y está peor posicionado** que el ordenador, más aún en los últimos
  3 meses.

## Datos que faltan

| Dato | Para decidir |
|---|---|
| Search Console con el cruce de consulta por página (filtrando por página, o por la API), al menos de las diez páginas con más clics | A qué página llega cada consulta: qué términos y encabezados proteger en cada una |
| Search Console, tipo de búsqueda "Imagen" | Si los diagramas y los GIF traen tráfico propio y si importan los nombres de archivo |
| Search Console, 12 a 16 meses, y la comparación con el periodo anterior | Si la caída de impresiones de junio a noviembre es estacional, de una consulta concreta o del sitio |
| Search Console, informe de indexación (páginas indexadas y canónica elegida por Google) | El alcance del problema de DOC-old-versions-canonical |
| Search Console, Core Web Vitals, o CrUX | Si el peso de las páginas con GIF afecta en móvil |
| Analytics, "Página de destino" con fuente y medio | Por dónde entra el lector: buscador, enlace directo, cienciadedatos.net, GitHub |
| Analytics, eventos de scroll y de clics salientes, si la medición mejorada está activada | Hasta dónde se leen las páginas largas y a qué guía se va después |
| Analytics, "Páginas y pantallas" por mes | La tendencia de cada página, que la exportación del año entero no da |

## Registro

El 2026-12-09 "Primer análisis" se reescribió sin cifras (Javier: las exportaciones son
privadas y no deben publicarse). Hasta el 2026-12-05, "Estado vigente" pedía los datos sin tener ninguno. Sus puntos sobre
qué pedir a Search Console y a Analytics se han reescrito en "Datos que faltan", quitando lo
que ya se tiene. El texto anterior está en `git log -p` de este fichero.
