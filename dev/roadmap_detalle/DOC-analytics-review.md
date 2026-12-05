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

Texto nuevo del 2026-12-05. Las cifras se calcularon con los tres archivos.

### Alcance de los archivos

- **Search Console**, Rendimiento, tipo de búsqueda "Web": últimos 6 meses (del 2026-06-04
  al 2026-12-03, 183 días) y últimos 3 (del 2026-09-04 al 2026-12-03, 91 días). Cada
  archivo trae la serie diaria, consultas, páginas, países, dispositivos y aparición en
  búsquedas. Las tablas de consultas y de páginas están cortadas en 1.000 filas, y no hay
  cruce de consulta por página. La propiedad incluye los subdominios
  (`studio.skforecast.org`, `ai.skforecast.org`).
- **Google Analytics 4**, "Páginas y pantallas" por ruta, del 2026-01-01 al 2026-12-05,
  todos los usuarios: 2.490 rutas, exportación completa. Solo cuenta a quien acepta las
  cookies, y la columna de usuarios no se puede sumar entre rutas.

### Search Console, todo el sitio

| Dato | 6 meses | 3 meses |
|---|---|---|
| Clics | 7.570 | 3.254 |
| Impresiones | 1.039.171 | 295.113 |
| Clics desde ordenador (posición media) | 6.696 (7,0) | 2.844 (6,3) |
| Clics desde móvil (posición media) | 849 (10,7) | 398 (15,2) |
| Clics desde tablet | 25 | 12 |
| Clics en la tabla de consultas (1.000 filas) | 2.234, en 216 consultas con clics | 931, en 141 consultas |
| De ellos, consultas con "skforecast" o "sk forecast" | 1.163 | 445 |
| Clics en la tabla de páginas (1.000 filas) | 7.775 | 3.326 |
| De ellos, a versiones numeradas | 4.449 (57 %) | 1.880 (57 %) |
| De ellos, a `latest` | 1.503 | 730 |
| De ellos, a la raíz del sitio | 1.735 | 678 |
| De ellos, a otros subdominios | 88 | 38 |

La tabla de páginas suma más clics que el total del sitio porque Search Console cuenta por
URL cuando agrupa por página.

- **Tendencia mensual** (clics e impresiones): junio 1.333 y 316.707; julio 1.513 y
  219.460; agosto 1.337 y 184.498; septiembre 1.138 y 169.498; octubre 1.078 y 74.933;
  noviembre 1.036 y 59.353. Las impresiones caen a menos de la quinta parte entre junio y
  noviembre y los clics un 22 %. Sin explicar.
- **Países**: Estados Unidos tiene 1.229 clics con 672.895 impresiones, el 65 % de las
  impresiones del sitio con un CTR del 0,18 %. Le siguen Alemania (584 clics), Reino Unido
  (542), España (427), Francia (359) e India (341).
- **Páginas con más clics en 6 meses**, sumando versiones y las URL con y sin `.html`: la
  portada (1.762), `faq/probabilistic-forecasting-crps-score` (1.075),
  `user_guides/forecasting-sarimax-arima` (425), `user_guides/backtesting` (354),
  `user_guides/forecasting-ets` (319),
  `user_guides/independent-multi-time-series-forecasting` (205),
  `introduction-forecasting/introduction-forecasting` (200),
  `user_guides/probabilistic-forecasting-quantile-regression` (194),
  `user_guides/forecasting-xgboost-lightgbm` (190) y `faq/cyclical-features-time-series`
  (175).
- **Por carpeta, 6 meses**: `user_guides` 3.625 clics, portada 1.762, `faq` 1.391, `api`
  454, `introduction-forecasting` 229 y `quick-start` 109.
- **Versiones con más clics, 6 meses**: `latest` 1.503, 0.14.0 803, 0.18.0 757, 0.13.0
  528, 0.12.1 421, 0.15.1 411 y 0.15.0 380.
- **Consultas con más clics, 6 meses**: "skforecast" (1.044), "continuous ranked
  probability score" (143), "crps metric" (68), "crps score" (64), "sk forecast" (55),
  "sarimax" (49, con 7.638 impresiones en la posición 7,3), "skforecast studio" (43),
  "recursive forecasting" (32), "crps statistics" (30) y "probabilistic forecasting" (25,
  con 2.409 impresiones en la posición 10,7).
- **URL con ancla**: 328 de las 1.000 filas de páginas del semestre, con 109.023
  impresiones y ningún clic.

### Google Analytics, todo el sitio

- **Vistas**: 76.829 del 2026-01-01 al 2026-12-05.
- **Páginas más vistas**, sumando versiones: la portada (13.292, con 40 s de interacción
  media), `introduction-forecasting/introduction-forecasting` (4.708, 109 s),
  `user_guides/backtesting` (3.661, 104 s), `examples/examples_english` (3.049),
  `faq/probabilistic-forecasting-crps-score` (2.940), `user_guides/table-of-contents`
  (2.746), `user_guides/independent-multi-time-series-forecasting` (2.427, 121 s) y
  `user_guides/foundation-forecasting-models` (2.196, 82 s).
- **Por carpeta**: `user_guides` 37.701 vistas, portada 13.292, `api` 6.635, `faq` 5.526,
  `introduction-forecasting` 4.811, `examples` 3.433 y `quick-start` 2.963.
- **Por versión**: `latest` 30.738 vistas (40 %); el resto, en carpetas de versión: 0.19.1
  (8.217), 0.20.1 (6.951), 0.14.0 (5.257), 0.18.0 (3.577) y 0.20.0 (3.230). Parte de esas
  vistas son de cuando esa versión era la última publicada.

### Lecturas provisionales

- **El buscador no es la entrada principal**: 7.570 clics de búsqueda en 6 meses frente a
  76.829 vistas en 11 meses. No se sabe de dónde viene el resto, porque falta la página de
  destino con su fuente.
- **La búsqueda premia páginas distintas de las más vistas**: la FAQ del CRPS es la segunda
  por clics y la quinta por vistas; la introducción es la segunda por vistas y la séptima
  por clics.
- **Más de la mitad de los clics de búsqueda llega a versiones antiguas**
  (DOC-old-versions-canonical). Mientras siga así, los clics por página hay que sumarlos
  entre versiones, y una mejora en `latest` solo llega a una parte de quien busca.
- **El móvil pesa poco y está peor posicionado**: el 11 % de los clics, con posición media
  10,7 frente a 7,0 (15,2 frente a 6,3 en los últimos 3 meses).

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

Hasta el 2026-12-05, "Estado vigente" pedía los datos sin tener ninguno. Sus puntos sobre
qué pedir a Search Console y a Analytics se han reescrito en "Datos que faltan", quitando lo
que ya se tiene. El texto anterior está en `git log -p` de este fichero.
