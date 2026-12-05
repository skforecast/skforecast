# DOC-old-versions-canonical

Detalle de la fila DOC-old-versions-canonical de [`dev/ROADMAP.md`](../ROADMAP.md)
(sección 8). La prioridad, lo que requiere y el orden están en la fila. Este fichero se
borra con la PR que cierre la fila.

## Estado vigente (2026-12-05)

- **Se resuelve en otra sesión**, que lleva Javier. Aquí solo está lo que se vio de paso al
  revisar la página de introducción (DOC-intro-forecasting-review): no hay investigación de
  la causa ni plan de arreglo.
- **Comprobado** (2026-12-05, con `curl` a skforecast.org, leyendo
  `<link rel="canonical">` de `introduction-forecasting/introduction-forecasting.html` en
  siete versiones):

  | Versión | URL canónica que declara |
  |---|---|
  | `latest` | `https://skforecast.org/latest/...` |
  | 0.27.0 | `https://skforecast.org/latest/...` |
  | 0.20.0 | `https://skforecast.org/0.20.0/...` (ella misma) |
  | 0.19.0 | `https://skforecast.org/0.19.0/...` (ella misma) |
  | 0.18.0 | `https://skforecast.org/0.18.0/...` (ella misma) |
  | 0.14.0 | `https://skforecast.org/0.14.0/...` (ella misma) |
  | 0.12.0 | `https://joaquinamatrodrigo.github.io/skforecast/0.12.0/...` |

  Ninguna de las siete lleva `<meta name="robots">`. El comentario de
  `tools/docs/robots.txt` dice que "Every version declares a canonical URL in /latest/",
  lo que no se cumple en cinco de las siete.
- **Dato que lo acompaña** (Search Console, búsqueda web, del 2026-06-04 al 2026-12-03,
  tabla de páginas cortada en 1.000 filas, que suma 7.775 clics): 4.449 clics (57 %) van a
  URL de versiones numeradas, 1.503 a `latest`, 1.735 a la raíz del sitio y 88 a otros
  subdominios (`studio.skforecast.org`, `ai.skforecast.org`). En la página de
  introducción, 152 de 200 clics van a versiones antiguas. En los últimos 3 meses la
  proporción es la misma: 1.880 de 3.326 clics.
- **Hipótesis, sin comprobar**: que la canónica sea la causa de ese reparto. No se ha
  mirado ninguna otra página ni versión, cuándo empezó cada versión a declarar `/latest/`,
  ni cómo trata Google esas URL (informe de indexación de Search Console).
