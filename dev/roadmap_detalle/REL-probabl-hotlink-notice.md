# REL-probabl-hotlink-notice

Detalle de la fila REL-probabl-hotlink-notice de [`dev/ROADMAP.md`](../ROADMAP.md)
(sección 1). Este fichero se borra cuando se cierre la fila.

## Estado vigente (2026-12-09)

- **Qué es**: avisar a los mantenedores del tutorial `probabl-ai/forecasting` de que
  incrustan una imagen de la documentación de skforecast que ya no usa ninguna página, y
  ofrecerles las animaciones nuevas. Sale de DOC-forecasting-animations (#1584).
- **Qué enlazan** (búsqueda en el código público de GitHub, 2026-12-09): el fichero
  `content/python_files/multiple_horizons_prediction.py`, líneas 49 a 51, enlaza la
  sección `#direct-multi-step-forecasting` de la introducción, cuyo ancla no cambia, e
  incrusta `https://skforecast.org/latest/img/diagram-direct-multi-step-forecasting.png`.
- **Por qué no se rompe hoy**: ese PNG (155 KB) sigue en `docs/img/` solo por este uso
  (Javier, 2026-12-09). Las páginas de skforecast ya no lo muestran.
- **Medio**: una issue en su repositorio, que es público, tiene las issues abiertas y
  actividad reciente (último push el 2026-11-15). La envía Javier.
- **Cuándo**: después de publicar la 0.28.0. Hasta entonces las animaciones no existen en
  el sitio: `https://skforecast.org/latest/animations/direct-forecasting.html` devuelve
  404 (comprobado el 2026-12-09).
- **Antes de enviarla**: abrir las dos URL de `0.28.0` del borrador. La de `0.27.0`
  responde (comprobado el 2026-12-09).
- **Comprobado el 2026-12-09**: el sitio no envía cabeceras que impidan incrustar una
  página en un `iframe` (`X-Frame-Options` o `Content-Security-Policy`). Sin comprobar: si
  el formato de su tutorial admite un `iframe`; por eso el borrador ofrece enlazar o
  incrustar, sin pedir ninguna de las dos cosas.
- **Después** (propuesta, por valorar): borrar el PNG de `docs/img/` cuando su tutorial
  deje de enlazarlo, o en la versión siguiente si no responden.
- **Sin buscar**: enlaces a esa imagen desde webs que no están en GitHub.

## Borrador de la issue

Título: `New animation for direct forecasting in the skforecast docs (and a hotlinked
image that may go away)`

```markdown
Hi, I am one of the maintainers of skforecast. Thanks for referencing the library in
the tutorial.

`content/python_files/multiple_horizons_prediction.py` (lines 49 to 51) links to our
introduction and embeds this image directly from our documentation site:

https://skforecast.org/latest/img/diagram-direct-multi-step-forecasting.png

Since version 0.28.0 our pages no longer use that diagram. Direct forecasting is now
explained with a step-by-step animation, which you are welcome to link or embed:

https://skforecast.org/0.28.0/animations/direct-forecasting.html

There is a matching one for the recursive strategy:

https://skforecast.org/0.28.0/animations/recursive-forecasting.html

The section you already link
(https://skforecast.org/latest/introduction-forecasting/introduction-forecasting#direct-multi-step-forecasting)
keeps working and now shows the animation.

About the image: we have kept the PNG file so the tutorial does not break, but `latest`
URLs follow the current version of the docs and we cannot guarantee it will stay. If
you prefer to keep a static image, a versioned URL will not change:

https://skforecast.org/0.27.0/img/diagram-direct-multi-step-forecasting.png
```
