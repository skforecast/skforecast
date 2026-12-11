# DOC-notebook-img-redo

Detalle de la fila DOC-notebook-img-redo de [`dev/ROADMAP.md`](../ROADMAP.md) (sección 8).
La prioridad, lo que requiere y el orden están en la fila. Este fichero se borra con la PR
que cierre la fila.

## Estado vigente (2026-12-09)

- **Qué es**: las imágenes de los cuadernos de `docs/` que DOC-notebook-img-alt revisó y
  dejó como estaban, porque su encargo era darles `alt`, dimensiones y carga diferida, no
  rehacerlas. Javier pidió el 2026-12-09 apuntarlas para valorarlas. Todo lo de este
  fichero es una propuesta, por valorar: qué se rehace, y con qué prioridad, lo decide una
  persona.
- **Sin empezar.** Ninguna imagen se ha cambiado.
- **De dónde sale el texto**: la lista "Imágenes" se ha movido desde el detalle de
  DOC-notebook-img-alt, fila cerrada en #1590 (su detalle, borrado, se lee con
  `git show 9dd8bd062:dev/roadmap_detalle/DOC-notebook-img-alt.md`). Se le han añadido
  los pesos
  medidos de los diagramas de bootstrapping, el script que genera cada imagen y la
  entrada del GIF de CRPS.
- **Imágenes** (vistas el 2026-12-09), de más a menos efecto en el lector, según la
  lectura de quien las revisó:

  | Imagen | Cuaderno | Qué le pasa | Cómo se rehace |
  |---|---|---|---|
  | `diagram-bootstrapping-prediction-intervals.png` y `diagram-bootstrapping-prediction-intervals-2.png` | `user_guides/probabilistic-forecasting-bootstrapped-residuals.ipynb` | Pesan 3,4 y 3,2 MB (unos 2400x1600 píxeles para mostrarse a 500 px de ancho): son las imágenes más pesadas de las revisadas. En la primera, la fórmula dice `y_t = y_t\|t-1 + e_t`, sin el acento circunflejo de la predicción que sí lleva el texto de la guía | No hay script en el repositorio. El peso se arregla sin redibujar (ver "Peso de los diagramas de bootstrapping"); la fórmula exige editar la imagen |
  | `time-series-backtesting-forecasting-foundation.gif` | `user_guides/foundation-forecasting-models.ipynb` | La leyenda llama "Train" al contexto y la animación solo enseña la fase en la que el contexto crece. El texto de la guía dice que el modelo no se entrena y describe una segunda fase en la que el contexto deja de crecer y se desliza | `tools/docs/figures/gif_backtesting_user_guide.py` (variante `foundation`), que usa `skforecast.plot.backtesting_gif_creator`: la etiqueta "Train" viene de esa función. Sin mirar si admite otra etiqueta |
  | `elapsed_time_vs_context_length.png` | `user_guides/foundation-forecasting-models.ipynb` | El eje "Elapsed time" no tiene unidades y la línea de Chronos queda tapada por la de Moirai. Las dos gráficas de longitud de contexto (esta y `prediction_error_vs_context_length.png`) comparan 4 modelos; la guía documenta 14 | No hay script en el repositorio: hay que volver a medir |
  | `crps.gif` | `faq/probabilistic-forecasting-crps-score.ipynb` | La leyenda dice "Area between step functions". El CRPS es la integral del cuadrado de la diferencia entre las dos curvas, no el área entre ellas; el texto de la página ya lo dice así (corregido en la rama `docs/search-landing-links`) | No hay script en el repositorio |

- **Vistas y sin propuesta de cambio**:
  - El diagrama de la celda LSTM de `user_guides/forecasting-with-deep-learning-rnn-lstm.ipynb`
    se carga desde `databasecamp.de` (responde 200 el 2026-12-09; 1024x709): no hay copia
    en `docs/img/`, así que depende de un servidor ajeno. Copiarlo exige comprobar su
    licencia. La guía de RNN no tiene trabajo previsto.
  - `population_drift_detection.gif` pesa 532 KB, el mayor de los GIF revisados. Lo
    genera `tools/docs/figures/gif_population_drift.ipynb`. Se carga con
    `loading="lazy"`, así que no retrasa el principio de la página.
- **Peso de los diagramas de bootstrapping** (medido el 2026-12-09, con Pillow, sobre
  copias fuera del repositorio):

  | Variante | Primera imagen | Segunda imagen | Qué cambia |
  |---|---|---|---|
  | Como están | 3381 KB | 3215 KB | |
  | PNG a 1000 px de ancho y 256 colores | 334 KB | 361 KB | Mismo nombre de fichero: no cambia ninguna URL. Hay que actualizar `width` y `height` en el cuaderno |
  | WebP (calidad 85) a 1000 px de ancho | 34 KB | 24 KB | Sería el primer WebP de `docs/img/` y cambia la URL de la imagen |

  Las imágenes se muestran a 500 px de ancho: 1000 px las deja nítidas en pantallas de
  alta densidad. Sin comprobar a ojo que las variantes reducidas se lean igual de bien.
- **Sin comprobar**: si `backtesting_gif_creator` admite cambiar la etiqueta "Train" o
  dibujar la fase en la que el contexto se desliza; cuánto pesan estas imágenes en la
  carga real de cada página (las cuatro llevan `loading="lazy"` desde
  DOC-notebook-img-alt).
