# DOC-notebook-img-alt

Detalle de la fila DOC-notebook-img-alt de [`dev/ROADMAP.md`](../ROADMAP.md) (sección 8).
La prioridad, lo que requiere y el orden están en la fila. Este fichero se borra con la PR
que cierre la fila.

## Estado vigente (2026-12-09)

- **Qué es**: las imágenes que se insertan a mano, con `<img>`, en las celdas de texto de
  los cuadernos de `docs/`. Si la etiqueta no lleva `alt`, nbconvert la publica con
  `alt="No description has been provided for this image"`. No son las gráficas que
  generan las celdas de código (194 en 44 cuadernos), que reciben ese mismo texto y que no
  se propone cambiar: exigirían una descripción por gráfica en cada ejecución.
- **Hecho en la rama `docs/search-landing-links`**, la misma que DOC-search-landing-links
  (el 2026-12-09 la rama es local: sin publicar en GitHub y sin pull request). La fila se
  cierra cuando se abra la pull request.
- **Qué cambia**: las 20 imágenes de los 12 cuadernos de la tabla van en
  `<figure class="skf-figure">`, con un `alt` que describe lo que enseña la imagen, su
  `width` y `height` reales y `loading="lazy"`, como en `user_guides/backtesting.ipynb`.
  Las 4 que ya tenían `alt` también se han reescrito (las dos de la FAQ de búsqueda decían
  "Grid Search Results", también la de la búsqueda bayesiana). Los pies conservan su
  texto y sus enlaces. Cambian 18 celdas de texto y ninguna otra: no se ha ejecutado
  ningún cuaderno.

  | Cuaderno | `<img>` |
  |---|---|
  | `faq/forecasting-with-delayed-historical-data.ipynb` | 1 |
  | `faq/parameters-search-backtesting-vs-one-step-ahead.ipynb` | 2 |
  | `faq/probabilistic-forecasting-calibrate-intervals.ipynb` | 1 |
  | `faq/probabilistic-forecasting-crps-score.ipynb` | 1 |
  | `faq/time-series-aggregation.ipynb` | 1 |
  | `user_guides/drift-detection.ipynb` | 1 |
  | `user_guides/forecasting-with-deep-learning-rnn-lstm.ipynb` | 5 |
  | `user_guides/foundation-forecasting-models.ipynb` | 3 |
  | `user_guides/independent-multi-time-series-forecasting.ipynb` | 1 |
  | `user_guides/probabilistic-forecasting-bootstrapped-residuals.ipynb` | 2 |
  | `user_guides/probabilistic-forecasting-conformal-calibration.ipynb` | 1 |
  | `user_guides/probabilistic-forecasting-conformal-prediction.ipynb` | 1 |

- **Imágenes de fondo oscuro**: la clase `.skf-figure` pone la imagen sobre una tarjeta
  blanca, pensada para imágenes de fondo blanco. Cinco imágenes tienen fondo azul oscuro
  propio (`grid_search_benchmark.png`, `bayesian_search_benchmark.png`,
  `population_drift_detection.gif`, `prediction_error_vs_context_length.png` y
  `elapsed_time_vs_context_length.png`): llevan `style="padding: 0; background: none;"`
  para no tener un marco blanco en el tema oscuro, y conservan el pie de la clase.
- **Comprobado el 2026-12-09**: `execute_notebooks.py --check` limpio en los 12
  cuadernos; `mkdocs build` sin avisos de enlaces ni de anclas; 10 de las figuras vistas
  en Chrome, en claro y en oscuro. Las imágenes generadas por celdas de código siguen
  fuera (194 en 44 cuadernos, recuento del 2026-12-06).
- **Imágenes que no se han rehecho**: los dos diagramas de bootstrapping (por su peso y
  por una fórmula), el GIF de backtesting de la guía de foundation, la gráfica de tiempos
  por longitud de contexto y la leyenda del GIF de CRPS están en la fila
  DOC-notebook-img-redo, con su detalle (la lista que había aquí se ha movido allí, con
  los pesos medidos). Las demás (los dos diagramas de conformal,
  `diagram-resampling-datetime.png`, `schema-rnn-model.jpg`, `overfitting3.jpg`,
  `forecaster_multi_series_sample_weight.png`,
  `forecasting_with_delayed_historical_data.gif`, las dos de arquitectura del modelo,
  que coinciden con el `model.summary()` del cuaderno, y las dos de la FAQ de búsqueda,
  que el propio cuaderno vuelve a guardar al ejecutarse) son correctas y pesan menos de
  200 KB.
- **Fuera de los cuadernos**: en `docs/quick-start/` y en la introducción no queda ningún
  `<img>` sin `alt` (el de `forecaster-parameters.md` se sustituyó por una animación).
  El `<video>` de `probabilistic-forecasting-bootstrapped-residuals.ipynb` no es una
  imagen y no se ha tocado.
