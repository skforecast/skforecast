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
- **Cuándo**: en una rama aparte, la misma que DOC-search-landing-links (Javier,
  2026-12-09).
- **Recuento** (2026-12-09, en la rama `docs/forecasting-animations`, buscando `<img ` en
  las celdas de texto): 20 imágenes en 12 cuadernos, sin contar
  `user_guides/backtesting.ipynb`; 16 no llevan `alt`. El 2026-12-06 eran 27 en 15
  cuadernos, 23 sin `alt`: las 7 de las guías recursiva, directa y de exógenas se
  sustituyeron por animaciones (DOC-forecasting-animations). Ninguna se ha revisado: no se sabe si la imagen sigue siendo correcta, ni
  su peso.

  | Cuaderno | `<img>` | Sin `alt` |
  |---|---|---|
  | `faq/forecasting-with-delayed-historical-data.ipynb` | 1 | 1 |
  | `faq/parameters-search-backtesting-vs-one-step-ahead.ipynb` | 2 | 0 |
  | `faq/probabilistic-forecasting-calibrate-intervals.ipynb` | 1 | 1 |
  | `faq/probabilistic-forecasting-crps-score.ipynb` | 1 | 1 |
  | `faq/time-series-aggregation.ipynb` | 1 | 1 |
  | `user_guides/drift-detection.ipynb` | 1 | 1 |
  | `user_guides/forecasting-with-deep-learning-rnn-lstm.ipynb` | 5 | 5 |
  | `user_guides/foundation-forecasting-models.ipynb` | 3 | 1 |
  | `user_guides/independent-multi-time-series-forecasting.ipynb` | 1 | 1 |
  | `user_guides/probabilistic-forecasting-bootstrapped-residuals.ipynb` | 2 | 2 |
  | `user_guides/probabilistic-forecasting-conformal-calibration.ipynb` | 1 | 1 |
  | `user_guides/probabilistic-forecasting-conformal-prediction.ipynb` | 1 | 1 |

- **Ya hecho, como modelo**: `user_guides/backtesting.ipynb` (9 imágenes) y
  `introduction-forecasting/introduction-forecasting.md` (14), en la rama
  `docs/intro-forecasting-review` (DOC-intro-forecasting-review). En un cuaderno la figura
  va en HTML directo, porque sus celdas no admiten `attr_list`:
  `<figure class="skf-figure"><img src="..." alt="..." width="..." height="..." loading="lazy" style="width: 500px;"><figcaption>...</figcaption></figure>`.
  La clase `.skf-figure` está en `docs/stylesheets/extra.css` de esa rama. Varias de estas
  imágenes son las mismas que las de la introducción, cuyo detalle trae un `alt` para cada
  una.
- **Cómo se aplica**: solo cambian celdas de texto, así que no hay que ejecutar los
  cuadernos; `python tools/docs/execute_notebooks/execute_notebooks.py --check` debe
  seguir sin avisos.
- **Fuera de los cuadernos**: en `docs/quick-start/` y en la introducción no queda ningún
  `<img>` sin `alt` (el de `forecaster-parameters.md` se sustituyó por una animación).
