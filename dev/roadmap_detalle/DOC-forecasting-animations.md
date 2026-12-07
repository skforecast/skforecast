# DOC-forecasting-animations

Detalle de la fila DOC-forecasting-animations de [`dev/ROADMAP.md`](../ROADMAP.md)
(sección 8). La prioridad, lo que requiere y el orden están en la fila. Este fichero se
borra con la PR que cierre la fila.

## Estado vigente (2026-12-06)

- **Qué es**: sustituir las nueve imágenes que explican los lags, el entrenamiento y las
  estrategias recursiva y directa por cuatro animaciones del sistema de `docs/animations/`,
  con un único lenguaje visual. Lo decidió Javier el 2026-12-06, tras la revisión de la
  página de introducción (DOC-intro-forecasting-review): se busca la mejor solución, aunque
  suponga rediseñar y borrar, no retocar lo que hay.
- **Estado**: solo está el diseño y el guion de este fichero. No hay nada construido. Se
  hace en una rama nueva, después de fusionar `docs/intro-forecasting-review`.
- **Primer paso**: que Javier valide el guion (sección 4) y la serie de ejemplo
  (sección 3). Después se construye `training-matrix.html`, que fija el lenguaje visual, y
  se revisa antes de hacer las otras tres.
- **Esfuerzo estimado**: entre semana y media y dos semanas con las revisiones. Las
  animaciones del resumen probabilístico necesitaron varias rondas cada una.
- **Sin decidir**: las preguntas de la sección 8.

## 1. Por qué

Los nueve recursos cuentan una sola historia (serie, tabla de lags, entrenar, predecir un
paso, predecir varios) en cinco estilos y tres notaciones: celdas del 1 al 10, bloques de
T-4 a T+1 y una gráfica con años. El lector tiene que traducir entre ellas. Además:

| Recurso | Dónde se usa | Problema |
|---|---|---|
| `transform_timeseries.gif` (2021) | Introducción y `quick-start/forecaster-parameters.md` | Los lags van en orden cronológico (`1 2 3 4 5`); `create_train_X_y` devuelve `lag_1` primero (`5 4 3 2 1`). Sin rótulos |
| `matrix_transformation_with_exog_variable.png` (2021) | Introducción, guía recursiva y guía de exógenas | El mismo orden de columnas |
| `diagram-training-forecaster.png` | Introducción | Repite la matriz, con iconos genéricos |
| `diagram-single-step-forecasting.png` | Introducción | Ninguno, pero usa la notación de bloques |
| `diagram-recursive-mutistep-forecasting.png` | Introducción y guía recursiva | Ninguno, pero usa la notación de bloques |
| `recursive-forecasting-gif.gif` | Introducción y guía recursiva | 1,2 MB, 37 s sin pausa, primer fotograma vacío, 600 píxeles, tipografía distinta; el modelo no aparece |
| `diagram-direct-multi-step-forecasting.png` | Introducción y guía directa | Ninguno, pero usa la notación de bloques |
| `direct-forecasting-gif.gif` | Introducción y guía directa | Los del GIF recursivo |
| `diagram-direct-forecasting-matrices.png` | Guía directa | Exportación borrosa de una diapositiva; las exógenas van agrupadas por variable y la salida real las agrupa por paso (`exog_1_step_1`, `exog_2_step_1`, `exog_1_step_2`...); una errata ("I") |

El orden de las columnas se comprobó el 2026-12-06 con `ForecasterRecursive` y
`ForecasterDirect` sobre la serie del 1 al 10. Ningún recurso actual muestra por qué el
recursivo acumula error, por qué el directo cuesta más, ni que para predecir con exógenas
hay que conocer sus valores futuros, que es el error más frecuente de los usuarios.

## 2. Criterios de diseño

- **Un concepto, una animación.** Las páginas reutilizan el mismo archivo.
- **Una sola notación**: la misma serie de ejemplo, los mismos colores para observado,
  lag, exógena y predicción, y el mismo dibujo de "cinta más tabla" en las cuatro.
- **Lo dibujado es lo que devuelve el código**: nombres y orden de columnas reales
  (`lag_1`, `lag_2`, `lag_3`, `temp`, `y`, `y_step_1`...).
- **Segmentos cortos**: de 20 a 30 segundos cada una, con los pasos en la cabecera, como
  las animaciones de multiseries.
- **Sin imágenes antiguas al lado.** Los diagramas de bloques usan otra notación, y las
  guías de multiseries ya funcionan solo con la animación.
- **Accesibilidad**: `title` en el `iframe`, `desc` en `SkfAnim.run`, y un fotograma final
  de resumen como `still` para quien pide movimiento reducido.

## 3. Serie de ejemplo

Común a las cuatro. Los números son reales: salen de ejecutar el código con
`LinearRegression`, `lags=3` y la serie siguiente (comprobado el 2026-12-06).

- **Serie** (`sales`, 10 días): 12, 15, 13, 17, 20, 18, 22, 25, 23, 27.
- **Exógena** (`temp`, 13 días: los 10 observados y 3 futuros): 14, 15, 13, 16, 18, 17, 19,
  21, 20, 22 y, a futuro, 23, 21, 24.
- **Tabla de entrenamiento** con `lags=3`: 7 filas. La primera es `lag_1=13`, `lag_2=15`,
  `lag_3=12`, `y=17`.
- **Predicción a 3 pasos sin exógena**: 30, 28, 32, tanto con `ForecasterRecursive` como
  con `ForecasterDirect(steps=3)`.
- **Directo con `steps=3`**: la tabla queda en 5 filas, con los objetivos `y_step_1`,
  `y_step_2` e `y_step_3`.
- **Con la exógena**: la predicción recursiva a 3 pasos es 29,6; 27,2; 31,6. Si `exog`
  tiene menos valores que pasos, `predict` lanza `ValueError`: "`exog` must have at least
  as many values as steps predicted".

## 4. Guion de las cuatro animaciones

Los rótulos van en inglés, como el resto de las animaciones. Los tiempos son orientativos.

### 4.1 `training-matrix.html`

Título: "From a time series to a training table". Pasos de la cabecera: Series, Lags,
Fit, Predict. Unos 24 s.

| Tiempo | Qué se ve | Rótulo |
|---|---|---|
| 0 a 4 s | La serie como línea y, debajo, como cinta de 10 celdas con su valor | A time series: one value per time step. |
| 4 a 14 s | Una ventana de 3 celdas y la celda siguiente recorren la cinta; cada posición deja una fila en la tabla, con columnas `lag_1`, `lag_2`, `lag_3` e `y`. Quedan 7 filas | Each row: the 3 previous values (lags) and the value that follows them. `lag_1` is the most recent one. |
| 14 a 18 s | La tabla entra en un nodo "Estimator" | Any scikit-learn compatible regressor learns `y` from the lags. |
| 18 a 24 s | Las tres últimas celdas forman una fila nueva sin `y`; el modelo devuelve 30, que se añade a la cinta en el color de las predicciones | To forecast, the last 3 values form a new row and the model predicts the next step. |

Fotograma final (`still`): cinta con la predicción, tabla completa y modelo.

### 4.2 `recursive-forecasting.html`

Título: "Recursive multi-step forecasting". Pasos: Step 1, Step 2, Step 3, Result. Unos
22 s.

| Tiempo | Qué se ve | Rótulo |
|---|---|---|
| 0 a 3 s | La cinta y un solo modelo, ya entrenado | One model, trained to predict the next step. |
| 3 a 8 s | La ventana (25, 23, 27) entra en el modelo, que devuelve 30 | Step 1: the last 3 observed values. |
| 8 a 13 s | La ventana se desliza a (23, 27, 30): la celda predicha, dentro de la ventana, conserva el color de predicción. Sale 28 | Step 2: the prediction becomes `lag_1`. |
| 13 a 18 s | Ventana (27, 30, 28), con dos celdas predichas. Sale 32 | Step 3: two of the three inputs are predictions, so errors can accumulate. |
| 18 a 22 s | Las tres predicciones resaltadas y un contador "1 model, 3 predictions" | A single model reaches any horizon. |

### 4.3 `direct-forecasting.html`

Título: "Direct multi-step forecasting". Pasos: Training tables, Fit, Predict, Result.
Unos 27 s.

| Tiempo | Qué se ve | Rótulo |
|---|---|---|
| 0 a 10 s | La misma tabla de lags. Aparecen una a una las columnas `y_step_1`, `y_step_2` e `y_step_3`, cada una con su color; las filas sin los tres objetivos se retiran y quedan 5 | Same lags, one target for each step of the horizon. |
| 10 a 15 s | Tres modelos, cada uno unido a los lags y a su columna objetivo | One model per step: 3 models for a horizon of 3. |
| 15 a 23 s | La ventana (25, 23, 27) se reparte a la vez a los tres modelos, que devuelven 30, 28 y 32. No hay ninguna flecha de vuelta | Every model predicts its own step from the same observed values. Predictions are never used as inputs. |
| 23 a 27 s | Contador "3 models, 3 predictions" | The horizon is fixed when the forecaster is created (`steps`). |

### 4.4 `exogenous-variables.html`

Título: "Exogenous variables". Pasos: Series, Training, Predict, Future values. Unos 25 s.

| Tiempo | Qué se ve | Rótulo |
|---|---|---|
| 0 a 5 s | Dos cintas: `sales` (10 días) y `temp` (13 días); las tres últimas celdas de `temp`, marcadas como conocidas de antemano | An exogenous variable: known for the past and for the days to predict. |
| 5 a 12 s | La tabla de lags gana la columna `temp`; una guía une cada valor con la fecha de su `y` | In each row, the exogenous value is the one of the date being predicted. |
| 12 a 20 s | Predicción recursiva de los días 11, 12 y 13: cada paso toma su celda futura de `temp`. Salen 29,6; 27,2 y 31,6 | To predict, the future values of the exogenous variable are needed: one per step. |
| 20 a 25 s | La misma escena con solo dos valores futuros: el tercer paso se queda con un "?" y sin predicción | No future value, no prediction: `exog` must cover the whole horizon. |

## 5. Construcción

- **Motor**: `docs/animations/skf-anim.js`, sin cambios. Cada animación es una página HTML
  con `SkfAnim.run({title, desc, total, height, still, render})` y `SkfAnim.header` para
  los rótulos y los pasos; las de multiseries son el modelo.
- **Módulo común nuevo** (propuesta: `docs/animations/skf-lags.js`): la cinta con la
  ventana deslizante, la tabla de entrenamiento con columnas reales y el nodo del modelo.
  Lo usan las cuatro, para que el dibujo sea el mismo y una animación futura (por ejemplo,
  de window features) lo reutilice.
- **Incrustación**, igual en Markdown y en cuadernos:
  `<div class="skf-anim-embed"><iframe src="../animations/<nombre>.html" title="Animation: ..." loading="lazy" allowfullscreen></iframe></div>`.
- **Comprobación**: verlas en claro y en oscuro y a 390 píxeles de ancho, y exportarlas con
  `tools/docs/animations_to_video` para repasarlas fotograma a fotograma.

## 6. Cambios en las páginas

| Página | Cambio |
|---|---|
| `introduction-forecasting/introduction-forecasting.md` | "Machine learning for forecasting": `training-matrix.html` en lugar del GIF de 2021 y del diagrama de entrenamiento. "Single-step forecasting" deja de ser sección propia, porque predecir un paso es el final de esa animación (su ancla no tiene enlaces entrantes ni impresiones). Secciones recursiva y directa: una animación cada una, sin diagrama ni GIF. "Exogenous variables": `exogenous-variables.html`. En "Multi-step forecasting", una tabla de tres filas "recursive vs direct" (modelos que se entrenan, si usa sus propias predicciones, coste) |
| `user_guides/autoregressive-forecaster.ipynb` | `recursive-forecasting.html` en lugar del diagrama y del GIF; `training-matrix.html` en lugar de la matriz con exógenas |
| `user_guides/direct-multi-step-forecasting.ipynb` | `direct-forecasting.html` en lugar del diagrama, del GIF y del diagrama de matrices; para el detalle de las matrices por paso, enlace a `faq/how-forecasters-create-training-matrices.md` |
| `user_guides/exogenous-variables.ipynb` | `exogenous-variables.html` en lugar del PNG de 2021 |
| `quick-start/forecaster-parameters.md` | `training-matrix.html` en el apartado de lags |

Al tocar esas celdas de texto se resuelven 7 de las 23 imágenes sin `alt` de
DOC-notebook-img-alt (las de las guías recursiva, directa y de exógenas) y la de
`forecaster-parameters.md`. Las anclas con el id fijado de la introducción no cambian.

## 7. Lo que se borra

Los nueve archivos de la sección 1, de `docs/img/`. Solo los usan las cinco páginas de la
sección 6 (comprobado el 2026-12-06 buscando cada nombre en `docs/`).

Costes aceptados: estas páginas se quedan sin imágenes indexables en este bloque (el
contenido de un `iframe` no cuenta como imagen, y no hay datos de búsqueda de imágenes), y
sin JavaScript no se ve nada, como ya ocurre en las otras cinco páginas con animaciones.

## 8. Preguntas abiertas

- **La explicación del error acumulado**: el rótulo del paso 3 del recursivo dice "errors
  can accumulate". Es la explicación habitual; la animación no lo mide.
- **La tabla "recursive vs direct"** de la introducción añade contenido a una página que
  debe ser ligera: tres filas, por valorar.
- **El directo con exógenas** no aparece en ninguna animación (sus columnas son por paso).
  Se deja a la FAQ de matrices, salvo que se quiera una quinta escena.
- **Los tres diagramas PNG de la guía de backtesting** (2021 y 2022) siguen con el estilo
  antiguo. No entran aquí; son candidatos a una animación o a un rediseño aparte.
