# DOC-forecasting-animations

Detalle de la fila DOC-forecasting-animations de [`dev/ROADMAP.md`](../ROADMAP.md)
(sección 8). La prioridad, lo que requiere y el orden están en la fila. Este fichero se
borra con la PR que cierre la fila.

## Estado vigente (2026-12-09)

- **Qué es**: sustituir las nueve imágenes que explican los lags, el entrenamiento y las
  estrategias recursiva y directa por cuatro animaciones del sistema de `docs/animations/`,
  con un único lenguaje visual. Lo decidió Javier el 2026-12-06, tras la revisión de la
  página de introducción (DOC-intro-forecasting-review): se busca la mejor solución, aunque
  suponga rediseñar y borrar, no retocar lo que hay.
- **Estado**: en la rama `docs/forecasting-animations` (sin pull request) están el módulo
  común `docs/animations/skf-lags.js`, las cuatro animaciones (secciones 4.1 a 4.4), que
  Javier dio por buenas el 2026-12-08 (las tres primeras) y el 2026-12-09 (la cuarta), los
  cambios en las cinco páginas (sección 6), el borrado de ocho de las nueve imágenes y de
  los tres diagramas PNG de backtesting (sección 7) y la nota de versión, una sola entrada
  en "Documentation" de la 0.28.0, sin enlace a la pull request.
- **Falta**: que Javier revise las páginas y pida la pull request; al abrirla, añadir su
  enlace a la nota de versión y mover la fila a la sección 13 del roadmap.
- **El ejemplo de la cuarta** se queda como está (Javier, 2026-12-08), aunque en él `temp`
  sea combinación lineal exacta de los lags (sección 8).
- **Decidido por Javier el 2026-12-08** para la segunda: el escenario de 1280 por 560, la
  línea de la serie se mantiene, la serie de ejemplo no cambia, aunque el modelo ajustado
  sea `y = lag_3 + 5`, y el error heredado no se dibuja con una marca: se enseña la
  escalera de lags que son predicciones (sección 4.2).
- **Decidido por Javier el 2026-12-08** para la tercera, antes de construirla: un solo
  color, naranja, para los tres pasos; dos actos (la tabla de entrenamiento se retira al
  predecir); la tabla de entrenamiento sin columna de fecha; la misma serie de ejemplo; y
  un solo coste en el último rótulo.
- **Las animaciones se apartan de su guion inicial** en los puntos de las secciones 4.1,
  4.2, 4.3 y 4.4. La segunda se rehízo tras cinco lecturas hechas por agentes que solo veían los
  fotogramas: dos "de usuario que no sabe de forecasting"; a petición de Javier, dos "de
  quien lee la página de introducción", con el texto de la página y la primera animación
  delante; y una revisión final en busca de errores y de malas interpretaciones. La
  escalera, posterior, pasó una sexta lectura. La tercera pasó cinco: una de usuario y una de lector antes de corregirla, la revisión final, y otra de usuario y otra de lector sobre la versión corregida. Su versión actual, con una
  sola fila, "Last window", para los tres modelos (sección 4.3), no ha pasado ninguna.
  La cuarta pasó seis: una de usuario y una de lector sobre la primera versión, otra de
  cada tipo sobre la corregida y, a petición de Javier, dos de quien se inicia en
  forecasting; los dos ajustes de ritmo que salieron de la última no han pasado otra
  (sección 4.4).
- **Duración**: 45,2 s la primera, 45,6 s la segunda, 46,4 s la tercera y 52,3 s la
  cuarta, por encima del criterio de la sección 2 ("de 30 a 45 segundos", subido por
  Javier el 2026-12-07); en la tercera Javier prefiere la pausa tras el entrenamiento a
  los 45 s, y la cuarta no tiene que durar 45 s ni lo mismo que las demás (2026-12-08).
- **Comprobado el 2026-12-08**: los números (Python 3.14.3, skforecast 0.28.0,
  scikit-learn 1.9.1, pandas 2.3.3, numpy 2.5.4, sección 3); las cuatro animaciones en
  claro y en oscuro, a 1280 y a 390 píxeles de ancho, y con movimiento reducido; la
  exportación a vídeo con `tools/docs/animations_to_video`; y la incrustación con el
  `iframe` de la sección 5 (la segunda, con `--skf-ratio: 0.4375`; la cuarta, con
  `--skf-ratio: 0.515625`) en un sitio de prueba de MkDocs Material fuera del repositorio,
  con el tema sincronizado.
- **Comprobado el 2026-12-09**: el sitio completo se construye con `mkdocs build` sin
  avisos de enlaces ni de anclas (mkdocs 1.6.1, mkdocs-material 9.7.7, mkdocs-jupyter
  0.26.3); las cinco páginas vistas en ese sitio con Chrome, a 1440 píxeles (la
  introducción en claro; las tres guías y la de parámetros en oscuro) y la introducción a
  390; ningún fichero del repositorio, fuera de `dev/`, nombra las imágenes borradas.
- **Sin comprobar**: las páginas en un teléfono real y con una persona que no sepa de
  forecasting; y si alguna web, fuera de lo que busca GitHub, enlaza las imágenes
  borradas (sección 7).
- **Revisión final (2026-12-09)**: tres lecturas de agentes con el papel de quien se
  inicia en forecasting (la introducción en dos mitades y las cuatro páginas restantes,
  con el texto y un fotograma por segundo de cada animación a 937 píxeles) no encuentran
  nada crítico: ni números, fechas o etiquetas equivocados, ni contradicciones entre el
  texto y las animaciones. Lo que señalan está en las secciones 6 y 8.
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
- **Duración**: de 30 a 45 segundos cada una, contando la pausa final y el fundido, con
  los pasos en la cabecera, como las animaciones de multiseries. El criterio inicial era
  de 20 a 30 segundos; Javier lo subió el 2026-12-07, tras la revisión de la primera
  animación: los rótulos necesitan tiempo para leerse mientras se mira el dibujo, y las
  animaciones que ya existen duran de 36 a 51 s.
- **Sin imágenes antiguas al lado.** Los diagramas de bloques usan otra notación, y las
  guías de multiseries ya funcionan solo con la animación.
- **Accesibilidad**: `title` en el `iframe`, `desc` en `SkfAnim.run`, y un fotograma final
  de resumen como `still` para quien pide movimiento reducido.

## 3. Serie de ejemplo

Común a las cuatro. Los números son reales: salen de ejecutar el código con
`LinearRegression`, `lags=3` y la serie siguiente (comprobado el 2026-12-06; la tabla y la
predicción sin exógena, otra vez el 2026-12-07). Están en `SkfLags.example`, con el código
que los reproduce en la cabecera de `skf-lags.js`.

- **Serie** (`sales`, 10 días): 12, 15, 13, 17, 20, 18, 22, 25, 23, 27.
- **Exógena** (`temp`, 13 días: los 10 observados y 3 futuros): 14, 15, 13, 16, 18, 17, 19,
  21, 20, 22 y, a futuro, 23, 21, 24.
- **Tabla de entrenamiento** con `lags=3`: 7 filas. La primera es `lag_1=13`, `lag_2=15`,
  `lag_3=12`, `y=17`.
- **Predicción a 3 pasos sin exógena**: 30, 28, 32, tanto con `ForecasterRecursive` como
  con `ForecasterDirect(steps=3)`.
- **El modelo ajustado** por `ForecasterRecursive` es exactamente `y = lag_3 + 5`
  (coeficientes 0, 0 y 1; comprobado el 2026-12-07): la serie repite su forma cada 3 días
  y sube 5. Por eso las predicciones son enteras y las dos estrategias coinciden (ver la
  sección 8).
- **Directo con `steps=3`**: la tabla queda en 5 filas, con los objetivos `y_step_1`,
  `y_step_2` e `y_step_3`.
- **Con la exógena**: la predicción recursiva a 3 pasos es 29,6; 27,2; 31,6. Si `exog`
  tiene menos valores que pasos, `predict` lanza `ValueError`: "`exog` must have at least
  as many values as steps predicted".
- **En las 7 filas de entrenamiento, `temp` es combinación lineal exacta de los lags**
  (comprobado el 2026-12-08: la matriz de la constante, los lags y `temp` tiene rango 4 de
  5): como `sales`, repite su forma cada 3 días con una tendencia. El ajuste no es único
  y `LinearRegression` devuelve el de norma mínima, que reparte el peso entre `lag_3` y
  `temp`; de ahí 29,6; 27,2 y 31,6. Ver la sección 8.

## 4. Guion de las cuatro animaciones

Los rótulos van en inglés, como el resto de las animaciones. Las 4.1, 4.2 y 4.3 describen
lo construido; la 4.4 es un guion propuesto, por valorar, rehecho el 2026-12-08 con lo
aprendido en las tres primeras.

### 4.1 `training-matrix.html` (construida)

Título: "From a time series to a training table". Pasos de la cabecera: Series (hasta
que aparece la tabla, en el segundo 12), Training table, Fit y Predict, los nombres que usan
las animaciones de multiseries. Dura 45,2 s: el
contenido acaba en el segundo 39 y siguen la pausa y el fundido. Escenario de 1280 por 640,
el de la incrustación sin `--skf-ratio`.

Disposición, que es la propuesta para las cuatro: arriba, la serie dentro de un panel con
título ("Daily sales", "10 days observed" y, cuando llega la predicción, "+ 1 predicted",
como en las otras tres desde el 2026-12-09; antes decía "10 days" a la derecha), con la línea
y, debajo, la cinta de celdas con la fecha sobre cada una; abajo a la izquierda, la tabla
de entrenamiento con su título; y abajo a la derecha, bajo el final de la cinta, la fila
que se predice y el modelo.

| Tiempo | Qué se ve | Rótulo |
|---|---|---|
| 0 a 3,6 s | El panel y la línea de la serie; al llegar a cada punto aparece debajo su celda, con la fecha y el valor | A time series: one value per time step. Here, the daily sales of a store. |
| 3,6 a 7,4 s | La celda del 4 de enero se marca en naranja, con la etiqueta `y` | A model learns from past examples. Each one has a value to predict, called y. |
| 7,4 a 12 s | Las 3 celdas anteriores se marcan en azul, con las etiquetas `lag_3`, `lag_2` y `lag_1` | The inputs are the values just before y, called lags. Here, 3 lags: lag_1 is the closest to y. |
| 12 a 18 s | Aparece la tabla ("Training table", "built automatically by the forecaster (lags=3)") con las columnas `date`, `lag_1`, `lag_2`, `lag_3` e `y`. Los 4 valores de la primera fila viajan de uno en uno de la cinta a la tabla; mientras viaja cada uno se resaltan su celda, su etiqueta y la cabecera de su columna | Each example is a row of the training table. Its lags go from the most recent, lag_1, to the oldest, lag_3. |
| 18 a 23,9 s | La ventana avanza un día; los valores de la segunda fila viajan más deprisa y las otras 5 filas aparecen al paso de la ventana | Moving the window one day gives the next row, until the end of the series. |
| 23,9 a 28,3 s | Un marco discontinuo rodea los 3 primeros días ("no row: fewer than 3 lags") y, bajo la tabla, "10 days - 3 lags = 7 rows" | The first 3 days have no row: there are not 3 values before them. 10 days, 7 rows. |
| 28,3 a 33,3 s | Aparecen las llaves "features X" y "target y" sobre la tabla y el nodo "Model" ("any scikit-learn compatible regressor", con `.fit(X, y)` y la barra de progreso en azul); una flecha lleva la tabla al modelo, que recorre las filas, y el estado pasa de "training" a "trained" | Fit: the model is trained to predict y (the target) from the lags (the features, X). |
| 33,3 a 39,6 s | La ventana se coloca sobre las 3 últimas celdas y aparece una celda "?" para el 11 de enero, con la etiqueta `y`. Los 3 valores bajan a una fila nueva ("New row", "the day to predict", con las mismas columnas y un "?" en `y`), que entra en el modelo (`.predict(X)`). El modelo devuelve 30 a la celda `y` de la fila, y de ahí sube a la cinta como celda naranja con la etiqueta "prediction"; la línea gana el punto predicho | To forecast the next day, the last 3 values form a new row and the model predicts its y. |
| 39,6 a 45,2 s | Todo queda a la vista | The series has become a table: now any regression model can learn from it and forecast. |

Fotograma final (`still`, segundo 43): serie con la predicción, tabla completa, fila nueva
y modelo.

Lo que cambia respecto al guion inicial, y por qué:

- **La fila que se predice no se añade a la tabla de entrenamiento.** Va en una tabla de
  una fila bajo las 3 últimas celdas, con su fecha y su columna `y`. Con la tabla a la
  izquierda, los valores tenían que cruzar todo el escenario por encima de ella; así el
  recorrido es corto, se ve el mismo cruce de `lag_1` a `lag_3` que en la primera fila, y
  la columna "ventana, fila, modelo, predicción" es la escena que repite la animación
  recursiva.
- **Nueve rótulos en lugar de cinco**, de 14 a 19 palabras y con una idea cada uno. Cada
  término se dice en palabras llanas antes de usarlo: "value to predict, called y",
  "inputs ... called lags", "y (the target)", "the lags (the features, X)". El último es
  una conclusión, como en las otras animaciones.
- **El orden de los lags se explica antes de que se mueva ningún valor** y se ve tres
  veces (primera fila, segunda fila y fila nueva): es el error de las imágenes antiguas.
- **La tabla lleva las fechas como índice**, con la cabecera `date`, y las llaves "features
  X" y "target y" de las animaciones de multiseries, que no aparecen hasta el paso Fit.
- **El modelo se llama siempre "model"** (antes "Estimator", "regressor" y "model").
- **La flecha de la tabla al modelo desaparece al predecir**, como en las animaciones de
  multiseries, para que no parezca que la tabla vuelve a entrar.
- **Tras la revisión de Javier del 2026-12-08**: la etiqueta `sales` aparece con el panel
  de la serie; el título de la tabla es más grande (16 píxeles, y 14 la nota) y tiene más
  aire entre el panel y la tabla; y el ajuste usa el azul (`.fit(X, y)` y su barra), igual
  que la predicción usa el naranja.

Las dos lecturas "de usuario que no sabe de forecasting" (un agente que solo veía los
fotogramas, uno cada 0,4 s) encontraron, sobre todo: términos usados sin explicar o antes
de verse en pantalla, rótulos demasiado largos para el tiempo que duraban, el orden
invertido de los lags sin explicación, "7 rows" sin motivo, tres nombres para el modelo y
la predicción sin etiqueta. Lo anterior responde a eso. Queda sin resolver, y por qué:

- **Los valores que viajan tapan un momento las etiquetas** que cruzan (la nota del título
  de la tabla, alguna cabecera). Con la cinta arriba y la tabla debajo no hay otro camino,
  y en las animaciones de multiseries ocurre lo mismo.
- **El rótulo desaparece un fotograma al cambiar de frase**: lo hace el motor.
- **La mitad derecha del escenario está vacía hasta el paso Fit**, y la inferior hasta que
  aparece la tabla.
- **Las filas 3 a 7 aparecen sin valores que viajen**, como en las animaciones de
  multiseries (primera fila despacio, el resto deprisa).
- **"regression model" y "scikit-learn" no se explican**: se dan por sabidos en la
  documentación.

### 4.2 `recursive-forecasting.html` (construida)

Título: "Recursive multi-step forecasting". Pasos de la cabecera: Starting point, First
prediction, Next predictions, Result. 45,6 s con la pausa final y el fundido. Escenario de
1280 por 560 (la incrustación lleva `style="--skf-ratio: 0.4375"`): sin tabla de
entrenamiento, el de 640 deja una banda vacía.

Disposición: arriba, el mismo panel de la serie que en la primera animación, con la línea
y la cinta, ahora de 13 celdas (los 10 días observados y los 3 que se predicen, con un
paso de 84 píxeles); junto al título, "10 days observed" y, en naranja, "+ 1 predicted"
(hasta 3). Debajo, en una sola línea que se lee de izquierda a derecha: la tabla "New
rows" ("one per day to predict, built by forecaster.predict(steps=3)", columnas `date`,
`lag_1`, `lag_2` y `lag_3`, con "step 1" a "step 3" a la izquierda de cada fila), el nodo
"Model" ("predicts the next day", "trained once") y la columna `y` con la llave
"prediction". Cada paso añade una fila, que atraviesa el modelo a su altura. Los lags que
son predicciones van en naranja, también en la tabla, con la leyenda "a previous
prediction, used as a lag": al final dibujan una escalera (ninguno en la primera fila,
uno en la segunda, dos en la tercera). Las tres filas son las que devuelve
`forecaster.create_predict_X(steps=3)`, con sus fechas como índice (comprobado el
2026-12-08).

| Tiempo | Qué se ve | Rótulo |
|---|---|---|
| 0 a 5,2 s | El panel de la serie, ya dibujada, y tres celdas "?" que aparecen una a una para los días 11, 12 y 13 | Multi-step forecasting: predicting the next 3 days, not only the next one. |
| 5,2 a 10,4 s | Aparece el nodo "Model", con el estado "trained once". La ventana se dibuja sobre el primer día que se predice: primero los lags (25, 23, 27, con sus etiquetas) y después `y`, sobre el "?" del día 11 | A trained model predicts one value, y, from the 3 values before it: the lags. |
| 10,4 a 17 s | La ventana no se mueve; los "?" de los días 12 y 13 se atenúan. Aparece la tabla con la fila "Jan 11" y los 3 valores bajan de uno en uno, cada uno resaltado mientras viaja. La fila entra en el modelo (`.predict(X)`, barra naranja) y sale 30 a la columna `y` | Jan 11: the first day to predict. Its lags are the last window: the last 3 observed values. |
| 17 a 21 s | El 30 sube a la cinta como celda naranja, con la etiqueta "prediction" (como en la primera animación), y la línea gana el punto | The prediction fills in Jan 11, next to the observed values. |
| 21 a 28,2 s | La ventana avanza un día: el 30 queda dentro y su etiqueta pasa a ser `lag_1`, resaltada, durante algo más de un segundo sin que se mueva nada más. Después el 30 baja a la tabla en naranja y su celda queda teñida; le siguen 27 y 23. El modelo devuelve 28, que sube a la cinta | Jan 12: the lags move one day. Now lag_1 is a prediction, not an observed value. |
| 28,2 a 33,8 s | Lo mismo, más deprisa: ventana sobre 27, 30 y 28; en la fila, 28 y 30 en naranja. El modelo devuelve 32 | Jan 13: the lags move again. Two of the three are now predictions. |
| 33,8 a 39,8 s | La ventana desaparece y un marco rodea las tres celdas predichas ("predictions"). Un contorno naranja rodea los lags que son predicciones: primero el de la fila del día 12 y después, en escalera, también los dos del día 13. La leyenda pasa a decir "a previous prediction, used as a lag: one more at every step" | Each step uses one more prediction as a lag: if one is wrong, later steps can inherit its error. |
| 39,8 a 45,6 s | Cuatro flechas, una tras otra, cierran el ciclo: de una llave bajo los días 8 a 12 de la serie, los que alimentan las filas, a las columnas de lags ("the 3 values before each day"), de las filas al modelo ("row by row"), del modelo a `y` y de `y` a la serie ("back to the series") | Recursive forecasting: one model predicts as many days as needed by reusing its own predictions. |

Fotograma final (`still`, segundo 44,1): la serie con las tres predicciones, las tres
filas con la escalera naranja y su contorno, la leyenda, el modelo, la columna `y` y las
cuatro flechas del ciclo.

En qué se aparta del guion que Javier valoró, y por qué (casi todo lo encontraron las
cuatro lecturas de agentes que solo veían los fotogramas):

- **La ventana se presenta con el modelo**, antes del primer paso y ya sobre el día 11:
  los lags y, después, `y`, que es lo que dice el rótulo. En el guion aparecía al empezar
  el primer paso, y los 4 s del modelo eran una escena quieta. Se probó a presentarla
  sobre los últimos días observados (22, 25, 23 e `y` = 27), como un ejemplo de los que
  aprendió el modelo ("The model learned from examples like this..."): a Javier no le
  pareció claro (2026-12-08) y un lector se preguntaba si el 27 era una predicción.
- **La ventana lleva su `y`**, como en la primera animación, y la etiqueta se mueve con
  ella: "y" mientras el día está por predecir y, en el primer paso, "prediction" desde que
  llega su valor hasta que la ventana avanza (en los otros dos avanza enseguida y se queda
  "y"). En el guion, "prediction" se quedaba quieta y chocaba con `lag_1`.
- **Los rótulos nombran el día ("Jan 11:") y no "Step 1:"**: el motor numera los cuatro
  pasos de la cabecera, y "② Step 1" y "③ Steps 2 and 3" se leían como una contradicción.
  "step 1" a "step 3" quedan junto a las filas, la nota de la tabla los une con
  `forecaster.predict(steps=3)` y la cabecera pasa a ser Starting point, First prediction,
  Next predictions y Result. Los rótulos de los pasos no dicen "the window": dicen "the
  lags move".
- **El tercer rótulo nombra la última ventana** (Javier, 2026-12-08, al cambiar el
  título de la fila de la directa por "Last window", sección 4.3): "Its lags are the
  last window: the last 3 observed values". Así las dos animaciones parten del mismo
  término, que es el de skforecast (`last_window`), y se ve la diferencia: la directa
  solo usa la última ventana y la recursiva parte de ella y forma filas con
  predicciones. La tabla sigue llamándose "New rows": solo su primera fila es la
  última ventana.
- **Rótulos más cortos y con más tiempo**: de 10 a 17 palabras, a unas 3 por segundo. "Any
  horizon" pasa a "as many days as needed". El primero, que eran dos frases ("several days
  ahead... Here, the next 3 days"), es una sola y concreta (Javier, 2026-12-08).
- **El error heredado no se dibuja: se enseña el hecho del que sale**, la escalera de
  lags que son predicciones (ninguno, uno, dos), con un contorno que crece fila a fila, y
  el rótulo dice la consecuencia ("can inherit"). Lo decidió Javier el 2026-12-08. Antes
  una marca pasaba de cada predicción a los lags que la reutilizan (un "±", que se leía
  como un "30 ± n" cortado o como algo que devuelve `predict`, y después un asterisco con
  su leyenda): a Javier no le convenció, y era la única parte que no salía de ejecutar el
  código. Con este ejemplo no hay otra forma de enseñar un error: no hay valor real con el
  que medirlo y el modelo ajustado (`y = lag_3 + 5`) no lo propagaría dentro de los 3 días
  (sección 8). El paso dura 0,6 s más, por las 19 palabras del rótulo.
- **El final dibuja el ciclo** en lugar de las tres flechas de fila a modelo, que se leían
  como "tres filas que se predicen a la vez"; "row by row" y "trained once" responden a
  las dos dudas de quien viene de scikit-learn (si es una sola llamada con las tres filas
  y si el modelo se reentrena).
- **La nota de la tabla dice quién hace el bucle** (`forecaster.predict(steps=3)`), y lo
  distingue del `.predict(X)` del modelo.
- **Detalles**: los "?" de los días que esperan se atenúan menos; el "?" no se borra hasta
  que llega su valor; el valor que sube a la serie se curva para no tapar la columna `y`;
  los textos propios de la animación van a 14 píxeles (13 el subtítulo del panel), porque
  en la columna de la página el escenario se ve al 73 %.
- **Composición** (2026-12-08, con el criterio que Javier pidió para la directa: nada
  apretado y sin huecos sin usar): la tabla "New rows" empieza bajo el primer día de la
  serie (antes, 150 px más a la derecha, con el margen izquierdo vacío), la columna `y`
  acaba bajo el último y el modelo queda a medio camino. Así el título de la tabla ya no
  roza la llave de los días 8 a 12, "row by row" deja de estar encajado entre la tabla y
  el modelo, y el ciclo del final se lee como un lazo que ocupa todo el ancho. Las filas
  pasan de 30 a 34 px de alto. La directa sigue la misma línea (fila, modelos y
  predicciones de izquierda a derecha), con sus propias posiciones (sección 4.3).

Lo que las lecturas señalan y no se ha cambiado: el orden de los lags se invierte entre la
serie (`lag_3`, `lag_2`, `lag_1`) y la tabla (`lag_1` primero), que es lo que devuelve el
código y lo que explica la primera animación; "features X" no se explica aquí (lo hace la
primera); el naranja marca tanto `y` como las predicciones; el subtítulo del modelo no es
el de la primera animación; el nodo "Model" está solo durante unos 6 s; los valores tapan
un instante lo que cruzan al viajar; no se ve si el error crece con el horizonte ni cómo
medirlo; y a 390 píxeles el texto es ilegible sin pantalla completa (sección 8). La
revisión final (2026-12-08) fue una lectura de un agente en busca de errores y de malas
interpretaciones, con los números de la sección 3 delante: no encontró ningún número,
fecha ni etiqueta equivocados. Sus observaciones están aplicadas (la llave bajo los días que alimentan las
filas, y el segundo y el cuarto rótulo). Quedan dos lecturas posibles que no se han
cambiado: "step 2" y "step 3" se construyen bajo el paso ③ de la cabecera, y la llave
del ciclo, rotulada "the 3 values before each day", abarca cinco celdas.

La escalera (2026-12-08) pasó otra lectura de un agente, con todos los fotogramas y los
números delante: entiende sin el rótulo que el naranja crece una celda por fila, pero la
consecuencia (el error que se hereda) solo la saca del texto: la escalera se lee como una
cuenta, no como un riesgo. No encontró números, fechas ni etiquetas equivocados, ni texto
cortado. Lecturas posibles que señala y no se han cambiado: las tres celdas del contorno
(30, 28, 30) pueden querer emparejarse con las tres predicciones (30, 28, 32), y propone
una cuenta por fila (0, 1, 2); un contorno cerrado puede leerse como una selección; y
"one more at every step" no dice que con 3 lags el máximo es tres.

Capturas y vídeos, fuera del control de versiones: `tools/docs/animations_to_video/videos/`
(`recursive-forecasting-light.mp4`, `recursive-forecasting-dark.mp4` y la carpeta
`recursive-forecasting-review/`, que incluye la página de prueba con las dos animaciones,
`page-mock-light.png`).

Lo aprendido, para las dos que faltan (además de lo de la sección 4.1):

- **Ninguna palabra numerada en los rótulos** ("Step 1") si no coincide con el número que
  el motor pone a los pasos de la cabecera.
- **El fotograma final dibuja el mecanismo** (aquí, el ciclo), no solo el resultado.
- **Cada pieza se enseña antes de nombrarla** en un rótulo (la ventana).
- **Unas 3 palabras por segundo** en cada rótulo, contando solo el tiempo en que se lee, y
  un segundo sin movimiento tras un rótulo que introduce la idea clave.
- **Leerla dentro de la página**, con el texto que la precede y la animación anterior, y a
  su tamaño real (unos 937 píxeles de ancho en escritorio): salen el vocabulario que no
  coincide, el texto demasiado pequeño y lo que el lector trae de scikit-learn.
- **Varias lecturas de agentes que solo vean los fotogramas**: cada una encontró algo que
  la corrección anterior no había resuelto.

### 4.3 `direct-forecasting.html` (construida)

Título: "Direct multi-step forecasting". Pasos de la cabecera: Starting point, Training,
Prediction, Result. Dura 46,4 s con la pausa final y el fundido. Escenario de 1280 por 640,
como la primera. Javier valoró el guion y sus cinco decisiones el 2026-12-08, antes de
construirla, y ese mismo día pidió cuatro cambios al verla: más aire en la composición,
una pausa tras el entrenamiento, menos texto en el final, una sola fila nueva para los
tres modelos, en lugar de tres filas iguales, y que esa fila se llame "Last window".

Qué devuelve el código (comprobado el 2026-12-08 con las versiones de "Estado vigente",
`ForecasterDirect(estimator=LinearRegression(), lags=3, steps=3)`):

- `create_train_X_y` devuelve `X_train`, de 5 filas, con `lag_1`, `lag_2` y `lag_3`, y
  `y_train`, un diccionario con tres series de 5 valores llamadas `y_step_1`, `y_step_2` e
  `y_step_3`. La primera fila es `lag_1=13`, `lag_2=15`, `lag_3=12` con 17, 20 y 18.
- El índice de `X_train` es la fecha del último objetivo de cada fila (el día 6 para la
  fila cuyos lags son los días 1 a 3), y cada serie de `y_train` lleva sus propias fechas.
- Los tres modelos ajustados son `y = lag_3 + 5`, `y = lag_2 + 5` e `y = lag_1 + 5`.
- `predict()` devuelve 30, 28 y 32, lo mismo que el recursivo (sección 8), y
  `create_predict_X()`, tres filas idénticas (27, 23, 25) con las fechas de los días 11 a
  13: una por modelo. La animación dibuja una sola (ver "Una sola fila").
- `predict(steps=4)` lanza `ValueError`: el horizonte queda fijado al crear el forecaster.

| Tiempo | Qué se ve | Rótulo |
|---|---|---|
| 0 a 4,6 s | El panel de la serie ("Daily sales", "10 days observed") con tres celdas "?" (días 11 a 13). Aparecen tres nodos, "Model 1", "Model 2" y "Model 3" ("predicts 1 day ahead", "2 days ahead", "3 days ahead"), "not trained"; al aparecer cada uno parpadea el "?" de su día | Direct forecasting: the next 3 days are predicted by 3 models, one per day. |
| 4,6 a 11,8 s | La cabecera de la tabla ("Training table", "features X", "targets: one per day to predict") y una ventana con los 3 lags y 3 objetivos (`y_step_1`, `y_step_2`, `y_step_3`) sobre los seis primeros días. Se forma la primera fila: los lags deprisa y, uno a uno, los tres objetivos (17, 20, 18) | To train them, each row has 3 lags and 3 targets: the values of the 3 days that follow. |
| 11,8 a 15,6 s | La ventana recorre la serie y la tabla se completa deprisa. Nota al pie: "5 rows: each one needs 3 lags and the 3 days after them" | The window slides over the series and fills the training table: 5 rows. |
| 15,6 a 26,2 s | Sobre los nodos, "forecaster.fit() trains 3 copies of the same regressor". Los modelos se entrenan de uno en uno: se resalta la columna objetivo de cada uno y se atenúan las otras dos; una llave abarca las 5 filas y de ella sale una flecha a cada modelo; `.fit(X, y_step_1)`, barra azul, "trained". El segundo va más despacio. Con los tres entrenados (segundo 23), la tabla entera, el abanico de flechas y los tres nodos quedan quietos 2,4 s | Each model learns a different target: the value 1, 2 or 3 days after the lags. |
| 26,2 a 32,6 s | La tabla de entrenamiento se retira, y con ella las llamadas `.fit`; los modelos se quedan en su sitio. La ventana va al final de la serie (25, 23, 27 y los tres "?"). A la izquierda se forma "Last window" ("the last 3 observed values"): una sola fila, con `lag_1`, `lag_2` y `lag_3`, cuyos valores llegan de la serie de uno en uno. A la derecha, la tabla de predicciones: `date` (días 11 a 13) e `y`, con tres "?". De la fila sale un abanico de tres flechas, una a cada modelo, y bajo ella aparece "the same input for the 3 models" | To predict, every model gets the same lags: the last 3 observed values. |
| 32,6 a 38,4 s | Los tres modelos predicen a la vez (`.predict(X)`, barra naranja). De cada uno sale una flecha a su fila de la tabla de predicciones, con "step 1", "step 2" y "step 3" encima; llegan 30, 28 y 32 y suben a la vez a la serie ("+ 3 predicted") | Each model predicts its own day. No prediction is used as a lag. |
| 38,4 a 46,4 s | Fotograma final | Direct forecasting avoids reusing predictions, at a cost: one model to train for each day to predict. |

Disposición: arriba, el panel de la serie de las otras dos, con la línea. Debajo, en el
entrenamiento, la tabla a la izquierda (lags y, separadas, las tres columnas objetivo),
tan alta como los tres nodos, que van en el centro, uno bajo otro. En la predicción, de
izquierda a derecha: la fila nueva, a la altura del modelo 2; los tres modelos; y la
tabla de predicciones, con la columna `y` bajo el último día de la serie y una fila por
modelo, a su misma altura, para que cada flecha de salida sea recta. Los nodos no se
mueven entre los dos actos.

Fotograma final (`still`, segundo 44,9): la serie con las tres predicciones y su marco
("predictions"); a su lado, la ventana azul sobre los días 8 a 10, con `lag_3`, `lag_2`
y `lag_1` debajo; la fila "Last window" (27, 23, 25), "the last 3 observed values", con
su nota, "the same input for the 3 models"; el abanico de la fila a los tres modelos; las
flechas de cada modelo a su predicción ("step 1" a "step 3"), con su fecha; y una flecha
de la columna `y` a la serie, sin vuelta a la fila. El coste solo lo dice el rótulo.

Las cinco decisiones de Javier (2026-12-08):

1. **Un solo color para los tres pasos**: los objetivos y las predicciones, en naranja,
   como en las dos primeras, y cada modelo se une a su columna resaltándola cuando se
   entrena, y a su día por su flecha de salida. La alternativa descartada, un color por paso, rompe
   "naranja es lo que se predice" y usa los colores que en las animaciones de multiseries
   identifican series.
2. **Dos actos**: la tabla de entrenamiento se retira al predecir y "Last window" ocupa
   su sitio, para que el final se compare con el de la recursiva, que en la página queda justo
   encima.
3. **La tabla de entrenamiento, sin columna de fecha**: el índice real es la fecha del
   último objetivo, que junto a unos lags de tres días antes confunde más que ayuda. La
   ventana enseña de dónde sale cada fila. En la predicción la fecha va junto a cada
   predicción (columna `date`), como en lo que devuelve `predict()`.
4. **La misma serie de ejemplo**, aunque dé las mismas predicciones que la recursiva: una
   sola serie en las cuatro (sección 2). Ningún rótulo compara la precisión de las dos
   estrategias.
5. **El último rótulo dice un solo coste**, un modelo por día. El horizonte fijo solo
   aparece en la nota de la tabla, "(lags=3, steps=3)".

En qué se aparta del guion que Javier valoró, y por qué (casi todo sale de las lecturas
de agentes que solo veían los fotogramas: "de usuario que no sabe de forecasting" y "de
quien lee la página de introducción", con el texto de la página y las dos primeras
animaciones delante; una de cada antes de corregirla y otra de cada después):

- **El último rótulo no dice "horizon"**: "one model to train for each day to predict" en
  lugar de "per day of the horizon". Era una palabra nueva en el último segundo, y el
  resto de la animación dice "days to predict".
- **Quién entrena los modelos y qué son**: sobre los nodos, "forecaster.fit() trains 3
  copies of the same regressor". Sin ese texto, `.fit(X, y_step_1)` se leía como tres
  llamadas que escribe el usuario, y "Model 1" a "Model 3", como tres algoritmos
  distintos.
- **Las flechas del entrenamiento salen de una llave** que abarca las 5 filas, en
  abanico hacia los tres modelos. Una flecha por modelo desde la tabla se leía como "una
  fila entrena cada modelo".
- **Una sola fila** (Javier, 2026-12-08: con tres filas no quedaba claro por qué los lags
  se "duplican"; prefiere una fila que va a los tres modelos y un texto que diga que
  todos usan la misma entrada). Es el único punto en que lo dibujado no es lo que
  devuelve el código: `create_predict_X()` devuelve tres filas idénticas, con las fechas
  de los días 11 a 13, y la animación dibuja una, sin fecha, con la nota "the same input
  for the 3 models". La tabla de predicciones (fecha e `y`) sí es lo que devuelve
  `predict()`. "step 1" a "step 3" pasan a las flechas que van de cada modelo a su
  predicción, y las fechas, a la columna `date`, junto a `y`. Con las tres filas se van
  el tinte azul de los nueve lags, su contorno y la leyenda "every lag is an observed
  value", que eran el contrapunto de la escalera naranja de la recursiva: ahora lo es que
  ninguna flecha vuelve a la fila. La animación dura 46,4 s en lugar de 47,0.
- **"Last window" en lugar de "New row"** (Javier, 2026-12-08: la fila no es nueva, es la
  última ventana). Es el nombre de skforecast (`last_window_`, que guarda `fit`, y el
  argumento `last_window` de `predict`), y "window" ya está en el tercer rótulo. La nota
  del título pasa de "built by forecaster.predict()" a "the last 3 observed values", que
  define el término; quién construye la fila ya no se dice. Solo cambia la directa: la
  primera animación conserva "New row", que es el mismo caso (su rótulo dice "the last 3
  values form a new row"), y la recursiva, "New rows", porque allí solo la primera fila
  es la última ventana y las otras dos llevan predicciones.
- **Sin flecha de la serie a la fila en el final** (Javier, 2026-12-08: aparecía cuando
  todo estaba hecho, para volver a señalar los predictores, y no aportaba). Se quitan la
  llave bajo los días 8 a 10, la flecha que rodeaba el título y su etiqueta, "the last 3
  observed values". En su lugar, la ventana azul que ya estaba sobre esos tres días no
  se retira: queda hasta el final, con `lag_3`, `lag_2` y `lag_1` debajo, los mismos
  nombres que las columnas de la fila. No es un elemento nuevo y no añade texto.
- **Composición** (Javier, 2026-12-08: el fotograma final quedaba apretado, con el hueco
  de abajo a la izquierda sin usar): la fila nueva va a la izquierda, los modelos en el
  centro y la columna `y` bajo el último día de la serie; para que los nodos no se muevan
  entre los dos actos, la tabla de entrenamiento es estrecha (columnas de 62 y 82 px). Las
  filas de la tabla de entrenamiento son altas (38 px), de modo que la tabla mide lo que los tres
  modelos y el abanico de flechas sale de su centro.
- **Una pausa tras el entrenamiento** (Javier, 2026-12-08: el salto a la predicción era
  muy rápido y no daba tiempo a asentar lo visto): con los tres modelos entrenados, la
  tabla y los nodos quedan quietos 2,4 s antes de que cambie el rótulo (antes, 0,5 s). La
  animación supera los 45 s del criterio, y Javier lo acepta.
- **Menos texto en el final** (Javier, 2026-12-08: demasiado texto flotante, alguno
  redundante). Quedan dos: la nota del título, "the last 3 observed values", y la de la
  fila, "the same input for the 3 models". Se han quitado:
  - "the cost: 3 models to train instead of 1": repetía el rótulo que tiene encima. Se
    había añadido porque dos lecturas decían que nada dibujaba el coste; un texto tampoco
    lo dibuja.
  - "to the series", junto a la flecha que sube a la serie: la flecha basta.
  - La nota "whatever the date, lag_1 is Jan 10: the last observed day", añadida ese día
    porque las cinco lecturas tropezaron con que, en las filas de los días 12 y 13,
    `lag_1` = 27 no es el valor del día anterior. Con una sola fila sin fecha ya no se
    dibuja ese choque; si hace falta explicarlo, va en el texto de la página (sección 6).
- **Cada modelo se une a su día al presentarse**: el "?" de su día parpadea con él.
- **La cabecera de la tabla aparece al empezar el segundo rótulo**, que dice "each row":
  en el guion la tabla no existía hasta que llegaba la primera fila.
- **La transición entre los dos actos es más corta y las llamadas `.fit` se van con la
  tabla**: los nodos quedaban unos segundos junto a media pantalla vacía y con una
  llamada que ya no tocaba.
- **Tiempos**: el segundo rótulo dura 1,2 s más (17 palabras y la primera fila, que se
  forma valor a valor) y el final empieza medio segundo antes. La nota al pie de la tabla
  ("5 rows: ...") aparece en cuanto llega la última fila, con el rótulo que dice "5 rows"
  todavía en pantalla.

Las cinco lecturas se hicieron sobre la versión de tres filas. Dos de sus observaciones
dejan de aplicarse con la fila única: que en las filas de los días 12 y 13 `lag_1` = 27
no es "el día anterior" (lo señalaron las cinco) y que había que adivinar por qué las
tres filas eran idénticas (las dos últimas). Siguen en pie, sin cambiar:

- **Nada dibuja el coste**: lo dice solo el último rótulo.
- **Las predicciones son las de la recursiva** (30, 28, 32; decisión 4): quien compare las
  dos animaciones puede concluir que las dos estrategias dan siempre lo mismo, o
  preguntarse qué gana. El último lector de la página lo da como lo más grave.
- **Por qué es malo reutilizar predicciones** no lo dice esta animación (lo dice el
  séptimo rótulo de la recursiva, "later steps can inherit its error") ni el texto de la
  sección (sección 6). Quien la ve sin la recursiva no sabe qué se evita.
- **El horizonte fijo** no aparece (decisión 5), y la recursiva dice "as many days as
  needed": los lectores preguntan si se puede predecir un cuarto día.
- **La salida tiene varios nombres**: `y_step_1` a `y_step_3` al entrenar, `y` al predecir
  y "prediction" en los rótulos (sección 8).
- **`forecaster.predict()` no lleva `steps`**, y en la recursiva es `predict(steps=3)`: es
  la diferencia real entre las dos clases, pero no se explica.
- La barra naranja de `.predict` se rellena junto a "trained", como en las otras dos; el
  orden de los lags se invierte entre la serie y la tabla; los valores tapan un instante
  lo que cruzan al viajar; y el rótulo queda vacío un fotograma en cada cambio (es del
  motor).
- "No prediction is used as a lag" se sostiene en el texto y en que ninguna flecha vuelve
  a la fila: no hay nada que se mueva para enseñar una ausencia.

El primer lector de la página dice que la diferencia con la recursiva se ve solo con los
dos fotogramas finales (un modelo y un ciclo frente a tres carriles sin vuelta). Ninguna
de las cinco lecturas encontró números, fechas ni etiquetas equivocados. Las dos
lecturas sobre la versión corregida (2026-12-08, 90 fotogramas cada una; la de lector, a
937 píxeles de ancho) explican bien con sus palabras qué es la estrategia, en qué se
diferencia de la recursiva y qué cuesta; el rótulo que mejor se ve es el cuarto (la
columna resaltada con su `.fit`) y los que solo se entienden por el texto son la segunda
frase del sexto y el séptimo. De ellas salen el texto de `lag_1`, el del coste, "3 copies
of the same regressor" y el adelanto de la nota al pie (los dos primeros se quitaron
después, al aligerar el final). Tras los cambios de composición, la pausa, el recorte de
textos, el paso a una sola fila y el cambio de su nombre no ha habido otra lectura.

La revisión final (2026-12-08) fue una tercera lectura de un agente en busca de errores y
de malas interpretaciones, con los números de esta sección delante y 90 fotogramas, uno
cada medio segundo: tampoco encontró números, fechas, etiquetas ni llamadas equivocados,
ni texto cortado ni solapes que duren. De lo que señala se ha corregido una cosa: el marco
de la fila que se está formando saltaba a la fila siguiente antes de que llegara la
ventana, y ahora baja con ella. No se ha cambiado, además de lo que ya está en la lista
(dos observaciones sobre el bloque de tres filas y su leyenda ya no aplican):

- **Los rótulos**: propone "To train the 3 models, each row of the table holds..." en el
  segundo (21 palabras), "learns to predict a different target" en el cuarto y "never
  reuses predictions, but it must train one model for each day to predict" en el último.
  Se han dejado los que Javier valoró: son más cortos y el antecedente de "them" está en
  el rótulo anterior y en pantalla.
- **"step 1" a "step 3" no tienen cabecera** y recuerdan a los cuatro pasos numerados de
  arriba; es como en la recursiva.
- **Al subir a la serie, el 28 pasa un instante sobre la celda del 30**, y un fotograma
  suelto puede leerse como 28, 28, 32.
- Las flechas, al empezar a dibujarse, son un trazo corto que en un fotograma suelto
  parece una marca.

Capturas y vídeos, fuera del control de versiones: `tools/docs/animations_to_video/videos/`
(`direct-forecasting-light.mp4`, `direct-forecasting-dark.mp4` y la carpeta
`direct-forecasting-review/`, que incluye la página de prueba con las tres animaciones,
`page-mock-light.png`).

Para la página (sección 6): el párrafo que precede a la animación pone el ejemplo de 5
valores y 5 modelos; conviene que diga 3. La página no menciona "last window": conviene
una frase que una el título de la fila con `last_window` (Javier, 2026-12-08).

### 4.4 `exogenous-variables.html` (construida)

Título: "Exogenous variables". Pasos de la cabecera: Series, Training, Prediction, Result.
52,3 s con la pausa final y el fundido (Javier, 2026-12-08: no tiene que durar exactamente
45 s ni ser igual que las anteriores). Escenario de 1280 por 660. Javier aceptó el guion y
sus seis decisiones el 2026-12-08; la animación construida está pendiente de su revisión.

La idea que ordena la animación: en la tabla de entrenamiento, cada fila lleva la
temperatura del mismo día que su `y`; por eso, para predecir el día 11 hace falta la
temperatura del día 11, que todavía no ha ocurrido. La necesidad de los valores futuros
sale de la tabla, no se enuncia al principio.

Qué devuelve el código (comprobado el 2026-12-08 con las versiones de "Estado vigente",
`ForecasterRecursive(estimator=LinearRegression(), lags=3)` y
`fit(y=sales, exog=temp)` con los 10 días observados):

- `create_train_X_y` devuelve 7 filas con las columnas `lag_1`, `lag_2`, `lag_3` y `temp`,
  en ese orden. El índice es la fecha de `y`, y `temp` es la temperatura de esa misma
  fecha: la primera fila es el día 4, con 13, 15, 12, `temp` = 16 e `y` = 17.
- El modelo ajustado ya no es `y = lag_3 + 5`: los coeficientes son -0,03; 0,011 y 0,766
  para los lags y 0,422 para `temp`.
- `predict(steps=3, exog=...)` con los tres valores futuros (23, 21, 24) devuelve
  29,577603; 27,167868 y 31,597943. Se dibujan con un decimal: 29.6, 27.2 y 31.6.
- `create_predict_X` devuelve tres filas: (27; 23; 25; `temp` 23), (29,58; 27; 23; `temp`
  21) y (27,17; 29,58; 27; `temp` 24).
- Con solo dos valores futuros, `predict(steps=3)` lanza `ValueError` antes de predecir
  nada ("`exog` must have at least as many values as steps predicted, 3."), y
  `predict(steps=2)` devuelve 29,58 y 27,17. Sin `exog`, lanza `ValueError` ("Forecaster
  trained with exogenous variable/s. Same variable/s must be provided when predicting.").

| Tiempo | Qué se ve | Rótulo |
|---|---|---|
| 0 a 4,8 s | El panel con la cinta `sales` (10 días y tres "?"), titulado "Daily sales". A los 2,3 s se le une, debajo y alineada por fechas, la cinta `temp` (10 valores, en el color de las exógenas) y el título pasa a "Daily sales and temperature" | An exogenous variable is another series that can help to predict: here, the daily temperature. |
| 4,8 a 10,6 s | La ventana sobre los días 1 a 4, con sus etiquetas. Un segundo después, la cabecera de la tabla ("Training table", "built by forecaster.fit(y=sales, exog=temp)"; "features X" abarca los lags y `temp`). La primera fila recibe sus lags y su `y`, que aparecen en sus celdas uno cada 0,85 s; cada uno se resalta 1,2 s, a la vez en la ventana y en su cabecera. Un segundo de reposo | A training row: the 3 previous sales, called lags, and the value to predict, y. |
| 10,6 a 14,4 s | Un marco rodea la celda de `temp` del día 4, justo debajo de la `y`, y su valor (16) viaja despacio a la columna `temp`, que se resalta | The temperature is one more column: its value on the same day as y. |
| 14,4 a 19,4 s | La ventana y el marco de `temp` recorren juntos las cintas y la tabla se completa: en la segunda fila la temperatura todavía viaja, las demás aparecen enteras. Nota al pie: "7 rows, 4 features: 3 lags and temp" | The window slides: every row takes the temperature of its own day. |
| 19,4 a 23,9 s | Aparece el modelo; una flecha desde la tabla, `.fit(X, y)`, barra azul, "trained". Un segundo de reposo | Fit: the model learns to predict y from the lags and the temperature. |
| 23,9 a 30,8 s | La tabla se retira y el modelo se queda. La ventana va al final de la serie (25, 23, 27 y el "?" del día 11). Se forma "New rows" ("one per day to predict") con la fila del día 11: aparecen sus lags, uno cada 0,85 s y resaltado cada uno 1,2 s en la ventana y en su cabecera, y, en la columna `temp`, un "?" que late. En la cinta `temp`, bajo el día 11, un hueco con "?" y el marco. Dos segundos y medio de reposo | To predict Jan 11, the new row needs the temperature of Jan 11: a future value. |
| 30,8 a 38,9 s | En la cinta `temp` aparecen, una tras otra, las tres celdas futuras (23, 21, 24), con borde discontinuo y la etiqueta "future values, known in advance". El título de las filas se completa con la llamada: ", built by forecaster.predict(steps=3, exog=future_temp)". Medio segundo después, el 23 viaja a la fila y sustituye al "?". Tras un reposo de 0,7 s, el modelo predice (`.predict(X)`) 29.6, que sube a la serie; bajo su celda, la etiqueta "y" pasa a "prediction" hasta que la ventana se mueve, 1,2 s después | The future values of an exogenous variable must be known in advance: here, a weather forecast. |
| 38,9 a 45,8 s | Los días 12 y 13, deprisa: cada fila recibe sus lags (los que son predicciones, en naranja, con la leyenda "a previous prediction, used as a lag" bajo las filas) y su `temp` (21 y 24), que viaja desde la cinta; salen 27.2 y 31.6 | Every day to predict takes its own future temperature: Jan 12, then Jan 13. |
| 45,8 a 52,3 s | Fotograma final | An exogenous variable is one more column to train with, and its future values are needed to predict. |

Disposición: el panel de arriba tiene las dos cintas, una bajo otra y con las mismas
fechas, y entre ellas las etiquetas de la ventana (`lag_3`, `lag_2`, `lag_1`, `y`); bajo
la cinta `temp`, la etiqueta de su marco. Debajo, dos actos, como en la directa: en el
entrenamiento, la tabla a la izquierda (con columna de fecha, porque aquí la fecha es lo
que une `temp` con `y`) y el modelo en el centro; en la predicción, "New rows" a la
izquierda, el modelo en el mismo sitio y la columna `y` bajo el último día, como en la
recursiva.

Fotograma final (`still`, a los 51,0 s): la serie con las tres predicciones y su marco
("predictions"); debajo, las tres celdas futuras de `temp` con su marco y "future values,
known in advance"; las tres filas nuevas, con la columna `temp` (23, 21, 24) contorneada
en el mismo color y los lags que son predicciones en naranja, con su leyenda; el modelo;
la columna `y` (29.6, 27.2, 31.6); y dos flechas a la altura del modelo, de las filas al
modelo y del modelo a la columna `y`. Ninguna flecha sube al panel: el color, los valores
y las fechas unen las celdas futuras y las predicciones con sus columnas.

Las seis decisiones, aceptadas por Javier el 2026-12-08:

1. **Sin la línea de la serie**: dos cintas alineadas por fecha. La línea necesitaría dos
   escalas y el alto que ocupa la segunda cinta.
2. **Los valores futuros aparecen cuando la predicción los necesita**, no en la primera
   escena: así se ve por qué hacen falta.
3. **Sin escena de fallo.** `predict(steps=3)` con dos valores futuros lanza un error
   antes de predecir nada, así que no hay un tercer paso sin predicción que dibujar. El
   requisito se enseña en positivo (el "?" del día 11, que se resuelve cuando llegan los
   valores futuros) y el error queda para el texto de la guía, que ya tiene un aviso.
4. **La predicción es recursiva y de tres días**, con los días 12 y 13 deprisa y los lags
   que son predicciones en naranja.
5. **Las predicciones se dibujan con un decimal** (29.6, 27.2, 31.6): son el redondeo de
   lo que devuelve el código. Ningún rótulo dice que sean mejores que 30, 28 y 32.
6. **Se mantiene `temp`**, y el sexto rótulo dice de dónde salen sus valores futuros: "a
   weather forecast".

En qué se aparta del guion aceptado, y por qué:

- **El escenario mide 660 de alto**, no 680: cabe todo con el mismo aire que en las otras.
  Su incrustación lleva `--skf-ratio: 0.515625` (sección 5).
- **Solo viajan las temperaturas y las predicciones.** Los lags y la `y` aparecen en sus
  celdas con un destello: al viajar cruzaban la cinta `temp`, y en esta animación lo que
  hay que seguir con la vista es la temperatura. En la primera fila, cada lag se resalta
  a la vez en la ventana y en su cabecera, con la cadencia y la duración de la primera
  animación (uno cada 0,85 s, 1,2 s cada uno; añadido el 2026-12-09, a propuesta aceptada
  por Javier): sin los vuelos, nada unía `lag_1` con el valor más cercano a la `y`.
- **Las tres celdas futuras aparecen una tras otra**, no a la vez.
- **Una leyenda bajo las filas nuevas** explica los lags en naranja ("a previous
  prediction, used as a lag"): en la guía de exógenas la animación no tiene la recursiva
  encima.
- **Sin flecha de la columna `y` a la serie** en el fotograma final: acababa bajo las
  temperaturas y parecía señalarlas. Quedan las dos flechas del modelo.
- **Nueve rótulos, no ocho.** El segundo del guion ("In the training table, it adds one
  column: the temperature of the same day as y.") se parte en dos: uno para la fila, sus
  lags y su `y`, con el vocabulario de la primera animación ("called lags", "the value
  to predict"), y otro para la temperatura, que empieza cuando la imagen la enseña. Con
  uno solo, el rótulo hablaba de la temperatura tres segundos antes que la imagen y nadie
  decía qué es un lag a quien llega a la guía de exógenas sin ver las otras animaciones.
  Cuesta 3,2 s: el rótulo nuevo, de 15 palabras, está 5,8 s, lo que dura el resaltado
  de los lags.
- **Otros dos rótulos reescritos.** El séptimo dice "its own future temperature", no "its
  own future value": no decía de qué. El último decía "Exogenous variables: one more
  column to train with, and their future values to predict.", que podía leerse como "sus
  valores futuros, por predecir".
- **La ventana aparece antes que la cabecera de la tabla**, medio segundo: a la vez eran
  demasiadas piezas nuevas en un fotograma.
- **La llamada a `predict` entra en el título cuando llegan los valores futuros** que
  pasa, y medio segundo antes de que el 23 viaje, no desde el principio: antes daba la
  respuesta (`exog=future_temp`) seis segundos antes que la pregunta.
- **Un reposo de 0,7 s entre que el 23 sustituye al "?" y la primera predicción**: es el
  momento que resuelve la pregunta de la animación, y la predicción llegaba encima.

Lecturas: pasó seis, hechas por agentes que solo veían los fotogramas (uno cada medio
segundo). Sobre la primera versión, una "de usuario que no sabe de forecasting" (a 1280
píxeles) y una "de quien lee la página de introducción" (a 937, el ancho que tiene en la
página, con el texto de la sección delante); sobre la versión corregida, otra de cada
tipo; y, a petición de Javier, dos más "de quien se inicia en forecasting" (a 937, con
tres preguntas de control: qué lleva cada fila, por qué aparece el "?" y qué haría falta
para predecir 5 días), una antes y otra después de partir el segundo rótulo. Las seis
compararon las 7 filas de entrenamiento y las 3 filas nuevas con las cintas y no
encontraron ningún número, fecha ni etiqueta equivocados; las dos últimas respondieron
bien a las tres preguntas. De las cuatro primeras salen los cambios de la lista
anterior hasta el último rótulo; de la quinta, el rótulo de los lags, "future
temperature" y la llamada separada del vuelo del 23; de la sexta, dos ajustes de ritmo
(el rótulo de los lags pasa de 4,2 a 5 s y el reposo tras el 23), que no han pasado otra
lectura: se revisaron sus fotogramas. Tampoco la han pasado los cambios del 2026-12-09,
pedidos o aceptados por Javier: el modelo y las filas nuevas con el tamaño de los de la
recursiva (el modelo, más alto, quedaba con una banda vacía), el resaltado de los lags
en la primera fila de entrenamiento y en la del día 11, y la etiqueta "prediction".

Lo que las lecturas señalan y no se ha cambiado:

- **`temp` es colineal con los lags** en el ejemplo: lo comprobó con números la segunda
  lectura "de lector". Javier decidió el 2026-12-08 dejar el ejemplo como está (sección
  8).
- **Los números de `sales` y de `temp` se confunden**: tienen el mismo rango y coinciden
  dos días (el 2, 15 y 15; el 3, 13 y 13), y hay filas con un número repetido en un lag y
  en `temp` (día 6: 17; día 10: 22; día 11: 23). Solo el color y la columna dicen de
  dónde sale cada uno. Otra escala para `temp` lo evitaría (sección 8).
- **El fotograma final no enseña la mitad de su rótulo**: "one more column to train with"
  no tiene imagen, porque la tabla de entrenamiento se retira al predecir. Como póster de
  la sección solo cuenta la predicción.
- **"Known in advance" para un pronóstico del tiempo**: un pronóstico no se conoce con
  certeza, y el modelo se entrena con temperaturas observadas y predice con pronosticadas.
- **Los lags en naranja y su leyenda** hablan de la predicción recursiva y compiten con
  la columna `temp`; el octavo rótulo no los menciona. Las dos lecturas "de quien se
  inicia" lo vieron como una idea nueva que solo explica la leyenda.
- **La primera predicción ocurre bajo el séptimo rótulo**, que habla de los valores
  futuros.
- **El rótulo va por delante de la imagen** al empezar la predicción: dice que la fila
  nueva necesita la temperatura del día 11 tres segundos antes de que aparezca el "?".
  Funciona como anuncio, y el reposo sobre el "?" lo resuelve.
- **Los lags se leen al revés** en la serie (`lag_3`, `lag_2`, `lag_1`) y en la tabla
  (`lag_1`, `lag_2`, `lag_3`): 12, 15, 13 pasa a 13, 15, 12. Es lo que devuelve el código
  y lo explica la primera animación; aquí lo enseña el resaltado de la primera fila. El
  orden de las columnas no se cambia (sección 8).
- **Las llamadas del título**, en gris, casi no se leen en un solo pase, y `forecaster` y
  `exog` no se presentan. Una lectura propone colorear `exog=temp` como la cinta `temp`.
- **Por qué 10 días dan 7 filas** no se dice (lo dice la primera animación).
- **Dos formas de cada llamada** a la vista: `forecaster.fit(y=sales, exog=temp)` en el
  título de la tabla y `.fit(X, y)` en el modelo, y lo mismo con `predict`.
- **Nada enseña que la exógena mejore la predicción**; el texto de la página dice "can
  enhance the accuracy".
- **Textos pequeños** al ancho de la página: la nota al pie de la tabla, las fechas de
  las filas y "predicts the next day", como en las otras animaciones.

## 5. Construcción

- **Motor**: `docs/animations/skf-anim.js`, sin cambios. Cada animación es una página HTML
  con `SkfAnim.run({title, desc, total, height, still, render})` y `SkfAnim.header` para
  los rótulos y los pasos; las de multiseries son el modelo.
- **Módulo común** `docs/animations/skf-lags.js` (`window.SkfLags`), que se carga después
  del motor. Solo dibuja; los tiempos los decide cada animación. Expone:
  - `example` y `trainRows(y, lags, steps)`: la serie, la exógena y las predicciones de la
    sección 3, y las filas de la tabla (con `steps=3`, las 5 filas del directo con
    `y_step_1` a `y_step_3`).
  - `panel`: el panel redondeado con título, subtítulo (`sub`), textos tras el subtítulo
    (`more`, por ejemplo "+ 3 predicted") y nota, como los de las series de las otras
    animaciones. Título, subtítulo y `more` son tramos de un mismo texto, que coloca el
    navegador: colocarlos midiendo su anchura fallaba en el modo de exportación (capturas
    y vídeo) cuando el texto se medía antes de cargar la fuente.
  - `tape`: la cinta. Celdas observadas, predichas, por predecir ("?"), futuras conocidas y
    futuras sin valor; papel `series` o `exog` (segunda cinta); ventana con los lags y uno
    o varios objetivos, que se desliza con posiciones fraccionarias, cuyas dos partes
    pueden aparecer por separado y que puede resaltar un lag; `frame` y `tag` para marcar
    celdas sueltas. Los marcos contiguos de la ventana (lags y objetivo, o dos objetivos)
    estrechan su margen en la junta (`padL`, `padR` de `frame`) para no solaparse: el
    margen normal, 5 px, no cabe dos veces en los 6 px que separan dos celdas.
  - `chart`: la serie como línea, alineada con las celdas de una cinta.
  - `table`: la tabla, con columnas de tipo índice, lag, exógena u objetivo (y color propio
    por columna), que pueden aparecer una a una; filas y celdas se dibujan por separado;
    título con nota (`title`), nota al pie (`foot`), llaves sobre grupos de columnas
    (`group`), resaltado de una cabecera (`headerMark`) y tinte de una celda con el color
    de otro papel (`mark`: un lag que es una predicción).
  - `model`: el nodo del modelo, con la llamada (`.fit(X, y)`), el estado ("training",
    "trained") y la barra de progreso; con `compact`, un nodo de dos líneas y 58 px de
    alto (título y llamada; qué predice y estado), para los tres de la directa.
  - `chip`, `fly`, `landed` y `flash`: los valores que viajan entre las piezas. Un valor
    sale con el tamaño de la celda que copia y llega con el de la tabla, y su trayectoria
    puede curvarse en vertical (`arc`) o hacia un lado (`arcX`).
  - `arrow`, `arrowV` y `elbow`: las flechas que unen las piezas (tangentes horizontales,
    tangentes verticales y en codo: baja y llega de lado, la que une la llave de la serie
    con las columnas de lags en la recursiva). Las tres dibujan la línea y la punta como
    una sola forma: la línea acaba dentro de la punta y las dos van en un grupo con la
    opacidad de la flecha. `arrow` tiene los argumentos de `SkfAnim.arrow`, la del motor,
    que las cuatro animaciones no usan: en ella la línea llega hasta la punta y, en una
    flecha translúcida, se veía a través del triángulo y asomaba por delante (Javier,
    2026-12-08). El motor no se ha tocado.
  - El contorno en escalera es de la página de la recursiva: no está en el módulo. La
    de exógenas no lo cambió: solo dibuja por su cuenta el título de "New rows", un texto
    de tres tramos (como el de `panel`) cuyo último tramo, la llamada a `predict`, aparece
    más tarde.

  Un prototipo desechable, fuera del repositorio, dibujó con él un fotograma de cada una
  de las otras tres animaciones sin añadir código de dibujo (2026-12-07, repetido tras los
  cambios del módulo).
- **Incrustación**, igual en Markdown y en cuadernos:
  `<div class="skf-anim-embed"><iframe src="../animations/<nombre>.html" title="Animation: ..." loading="lazy" allowfullscreen></iframe></div>`.
  La recursiva, con su escenario de 560 de alto, añade `style="--skf-ratio: 0.4375"` al
  `div`, y la de exógenas, con 660, `style="--skf-ratio: 0.515625"`.
- **Comprobación**: verlas en claro y en oscuro y a 390 píxeles de ancho, y exportarlas con
  `tools/docs/animations_to_video` para repasarlas fotograma a fotograma. Las capturas se
  sacan con el Chrome y el `puppeteer-core` de esa herramienta, abriendo la página con
  `?t=<segundos>&theme=light|dark`; en el entorno local no hay Playwright.

## 6. Cambios en las páginas (hechos el 2026-12-09)

| Página | Cambio |
|---|---|
| `introduction-forecasting/introduction-forecasting.md` | "Machine learning for forecasting": `training-matrix.html` en lugar del GIF de 2021 y del diagrama de entrenamiento, tras el párrafo del entrenamiento, que ahora dice "this matrix, or training table" (la palabra de la animación) y acaba con cómo se predice el siguiente valor. "Single-step forecasting" ya no es sección. "Multi-step forecasting": tabla de tres filas "Recursive" frente a "Direct" (modelos que se entrenan, predicciones usadas como lags, coste; la celda del coste de la directa, "the number of models grows with the number of steps", es de Javier, 2026-12-09). Secciones recursiva y directa: una animación cada una y el párrafo reescrito. "Exogenous variables": `exogenous-variables.html` |
| `user_guides/autoregressive-forecaster.ipynb` | `recursive-forecasting.html` en lugar del diagrama y del GIF; `training-matrix.html` en lugar de la matriz con exógenas. El texto no cambia |
| `user_guides/direct-multi-step-forecasting.ipynb` | `direct-forecasting.html` en lugar del diagrama, del GIF y del diagrama de matrices; la frase de las matrices dice que los modelos comparten los lags y cada uno tiene su objetivo, y enlaza a `faq/how-forecasters-create-training-matrices.html#forecasterdirect` |
| `user_guides/exogenous-variables.ipynb` | `exogenous-variables.html` en lugar del PNG de 2021 |
| `quick-start/forecaster-parameters.md` | `training-matrix.html` en el apartado de lags, antes del enlace a la introducción |

Decidido por Javier el 2026-12-09, sobre cuatro propuestas:

- **La tabla "Recursive" frente a "Direct"** se pone, en la entrada de "Multi-step
  forecasting", antes de las dos subsecciones: dice en qué fijarse en las dos animaciones.
- **El encabezado "Exogenous variables (features)" pasa a "Exogenous variables"**, con el
  mismo id (`#exogenous-variables-features`): la animación llama "features X" a todas las
  columnas, lags incluidos. Ese id es una de las seis anclas con impresiones de
  DOC-intro-forecasting-review, la menor (46 en 6 meses, ninguna en `latest`, sin clics),
  y aquella revisión no tocó el texto de esos encabezados: esto no se dijo al proponer el
  cambio. La guía de usuario conserva su título, "Exogenous variables (features)".
- **"Single-step forecasting" deja de ser sección**: predecir un paso es el final de la
  primera animación, y su ancla (`#single-step-forecasting`) no tiene enlaces entrantes ni
  impresiones. Los demás ids de encabezado de la página no cambian.
- **El párrafo de la recursiva se reescribe**: parte del modelo que predice un valor, dice
  que es un solo modelo aplicado una vez por paso, que cada predicción se usa como lag,
  que un error puede heredarse y que `ForecasterRecursive` lo automatiza. Conserva en
  negrita "recursive forecasting" y el nombre "recursive multi-step forecasting", los
  términos con clics.

Además, de las lecturas de las animaciones (secciones 4.2 a 4.4):

- **El párrafo de la directa** pone el ejemplo de 3 valores y 3 modelos (decía 5), nombra
  la última ventana ("the last window", el título de la fila de la animación) y dice que
  el número de pasos se fija al crear el forecaster.
- **Una frase tras la animación directa** avisa de que las dos estrategias dan las mismas
  predicciones con la serie de las animaciones, y de que con datos reales suelen diferir.
  Es lo que el último lector dio como más grave (sección 4.3).
- **Los `iframe`** llevan un `title` que describe la animación, y `--skf-ratio` de
  `0.4375` (recursiva) y `0.515625` (exógenas).

Corregido tras la revisión final (2026-12-09), en dos frases escritas ese mismo día:

- La frase tras la animación directa decía "With the short series of these animations":
  la causa de que las dos estrategias coincidan no es que la serie sea corta, sino que
  sigue un patrón exacto (cada valor es el de 3 días antes más 5). Ahora lo dice.
- En el párrafo de la recursiva, "the value of the first one, which is not yet known" se
  leía como la primera predicción, que sí se conoce. Ahora dice que lo que no se conoce
  es el valor real del primer paso, y que la predicción ocupa su lugar.

Aplicado tras la revisión final (Javier, 2026-12-09):

- **Qué es un forecaster**: una frase antes de la primera animación dice que es el objeto
  que envuelve al modelo de regresión, construye la tabla, lo entrena y construye las
  filas para predecir. Las animaciones usan la palabra (`built automatically by the
  forecaster`, `forecaster.predict(steps=3)`) y el texto no la definía hasta mucho
  después.
- **"Error accumulation"**: el párrafo de la recursiva nombra el término, la tabla dice
  "errors can accumulate from step to step" y "errors do not accumulate", y el párrafo de
  la directa, que los errores no se acumulan de un paso a otro. Search Console tiene unas
  800 impresiones en 6 meses de consultas con ese término, sin clics.
- **"Also called exogenous features"** en la primera frase de la sección de exógenas:
  "exogenous features" tiene 8 clics en 6 meses, en posición 2.
- **Los enlaces a las guías se ven**: los nombres de las clases del texto ya no son
  enlaces (parecían llevar a la referencia de la API) y cada sección acaba con una línea
  "**User guide:** título de la guía". En la tabla de forecasters los nombres siguen
  enlazando a su guía, y una frase lo dice. Javier pidió conservar los nombres de las
  clases y hacer visible el enlace; quitar el enlace del nombre es decisión de diseño de
  quien lo aplicó, por valorar.
- En `forecaster-parameters.md`, el ejemplo de "Estimator" pasa de `lags = None`, que
  lanzaba `ValueError`, a `lags = 5` (cambio de Javier).

Aplicado el 2026-12-09, a petición de Javier, con las vistas de Google Analytics de
`latest` (2026-01-01 a 2026-12-05) y los clics de Search Console de 6 meses:

- **La sección de backtesting de la introducción se reduce** de 120 a 65 líneas: quedan
  la definición, dos estrategias con su GIF (sin reentrenar y con reentrenamiento y
  ventana creciente), una lista de las otras cuatro (ventana fija, reentrenamiento
  intermitente, gap y fold stride) bajo el encabezado "Other strategies: rolling origin,
  intermittent refit, gap and fold stride", que conserva los términos con búsquedas, y
  "Which strategy should I use?" con las cuatro conclusiones y un enlace a la comparación
  de la guía, sin las dos tablas. La guía de backtesting tiene los seis GIF y las tablas,
  y es la página con más clics de búsqueda (155). Desaparecen cuatro ids de subsección
  (ninguno con impresiones ni enlaces entrantes); los dos ids fijados de la sección se
  conservan. DOC-intro-forecasting-review lo había descartado a falta de datos de
  scroll, que sigue sin haber: la razón ahora es que la página lleva cinco animaciones y
  que la permanencia media (125 s) no da para llegar al final.
- **Las páginas de la API enlazan a su guía** con una línea "User guide:" bajo el título:
  los nueve forecasters, `FoundationModel`, `stats`, `model_selection`,
  `feature_selection`, `drift_detection`, `metrics`, `plot` y `datasets`.
  `api/ForecasterRecursive` es la décima página más vista (623) y solo tenía la
  referencia. Sin enlace: `preprocessing`, `utils`, `exceptions` y `experimental`, que no
  tienen una guía única.
- **La portada enlaza a la introducción bajo los botones**: "New to forecasting? Start
  with the Introduction to forecasting". Ya la enlazaba la sección "Start here", al final
  de la página. No se añade un cuarto botón: la introducción es la tercera página más
  vista (1.919 vistas, el doble que el quick start, que sí tiene botón).
- **Enlazan a la introducción**: el quick start (903 vistas), el índice de guías (1.481)
  y las guías recursiva y directa (a la comparación de "Multi-step forecasting") y de
  exógenas (a "Machine learning for forecasting").

Con esto desaparecen 7 de las 23 imágenes sin `alt` de DOC-notebook-img-alt (las de las
guías recursiva, directa y de exógenas) y la de `forecaster-parameters.md`.

## 7. Lo que se borra (hecho el 2026-12-09)

Ocho de los nueve archivos de la sección 1, de `docs/img/` (todos menos
`diagram-direct-multi-step-forecasting.png`, ver más abajo). Solo los usaban las cinco páginas de la
sección 6 (comprobado el 2026-12-06 y otra vez el 2026-12-09, antes de borrar, buscando
cada nombre en los ficheros del repositorio).

También se quitan de la guía de backtesting y se borran sus tres diagramas PNG de 2021
y 2022 (`diagram-backtesting-no-refit.png`, `diagram-backtesting-refit.png` y
`diagram-backtesting-refit-fixed-train-size.png`), cada uno junto a un GIF que cuenta lo
mismo (Javier, 2026-12-09). Era lo que quedaba por decidir en
DOC-intro-forecasting-review. Solo los usaba esa guía, y en GitHub no aparece ningún
enlace externo a ellos.

Uso fuera del repositorio, buscando cada nombre en el código público de GitHub
(2026-12-09): el tutorial `probabl-ai/forecasting`
(`content/python_files/multiple_horizons_prediction.py`) enlaza
`https://skforecast.org/latest/img/diagram-direct-multi-step-forecasting.png`, que dejará
de existir al publicar la 0.28; `davidusb-geek/emhass` enlaza la imagen de la recursiva
en `/0.11.0/`, que no cambia. Por eso ese PNG (155 KB) sigue en `docs/img/`, sin que lo
use ninguna página (Javier, 2026-12-09): se borran ocho archivos, no nueve. Los enlaces desde otras webs no se han
buscado.

Costes aceptados: estas páginas se quedan sin imágenes indexables en este bloque (el
contenido de un `iframe` no cuenta como imagen, y no hay datos de búsqueda de imágenes), y
sin JavaScript no se ve nada, como ya ocurre en las otras cinco páginas con animaciones.

## 8. Preguntas abiertas

- **La cabecera de la columna de salida de la recursiva** es `y`, con la llave
  "prediction", como en la fila nueva de la primera animación; `predict()` devuelve una
  serie llamada `pred`. Propuesta, por valorar: dejar `y`, que es la palabra de los
  rótulos y de `.fit(X, y)`. La directa hace lo mismo, con la columna `date` a su lado.
- **El orden de las columnas de lags** es el del código, `lag_1`, `lag_2`, `lag_3`, en
  las cuatro animaciones (Javier, 2026-12-09). Se valoró dibujarlas como `lag_3`, `lag_2`,
  `lag_1`, para que la fila fuese una copia literal de la ventana: el espejo es lo que
  más repiten las lecturas. Se descartó porque ese orden no se puede obtener de skforecast
  (ordena los lags con `np.sort`), porque las páginas imprimen debajo `X_train` con el
  orden real, y porque en las lecturas el espejo costó una pausa pero ninguna respuesta
  equivocada. A cambio, las cuatro resaltan cada lag en la ventana y en su cabecera.
- **Diferencias entre las cuatro animaciones sin una razón**, de una comparación de sus
  elementos comunes (2026-12-09). Javier aceptó corregir tres, hechas ese día: el panel
  de la primera dice "10 days observed" y "+ 1 predicted", como los otros (decía "10
  days", a la derecha, y no contaba su predicción); en la de exógenas, los lags de la
  fila del día 11 se resaltan en la ventana y en su cabecera, con la cadencia común (ni
  viajaban ni se resaltaban; cuesta 0,9 s); y, también en ella, la celda que recibe la
  primera predicción muestra "prediction", como en la recursiva (cuesta 0,6 s de reposo
  para que se lea, no "nada", como se estimó al proponerlo). Quedan dos, que no se
  corrigen (Javier pidió aplicar solo las otras tres; la propuesta era dejarlas):
  1. La fila nueva de la primera no lleva las llaves "features X" y "prediction", que las
     otras tres ponen sobre sus filas de predicción: está junto a la tabla de
     entrenamiento, que lleva las suyas.
  2. Los pasos de la cabecera: "Predict" en la primera y "Prediction" en la directa y en
     la de exógenas; "Series" en la primera y en la de exógenas y "Starting point" en las
     otras dos. La primera tiene otra estructura: el ajuste es un paso propio.

  Con razón, y se dejan: la de exógenas no tiene la línea de la serie (dos cintas); el
  tamaño del modelo en la primera y en la directa (otra disposición); "trained once" y
  el contorno en escalera, solo en la recursiva (son su mensaje); las flechas del
  fotograma final (sección 4.4); la tabla de entrenamiento de la directa, sin fecha; las
  celdas más anchas de la primera (11 días, no 13); la nota de la tabla de entrenamiento
  (el argumento `lags=3` en la primera y en la directa, la llamada con `exog=` en la de
  exógenas); y la primera fila de entrenamiento de la directa, que resalta los tres
  objetivos, lo nuevo, mientras sus lags viajan deprisa. Sin efecto visible: el fundido
  final dura 0,8 s en la primera y 0,7 s en las otras, y el margen izquierdo de la tabla
  de entrenamiento es de 40 píxeles en la primera y de 44 en las otras.
- **De la revisión final, decidido por Javier el 2026-12-09**: se aplican tres propuestas
  (sección 6) y se descarta la cuarta: una frase tras la animación de exógenas que
  explicase por qué sus predicciones (29,6; 27,2; 31,6) difieren de las anteriores y que
  usa la estrategia recursiva. Su razón: en un diagrama de introducción importa ver la
  metodología, no el resultado.
- **Lo que la revisión final señala y sigue igual**:
  1. Las consultas de "one step ahead" (unas 250 impresiones y 3 clics en 6 meses) pueden
     llegar a la sección "Single-step forecasting", que ya no existe; la exportación no lo
     dice. El texto conserva "predict the next value (step)".
  2. La primera celda de código de las guías recursiva y directa usa `window_features`
     sin explicarlo, justo después de animaciones donde las "features" son solo lags.
- **Animación en el quick start**: propuesta de no ponerla, sin respuesta de Javier.
  Tiene 903 vistas, ningún clic de búsqueda (se llega desde la portada) y 64 s de
  permanencia media; promete código. Ya enlaza a la introducción.
- **Descartado por Javier el 2026-12-09**, de lo que se propuso aprovechar: una quinta
  animación de window features con el mismo módulo; un evento de Analytics que mida si
  las animaciones se ven (tocaría el motor); y reutilizar los vídeos exportados.
- **Adónde mandan al lector las páginas con más clics de búsqueda** pasa a
  DOC-search-landing-links, que se hace en otra rama junto con DOC-notebook-img-alt
  (Javier, 2026-12-09).
- **Aviso a `probabl-ai/forecasting`** de que su tutorial enlaza una imagen que ya no usa
  ninguna página (sección 7): lo envía Javier, con un borrador de issue que se le dio el
  2026-12-09. Mientras tanto el PNG restaurado lo mantiene funcionando.
- **El directo con exógenas** no aparece en ninguna animación (sus columnas son por paso).
  Se deja a la FAQ de matrices, salvo que se quiera una quinta escena.
- **La serie de ejemplo hace que el modelo sea `y = lag_3 + 5`** (sección 3). No se ve en
  ninguna animación, pero en la recursiva las predicciones entran como `lag_1` y `lag_2`
  con coeficiente 0, así que con este ejemplo un error no pasaría de un paso a otro dentro
  de los 3 días, y recursivo y directo dan lo mismo. Javier decidió el 2026-12-08 dejarla
  para la recursiva (las predicciones enteras se leen mejor). Queda por valorar si la
  directa, que da las mismas tres predicciones, necesita otra (propuesta: no; decisión 4
  de la sección 4.3).
- **El tamaño del texto en un teléfono**: a 390 píxeles de ancho el escenario de 1280 se
  reduce a un 30 %. Los números de la cinta quedan en unos 6 píxeles y los rótulos de la
  cabecera, que dibuja el motor, en unos 5, como en las demás animaciones; hay que usar la
  pantalla completa. Mejorarlo exige cambiar el motor, que queda fuera de este elemento.
- **El ejemplo de la animación de exógenas** se queda como está (Javier, 2026-12-08).
  Con la serie `sales` actual, que se ajusta de forma exacta con `y = lag_3 + 5`, ninguna
  exógena aporta información, y en las filas de entrenamiento `temp` es combinación lineal
  exacta de los lags (sección 3): el peso de `temp` sale de esa colinealidad y no de que
  la temperatura explique las ventas. Se dibuja lo que devuelve el código, las
  predicciones dependen de los valores futuros (con 20, 20, 20 serían 28,3; 26,8; 29,9;
  `Ridge(alpha=1e-6)` da lo mismo que `LinearRegression`) y nada en pantalla es falso.
  Se descartaron dos alternativas: cambiar un valor observado de `temp` para romper la
  colinealidad (el modelo vuelve a ser `y = lag_3 + 5`, con coeficiente 0 para `temp`, y
  las predicciones son 30, 28 y 32, las mismas que sin exógena) y otra serie `sales` solo
  para esta animación, en la que `temp` explique parte de las ventas (rompe la serie
  común y obliga a rehacer los números).
- **Otra escala para `temp`** (por ejemplo, con un decimal o en otro rango) evitaría que
  sus números se confundan con los de `sales` (sección 4.4). Cambia el ejemplo del módulo
  y los números, así que no encaja con dejar el ejemplo como está; por valorar.
