# FE-html-repr

Detalle de la fila FE-html-repr de [`dev/ROADMAP.md`](../ROADMAP.md) (sección 5).
La prioridad, lo que requiere y el orden están en la fila. Este fichero y la carpeta
`dev/html_repr_review/` se borran con la PR que cierre la fila.

## Estado vigente (2026-12-10)

- **Qué es**: mejorar la vista HTML de los objetos de skforecast (`_repr_html_`, la que
  muestra Jupyter o VS Code al evaluar un forecaster en una celda). Esa vista se inspiró
  en la de scikit-learn, que desde la 1.7 se ha convertido en un inspector: tablas de
  parámetros, atributos ajustados, features de salida, ayuda contextual y botones de
  copiar. La de skforecast sigue siendo una ficha de texto con secciones plegables.
- **Estado**: revisado y prototipado, sin implementar. La prioridad (P3), el orden de las
  propuestas y lo que se descarta son una propuesta, por valorar.
- **Propuestas, en este orden** (detalle en "Propuestas"):
  1. Mostrar el estimador con el diagrama de scikit-learn (`sklearn.utils.estimator_html_repr`,
     pública), con una alternativa propia para los estimadores no compatibles.
  2. Una sección "Training features (N)" con los nombres de las columnas de entrenamiento
     y un botón para copiarlas como lista de Python.
  3. Una etiqueta de estado ("Fitted" / "Not fitted") en la cabecera y los valores largos
     resumidos (lags, rango de entrenamiento).
  4. Un renderizador compartido para las 15 clases, que hoy escriben su HTML a mano. Es lo
     que permite aplicar 1 a 3 en todas sin multiplicar el código: hacerlo antes o a la vez.
  5. Descripciones emergentes (tooltips) de los campos, sacadas del docstring.
  6. Tema oscuro.
- **Medido** (2026-12-10, skforecast 0.28.0, scikit-learn 1.9.1, pandas 3.1.2, numpy 2.5.5,
  Python 3.12; solo con `ForecasterRecursive`): ver "Estado de skforecast" y "Prototipo".
  Se repite con los scripts de `dev/html_repr_review/` (ver su `README.md`).
- **Sin comprobar**:
  - El prototipo con scikit-learn 1.6 (el mínimo soportado), que no tiene tablas de
    parámetros: se espera que el diagrama salga más pobre, no que falle.
  - El aspecto del diagrama de scikit-learn incrustado con un tema oscuro real de
    JupyterLab o VS Code: scikit-learn detecta el tema y se pinta oscuro dentro de la
    tarjeta clara de skforecast.
  - Cómo se ve en GitHub y en la documentación (mkdocs-jupyter), que quitan los `<style>`
    o los `<script>`.
  - Los demás forecasters (multiserie, Direct, Stats, Foundation, RNN), los detectores de
    drift, `TimeSeriesFold` y `OneStepAheadFold`.

## Qué ha añadido scikit-learn

Leído en el código de las wheels publicadas (`sklearn/utils/_repr_html/`, y en la 1.6
`sklearn/utils/_estimator_html_repr.py`).

| Versión | Novedad |
|---|---|
| 1.6 y antes | Diagrama de pipelines y composiciones, icono de estado "Fitted" / "Not fitted" con su color, enlace "?" a la documentación del estimador, tema oscuro con `prefers-color-scheme` |
| 1.7 | Tabla de parámetros que resalta en naranja los que el usuario cambió (`user-set`) frente a los valores por defecto. Botón para copiar el nombre del parámetro con su prefijo dentro del pipeline (`standardscaler__with_mean`) |
| 1.8 | Al pasar el ratón por un parámetro sale su descripción, sacada del docstring numpydoc, con enlace a esa línea de la documentación (fragmento de texto `#:~:text=`). Detección del tema oscuro de JupyterLab y VS Code por JavaScript |
| 1.9 | Tabla de atributos ajustados (nombre, tipo y valor resumido; para arrays, dtype y forma). Bloque "N features" con las features de salida, como mucho 100, y botón para copiarlas como lista de Python |
| 1.10 | Accesibilidad: `details` y `summary` en lugar de casillas ocultas, navegación con teclado (las teclas no disparan atajos del notebook), etiquetas `aria` y botones de copiar accesibles |

Todo vive en la función pública `sklearn.utils.estimator_html_repr` y, por debajo, en el
módulo privado `sklearn.utils._repr_html`. La vista se desactiva con
`sklearn.set_config(display="text")`.

## Estado de skforecast

Lo que funciona y conviene conservar: secciones plegables con `details` (accesibles sin
más), la etiqueta CAT de las exógenas categóricas, los enlaces a la API y a la guía de
usuario, el escapado de todos los valores (`_escape_html`) y el peso, unos 6 KB por vista.
Sin `<style>`, en GitHub, se sigue leyendo bien.

Problemas, medidos con `repr_review.py`:

1. **Parámetros del estimador**: salen como un solo bloque con el diccionario entero de
   `get_params()` (20 parámetros en `HistGradientBoostingRegressor`), sin distinguir los
   que cambió el usuario. Un `Pipeline` queda como texto plano. `ForecasterStats` ya
   calcula los parámetros distintos del valor por defecto
   (`_get_non_default_estimator_params`).
2. **Las features de entrenamiento no aparecen**: con `lags=168` y 120 exógenas,
   `X_train_features_names_out_` tiene 288 nombres y ninguno sale en la vista.
3. **El estado ajustado solo se ve por el color** del fondo (naranja sin ajustar, azul
   ajustado), sin ninguna etiqueta. Es poco descubrible y no es accesible.
4. **Valores largos sin resumir**: el valor de "Lags" con `lags=168` ocupa 682
   caracteres, y el rango de entrenamiento sale como
   `[Timestamp('2020-01-01 00:00:00'), Timestamp('2020-07-18 00:00:00')]`.
5. **Código duplicado**: 15 clases escriben su `_repr_html_` a mano (unas 1.150 líneas en
   total: de 26 a 129 por clase) y 16 ficheros de tests las comprueban. Cada mejora hay
   que repetirla en todas.
6. **Colores fijos**: sin tema oscuro. Se lee bien (texto oscuro sobre fondo claro), pero
   con un tema oscuro aparece como una tarjeta clara.

Ficheros con `_repr_html_`: `recursive/` (`_forecaster_recursive.py`,
`_forecaster_recursive_multiseries.py`, `_forecaster_recursive_classifier.py`,
`_forecaster_stats.py`, `_forecaster_equivalent_date.py`), `direct/`
(`_forecaster_direct.py`, `_forecaster_direct_multivariate.py`),
`deep_learning/_forecaster_rnn.py`, `foundation/` (`_forecaster_foundation.py`,
`_foundation_model.py`), `drift_detection/` (`_range_drift.py`, `_population_drift.py`),
`experimental/_splitter.py`, `model_selection/_split.py` y
`preprocessing/_preprocessing.py`. Los estilos, en `get_style_repr_html` de
`utils/utils.py`; la preparación de los valores, en `_preprocess_repr` de
`base/_forecaster_base.py`; los estimadores de `ForecasterStats`, en
`_build_estimators_repr_html` de `base/_multi_estimator_mixin.py`.

## Prototipo

`repr_review.py` sustituye la sección "Estimator Parameters" de `ForecasterRecursive`
(ajustado, `lags=7`, una media móvil y una exógena) por
`estimator_html_repr(forecaster.estimator)` y añade un bloque "Training Features (N)".
`screenshots.js` hace las capturas.

| Estimador | HTML actual | Prototipo | Tiempo de generarlo |
|---|---|---|---|
| `Pipeline(StandardScaler, Ridge)` | 5,7 KB | 65 KB | 6 ms |
| `LGBMRegressor` | 5,9 KB | 43 KB | 3 ms |
| `XGBRegressor` | 6,6 KB | 77 KB | 16 ms |
| `CatBoostRegressor` | 5,3 KB | 31 KB | 1 ms |

- **Lo que se gana**: con LightGBM, XGBoost y los pipelines salen, sin código propio, los
  parámetros cambiados resaltados, los atributos ajustados (por ejemplo
  `feature_importances_`), los enlaces a la documentación y el botón de copiar. El nombre
  que copia es el formato de las claves de `param_grid` en las búsquedas de skforecast
  (`ridge__alpha` dentro de un pipeline).
- **Lo que hay que resolver**:
  - skforecast entrena el estimador con arrays de numpy, así que el bloque de features de
    scikit-learn (dentro de un pipeline, tras `StandardScaler`) muestra `x0` a `x8` en
    lugar de `lag_1`, `roll_mean_7`, `temp`. Hay que ocultarlo con CSS limitado al
    contenedor de skforecast y mostrar el bloque propio con los nombres reales.
  - CatBoost no es compatible con scikit-learn y sale como texto plano truncado: hace
    falta la alternativa propia (parámetros distintos del valor por defecto).
  - Cada vista pesa de 25 a 70 KB más (scikit-learn incluye su CSS y su JavaScript en cada
    vista). Pesa en los cuadernos con muchas salidas.
  - Respetar `sklearn.set_config(display="text")`: con ese valor, volver a la alternativa
    propia.

## Propuestas

1. **Estimador con el diagrama de scikit-learn** si el estimador tiene `get_params` y la
   configuración de scikit-learn es `display="diagram"`; si no, una lista con los
   parámetros distintos del valor por defecto. Valor alto; coste bajo si se hace en una
   función común. Para `ForecasterStats` (varios estimadores de statsmodels o propios) no
   aplica: se queda la alternativa.
2. **Sección "Training features (N)"** con lags, ventanas, calendario y exógenas (con la
   etiqueta CAT), como mucho 100, y un botón para copiar la lista. Sirve para
   `select_features`, para leer la importancia de las features y para depurar
   `create_train_X_y`. Solo con el forecaster ajustado.
3. **Etiqueta de estado y valores compactos**: "Fitted" / "Not fitted" junto al nombre de
   la clase, además del color; `Lags: 1–168 (168)` cuando los lags son consecutivos; el
   rango como `2020-01-01 → 2020-07-18 · 200 obs · D`.
4. **Renderizador compartido**: cada clase devuelve sus secciones como datos (título,
   abierta o no, filas) y una función común escribe el HTML con los estilos. Requisito
   práctico de 1 a 3.
5. **Descripciones emergentes** de los campos a partir del docstring numpydoc de la clase,
   como scikit-learn 1.8. Valor medio: el analizador de scikit-learn es privado
   (`sklearn.externals._numpydoc`), así que habría que escribir uno mínimo.
6. **Tema oscuro** con variables CSS, `prefers-color-scheme` y los atributos de tema de
   JupyterLab y VS Code. Prioridad baja.

Propuesta de descarte, por valorar: el diagrama de grafo para el propio forecaster (no es
una composición de estimadores; las secciones encajan mejor) y una opción de
configuración propia para desactivar la vista HTML (no hay demanda y skforecast no tiene
un sistema de configuración).
