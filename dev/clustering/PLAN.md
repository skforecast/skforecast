# Plan: módulo de clustering de series temporales (FEAT-clustering)

Fila del roadmap: **FEAT-clustering**. Decisiones: **D-CLUSTERING** (sección 5), todas
tomadas; D9 queda aplazada con la clase a la que afecta.

**Estado:** plan escrito el 2026-12-29 sobre `0.29.x` (`21e9f6c`), sin implementar. No hay
código en el paquete. Esta carpeta contiene el plan, los prototipos y los scripts de medida.
El objetivo y las decisiones de la sección 5 los ha fijado Joaquín. Quedan detalles para la
implementación, marcados en el texto como propuesta o por fijar.

## 1. Objetivo

Que los usuarios encuentren en skforecast las principales opciones de clustering de series
temporales, **solo las más utilizadas**, sin tener que cambiar a otra librería.

De ahí salen tres criterios:

- **Se elige por uso, no por novedad.** Un método entra si es de los más utilizados. DTW entra
  por eso, aunque en las medidas de forecasting no sea el mejor.
- **Mejorar el forecasting es un uso posible, no el requisito.** Entrenar un modelo por
  cluster ayuda con series heterogéneas y apenas cambia nada con las homogéneas (sección 8.1).
- **Las mismas entradas que el resto de skforecast**: formato ancho, largo o diccionario, y
  sin dependencias nuevas (numpy, scipy, scikit-learn y numba ya son obligatorias).

**Fuera de alcance:** el jerárquico y k-Shape como clases propias (posibles ampliaciones, sección
2.5), k-medoids, MSM y TWE, DBSCAN sobre las series (sobre características se
puede usar con `estimator`), deep learning, la cota LB_Keogh (ahorra poco, sección 8.3),
`MiniBatchKMeans` (no admite NaN y solo compensa con decenas de miles de series) y entrenar
automáticamente un forecaster por cluster.

## 2. Implementaciones

Dos clases públicas en `skforecast.clustering`: una agrupa por la forma de las series y otra por
sus características (separación decidida, D8). El diseño de las dos está cerrado:

| Clase | Qué compara | Opciones | Fase |
|---|---|---|---|
| `TimeSeriesKMeans` | La forma | `metric="euclidean"` (por defecto) o `"dtw"` (k-DBA) | 1 y 2 |
| `TimeSeriesFeatureClusterer` | El comportamiento, resumido en características | `estimator`: `KMeans` por defecto o cualquier método de clustering de scikit-learn | 1 |

| Si el usuario quiere... | Opción |
|---|---|
| Segmentar muchas series por su comportamiento, o un modelo por cluster | `TimeSeriesFeatureClusterer` |
| Agrupar por la forma, fecha a fecha | `TimeSeriesKMeans(metric="euclidean")` |
| Agrupar por la forma, con desfases locales pequeños | `metric="dtw"` |

### 2.1 `TimeSeriesKMeans`

**Diseño cerrado** (2026-12-29): decisiones D1, D2, D4, D6, D12, D13 y D14.

- **`euclidean`** (decidido): k-means propio en numpy, el mismo código con y sin NaN. Alinea
  las series por fecha, las normaliza y agrupa instante a instante.
  - **Distancia**: usa solo las fechas en las que la serie tiene dato.
  - **Centroide**: en cada fecha, la media de las series del grupo que tienen dato.
  - No elimina series ni fechas y no rellena nada. Sin NaN, y con los mismos centroides
    iniciales, da el mismo resultado que el `KMeans` de scikit-learn, que queda solo en los
    tests, como referencia.
  - Sin numba: con datos completos es más lento que numpy, y con NaN gana poco (sección 8.4).
  - Falta escribir la inicialización k-means++ que admita NaN.
- **`dtw`**: k-DBA, con funciones propias en numba. Alterna la asignación al centroide más
  cercano según DTW, con ventana, y el recálculo del centroide con DTW Barycenter Averaging.
- **NaN con `dtw`** (D4, decidido). DTW no compara fecha con fecha, así que no basta con saltarse
  las fechas sin dato, como en `euclidean`:
  - **Al principio o al final**: se recortan, sin límite ni aviso.
  - **Huecos de hasta `max_gap` observaciones**: se interpolan en línea recta.
    `metric_params={"max_gap": 7}` por defecto (sección 8.10).
  - **Huecos más largos**: la serie se queda sin grupo, con `-1` en `labels_`, y un aviso indica
    cuáles son. No impide agrupar las demás.
  - `predict` sigue las mismas reglas.
- **Ventana de `dtw`** (D13, decidido): `metric_params={"window": 7}` por defecto, en
  observaciones. Un punto se empareja con otros a 7 posiciones como mucho. `None` la quita. Las
  demás librerías no ponen ventana por defecto (sección 6.3); aquí sí, porque tarda unas 20 veces
  menos sin una pérdida clara de calidad (sección 8.11).
  - Con datos diarios, 7 permite emparejar un viernes con un sábado: si importa el día exacto
    del pico, la documentación recomienda `euclidean`.
- **Series de distinta longitud con `dtw`** (D14, decidido): comparar cada serie con el tramo del
  centroide de sus mismas fechas, más o menos la ventana.
  - Los dos tramos miden lo mismo, así que la ventana no hay que ampliarla ni inclinarla.
  - Es el mismo criterio que `euclidean`, que usa solo las fechas con dato.
  - Al recalcular el centroide, cada serie aporta solo en sus fechas. Una fecha a la que no llega
    ninguna serie del grupo conserva el valor anterior.
  - No sirve para alinear series por su arranque, como el lanzamiento de varios productos: el
    usuario tiene que darles antes un índice común.
- **Estructura**: un bucle común y dos piezas por métrica, cómo se mide la distancia y cómo
  se calcula el centroide. Una matriz de distancias entre series no sirve para k-means, porque
  no dice cómo calcular el centroide; esa opción encaja en un jerárquico
  (sección 2.5).
- **Normalización** (D6): por defecto, z-score de cada serie, para agrupar por forma y no por
  volumen. Se desactiva con `normalize=False`.
  - **Para qué**: series que ya vienen en una escala común elegida por el usuario (de 0 a 1, o
    porcentaje de la capacidad), o cuando se quiere que el nivel cuente.
  - Si ya tienen z-score no hace falta tocarlo: volver a aplicarlo no cambia nada.
  - Con `False` y series de distinto volumen, casi todas acaban en un grupo (hasta 182 de 200 en
    M5). Se explica en la documentación, sin aviso en el código.
  - No se admite un escalador de scikit-learn: quien quiera otra escala transforma antes las
    series y usa `normalize=False`.
  - `predict` hace lo mismo que `fit`, y los centroides quedan en la escala usada al agrupar.
- **Parámetros:** `n_clusters`, `metric`, `metric_params`, `normalize`, `n_init`, `max_iter`,
  `random_state`.
- **Atributos propios:** `cluster_centers_`, `inertia_`, `n_iter_`.

### 2.2 `TimeSeriesFeatureClusterer`

**Diseño cerrado** (2026-12-29): decisiones D3, D4, D8, D10, D11, D12 y D16.

Resume cada serie en una fila de características y agrupa las filas. Las características se
calculan en skforecast, con numpy y sin dependencias nuevas. La lista está decidida (D3) y sale
de la revisión de la sección 6.1 y de las medidas de la 8.7.

**Activas por defecto (11):**

| Característica | Qué mide |
|---|---|
| `trend_strength` | Peso de la tendencia frente al ruido, de 0 a 1 |
| `seasonal_strength` | Peso de la estacionalidad frente al ruido, de 0 a 1 |
| `linearity` | Sentido e intensidad de la tendencia: sube o baja |
| `curvature` | Si la tendencia se acelera o cambia de sentido |
| `entropy` | Lo difícil que es predecir la serie (entropía espectral), de 0 a 1 |
| `acf_1` | Parecido de cada valor con el anterior |
| `acf_diff1` | Lo mismo sobre los cambios entre valores consecutivos |
| `spikiness` | Presencia de picos aislados. 0 es sin picos |
| `cv2` | Variabilidad de los valores distintos de cero |
| `zeros` | Proporción de ceros. Equivale al ADI: ADI = 1 / (1 - `zeros`) |
| `seasonal_profile` | Perfil estacional medio: un valor por día de la semana, por hora... |

**Opcionales, desactivadas por defecto (6):**

| Característica | Para qué |
|---|---|
| `mean` | Agrupar también por volumen |
| `median` | Volumen, cuando hay valores extremos |
| `std` | Variabilidad en las unidades de la serie. Se ofrece en lugar de la varianza |
| `min` | Nivel mínimo, por ejemplo en temperatura o consumo; en ventas casi siempre es 0 |
| `max` | Capacidad o picos de demanda |
| `trailing_zeros` | Ceros seguidos al final: productos que han dejado de venderse |

- **Por qué las estadísticas básicas son opcionales**: los usuarios las esperan, pero dependen
  de la escala y miden sobre todo volumen. Activas por defecto, los grupos reflejarían el
  tamaño de las series. La documentación avisa de que, para agrupar por tamaño, suele bastar
  con `mean`.
- **Escala**: `features_` muestra los valores reales. En las estadísticas básicas y en
  `spikiness`, al agrupar se usa el logaritmo (con signo en las estadísticas básicas, para
  admitir valores negativos). En `spikiness`, el logaritmo de 0 no existe: propuesta, usar en su
  lugar el menor valor positivo del ajuste.
- `cv2` y `zeros` son los dos ejes de la clasificación de demanda más conocida (Syntetos y
  Boylan: suave, errática, intermitente e irregular). El coeficiente de variación total se
  deduce de ellas, así que no se incluye.
- **Descartadas**: autocorrelación estacional, `acf_10`, `stability`, `lumpiness`, curtosis,
  asimetría y valor extremo, por repetir otras de la lista; `flat_spots` y `crossing_points`,
  porque cambian mucho cuando faltan datos; parámetros de Holt-Winters, raíz unitaria, Hurst y
  ARCH, porque ajustan un modelo o un test por serie y son difíciles de explicar.
- **Cálculo**: ignora los NaN (ver "Tratamiento de los NaN"), sitúa cada dato del perfil según su
  fecha, estandariza las columnas y limita los valores extremos a 4 desviaciones.
- **`seasonal_profile`**: se normaliza la serie, se le resta la tendencia y se hace la media de
  cada posición del periodo (todos los lunes, todos los martes...). Da una columna por posición,
  en desviaciones típicas de la serie, donde 0 es su nivel habitual. `seasonal_strength` dice
  cuánta estacionalidad hay; el perfil, qué forma tiene.
- **Peso del perfil** (D11, decidido): como máximo, el mismo que las demás características
  juntas. El perfil es una sola característica, pero ocupa tantas columnas como el periodo, y
  sin límite dominaría con periodos largos (sección 8.9).
  - Con `p` columnas de perfil y `q` columnas del resto, si `p > q`, las columnas del perfil ya
    estandarizadas se multiplican por `sqrt(q / p)`. Se siguen usando todas.
  - Con la lista por defecto (`q` = 10), el perfil pasa de pesar el 55 % al 50 % con periodo 12,
    del 71 % al 50 % con 24 y del 84 % al 50 % con 52. Con 7 no cambia (41 %).
  - Si el usuario elige solo `seasonal_profile`, no hay nada que limitar.
  - Se aplica siempre, sin argumento, y se explica en la documentación.
- **Agrupación** (D10): la hace `estimator`, un método de clustering de scikit-learn, que recibe
  la tabla de características ya escalada.
  - `estimator=None` usa `KMeans(n_clusters, n_init=10, random_state)`. No es `KMeans()` en la
    firma porque scikit-learn usa por defecto 8 grupos y una sola inicialización, y con una los
    grupos cambian según la semilla (sección 8.6).
  - Se acepta cualquier objeto con `fit_predict`, también un `Pipeline` (por ejemplo, PCA y
    `KMeans`). Si no lo tiene, error claro.
  - Con `estimator`, el número de grupos y la semilla se configuran en él. Indicar también
    `n_clusters` da error. `random_state` se ignora, porque con un valor por defecto no se puede
    saber si lo ha escrito el usuario; la documentación lo dice. Sin `estimator`, `n_clusters`
    es obligatorio.
  - Se ajusta una copia, `estimator_`, y no se modifica el objeto del usuario.
  - Las series que el método deja sin grupo (etiqueta negativa en DBSCAN y HDBSCAN) la
    conservan, y `summary()` las muestra aparte.
- **Periodo estacional**: `seasonal_period=None` lo deduce de la frecuencia de las series
  (diaria 7, horaria 24, mensual 12). Si no se puede deducir, error claro que pide indicarlo.
- **Parámetros:** `n_clusters`, `estimator`, `seasonal_period`, `features`,
  `dropna_from_features`, `random_state`.
  `features=None` usa las activas por defecto; si no, una lista de nombres. `fit` y `predict`
  admiten además `extra_features` (D16).
- **Atributos propios:** `features_`, la tabla con una fila por serie, `estimator_` y
  `seasonal_period_`.
- **`predict`**: calcula las características, las escala con los valores del ajuste y llama al
  `predict` del estimador. Los que no lo tienen (jerárquico, DBSCAN, HDBSCAN, espectral) se
  ajustan con normalidad, pero `predict` da un error que lo explica.
- **Límites**: una sola estacionalidad. Con `seasonal_period=1` se omiten las columnas
  estacionales, no quedan en NaN.
- **Fuera de la primera versión**: pasar funciones propias en `features`. Una tabla ya calculada
  cubre ese uso y el de librerías como tsfresh, que calculan todas las características a la vez.

#### Características del usuario: `extra_features`

Decidido (D16). `fit(series, extra_features=None)` y `predict(series, extra_features=None)`
admiten una tabla ya calculada, con una fila por serie y una columna por característica. Sirve para
usar otras librerías, como tsfresh, y para añadir datos que no salen de la serie, como la
superficie de una tienda. Va en `fit` y no en el constructor porque depende de las series.

**Se añaden** a las que calcula skforecast, y `features` controla cuáles de estas entran:

| Qué se quiere | Cómo |
|---|---|
| Solo las de skforecast | `fit(series)` |
| Las 11 por defecto más las propias | `fit(series, extra_features=extra)` |
| Algunas de skforecast más las propias | `features=["trend_strength", "acf_1"]` y `extra_features=extra` |
| Solo las propias | `features=[]` y `extra_features=extra` |

```python
extra = tsfresh.extract_features(
    series_long, column_id="series_id", column_sort="datetime", column_value="value",
    default_fc_parameters=my_features,
)
clusterer = TimeSeriesFeatureClusterer(n_clusters=6, features=[])
clusterer.fit(series, extra_features=extra)
```

**Reglas:**

- `DataFrame` de pandas con los nombres de las series en el índice, sin repetir. Si falta alguna
  serie, error que dice cuáles. Se ordena por nombre de serie, no por posición.
- Solo columnas numéricas, sin valores infinitos y sin nombres repetidos con los de skforecast. Si
  no, error que dice qué columnas.
- Se estandarizan, se limitan a 4 desviaciones y aparecen en `features_` como las demás. No se les
  aplica el logaritmo.
- Los NaN siguen los pasos 4 a 6 del apartado siguiente; el valor fijo del paso 2 es solo para las de
  skforecast. Una columna con NaN en todas las series dejaría fuera a todas: error que dice cuál es.
- `predict` pide las mismas columnas que `fit`, porque skforecast no sabe recalcularlas. Si faltan,
  error claro.
- `features=[]` sin `extra_features` da error. Con `features=[]` no hace falta `seasonal_period`.
- `series` sigue siendo obligatorio: lo usan `labels_` y `summary()`.
- Para el peso del perfil (D11), cuentan como las demás características.

**La documentación avisa de que:**

- `extra_features` se suma a las de skforecast; para sustituirlas hace falta `features=[]`. Lleva
  un ejemplo, y `features_` muestra las columnas usadas.
- Cada columna cuenta igual, sin límite: con cientos de columnas de tsfresh, las de skforecast casi
  no influyen. Conviene elegir pocas.
- tsfresh no normaliza las series: características como la media o la suma agrupan por volumen.

tsfresh no pasa a ser dependencia, ni siquiera opcional. Comprobado con tsfresh 0.22.0, 8 series
sintéticas de 200 observaciones: la tabla que devuelve tiene el formato que pide `extra_features`
(series en el índice, columnas numéricas). Con todas sus características son 785 columnas, y una de
ellas es NaN en todas las series, el caso que da error.

**Uso avanzado: embeddings de un modelo fundacional.** La tabla puede ser el embedding de cada serie.
La guía de usuario incluye este ejemplo con Chronos-3:

```python
from chronos import BaseChronosPipeline

pipeline = BaseChronosPipeline.from_pretrained("amazon/chronos-3-small")
embeddings, _ = pipeline.embed(tensors)    # lista con un tensor por serie

# embed devuelve un vector por tramo de la serie; se usa solo el vector resumen [REG]
extra = pd.DataFrame(
    [e[0, -2].float().numpy() for e in embeddings], index=series_names
).add_prefix("emb_")

clusterer = TimeSeriesFeatureClusterer(n_clusters=6, features=[])
clusterer.fit(series, extra_features=extra)
```

- Las características de skforecast siguen siendo las de por defecto: los embeddings no agrupan
  mejor en general, no se pueden interpretar y requieren torch (sección 8.13).
- No se añade una opción propia para calcularlos: `extra_features` ya lo permite.
- Son 768 columnas: si se combinan con las de skforecast, conviene reducirlas antes, por ejemplo con
  PCA.

#### Tratamiento de los NaN en `TimeSeriesFeatureClusterer`

Decidido (D4). Hay que distinguir dos cosas: los NaN de las **series** (huecos, inicios o finales
distintos) y los NaN de la **tabla de características** (una característica que no se puede
calcular). Lo primero no lleva necesariamente a lo segundo, y lo segundo también ocurre en series
sin ningún NaN, por ejemplo si son constantes.

**Pasos, en este orden:**

1. **Calcular** cada característica con los valores que tiene la serie. No se interpola ni se
   rellena nada (medidas en la sección 8.8).
2. **Poner un valor fijo** donde no se pueda calcular pero haya uno con sentido (tabla
   siguiente). El resultado es `features_`.
3. **Dejar NaN** en `features_` donde no haya un valor con sentido.
4. **Quitar las filas con algún NaN**, si `dropna_from_features=True`, sobre una copia de la
   tabla. Se quitan filas (series) y no columnas: si no, una serie con pocos datos dejaría a
   todas sin esa característica.
5. **Escalar y agrupar** las filas que quedan. Las eliminadas no influyen ni en la escala ni en
   los grupos.
6. **Poner `-1` en `labels_`** a las series eliminadas, y avisar de cuáles son y de qué
   características faltan. Así `labels_` contiene siempre todas las series.

**Paso 2, valores fijos.** Salen de la propia serie; no es una imputación con datos de otras. La
regla general es que un cociente 0/0 vale 0.

| Característica | Cuándo no se puede calcular | Valor | Por qué |
|---|---|---|---|
| `trend_strength` | Serie constante, o sin tendencia ni ruido | 0 | No hay tendencia |
| `seasonal_strength` | Serie constante, o sin estacionalidad ni ruido | 0 | No hay estacionalidad |
| `linearity`, `curvature` | Serie constante | 0 | Ni sube ni baja |
| `acf_1` | Serie constante | 0 | No hay variación que comparar |
| `acf_diff1` | Cambios constantes: serie constante o recta perfecta | 0 | Igual que la anterior |
| `entropy` | Serie constante | 0 | Es totalmente predecible |
| `spikiness` | Sin ruido alrededor de la tendencia y la estacionalidad | 0 | No hay picos |
| `cv2` | Todo ceros: no hay valores distintos de cero | 0 | No hay variabilidad |
| `seasonal_profile` | Serie constante | 0 en todo el perfil | Está siempre en su nivel medio |
| `seasonal_profile` | Un punto sin ningún dato (cerrado los domingos) | 0 en ese punto, sin aviso | 0 es el nivel medio de la serie. Se explica en la documentación, porque es habitual |

`zeros` y las opcionales (`mean`, `median`, `std`, `min`, `max`, `trailing_zeros`) se pueden
calcular siempre que haya un dato. Una serie entera en NaN ya da error en
`check_preprocess_series`. Si hay series constantes, se avisa de cuáles son.

**Paso 3, casos que se quedan en NaN:**

| Característica | Cuándo |
|---|---|
| `seasonal_strength`, `seasonal_profile` | Menos de dos periodos completos de datos válidos |
| `trend_strength`, `spikiness` | Datos insuficientes para calcular la media móvil de la tendencia |
| `acf_1`, `acf_diff1` | Sin bastantes valores consecutivos, por ejemplo con dato un día sí y otro no |
| `cv2` | La media de los valores distintos de cero es 0 (posible con valores negativos) |

Los mínimos exactos de cada caso se fijan en la implementación.

**Paso 4, argumento `dropna_from_features`**, con un nombre coherente con el
`dropna_from_series` de los forecasters:

| Valor | Qué hace |
|---|---|
| `True` (por defecto) | Quita las series con algún NaN en la tabla y les asigna `-1` |
| `False` | Pasa la tabla con sus NaN a `estimator`. Sirve con los que los admiten (HDBSCAN) o con un `Pipeline` que los rellena |

- A diferencia de `dropna_from_series`, el valor por defecto es `True`: `KMeans` falla con un
  solo NaN.
- Con `False` y un estimador que no los admite, error propio: qué series tienen NaN y las dos
  salidas posibles (`True` u otro estimador).
- Si tras quitar filas no quedan series suficientes para formar los grupos, error claro.
- `predict` sigue los mismos pasos con las series nuevas.

```python
# Rellenar los NaN de la tabla en lugar de dejar series sin grupo
TimeSeriesFeatureClusterer(
    estimator            = make_pipeline(SimpleImputer(), KMeans(n_clusters=6)),
    dropna_from_features = False,
)
```

No se avisa por la proporción de NaN de una serie: es muy habitual y, mientras las
características se puedan calcular, la serie se agrupa como las demás.

El prototipo (`scripts/feats3.py`) no sigue estas reglas: a una serie constante le da fuerza 1, y
convierte en 0, sin avisar, todo lo que no se puede calcular. Los tests tienen que cubrir cada
fila de las tablas anteriores.

### 2.3 Lo común: clase base privada

| Elemento | Qué hace |
|---|---|
| `fit(series)` | Valida con `check_preprocess_series`, normaliza, agrupa y guarda `labels_`. `TimeSeriesFeatureClusterer` admite además `extra_features` (D16) |
| `predict(series)` | Asigna series nuevas a los clusters ya calculados |
| `labels_` | Serie de pandas: nombre de la serie y su cluster |
| `summary()` | Tamaño y rasgos de cada cluster. Incluye siempre media, mediana, desviación típica, mínimo y máximo en las unidades originales, aunque no se usen para agrupar |
| `silhouette` | Calidad de la partición, como orientación (no basta para elegir k, sección 8.1) |
| Gráfico | Series y centroide de cada cluster, con matplotlib opcional |

```python
from sklearn.cluster import HDBSCAN
from skforecast.clustering import (
    TimeSeriesFeatureClusterer,
    TimeSeriesKMeans,
)

clusterer = TimeSeriesFeatureClusterer(
    n_clusters      = 6,
    seasonal_period = None,      # se deduce de la frecuencia
    features        = None,      # las 11 por defecto, o una lista de nombres
    random_state    = 123,
)  # dropna_from_features=True por defecto
clusterer.fit(series_train)
clusterer.labels_
clusterer.features_
clusterer.summary()
clusterer.predict(new_series)

# Cualquier otro método de clustering de scikit-learn
TimeSeriesFeatureClusterer(estimator=HDBSCAN(min_cluster_size=10))

TimeSeriesKMeans(n_clusters=6, metric="euclidean", random_state=123)
TimeSeriesKMeans(n_clusters=6, metric="dtw", metric_params={"window": 14})
```

### 2.4 Reglas de comportamiento

| Caso | Regla |
|---|---|
| Longitudes distintas | Se admiten con `TimeSeriesFeatureClusterer`, `euclidean` (alineadas por fecha) y `dtw` (en las mismas fechas, D14) |
| NaN | `euclidean` y `TimeSeriesFeatureClusterer`: se ignoran, sin interpolar. `dtw`: se recortan los extremos y se interpolan los huecos cortos (D4) |
| Series con muy pocos datos | En `TimeSeriesFeatureClusterer`, sin aviso mientras se puedan calcular las características; si falta alguna, etiqueta `-1` (sección 2.2). En `TimeSeriesKMeans`, propuesta: aviso por debajo de un mínimo, por fijar |
| Series constantes o muy cortas, clusters de una sola serie | Aviso |
| Normalización | z-score por serie en `TimeSeriesKMeans`. Se puede desactivar (D6) |
| Ventana de DTW | 7 por defecto (D13), en observaciones y no en porcentaje: el 5 % de un año diario son 18 días |
| Semilla | `random_state=123` por defecto en las clases que usan azar (D12). La guía recomienda repetir el ajuste con otras semillas para ver si los grupos dependen de ella |
| Backtesting | La guía explica que se ajusta solo con train, para no filtrar información |

### 2.5 Posibles ampliaciones, fuera de la primera versión

`TimeSeriesHierarchical` y `TimeSeriesKShape` se quedan fuera (D5 y D15, decidido) y se añadirían
si los usuarios las piden: añadir una clase después es fácil; quitarla rompe el código de quien la
use.

**`TimeSeriesHierarchical`**: clustering aglomerativo con scipy sobre la forma de las series.

- **Por qué fuera**:
  - El método ya se puede usar sobre las características, con
    `TimeSeriesFeatureClusterer(estimator=AgglomerativeClustering(n_clusters=6))`. La guía de
    usuario incluye este ejemplo.
  - Con DTW predice peor que `TimeSeriesKMeans` en M4: entre -14 y -21 % con `complete`, frente a
    entre -35 y -39 % (sección 8.1). Con `euclidean` no se ha medido.
  - Tiempo y memoria crecen con el cuadrado del número de series (sección 8.3).
  - No define cómo clasificar series nuevas.
- **Qué se pierde**: el dendrograma sobre la forma de las series.
- **Si se retoma**: quedan por decidir la distancia con NaN y entre series sin fechas en común, si
  se acepta una matriz de distancias del usuario (D9) y si `predict` da error. `ward` supone
  distancias euclídeas: no vale con DTW, y con NaN deja de ser exacto. `average` junta casi todas
  las series en un grupo (sección 8.3).

**`TimeSeriesKShape`** (Paparrizos y Gravano, 2015): desliza cada serie entera sobre el centroide
hasta que mejor encaja y las compara así. Prototipo en `scripts/kshape.py`.

- **Por qué fuera**:
  - Ignora cuándo ocurre el patrón, que en forecasting suele ser lo importante: no distingue un
    pico semanal en viernes de otro en domingo (ARI 0,01, sección 8.2).
  - No es la mejor en ninguna columna de la tabla 8.1 y hay poca evidencia de uso (sección 7).
- **Qué se pierde**: agrupar series con la misma forma y desfases grandes. `dtw` lo cubre en parte,
  con una ventana mayor.
- **Si se retoma**: normaliza siempre, sin argumento `normalize`; queda por decidir qué hace con los
  NaN. Los tests se comparan con el código de sus autores, porque VLDB 2025 señala errores en el de
  tslearn.

## 3. Por qué una clase por algoritmo

Frente a una única clase con `method`:

- Los parámetros no se comparten: `metric`, `normalize` y `max_iter` son de `TimeSeriesKMeans`;
  `features`, `seasonal_period` y `estimator`, de `TimeSeriesFeatureClusterer`.
- Los atributos tampoco: centroides e inercia frente a la tabla de características.
- scikit-learn, aeon y tslearn separan por algoritmo, y skforecast separa por estrategia.
- Añadir otro algoritmo no toca las clases existentes.

Frente a una clase por combinación, serían varias clases casi iguales: la métrica es un
parámetro, y sus ajustes van en `metric_params`. Las características sí van aparte: no son una
distancia, necesitan `seasonal_period` y sus centroides no son series. Lo que se pierde,
cambiar de método con un texto, lo compensa la interfaz común.

## 4. Fases y ficheros

1. **Base y métodos sin DTW**: clase base, `TimeSeriesFeatureClusterer` y `TimeSeriesKMeans` con
   `euclidean`.
2. **DTW**: distancia con ventana y DBA; `metric="dtw"` en `TimeSeriesKMeans`.

```
skforecast/clustering/
    __init__.py
    _base.py               clase base privada
    _kmeans.py             TimeSeriesKMeans
    _feature_clusterer.py  TimeSeriesFeatureClusterer
    _features.py           cálculo de las características
    _distances.py          DTW y DBA en numba
    tests/
```

Importar `skforecast.clustering` no debe importar numba: se compila en el primer uso, como
hace `_lazy_njit` en `preprocessing`.

Cada fase incluye tests, docstrings, página de API, guía de usuario, fuentes de contexto
(`tools/ai/llms-base.txt` y skills) y nota de versión. Los tests numéricos comparan
el k-means propio con scikit-learn, y DTW y k-DBA con aeon, con valores de referencia guardados
para no añadir dependencias.

## 5. Decisiones (D-CLUSTERING)

| Nº | Pregunta | Decisión |
|---|---|---|
| D1 | Una clase por algoritmo o una única clase | **Decidido** (2026-12-29): una por algoritmo, con los nombres de la sección 2. `TimeSeriesKMeans` coincide con el de tslearn y aeon |
| D2 | Valor por defecto de `metric` | **Decidido** (2026-12-29): `"euclidean"`, como en tslearn, al ir las características en su propia clase (D8) |
| D3 | Qué características y de dónde sale el periodo estacional | **Decidido** (2026-12-29): la lista de la sección 2.2, 11 activas por defecto y 6 opcionales, calculadas en skforecast. `seasonal_period` es opcional: si no se indica, se deduce de la frecuencia (diaria 7, horaria 24, mensual 12) y se guarda en `seasonal_period_`; si no se puede, error claro |
| D4 | Tratamiento de los NaN | **Decidido para `euclidean`** (2026-12-29): k-means propio en numpy que los ignora. **Decidido para `TimeSeriesFeatureClusterer`** (2026-12-29): ignorarlos en el cálculo, valor fijo donde tenga sentido, y `dropna_from_features=True` para las series con características sin calcular, que reciben `-1` (sección 2.2). **Decidido para `dtw`** (2026-12-29): recortar inicios y finales, interpolar huecos de hasta `max_gap` observaciones y `-1` si son más largos (sección 2.1). |
| D5 | Si k-Shape entra en la primera versión | **Decidido** (2026-12-29): no. Queda como posible ampliación (sección 2.5) |
| D6 | Si se puede desactivar la normalización | **Decidido** (2026-12-29): sí, con `normalize=True` por defecto en `TimeSeriesKMeans` |
| D7 | Si el módulo sale como experimental | **Decidido** (2026-12-29): no. Sale como un módulo nuevo más, sin aviso de experimental. Los nombres y valores por defecto se revisan antes de publicar, porque cambiarlos después rompe código |
| D8 | Si las características van en una clase propia | **Decidido** (2026-12-29): sí, con el nombre `TimeSeriesFeatureClusterer`, coherente con `TimeSeriesKMeans` |
| D9 | Si `TimeSeriesHierarchical` acepta `metric="precomputed"`, con una matriz de distancias del usuario | Aplazada: la clase queda fuera de la primera versión (D15) |
| D10 | Si `TimeSeriesFeatureClusterer` acepta cualquier método de clustering de scikit-learn | **Decidido** (2026-12-29): sí, con el argumento `estimator`. Por defecto es `None`, que usa `KMeans` con `n_init=10` |
| D11 | Cuánto pesa el perfil estacional en `TimeSeriesFeatureClusterer` | **Decidido** (2026-12-29): como máximo, lo mismo que las demás características juntas. Sin límite, domina con periodos largos. En contra: en M4 semanal la predicción con un modelo por grupo empeora (sección 8.9) |
| D12 | Valor por defecto de `random_state` | **Decidido** (2026-12-29): `123` en `TimeSeriesKMeans` y `TimeSeriesFeatureClusterer`, como en casi todo skforecast. scikit-learn usa `None`, con el que los grupos y su numeración pueden cambiar en cada ejecución |
| D13 | Ventana de DTW por defecto | **Decidido** (2026-12-29): `window=7`, en observaciones; `None` la quita (secciones 6.3 y 8.11) |
| D14 | Cómo comparar con `dtw` series de distinta longitud | **Decidido** (2026-12-29): cada serie con el tramo del centroide de sus mismas fechas. Ampliar o inclinar la ventana, como otras librerías, cambia muchas series de grupo (sección 8.12) |
| D15 | Si `TimeSeriesHierarchical` entra en la primera versión | **Decidido** (2026-12-29): no. Queda como posible ampliación; mientras, `AgglomerativeClustering` se usa con `estimator` (sección 2.5) |
| D16 | Si `TimeSeriesFeatureClusterer` acepta características ya calculadas por el usuario | **Decidido** (2026-12-29): sí, con `extra_features` en `fit` y `predict`. Se añaden a las de skforecast; con `features=[]` se usan solo las del usuario (sección 2.2). Los embeddings de un modelo fundacional se pasan así, sin una opción propia (2027-01-01, sección 8.13) |

## 6. Bibliografía

Leídas las secciones de resultados de los artículos marcados con (R); del resto, solo el
resumen o extractos de búsqueda. No hay un ganador único: depende de cómo se evalúe.

**Recuperar grupos conocidos (archivo UCR):**

- Paparrizos et al., VLDB 2025 (R), <https://www.vldb.org/pvldb/vol18/p4380-paparrizos.pdf>:
  128 datasets. Ningún método supera significativamente a k-Shape. ARI medio: k-Shape 0,261;
  k-means euclídeo 0,215; k-DBA 0,202; k-means sobre catch22 0,141. En el jerárquico,
  `complete` supera a `average`. Señala errores graves en el k-Shape de tslearn.
- Holder et al. (R), <https://arxiv.org/pdf/2205.15181>: DTW no mejora a la distancia
  euclídea; recomienda MSM con k-medoids. VLDB 2025 lo contradice: como distancia, DTW gana a
  la euclídea.
- Holder et al. (R), <https://arxiv.org/pdf/2410.14269>: k-Shape empeora mucho al separar
  train y test; DBA queda entre los mejores.
- Javed et al., <https://arxiv.org/pdf/2004.09546>: solo el resumen.

**Mejorar el forecasting con un modelo por cluster:**

- Godahewa et al. (R), <https://arxiv.org/pdf/2012.15059>: 8 datasets y 3 modelos (24 casos).
  Mediana del cambio de sMAPE frente al modelo global, calculada aquí a partir de su tabla 4:
  un solo clustering por características, -0,3 % (mejora en 13 de 24); combinando varios
  valores de k, -2,9 % con características (20 de 24), -2,1 % con DTW (17 de 24) y -0,5 % con
  grupos aleatorios (16 de 24).
- Montero-Manso y Hyndman (R), <https://arxiv.org/pdf/2008.00444>: en M4, separar por
  frecuencia baja el MASE de 0,815 a 0,763 en la red; añadir características a un único
  modelo global da 0,760.
- Demanda de bicicletas Divvy (resumen), <https://arxiv.org/pdf/2509.08214>: un LightGBM
  global con identificador de estación gana a los modelos por cluster en casi todos los
  escenarios.

### 6.1 Qué características se usan

Leído el código de las cinco librerías (versiones de PyPI a 2026-12-29) y las tablas de
características de los artículos marcados con (R).

**Librerías:**

| Librería | Qué calcula | Por qué no usarla |
|---|---|---|
| tsfresh 0.22.0 | 85 funciones en su módulo de cálculo, entre públicas y auxiliares. Su modo mínimo son 10 estadísticos básicos | Añade statsmodels, stumpy, pywavelets y otras; difícil de interpretar |
| tsfeatures 0.4.5 (Nixtla) | Las de Hyndman: tendencia, estacionalidad, entropía, autocorrelaciones... | Sin versión nueva desde 2023; depende de arch, antropy y supersmoother |
| pycatch22 1.0.2 | 22, elegidas para clasificar series | Licencia GPLv3; skforecast es BSD-3 |
| tsfel 0.3.0 | 67, orientadas a sensores: audio, espectro, wavelets | Añade statsmodels y PyWavelets |
| Kats 0.2.0 (Meta) | Las de Hyndman, más detectores de cambios | Solo como referencia |

**Artículos:**

- Wang, Smith y Hyndman, 2006 (resumen), <https://doi.org/10.1007/s10618-005-0039-x>: origen
  del clustering por características. Nueve: tendencia, estacionalidad, periodicidad,
  correlación serial, asimetría, curtosis, no linealidad, autosimilitud y caos.
- Bandara et al. (R), <https://arxiv.org/pdf/1710.03222>: 18 características para entrenar un
  modelo por grupo.
- Godahewa et al. (R), <https://arxiv.org/pdf/2012.15059>: 15, casi las mismas, para k-means.
- GRATIS (R), <https://arxiv.org/pdf/1903.02787>: 26 grupos de características.
- FFORMPP (R), <https://arxiv.org/pdf/1908.11500>: 37, para elegir modelo de predicción.
- Li et al. (R), <https://arxiv.org/pdf/2204.08283>: nueve para demanda intermitente. Las más
  importantes son las de demanda reciente, como los ceros finales.
- Theodorou et al. (R), <https://arxiv.org/pdf/2103.02941>: de 836 características de tsfresh y
  tsfeatures (calculadas por día, semana y mes), 42 bastan para describir las series de M5.
- Marco para inventario de tiendas (R), <https://arxiv.org/pdf/2207.13923>: k-means con
  tendencia, estacionalidad, variabilidad e intermitencia, entre otras.
- Henderson y Fulcher (R), <https://arxiv.org/pdf/2110.10914>: mucha redundancia dentro de las
  librerías grandes; en tsfel, cuatro componentes explican el 90 % de la varianza de 390
  características.

**Cuántas fuentes incluyen cada una**, de 12: las cinco librerías y los siete artículos que dan
una lista (todos menos Theodorou y Henderson). Muchas vienen del mismo grupo (Hyndman), así que
no son votos independientes.

| Característica | Fuentes |
|---|---|
| Autocorrelación de orden 1 o equivalente | 10 |
| Fuerza de la tendencia, linealidad o pendiente, entropía espectral | 8 cada una |
| Fuerza de la estacionalidad | 7 |
| `spikiness` | 6 |
| `curvature` | 5 |
| Autocorrelación de la serie diferenciada, proporción de ceros o intermitencia | 4 cada una |
| Coeficiente de variación | 3 |

**Uso en GitHub** (ficheros Python que devuelve la búsqueda de código, orientativo): "ADI CV2
intermittent lumpy", 746; "tsfresh MinimalFCParameters", 562; "tsfresh KMeans", 105;
"seasonal_strength trend_strength kmeans", 64; "tsfel KMeans", 26; "pycatch22 KMeans", 11. Por
eso entran `cv2` y `zeros`, poco citadas en los artículos generales.

### 6.2 NaN y longitudes distintas en otras librerías

Leído el código de las versiones de PyPI a 2026-12-29 y probado en tslearn, aeon y la distancia
de dtaidistance. De dtwclust, solo la documentación.

| Librería | NaN en medio de la serie | Series de distinta longitud |
|---|---|---|
| tslearn 0.11.0, `euclidean` | Error | Error |
| tslearn 0.11.0, `dtw` | `fit_predict` devuelve `None`, sin aviso. Igual con NaN al principio | Sí: rellena con NaN al final y su DTW ignora solo esos |
| aeon 1.7.0, k-means | Error claro | Error claro; ofrece transformadores para igualarlas |
| sktime 1.3.0, k-means | Error, según su código | Error, según su código |
| dtaidistance 2.5.1 | La distancia sale NaN | Sí, en la distancia |
| dtwclust (R) | No los admite | Sí con DBA; recomienda igualarlas para ir más rápido |

No hay un criterio común que copiar para los huecos en medio: dejan que el usuario rellene antes.
Que las series empiecen en fechas distintas, lo más habitual en skforecast, falla en todas las
probadas si llega como NaN al principio.

### 6.3 Ventana de DTW en otras librerías

| Librería | Por defecto | Cómo se indica |
|---|---|---|
| tslearn 0.11.0 | Sin ventana | Observaciones (`sakoe_chiba_radius`) |
| aeon 1.7.0 | Sin ventana | Proporción de la serie; su ejemplo de k-means usa `0.2` |
| sktime 1.3.0 | Sin ventana | `window` |
| dtaidistance 2.5.1 | Sin ventana | Observaciones; le suma la diferencia de longitud entre las series |
| dtwclust (R) | Sin ventana | Observaciones; la inclina si las longitudes son distintas |

Las de Python, vistas en su código; dtwclust, en su documentación (el valor por defecto, en la de
la versión 1.3.0). Dau y otros (2018), "Optimizing dynamic time warping's window width for time
series data mining applications", muestran que una ventana mayor no siempre es mejor y que la
adecuada depende de los datos (consultado solo a través de un buscador).

## 7. Demanda

- Stack Exchange: "Dynamic Time Warping Clustering", 69.599 visitas; "How can I perform
  K-means clustering on time series data?", 41.809; "clustering based on curve shape?",
  30.127. También se pregunta por NaN y longitudes distintas.
- Descargas de PyPI en el último mes (pypistats): tsfresh 241.770, tslearn 201.268,
  skforecast 97.731, dtaidistance 83.872, aeon 53.801, kshape 616. Incluyen usos ajenos al
  clustering.
- skforecast: la búsqueda en GitHub no devuelve ningún issue que lo pida. Darts tiene uno
  abierto (#3140, "Efficient DTW and clustering"), sin reacciones.
- No se han encontrado datos fiables de adopción en la industria. Lo más cercano son
  revisiones de contadores eléctricos, que citan k-means y jerárquico (extractos).

## 8. Medidas propias

Entorno: 4 núcleos, Python 3.12.3, numpy 2.5.5, pandas 3.1.2, scikit-learn 1.10.0, numba
0.68.1, LightGBM 4.7.0. Los prototipos son propios y no están validados contra otra librería.

### 8.1 Forecasting

Un `ForecasterRecursiveMultiSeries` por cluster frente a uno global. Cambio del MASE medio
(negativo es mejor) en dos muestras de 200 series, k=6, clusters calculados solo con train:

| Partición | M4 horario | BDG2 (edificios) | Store sales |
|---|---|---|---|
| Características + KMeans | -43,8 / -42,7 % | -3,2 / -3,6 % | 0,0 / -0,2 % |
| k-DBA (DTW) | -35,3 / -39,2 % | -3,3 / -0,9 % | -0,1 / 0,0 % |
| KMeans euclídeo | -36,6 / -30,5 % | +1,0 / -1,6 % | +0,1 / -0,1 % |
| KMeans sobre el perfil estacional | -29,6 / -31,1 % | +0,5 / -5,2 % | +0,5 / -0,2 % |
| k-Shape | -29,9 / -22,8 % | -0,3 / -2,7 % | +0,2 / +0,3 % |
| DTW + k-medoids | -21,0 / -18,0 % | -1,2 / -2,1 % | +0,2 / +0,5 % |
| DTW + `complete` | -14,0 / -20,9 % | -1,7 / -1,2 % | +0,2 / -0,1 % |
| DTW + `average` | -1,3 / -5,3 % | -1,3 / +0,4 % | +0,1 / +0,3 % |
| Global más grande, sin clusters | -16,4 / -17,5 % | -0,1 / -4,1 % | +0,4 / +1,2 % |

Límites de esta tabla:

- M4 exagera el efecto: el modelo global parte de un MASE de 1,63 y un modelo por serie ya lo
  baja un 33,5 %. Sus series no comparten fechas y se alinearon con un índice artificial.
- En BDG2 la mejora es dudosa: en la primera muestra la mediana empeora un 2,2 %.
- DTW y k-Shape usan las últimas 364 observaciones; las características, todo train.
- La silueta no sirve para elegir k: en M4 vale 0,39 con k=3 y con k=6, y la mejora pasa del
  18,1 al 43,8 %.
- Pasar el cluster como exógena al modelo global da -6,5 % en M4 y -2,1 % en BDG2.

### 8.2 Datos sintéticos (ARI medio de 5 semillas)

| Caso | Euclídea | k-DBA, ventana 5 % | k-Shape | Características |
|---|---|---|---|---|
| Pico semanal en viernes, sábado o domingo | 1,00 | 0,69 | 0,01 | 1,00 |
| Evento puntual desplazado hasta 9 días | 0,14 | 0,61 | 0,89 | 0,99 |

DTW y k-Shape ignoran desfases que en datos con calendario son información. La guía de
usuario tiene que avisarlo.

### 8.3 Coste y forma de los clusters

- Matriz DTW, 365 observaciones, ventana del 5 %: 600 series en 2,5 s; 3.000, unos 63 s
  (extrapolado). Sin ventana, unas 10 veces más.
- k-DBA, 3.000 series y k=8: 3,7 s. Características de 10.000 series: 0,3 s, y su KMeans 2,7 s.
- k-Shape en numpy, 1.000 series de 365: 2,3 s con 10 iteraciones y una inicialización.
- Primera compilación de numba: 1,5 s la matriz y 5,6 s k-DBA; con `parallel=True`, 4,6 y
  16,4 s. Con la caché en disco, 0,3 y 0,9 s.
- LB_Keogh descarta entre el 0 y el 41 % de los cálculos y baja k-DBA de 3,7 a 2,7 s.
- 600 edificios en 4 clusters con DTW: `average` da 591, 6, 2 y 1; `complete`, 316, 168, 59
  y 57.

### 8.4 k-means que ignora los NaN: numpy, numba y scikit-learn

Series sintéticas de 1.000 observaciones, 8 clusters, una inicialización con los mismos
centroides de partida, mediana de 5 repeticiones. Los NaN son alrededor del 30 %: inicios
distintos y un 5 % de valores sueltos.

| Series | Datos | scikit-learn | numpy | numba |
|---|---|---|---|---|
| 500 | Completos | 0,010 s | 0,008 s | 0,012 s |
| 3.000 | Completos | 0,098 s | 0,129 s | 0,156 s |
| 10.000 | Completos | 0,199 s | 0,322 s | 0,494 s |
| 500 | Con NaN | No admite | 0,016 s | 0,011 s |
| 3.000 | Con NaN | No admite | 0,131 s | 0,105 s |
| 10.000 | Con NaN | No admite | 1,699 s | 1,537 s |

- Con datos completos, los tres dan los mismos grupos y centroides (diferencias de 1e-15).
- La primera llamada con numba tarda 1,9 s más, por la compilación.
- Las filas con y sin NaN no son comparables entre sí: cambia el número de iteraciones (84
  frente a 28 con 10.000 series).
- No incluye elegir los centroides iniciales. Con 10 inicializaciones, unas 10 veces más.

### 8.5 Qué características y con qué peso

Mismo método que la sección 8.1 (cambio del MASE medio, dos muestras de 200 series, k=6), pero
cada valor es la media de 3 semillas de k-means.

| Partición | M4 horario | BDG2 | M5 |
|---|---|---|---|
| Dos bloques, columnas por igual | -44,5 / -43,5 % | -2,4 / -2,8 % | +1,2 / +1,4 % |
| Dos bloques, pesos a mano | -43,6 / -42,7 % | -2,3 / -3,0 % | +1,3 / +1,1 % |
| Solo rasgos generales | -18,4 / -19,1 % | -4,5 / -3,2 % | +0,1 / +1,3 % |
| Solo perfil estacional | -29,8 / -30,9 % | -0,9 / -5,4 % | +1,7 / +0,7 % |
| KMeans euclídeo | -35,3 % / sin medir | -0,5 / -2,7 % | +0,7 / +1,7 % |
| Series sin normalizar | sin medir | +2,2 / -2,6 % | +0,8 / +0,1 % |
| Grupos aleatorios | sin medir | -0,4 % / sin medir | +1,1 % / sin medir |

"Sin medir": las pruebas se pararon antes de terminar. En M5 (demanda intermitente, 65 % de
ceros en la serie mediana) ningún clustering mejora al modelo global.

### 8.6 NaN y fechas de fin distintas

ARI entre los grupos con datos completos y los obtenidos al quitar datos, en M4 horario (414
series de 600 observaciones, k=6):

| Caso | `features` ignorando | `features` interpolando | `euclidean` ignorando | `euclidean` interpolando |
|---|---|---|---|---|
| 20 % de NaN sueltos | 0,97 | 0,98 | 0,98 | 0,99 |
| Hueco de 180 observaciones | 0,97 | 0,98 | 0,97 | 0,39 |
| Inicio distinto, hasta el 50 % | 0,97 | 0,58 | 0,94 | 0,29 |

- En BDG2 solo se midieron NaN sueltos y huecos de 60
  observaciones, sin diferencia clara entre los métodos.
- Series que acaban en fechas distintas, con `features`: 0,24 con el perfil por posición y
  0,98 con el perfil por fecha.
- Estabilidad entre semillas (ARI medio) con 1, 3 y 10 inicializaciones: 0,82, 0,90 y 1,00
  con `features`; 0,87, 0,97 y 0,99 con `euclidean`. Propuesta: `n_init=10`.

### 8.7 Elección de las características

23 candidatas en numpy, ignorando NaN (`scripts/feats3.py`).

- **Coste**: 2.500 series de 1.000 observaciones, unos 1,7 s las 23, con un núcleo. No sirve
  para descartar ninguna.
- **Redundancia** (Spearman medio en valor absoluto, M4, BDG2 y M5): ceros y ADI, 1,00; valor
  extremo y curtosis, 0,90; autocorrelación estacional y entropía, 0,89; `lumpiness` y
  `spikiness`, 0,85. Dentro de la lista elegida queda un par alto: `acf_1` y `trend_strength`,
  0,87.
- **Sensibilidad a los NaN** (Spearman entre la serie completa y la incompleta): `flat_spots`
  baja a -0,01 y 0,05 cuando las series empiezan más tarde, y `crossing_points` a 0,52 con un
  20 % de NaN sueltos. `linearity` y `curvature` también cambian si falta el inicio (0,40 a
  0,84), porque describen otro periodo.

Cambio del MASE medio, mismo método que la sección 8.5:

| Lista | M4 horario | BDG2 | M5 |
|---|---|---|---|
| Elegida: 10 y el perfil | -43,8 / -45,3 % | -3,2 / -4,2 % | -0,1 / -0,4 % |
| Prototipo anterior: 9 y el perfil | -44,5 / -43,2 % | -1,8 / -4,3 % | +0,4 / +1,4 % |
| Las 22 candidatas (sin ADI) y el perfil | -44,2 / -45,3 % | -2,8 / -3,3 % | +0,6 / +1,8 % |
| 10 de la bibliografía, sin perfil | -44,7 / -46,4 % | -1,2 / -3,4 % | +2,5 / +0,2 % |

- La lista elegida iguala o mejora un poco a las demás, pero las diferencias son pequeñas y
  están cerca del ruido entre semillas. No demuestra que sea la mejor posible.
- Más características no ayudan: las 22 no superan a las 10.
- El perfil no es imprescindible para predecir. Se mantiene porque distingue, por ejemplo, un
  pico en viernes de uno en domingo, algo que las demás no ven, y porque hace los grupos
  fáciles de explicar.

### 8.8 Lista definitiva de características con NaN

ARI entre los grupos con datos completos y los obtenidos al quitar datos, con las 11
características por defecto, columnas al mismo peso y k=6. Cada celda: ignorar / interpolar.

| Caso | M4 horario | BDG2 | M5 |
|---|---|---|---|
| 20 % de NaN sueltos | 0,99 / 0,99 | 0,61 / 0,65 | 0,54 / 0,57 |
| Hueco de 180 de 600 observaciones | 0,95 / 0,96 | 0,58 / 0,49 | 0,53 / 0,33 |
| Inicio más tarde, hasta el 25 % | 0,99 / 0,93 | 0,51 / 0,48 | 0,72 / 0,42 |
| Inicio más tarde, hasta el 50 % | 0,93 / 0,94 | 0,47 / 0,37 | 0,59 / 0,39 |
| Control: solo el último 75 %, sin NaN | 0,99 | 0,43 | 0,66 |

- Con NaN sueltos da casi igual. Con huecos largos o inicios distintos, ignorar es igual o
  mejor, sobre todo en M5: con tantos ceros, interpolar inventa ventas.
- En BDG2 y M5 los grupos no están bien separados: usar otro tramo de datos, sin ningún NaN, ya
  los cambia tanto como los NaN.

### 8.9 Peso del perfil estacional con periodos largos

"Mismo peso": todas las columnas estandarizadas por igual. "Peso limitado": el perfil pesa, como
máximo, lo mismo que las otras 10 juntas.

- **Con el mismo peso, el perfil domina**: el ARI entre usar todo y usar solo el perfil es de
  0,97 y 0,90 con periodo 168, y de 0,49 a 0,73 con periodo 52.
- **Sintético** (series con tendencia, sin ella y autocorreladas, la misma estacionalidad): con
  periodos 24, 52 y 168, el mismo peso da un ARI de 0,00; el peso limitado, 0,84, 0,81 y 0,63.
  Si solo cambia la posición del pico, los dos dan 1,00.

Cambio del MASE medio de un modelo por grupo frente al global (200 series por muestra, k=6, media
de 3 semillas):

| Datos | Mismo peso | Peso limitado |
|---|---|---|
| M4 horario, periodo 24 (2 muestras) | -44,3 / -41,5 % | -46,2 / -41,9 % |
| M4 horario, periodo 168 (2 muestras) | -16,8 / -14,5 % | -20,7 / -20,7 % |
| M4 semanal, periodo 52 (4 muestras) | De -7,0 a -9,9 % | De -6,7 a +14,4 % |
| Electricidad semanal, periodo 52 (2 muestras) | +6,8 / +6,9 % | +2,6 / +8,7 % |

En M4 semanal el peso limitado empeora en tres de las cuatro muestras y queda casi igual en la
otra. Con el mismo peso, entre el 52 y el 67 % de las series cae en un solo grupo, casi un
modelo global; con el límite los grupos son más equilibrados y cada modelo tiene menos datos.
La guía debe avisar de que, con datos semanales, un modelo por grupo puede predecir peor que
uno global.

### 8.10 Huecos que se pueden interpolar con DTW

Porcentaje de series que siguen en su grupo al interpolar un hueco de cada longitud. k-DBA con
k=6, 400 series de 364 observaciones, centroides fijos calculados con datos completos.

| Datos (periodo) | Ventana | 1 | 7 | 10 | 14 | 18 | 24 | 48 |
|---|---|---|---|---|---|---|---|---|
| BDG2 (7) | 3 | 100 | 100 | 99 | 98 | 98 | 97 | 91 |
| BDG2 (7) | 18 | 100 | 99 | 99 | 99 | 98 | 98 | 93 |
| M4 horario (24) | 3 | 100 | 100 | 99 | 98 | 96 | 95 | 91 |
| M4 horario (24) | 18 | 100 | 100 | 100 | 97 | 86 | 72 | 60 |
| M5 (7) | 3 | 99 | 97 | 96 | 95 | 94 | 91 | 78 |
| M5 (7) | 18 | 100 | 98 | 97 | 96 | 94 | 93 | 82 |

- **`max_gap=7`**: con un hueco de 7, al menos el 97 % sigue en su grupo en los seis casos. A
  partir de 18, M4 horario con ventana ancha cae rápido, porque la recta borra el ciclo diario.
- **No sirve como valor por defecto la ventana de DTW**, que era la idea inicial: con ventana 18,
  M4 horario baja al 86 % con huecos de esa longitud.
- **Con varios huecos cuenta más el total que falta que su longitud**: en M5, con un 25 % de NaN,
  sigue en su grupo el 82-83 % con huecos de 1 y el 77-79 % con huecos de 7.
- No se ha medido con datos mensuales ni semanales. Con datos mensuales, 7 es más de medio año y
  puede convenir bajarlo; la documentación lo indica.

### 8.11 Ventana de DTW por defecto

Cambio del MASE medio de un modelo por grupo frente a uno global, con k-DBA y k=6, en dos
muestras de 200 series y con la media de 3 semillas. Usa las últimas 364 observaciones de train.

| Ventana | M4 horario | BDG2 | M5 |
|---|---|---|---|
| `euclidean` | -31,1 / -32,6 % | -2,3 / -2,3 % | +1,7 / +2,2 % |
| 1 | -28,0 / -22,6 % | +0,1 / -2,2 % | +1,4 / +1,7 % |
| 3 | -29,7 / -24,3 % | +0,6 / -1,2 % | +1,8 / +1,7 % |
| **7** | -34,5 / -39,2 % | -0,6 / -2,5 % | +1,5 / +1,7 % |
| 14 | -31,2 / -37,5 % | -1,7 / -2,5 % | +2,0 / +2,0 % |
| 28 | -32,5 / -38,1 % | -1,3 / -2,9 % | +1,7 / +2,5 % |
| Sin ventana | -32,4 / -37,8 % | -1,8 / -2,0 % | +2,1 / +4,1 % |

ARI medio de 5 semillas con datos sintéticos (120 series, 182 observaciones, 3 grupos):

| Caso | `euclidean` | 1 | 3 | 7 | 14 | 28 | Sin ventana |
|---|---|---|---|---|---|---|---|
| Pico semanal en viernes, sábado o domingo | 1,00 | 0,93 | 0,72 | 0,70 | 0,69 | 0,69 | 0,69 |
| Evento desplazado hasta 3 días | 0,45 | 0,53 | 0,68 | 1,00 | 1,00 | 1,00 | 1,00 |
| Evento desplazado hasta 9 días | 0,14 | 0,16 | 0,19 | 0,42 | 1,00 | 1,00 | 1,00 |
| Evento desplazado hasta 20 días | 0,00 | 0,01 | 0,01 | 0,04 | 0,30 | 0,77 | 0,74 |

Tiempo de k-DBA con 1.000 series de 364 observaciones, 10 iteraciones, 4 núcleos y sin contar la
compilación: 0,23 s con ventana 1; 0,28 con 3; 0,40 con 7; 0,53 con 14; 1,04 con 28, y 7,81 sin
ventana.

- **Por qué 7**: en M4 horario es la mejor en las dos muestras. En BDG2 y M5 las diferencias entre
  ventanas son del orden de la variación entre semillas.
- Para eventos desplazados más de una semana hace falta una ventana mayor, que el usuario elige.
- Desde una ventana de 3 se pierde parte de la diferencia entre días de la semana; `euclidean`
  la conserva.
- Una ventana de 7 no significa lo mismo con datos horarios que mensuales. No se ha medido con
  datos semanales ni mensuales.

### 8.12 DTW con series que empiezan en fechas distintas

Se quita a cada serie un tramo inicial al azar, de hasta el porcentaje indicado, y se comparan tres
formas de aplicar la ventana: **ampliarla** con la diferencia de longitud, **inclinarla** para que
siga la diagonal, o comparar solo **las mismas fechas**. Las dos primeras comparan la serie con el
centroide entero.

ARI con los grupos verdaderos, 4 grupos sintéticos de 40 series diarias, media de 4 semillas:

| Tramo que falta | Ventana | Ampliar | Inclinar | Mismas fechas |
|---|---|---|---|---|
| Hasta el 25 % | 3 | 0,50 | 0,36 | 1,00 |
| Hasta el 50 % | 3 | 0,35 | 0,36 | 1,00 |
| Hasta el 25 % | 7 | 0,49 | 0,39 | 0,69 |
| Hasta el 50 % | 7 | 0,29 | 0,32 | 0,66 |

Sin recortar nada, los tres dan 1,00 con ventana 3 y 0,63 con 7.

Porcentaje de series reales que siguen en su grupo, con centroides fijos calculados con las series
completas, 200 series y ventana 7:

| Datos | Tramo que falta | Ampliar | Inclinar | Mismas fechas |
|---|---|---|---|---|
| M4 horario | Hasta el 10 % | 60 | 57 | 98 |
| M4 horario | Hasta el 50 % | 32 | 22 | 92 |
| BDG2 | Hasta el 10 % | 93 | 92 | 100 |
| BDG2 | Hasta el 50 % | 57 | 54 | 88 |
| M5 | Hasta el 10 % | 75 | 81 | 100 |
| M5 | Hasta el 50 % | 40 | 52 | 87 |

- Comparar las mismas fechas es lo mejor en todas las filas de las dos tablas.
- La segunda tabla favorece algo a las mismas fechas, porque la referencia se calcula con las
  series alineadas por fecha. La primera no: compara con los grupos verdaderos.
- Al repetir el ajuste completo, los grupos cambian más. En M5, con hasta el 50 % recortado y
  ventana 7, el ARI con los grupos originales es 0,32, frente a 0,17 y 0,22 de las otras dos.

### 8.13 Embeddings de Chronos-3 como características

Medido el 2027-01-01 con `amazon/chronos-3-small` y chronos-forecasting 3.0.0, en CPU. `embed`
devuelve un vector de 768 valores por cada tramo de 16 observaciones, más el vector resumen [REG].
Se prueban dos formas de tener uno por serie: la media de los tramos y [REG].

Cambio del MASE medio de un modelo por grupo frente a uno global, con `KMeans` y k=6, en dos
muestras de 200 series y con la media de 3 semillas:

| Tabla que se agrupa | M4 horario | BDG2 | M5 |
|---|---|---|---|
| Características de skforecast | -44,8 / -45,3 % | -3,2 / -4,2 % | -0,1 / -0,4 % |
| Embedding, [REG] | -43,3 / -46,5 % | -3,5 / -2,0 % | +1,5 / +2,5 % |
| Embedding, media de los tramos | -41,6 / -45,2 % | +0,7 / -2,1 % | +2,8 / +3,4 % |
| Características y media de los tramos | -40,0 / -44,9 % | +1,4 / -0,8 % | +2,7 / +2,7 % |
| Características y media reducida a 10 columnas con PCA | -45,3 / -40,4 % | -2,7 / -4,5 % | +1,0 / +0,2 % |

ARI con los grupos verdaderos, 3 grupos sintéticos de 40 series diarias, media de 5 semillas de
`KMeans` sobre un solo conjunto de datos:

| Caso | Características | [REG] | Media de los tramos | Características y media |
|---|---|---|---|---|
| Serie plana, estacional o con tendencia | 0,68 | 1,00 | 1,00 | 1,00 |
| Pico semanal en viernes, sábado o domingo | 0,55 | 0,45 | 0,05 | 0,06 |

- **Las características de skforecast se mantienen por defecto.** [REG] las supera en dos de las seis
  muestras (una de M4 y una de BDG2) y es peor en M5.
- [REG] es mejor que la media de los tramos en casi todo: lo usa el ejemplo de la guía.
- Al combinar sin reducir, las 768 columnas dominan y el resultado se parece al del embedding solo.
- Tiempo: entre 4 y 6 s para 200 series de unas 600 observaciones, sin contar la descarga del modelo
  (311 MB).
- No se ha probado [REG] combinado con las características, ni modelos más grandes.

## 9. Scripts

Se ejecutan desde `scripts/`. `data.py` va primero: descarga los datos y crea ficheros `.pkl`
y una carpeta `hf/`. Ni eso ni los `.npz` de `emb_data.py` y `emb.py` se suben al repositorio.

| Script | Qué mide |
|---|---|
| `dtw.py`, `kshape.py`, `feats.py`, `feats2.py` | Prototipos que usan los demás. `feats2.py` admite NaN y sustituye a `feats.py` |
| `fc.py`, `fc3.py` | Tabla 8.1: `python fc.py <store, bdg o m4> <semilla>` |
| `fc2.py` | Valores de k, exógenas y modelos locales: añade `k`, `alt` o `local` |
| `synth.py`, `synth2.py` | Tabla 8.2 |
| `timing.py`, `lb.py`, `cold.py`, `nopar.py` | Sección 8.3 |
| `kmeans_nan.py` | Sección 8.4 y prototipo del k-means propio |
| `fc4.py` | Sección 8.5: `python fc4.py <m4, bdg o m5> <semilla>` |
| `nan_ari.py` | Sección 8.6 |
| `feats3.py`, `cand.py`, `nanfeat.py` | Sección 8.7: candidatas, coste (`cand.py time`), redundancia (`cand.py corr`) y sensibilidad a los NaN |
| `nanfin.py` | Sección 8.8: `python nanfin.py <m4, bdg o m5>` |
| `longp.py`, `longp2.py` | Sección 8.9: `python longp.py synth`, `python longp.py <m4w, elw, m4h24 o m4h168> <semilla>`. `longp2.py` da el detalle por semilla de k-means |
| `gapdtw.py` | Sección 8.10: `python gapdtw.py <m4, bdg o m5>` |
| `window.py` | Sección 8.11: `python window.py synth`, `time` o `<m4, bdg o m5> <semilla>` |
| `lengths.py` | Sección 8.12: `python lengths.py <synth, m4, bdg o m5>` |
| `emb_data.py`, `emb.py`, `emb_ari.py`, `emb_fc.py` | Sección 8.13, en ese orden: `python emb_data.py`, `python emb.py chronos-3-small` (necesita chronos-forecasting, mejor en un entorno aparte), `python emb_ari.py` y `python emb_fc.py <m4, bdg o m5> <semilla>` |
| `fc5.py` | Tabla 8.7: `python fc5.py <m4, bdg o m5> <semilla>` |
