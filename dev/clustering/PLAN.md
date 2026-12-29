# Plan: módulo de clustering de series temporales (FEAT-clustering)

Fila del roadmap: **FEAT-clustering**. Decisiones abiertas: **D-CLUSTERING** (sección 5).

**Estado:** plan escrito el 2026-12-29 sobre `0.29.x` (`21e9f6c`), sin implementar. No hay
código en el paquete. Esta carpeta contiene el plan, los prototipos y los scripts de medida.
El objetivo lo ha fijado Joaquín; el diseño y las fases son una propuesta por valorar, salvo
lo que la sección 5 marca como decidido.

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

**Fuera de alcance:** k-medoids, MSM y TWE, DBSCAN, deep learning, la cota LB_Keogh (ahorra
poco, sección 8.3), `MiniBatchKMeans` (no admite NaN y solo compensa con decenas de miles de
series) y entrenar automáticamente un forecaster por cluster.

## 2. Implementaciones propuestas

Tres clases públicas, una por algoritmo, en `skforecast.clustering`. Está abierto si las
características pasan a una clase propia (D8); la tabla describe el diseño sin separarlas:

| Clase | `metric="features"` | `metric="euclidean"` | `metric="dtw"` | Fase |
|---|---|---|---|---|
| `TimeSeriesKMeans` | Sí (por defecto) | Sí | Sí (k-DBA) | 1 y 2 |
| `TimeSeriesHierarchical` | Sí (`ward`) | Sí (`ward`) | Sí (`complete`) | 1 y 2 |
| `TimeSeriesKShape` | No tiene `metric`: usa su propia distancia (SBD) | | | 3 |

| Si el usuario quiere... | Opción |
|---|---|
| Segmentar muchas series por su comportamiento, o un modelo por cluster | `TimeSeriesKMeans(metric="features")` |
| Agrupar por la forma, fecha a fecha | `TimeSeriesKMeans(metric="euclidean")` |
| Agrupar por la forma, con desfases locales pequeños | `metric="dtw"` |
| Ver la jerarquía y decidir después el número de grupos | `TimeSeriesHierarchical` |
| Agrupar por la forma, con toda la serie desplazada | `TimeSeriesKShape` |

### 2.1 `TimeSeriesKMeans`

- **`euclidean`** (decidido): k-means propio en numpy, el mismo código con y sin NaN. Alinea
  las series por fecha, aplica z-score a cada una y agrupa instante a instante.
  - **Distancia**: usa solo las fechas en las que la serie tiene dato.
  - **Centroide**: en cada fecha, la media de las series del grupo que tienen dato.
  - No elimina series ni fechas y no rellena nada. Sin NaN, y con los mismos centroides
    iniciales, da el mismo resultado que el `KMeans` de scikit-learn, que queda solo en los
    tests, como referencia.
  - Sin numba: con datos completos es más lento que numpy, y con NaN gana poco (sección 8.4).
  - Falta escribir la inicialización k-means++ que admita NaN.
- **`features`**: cada serie se resume en un vector de características, y se agrupan con
  k-means. El vector tiene dos bloques: el perfil estacional medio y los rasgos generales
  (fuerza de la tendencia y de la estacionalidad, autocorrelaciones de orden 1 y estacional,
  autocorrelación de la serie diferenciada, pendiente, coeficiente de variación, proporción
  de ceros y valor extremo). Prototipo: `scripts/feats2.py`.
  - **Ponderación**: todas las columnas estandarizadas por igual (sección 8.5).
  - **Perfil**: según la fecha, no según la posición. Si no, las series que acaban en días
    distintos se agrupan mal (sección 8.6).
- **`dtw`**: k-DBA, con funciones propias en numba. Alterna la asignación al centroide más
  cercano según DTW, con ventana, y el recálculo del centroide con DTW Barycenter Averaging.
- **Estructura**: un bucle común y dos piezas por métrica, cómo se mide la distancia y cómo
  se calcula el centroide. Una matriz de distancias entre series no sirve para k-means, porque
  no dice cómo calcular el centroide; esa opción encaja en el jerárquico (D9).
- **Parámetros:** `n_clusters`, `metric`, `metric_params`, `n_init`, `max_iter`,
  `random_state`.
- **Atributos propios:** `cluster_centers_`, `inertia_`, `n_iter_`.

### 2.2 `TimeSeriesHierarchical`

- Clustering aglomerativo con `scipy.cluster.hierarchy` sobre las características, las series
  normalizadas o la matriz de distancias DTW, calculada en paralelo con numba.
- **`linkage`** por defecto: `ward` con `features` y `euclidean`, y `complete` con `dtw`.
  `ward` con `dtw` da error, porque Ward supone distancias euclídeas. `average` se admite,
  pero en las medidas junta casi todas las series en un cluster (sección 8.3).
- **Parámetros:** `n_clusters`, `metric`, `metric_params`, `linkage`.
- **Atributos propios:** `linkage_matrix_`, para dibujar el dendrograma.
- **`predict`**: el algoritmo no lo define. Asigna la serie al cluster más cercano y se
  documenta como una aproximación.
- **Escala**: tiempo y memoria crecen con el cuadrado del número de series. Avisar a partir de
  un tamaño, por fijar.

### 2.3 `TimeSeriesKShape`

- k-Shape (Paparrizos y Gravano, 2015): distancia SBD, basada en la correlación cruzada
  calculada con FFT, y centroides por extracción de forma. Basta numpy (`scripts/kshape.py`).
- **Parámetros:** `n_clusters`, `n_init`, `max_iter`, `random_state`.
- **Atributos propios:** `cluster_centers_`, `inertia_`, `n_iter_`.

### 2.4 Lo común: clase base privada

| Elemento | Qué hace |
|---|---|
| `fit(series)` | Valida con `check_preprocess_series`, normaliza, agrupa y guarda `labels_` |
| `predict(series)` | Asigna series nuevas a los clusters ya calculados |
| `labels_` | Serie de pandas: nombre de la serie y su cluster |
| `summary()` | Tamaño y rasgos de cada cluster |
| `silhouette` | Calidad de la partición, como orientación (no basta para elegir k, sección 8.1) |
| Gráfico | Series y centroide de cada cluster, con matplotlib opcional |

```python
from skforecast.clustering import TimeSeriesKMeans, TimeSeriesHierarchical

clusterer = TimeSeriesKMeans(
    n_clusters    = 6,
    metric        = "features",
    metric_params = {"seasonal_period": 7},
    random_state  = 123,
)
clusterer.fit(series_train)
clusterer.labels_
clusterer.predict(new_series)
clusterer.summary()

TimeSeriesHierarchical(n_clusters=6, metric="dtw", metric_params={"window": 3})
```

### 2.5 Reglas de comportamiento

| Caso | Propuesta |
|---|---|
| Longitudes distintas | Se admiten con `features`, `euclidean` (alineadas por fecha) y `dtw`; con k-Shape, error claro |
| NaN | Se admiten sin interpolar: `euclidean`, decidido; `features`, propuesto; `dtw` y k-Shape, por decidir (D4) |
| Series con muy pocos datos | Aviso por debajo de un mínimo, por fijar: su grupo es poco fiable |
| Series constantes o muy cortas, clusters de una sola serie | Aviso |
| Normalización | z-score por serie en `euclidean`, `dtw` y k-Shape |
| Ventana de DTW | En observaciones, no en porcentaje: el 5 % de un año diario son 18 días |
| Backtesting | La guía explica que se ajusta solo con train, para no filtrar información |

## 3. Por qué una clase por algoritmo

Frente a una única clase con `method`:

- Los parámetros no se comparten: `linkage` es del jerárquico; `n_init` y `max_iter`, de
  KMeans y k-Shape; k-Shape no admite `metric`.
- Los atributos tampoco: centroides e inercia frente a dendrograma.
- scikit-learn, aeon y tslearn separan por algoritmo, y skforecast separa por estrategia.
- Añadir otro algoritmo no toca las clases existentes.

Frente a una clase por combinación, serían siete clases casi iguales: la métrica es un
parámetro, y sus ajustes van en `metric_params`. Lo que se pierde, cambiar de método con un
texto, lo compensa la interfaz común.

## 4. Fases y ficheros

1. **Base y métodos sin DTW**: clase base, `TimeSeriesKMeans` y `TimeSeriesHierarchical` con
   `features` y `euclidean`.
2. **DTW**: distancia con ventana, matriz de distancias y DBA; `metric="dtw"` en las dos clases.
3. **k-Shape**: `TimeSeriesKShape`. Es la más prescindible: buenos resultados en UCR, poca
   evidencia de uso.

```
skforecast/clustering/
    __init__.py
    _base.py            clase base privada
    _kmeans.py          TimeSeriesKMeans
    _hierarchical.py    TimeSeriesHierarchical
    _kshape.py          TimeSeriesKShape
    _features.py        cálculo de las características
    _distances.py       DTW y DBA en numba
    tests/
```

Importar `skforecast.clustering` no debe importar numba: se compila en el primer uso, como
hace `_lazy_njit` en `preprocessing`.

Cada fase incluye tests, docstrings, página de API, guía de usuario, fuentes de contexto
(`tools/ai/llms-base.txt` y skills) y nota de versión. Los tests numéricos comparan
el k-means propio con scikit-learn, DTW y k-DBA con aeon, y k-Shape con el código de sus autores (VLDB 2025 señala errores en el de
tslearn), con valores de referencia guardados para no añadir dependencias.

## 5. Decisiones abiertas (D-CLUSTERING)

| Nº | Pregunta | Propuesta |
|---|---|---|
| D1 | Una clase por algoritmo o una única clase | Una por algoritmo, con los nombres de la sección 2. `TimeSeriesKMeans` coincide con el de tslearn y aeon |
| D2 | Valor por defecto de `metric` | Depende de D8: si las características van en su propia clase, `"euclidean"`, como en tslearn; si no, `"features"`, lo mejor en M4. En M5 ningún clustering mejora al modelo global (sección 8.5) |
| D3 | Qué características y de dónde sale el periodo estacional | Las del prototipo, estandarizadas por igual. `seasonal_period` opcional: si no se indica, se deduce de la frecuencia (diaria 7, horaria 24, mensual 12) y se guarda en `seasonal_period_`; si no se puede, error claro |
| D4 | Tratamiento de los NaN | **Decidido para `euclidean`** (2026-12-29): k-means propio en numpy que los ignora. En `features`, propuesta: ignorarlos en el cálculo. En `dtw`, propuesta: recortar inicios y finales; los huecos intermedios, sin propuesta. k-Shape, sin propuesta |
| D5 | Si k-Shape entra en la primera versión | Sí, en último lugar (fase 3) |
| D6 | Si se puede desactivar la normalización, para agrupar por volumen | No: casi todas las series acaban en un grupo (hasta 182 de 200 en M5). En su lugar, el nivel medio en logaritmo como característica opcional |
| D7 | Si el módulo sale como experimental | Sí, en su primera versión |
| D8 | Si las características van en una clase propia (`FeatureClusterer`, nombre provisional), con k-means o jerárquico, y las otras clases se quedan solo con distancias | Sí: no son una distancia, `seasonal_period` solo hace falta ahí y los centroides de `TimeSeriesKMeans` serían siempre series. En contra: una clase más y la opción con mejor resultado en M4 queda menos a la vista |
| D9 | Si `TimeSeriesHierarchical` acepta `metric="precomputed"`, con una matriz de distancias del usuario | Sí: scipy ya trabaja así y cuesta poco |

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

## 9. Scripts

Se ejecutan desde `scripts/`. `data.py` va primero: descarga los datos y crea ficheros `.pkl`
en esa carpeta, que no hay que subir al repositorio.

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
