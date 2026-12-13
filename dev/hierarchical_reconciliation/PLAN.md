# Plan: reconciliación jerárquica (FEAT-hier-*)

Plan para que skforecast produzca previsiones coherentes en series organizadas en
jerarquías (total, zonas, subestaciones; total, región, tienda, producto). Parte de una
propuesta inicial de un compañero (anexo A, texto original sin cambios), la contrasta con el
código de skforecast, con el de las otras librerías y con una medida en M5, y la convierte
en un plan por fases.

**Estado:** plan escrito el 2026-12-13 sobre `0.28.x` (`35860b4`), sin implementar. Nada
del paquete se ha tocado. Todo lo que dice este documento sobre prioridad, alcance y
decisiones es una propuesta, por valorar.

**Filas del roadmap:** FEAT-hier-reconcile, FEAT-hier-backtesting, FEAT-hier-probabilistic
y FEAT-hier-temporal (sección 5). Decisiones: D-HIER (sección 7 de este documento).
Orden: cadena C15.

**Resumen en cinco frases:**

1. La dirección es correcta: la coherencia entre niveles es una necesidad real, se resuelve
   con álgebra lineal (numpy y scipy, sin dependencias nuevas) y en M5 mejora entre un 7 y
   un 18 % el error del total sin empeorar el nivel de abajo.
2. Dos supuestos de la propuesta inicial no se cumplen en el código actual: los residuos
   guardados en los forecasters no sirven para estimar la covarianza de MinT (no tienen
   fechas), y reconciliar las muestras de `predict_bootstrapping` da intervalos muy
   estrechos en los niveles agregados (cobertura del 33 al 41 % en el total, con un 80 %
   nominal), porque se muestrean de forma independiente para cada serie.
3. El hueco frente a otras librerías es más estrecho de lo que dice la propuesta: sktime ya
   envuelve un forecaster y calcula sus residuos, y Darts ya reconcilia cada muestra. Lo
   que justifica hacerlo es que los usuarios de skforecast lo tengan con sus forecasters,
   su backtesting y sus formatos, no superar a hierarchicalforecast en métodos.
4. MinT no es automáticamente el mejor método: en M5, bottom-up y `wls_var` igualan o
   mejoran a `mint_shrink`, y `ols` empeora entre un 14 y un 25 % los niveles de abajo. Lo
   valioso es poder comparar métodos en backtesting, por nivel.
5. Propuesta: módulo propio `skforecast.hierarchical` en tres fases (reconciliación
   puntual, backtesting por nivel, muestras conjuntas), sin tocar los forecasters ni las
   funciones de backtesting; las jerarquías temporales, aparte y solo con demanda.

---

## 1. Qué resuelve

Cuando las series forman una jerarquía, las previsiones de cada nivel, hechas por
separado, no suman: la suma de las zonas no da el total previsto. Cada nivel lo usa un
equipo distinto (planificación, operación, compras) y necesitan cifras que cuadren. La
reconciliación ajusta las previsiones base para que sean coherentes. Los métodos lineales
clásicos se escriben como una proyección:

```
y_rec = S (S' W⁻¹ S)⁻¹ S' W⁻¹ ŷ
```

donde `S` es la matriz de agregación (una fila por nodo de la jerarquía, una columna por
serie de abajo) y `W` define el método: identidad (`ols`), diagonal con el número de series
de abajo de cada nodo (`wls_struct`), diagonal con la varianza de los errores (`wls_var`) o
la covarianza de los errores con contracción hacia la diagonal (`mint_shrink`). Bottom-up y
top-down no necesitan `W`.

Hoy, un usuario de skforecast tiene que construir las series agregadas, la matriz `S` y la
proyección a mano, o pasar sus previsiones al formato de hierarchicalforecast. No hay ningún
issue en GitHub que lo pida (búsqueda del 2026-12-13 con "hierarchical" y
"reconciliation"); la motivación es del equipo: formación a empresas y proyectos de energía.

## 2. Valoración de la propuesta inicial

| Afirmación de la propuesta | Comprobación | Consecuencia para el plan |
|---|---|---|
| No hay nada jerárquico en skforecast | Cierto: ni en el código ni en la documentación. El dataset `m5` ya trae las columnas de la jerarquía (`store_id`, `dept_id`, `cat_id`, `state_id`) | Se puede documentar con un dataset que ya existe |
| La reconciliación es un paso aparte en todas las librerías; nadie integra modelo, backtesting e intervalos | En parte. sktime 1.3.0: `ReconcilerForecaster` envuelve un forecaster, calcula los residuos en `fit` (`y - forecaster.predict(...)`) y se evalúa con su backtesting. Darts 0.48.1: sus reconciliadores multiplican todas las muestras de una serie estocástica (`S @ G @ y_hat` sobre `(time, n, samples)`). hierarchicalforecast sí es un paso aparte | El argumento es "lo tienen los usuarios de skforecast con sus herramientas", no "nadie lo hace" (sección 3) |
| Un único modelo global para toda la jerarquía es la ventaja de skforecast | Medido: un modelo global entrenado solo con las 70 series de abajo, más bottom-up, iguala o mejora al global entrenado con los 112 nodos y reconciliado (sección 4) | Se documentan las dos opciones; ninguna es el titular |
| Los residuos ya están guardados: MinT no necesita reentrenar | No sirven: `in_sample_residuals_` y `out_sample_residuals_` son arrays 1D por serie, sin fechas, submuestreados con reemplazo a 10.000 valores (`_binning_in_sample_residuals`, `set_out_sample_residuals`) y, en el modo por bins, repartidos por bins. Las series no quedan alineadas en el tiempo, que es lo que necesita una covarianza | `W` se estima con una matriz de errores alineados por fecha, que ya da la salida del backtesting (columnas `level`, `fold`, `step`, `y_true`, `pred`) |
| Probabilístico casi gratis: reconciliar cada trayectoria de `predict_bootstrapping` | No: `_recursive_predict_bootstrapping` recibe residuos muestreados con un `rng.choice` distinto para cada serie, así que los errores de las series son independientes. Al sumar, la varianza de los niveles agregados sale muy pequeña: bottom-up de esas muestras cubre entre el 33 y el 41 % en el total con un 80 % nominal (sección 4) | Hace falta muestreo conjunto (la misma fecha para todas las series). Es el trabajo de la fase 3, no un añadido gratis |
| MinT (`mint_shrink`) como método principal | Medido: no es el mejor en las dos ventanas; `ols` y `wls_struct` empeoran los niveles de abajo y dan predicciones negativas (167 y 24 en la primera ventana) | Sin método por defecto o con uno prudente (D3); la guía enseña a comparar métodos en backtesting |
| Integrar la reconciliación en `backtesting_forecaster_multiseries` con parámetros nuevos | Posible, pero esa función ya tiene muchos caminos (refit, intervalos, `n_jobs`, varios forecasters) y hay otras cuatro funciones de backtesting | Una función que reconcilia la salida del backtesting por fold (`reconcile_backtesting`) sirve para todas sin tocarlas |
| `reconcile()` funciona con cualquier forecaster | Cierto si recibe el formato largo de skforecast (`level`, `pred`), que comparten `ForecasterRecursiveMultiSeries`, `ForecasterDirectMultiVariate`, `ForecasterRnn` y `ForecasterFoundation` | Se mantiene |
| Jerarquías agrupadas desde el principio, con `S` dispersa | Correcto: con `S` no cuesta más. Top-down y middle-out solo valen para árboles estrictos (igual en hierarchicalforecast) | Se mantiene |
| Sin dependencias nuevas | Correcto para los métodos clásicos. La no negatividad exacta es un problema cuadrático; `scipy.optimize.lsq_linear` con cotas lo resuelve sin dependencias, a un coste por medir | Se mantiene; la no negatividad, en D5 |
| Jerarquías temporales (15 min, hora, día) | Es otro problema: los forecasters de skforecast son de una frecuencia, así que cada nivel temporal necesita su forecaster y una forma de alinear índices de distinta frecuencia | Fila aparte, P4, solo con demanda o financiación |
| Estimación: fases 1 y 2 en unos 3 o 4 meses con 40 horas al mes | Coherente con este plan (sección 6), siempre que la fase 1 no persiga la paridad con todos los métodos de hierarchicalforecast | Se mantiene, con el alcance recortado |

### Alternativas consideradas

1. **No implementar nada y publicar una guía que use hierarchicalforecast** para
   reconciliar previsiones de skforecast. Coste S. hierarchicalforecast 1.5.3 depende de
   `numpy`, `pandas>=2.1`, `scikit-learn`, `matplotlib`, `narwhals`, `qpsolvers[clarabel]`
   y `utilsforecast`, y trae una extensión compilada. Da todos los métodos, pero el usuario
   convierte formatos, estima los residuos por su cuenta y no tiene reconciliación por fold
   ni muestreo conjunto. Útil como **fase 0** para medir el interés antes de invertir una L
   (propuesta en D8), y como la sección de interoperabilidad de la guía final.
2. **Dependencia opcional de hierarchicalforecast** dentro de skforecast (un adaptador).
   Descartada como propuesta: una dependencia externa para una función central, con su
   propio formato (`unique_id`, `ds`) y su ritmo de versiones, para ahorrar unas 300 líneas
   de álgebra lineal. Lo difícil (backtesting honesto, muestreo conjunto, formatos) habría
   que hacerlo igual en skforecast.
3. **Un `ForecasterHierarchical` envolvente.** Después, si hace falta: obligaría a
   duplicar `fit`, `predict`, los intervalos, el guardado y las búsquedas, y no serviría
   para los forecasters ya existentes.
4. **Módulo propio de funciones (recomendada).** Lo que propone la sección 5.

## 3. Qué ofrecen las otras librerías

Comprobado en el código de las versiones publicadas en PyPI el 2026-12-13 (las
documentaciones web no eran accesibles desde la sesión).

| | hierarchicalforecast 1.5.3 | sktime 1.3.0 | Darts 0.48.1 |
|---|---|---|---|
| Métodos puntuales | `BottomUp`, `TopDown` (`forecast_proportions`, `average_proportions`, `proportion_averages`), `MiddleOut`, `MinTrace` (`ols`, `wls_struct`, `wls_var`, `mint_cov`, `mint_shrink`, `emint`), `OptimalCombination`, `ERM`, y variantes dispersas | `bu`, `td_fcst`, `td_share`, `ols`, `wls_str`, `wls_var`, `mint_cov`, `mint_shrink`, `MiddleOutReconciler` | `BottomUpReconciliator`, `TopDownReconciliator`, `MinTReconciliator` (`ols`, `wls`, `wls_var`, `wls_struct`, `wls_val`, `mint_cov`) |
| No negatividad | `MinTrace(nonnegative=True)` (QP con clarabel) | `ols:nonneg` y `wls_str:nonneg` (con `cvxpy`) | No |
| Probabilístico | `normality`, `bootstrap`, `permbu`, `conformal` | Sin reconciliación de distribuciones | Reconcilia cada muestra de una serie estocástica |
| Residuos para `W` | Los pasa el usuario (`Y_df` con valores ajustados) | `ReconcilerForecaster` los calcula en `fit` | Del propio `TimeSeries` (`wls_var`, `mint_cov`) |
| Jerarquía | `aggregate(df, spec)` devuelve `S_df` (densa o dispersa) y `tags` | Índice MultiIndex y `Aggregator` | Diccionario `hierarchy` dentro del `TimeSeries` |
| Temporal | Sí (`aggregate_temporal`, `temporal=True`, también cruzada), solo con `normality` y `conformal` | No | No |

## 4. Medidas en M5

**Montaje.** Ventas diarias de M5 agregadas a 70 series tienda × departamento, y una
jerarquía agrupada de 112 nodos: total (1), estado (3), tienda (10), departamento (7),
estado × departamento (21) y tienda × departamento (70). Datos desde 2013-01-01. Un
`ForecasterRecursiveMultiSeries` con LightGBM (400 árboles, `learning_rate=0.05`,
`num_leaves=63`), lags 1 a 7, 14, 21 y 28, medias móviles de 7 y 28 días,
`StandardScaler` por serie, `encoding='ordinal_category'` y día de la semana, del mes y mes
como exógenas. Test: 6 folds de 28 días sin reentrenar; validación: los 6 × 28 días
anteriores, cuyos errores estiman `W`. Dos ventanas de test: la final (del 2016-01-04 al
2016-06-19) y otra 168 días antes (del 2015-07-20 al 2016-01-03). Error: MASE con la escala del naive estacional de
7 días en el entrenamiento, medio por nivel. Entorno: Python 3.12.3, numpy 2.5.5, pandas
3.1.2, scikit-learn 1.10.0, LightGBM 4.7.0, skforecast `0.28.x` (`35860b4`). Cada script
tarda menos de 30 segundos.

**Precisión puntual (cambio del MASE frente a las previsiones base, en %; negativo es
mejor).**

| Método | Total | Estado | Tienda | Dpto. | Estado × dpto. | Tienda × dpto. | Todas |
|---|---|---|---|---|---|---|---|
| bottom-up | -18,5 / -7,3 | -14,1 / -5,8 | -6,8 / -1,5 | -2,9 / -1,3 | -1,7 / -1,5 | 0,0 / 0,0 | -1,6 / -0,6 |
| `ols` | -2,7 / -3,8 | -4,6 / -3,1 | +3,6 / +1,5 | +25,4 / +23,1 | +22,0 / +16,5 | +21,0 / +14,1 | +19,1 / +13,6 |
| `wls_struct` | -10,0 / -6,5 | -9,4 / -6,3 | -2,3 / -2,0 | +6,4 / +5,6 | +6,7 / +2,9 | +7,5 / +3,8 | +5,9 / +3,0 |
| `wls_var` | -14,4 / -7,3 | -11,9 / -6,8 | -5,0 / -2,7 | -2,2 / -0,9 | -1,4 / -1,9 | +0,1 / -0,6 | -1,1 / -1,2 |
| `mint_shrink` | -17,0 / -6,5 | -12,5 / -4,2 | -5,4 / +0,4 | -2,8 / +0,3 | -1,4 / +0,1 | +0,2 / +1,2 | -1,2 / +0,7 |
| modelo solo con las 70 de abajo + bottom-up | -17,2 / -8,9 | -13,9 / -7,3 | -7,6 / -3,3 | -2,2 / +0,6 | -1,2 / -0,4 | -0,3 / -0,1 | -1,6 / -0,6 |

Cada celda: ventana final / ventana 168 días antes. Predicciones negativas (de 18.816):
`ols` 167 y 55, `wls_struct` 24 y 5, los demás 0. Contracción de `mint_shrink`: 0,205 y
0,147. Correlación media entre los errores de las 70 series de abajo: 0,206 y 0,117.

**Cobertura del intervalo del 80 % por nivel** (muestras aditivas: previsión base más
errores de validación; 1.000 muestras).

| Muestras | Total | Estado | Tienda | Dpto. | Estado × dpto. | Tienda × dpto. |
|---|---|---|---|---|---|---|
| base, independientes por serie | 0,71 / 0,76 | 0,71 / 0,76 | 0,74 / 0,75 | 0,73 / 0,72 | 0,73 / 0,75 | 0,76 / 0,74 |
| bottom-up de independientes | **0,37 / 0,38** | 0,51 / 0,53 | 0,66 / 0,65 | 0,55 / 0,55 | 0,66 / 0,65 | 0,76 / 0,74 |
| bottom-up de conjuntas (misma fecha) | 0,75 / 0,80 | 0,73 / 0,78 | 0,75 / 0,75 | 0,75 / 0,72 | 0,74 / 0,75 | 0,76 / 0,74 |
| `mint_shrink` de independientes | 0,64 / 0,59 | 0,59 / 0,63 | 0,70 / 0,69 | 0,64 / 0,62 | 0,68 / 0,68 | 0,79 / 0,78 |
| `mint_shrink` de conjuntas | 0,71 / 0,76 | 0,70 / 0,73 | 0,72 / 0,72 | 0,70 / 0,67 | 0,70 / 0,69 | 0,73 / 0,70 |

Segundo experimento (`trajectories.py`): `W` y las muestras con los errores de previsiones
hechas cada día de la validación (141 orígenes × 28 pasos). Muestrear la misma fecha para
todas las series o la trayectoria completa de un origen (todas las series y los 28 pasos)
da la misma cobertura: bottom-up 0,71 a 0,80 en el total; `mint_shrink` 0,59 a 0,69; con
muestras independientes, bottom-up 0,33 a 0,41 y `mint_shrink` 0,95 a 0,98.

**Conclusiones.**

1. Reconciliar mejora los niveles agregados (del 7 al 18 % en el total) y deja igual el de
   abajo. En la media de los 112 nodos el efecto es pequeño (del -1,6 al +0,7 % con
   bottom-up, `wls_var` y `mint_shrink`), porque
   la mayoría de los nodos están abajo: el valor está en la coherencia y en los niveles
   altos, y así hay que contarlo.
2. Bottom-up y `wls_var` son los más estables en las dos ventanas. `mint_shrink` es bueno en
   la primera y algo peor que la base abajo en la segunda: con 168 fechas de validación y
   112 nodos la covarianza se estima mal. `ols` no debe ser el valor por defecto.
3. El modelo global entrenado solo con las series de abajo, más bottom-up, es tan bueno
   como cualquier reconciliación del modelo con todos los nodos.
4. Las muestras tienen que ser conjuntas. Con las independientes, bottom-up cubre la mitad
   de lo que dice en el total, y el efecto de MinT sobre ellas no es predecible (del 0,59
   al 0,98 según cómo se estime `W`).
5. MinT sobre muestras conjuntas da intervalos más estrechos de lo que cubren (0,59 a 0,76
   con un 80 % nominal): reducir la varianza de la proyección no basta si el error de la
   previsión reconciliada no baja lo mismo. Los intervalos de un método con `W` hay que
   validarlos por nivel o calibrarlos con los errores reconciliados del backtesting.

**Límites.** Un dataset, una configuración de LightGBM, sin reentrenar en los folds, dos
ventanas. Las muestras son aditivas (previsión más error de validación), no las
trayectorias recursivas de `predict_bootstrapping`: muestran el efecto de la dependencia
entre series, no la calibración del bootstrapping de skforecast. No se ha medido top-down,
middle-out, `mint_cov` ni la no negatividad.

## 5. Diseño propuesto

### 5.1 Módulo y vocabulario

Módulo nuevo `skforecast.hierarchical`, solo funciones y una clase de datos; no cambia
ningún forecaster ni ninguna función de backtesting (salvo D7).

Vocabulario: en skforecast, `level` ya significa el identificador de una serie (columna
`level` de las predicciones, argumento `levels` de `predict`). Para no confundir, cada serie
de la jerarquía es un **nodo** (y su id es el `level` de skforecast) y cada fila de la
jerarquía (total, estado, tienda...) es una **agregación**. Nombres en D1.

### 5.2 `Hierarchy`

```python
from skforecast.hierarchical import Hierarchy

hierarchy = Hierarchy.from_keys(
    keys,                                          # DataFrame: una fila por serie de abajo
    aggregations=[[], ["state"], ["state", "store"], ["dept"], ["state", "dept"]],
    bottom_id="series_id",                         # columna con el id de la serie de abajo
)
hierarchy.S_            # scipy.sparse.csr_array (n_nodos, n_abajo)
hierarchy.nodes_        # ids de los nodos, en el orden de las filas de S_
hierarchy.bottom_nodes_ # ids de las series de abajo (los de keys)
hierarchy.tags_         # {"total": [...], "state": [...], ...}
hierarchy.is_tree_      # True si cada nodo tiene un solo padre (top-down y middle-out)
```

- `aggregations=[]` es el total (id `"total"`, configurable). La lista vacía o un orden
  distinto no cambian el resultado; los nodos de abajo se añaden siempre.
- Ids de los nodos agregados: valores de las claves unidos por un separador (`"CA"`,
  `"CA/CA_1"`, `"CA/FOODS_1"`), como hierarchicalforecast (D2). Error claro si un id
  agregado coincide con el de una serie de abajo o si el separador aparece en las claves.
- `Hierarchy.from_S(S_df)` para traer una matriz de otra librería (interoperabilidad con
  hierarchicalforecast), y `to_frame()` para inspeccionarla.

### 5.3 `aggregate`

```python
series_all = hierarchy.aggregate(series_bottom)
```

Acepta los formatos de `series` de skforecast (DataFrame ancho, diccionario de Series y
DataFrame largo con MultiIndex) y devuelve el mismo formato (D6). Exige que las series de
abajo compartan índice; con tramos distintos (un diccionario con series que empiezan en
fechas distintas, que skforecast admite) hay que decidir qué es el agregado de un día en que
falta un hijo: error por defecto y `fill_value=0` explícito para el caso de productos que
aún no existían (D6). Las exógenas de los nodos agregados son cosa del usuario (un
calendario común sirve tal cual); la guía lo explica.

### 5.4 `reconcile`

```python
from skforecast.hierarchical import reconcile

preds = forecaster.predict(steps=28)                       # columnas: level, pred
preds_rec = reconcile(preds, hierarchy, method="wls_var", residuals=errors)
```

- **Entrada:** la salida de `predict` (`level`, `pred`), de `predict_bootstrapping`
  (`level`, `pred_boot_*`, se reconcilia cada columna) o de un backtesting (sección 5.6).
  Los cuantiles y los intervalos (`lower_bound`, `upper_bound`, `q_*`) no se pueden
  reconciliar de forma lineal: error que lo explica y remite a las muestras (5.7).
- **Salida:** el mismo formato, con todos los nodos de la jerarquía.
- **Métodos de la fase 1:** `bottom_up`; `top_down` con proporciones de la previsión y con
  proporciones históricas medias (solo árboles); `ols`, `wls_struct`, `wls_var`,
  `mint_shrink` y `mint_cov` (este último solo si hay más fechas que nodos; si no, error que
  sugiere `mint_shrink`). Middle-out, después si se pide: es top-down desde un nivel más
  bottom-up hasta él. Fuera: ERM, `OptimalCombination`, `emint`. Método como texto
  (`method="mint_shrink"`), al estilo de `method='conformal'` de skforecast, en lugar de
  clases (D1); sin método por defecto (D3).
- **Nodos que faltan:** bottom-up solo necesita los de abajo; los demás métodos necesitan
  todos. Error con la lista de los que faltan.
- **No negatividad** (`nonnegative=True`): D5. Propuesta: en la fase 1, recortar a cero las
  series de abajo reconciliadas y volver a agregar (coherente y barato; es lo que se hace en
  la práctica); el QP exacto con `scipy.optimize.lsq_linear`, solo si una medida muestra
  diferencia.
- **Escala.** `S` dispersa siempre. `W` densa (`mint_shrink`, `mint_cov`) cuesta `n²`:
  8 × 5.000² = 200 MB; para la jerarquía completa de M5 (42.840 nodos, 30.490 abajo) serían
  14,7 GB, imposible. Con `W` diagonal (`ols`, `wls_struct`, `wls_var`), `S' W⁻¹ S` es
  dispersa y se resuelve con `scipy.sparse.linalg` sin formar nada denso. Criterio de la
  fase 1: la jerarquía completa de M5 con los métodos diagonales en segundos y memoria
  acotada; los métodos densos, con un error claro por encima de un número de nodos.

### 5.5 Residuos para `W`

`W` necesita errores alineados por fecha (una fila por fecha, una columna por nodo). Los
residuos guardados en los forecasters no lo son (sección 2), así que salen de un
backtesting:

```python
_, bt_val = backtesting_forecaster_multiseries(forecaster, series_all, cv=cv_val, ...)
preds_rec = reconcile(preds, hierarchy, method="mint_shrink", residuals=bt_val)
```

`residuals` acepta la salida de un backtesting (se calcula `y_true - pred` y se pasa a
ancho por fecha y paso) o una matriz ancha de errores ya hecha. Errores de varios pasos
agrupados: es lo medido en la sección 4. Con folds solapados (`fold_stride < steps`) el
backtesting conserva una sola predicción por fecha (D-BUG02 del roadmap): sirve igual para
`W`, pero conviene decirlo en el docstring.

### 5.6 Backtesting con reconciliación por fold

```python
from skforecast.hierarchical import reconcile_backtesting

metrics, bt = backtesting_forecaster_multiseries(forecaster, series_all, cv=cv, ...)
metrics_by_aggregation, bt_rec = reconcile_backtesting(
    bt, hierarchy,
    methods=["base", "bottom_up", "wls_var", "mint_shrink"],
    residuals=bt_val,                   # o "previous_folds"
    metric=["mean_absolute_error", "mean_absolute_scaled_error"],
    y_train=series_all,                 # para las métricas escaladas
)
```

- Reconcilia cada fold por separado. `W` sale de un backtesting de validación anterior
  (`residuals=bt_val`) o, con `residuals="previous_folds"`, de los errores de los folds
  anteriores al que se reconcilia, sin usar nunca errores de fechas posteriores al origen
  del fold (el primer fold necesita una validación o un mínimo de fechas; error claro si
  no). Es lo que la propuesta llamaba "backtesting honesto".
- Métricas por método, nodo y agregación, con las métricas de skforecast (incluidas las
  escaladas, que necesitan `y_train`). Una tabla como la de la sección 4 sale en una
  llamada; es la pieza que permite elegir método con datos.
- Funciona con la salida de `backtesting_forecaster_multiseries` y de
  `backtesting_foundation` en multiserie, sin tocarlas. Parámetros nuevos en esas
  funciones, solo si después hay demanda.
- Gráfico por agregación: opcional, al final de la fase 2 si cabe.

### 5.7 Previsiones probabilísticas coherentes

El problema medido: las muestras de `predict_bootstrapping` son independientes entre
series y reconciliarlas da intervalos agregados muy estrechos (sección 4). Dos caminos (D7):

- **(a) En el módulo (propuesta):** una función que construye muestras conjuntas a partir de
  las previsiones puntuales y de una matriz de errores alineados por fecha (la misma de
  `W`): cada muestra toma, en cada paso, la fila de errores de una misma fecha para todos
  los nodos, o una trayectoria completa de un origen. Funciona con cualquier forecaster
  (foundation y stats incluidos) y usa errores de varios pasos de un backtesting. Medido:
  bottom-up de esas muestras conserva la calibración de las previsiones base.
- **(b) En los forecasters:** guardar los residuos alineados por fecha y añadir a
  `predict_bootstrapping` de `ForecasterRecursiveMultiSeries` una opción de muestreo
  conjunto, que propaga los errores por la recursión como hoy. Choca con los residuos por
  bins (cada serie tiene sus bins) y con el submuestreo a 10.000 valores (habría que
  muestrear fechas, no valores), toca `_recursive_predict_bootstrapping` (cadena C2) y
  habría que repetirlo en `ForecasterDirectMultiVariate` y `ForecasterRnn`. Solo si (a) no
  basta.

Además: `reconcile` sobre la salida de `predict_bootstrapping` funciona (multiplica cada
muestra), pero el docstring y la guía dicen que esas muestras son independientes entre
series y remiten a (a). Para los métodos con `W`, cuyos intervalos se quedaron cortos en la
medida, la fase 3 añade intervalos por nodo calibrados con los errores reconciliados del
backtesting (cuantiles empíricos o conformal sobre `bt_rec`): no son coherentes como
distribución conjunta, pero cada nodo cubre lo que dice. Criterio de terminado de la
fase 3: cobertura y anchura por agregación en un backtesting de M5, cerca de la nominal
con bottom-up y con el método con `W` que se recomiende.

### 5.8 Fuera de alcance

- Jerarquías temporales y cruzadas (FEAT-hier-temporal, P4): cada frecuencia necesita su
  forecaster y una forma de alinear índices de distinta frecuencia. hierarchicalforecast ya
  lo resuelve; se cita en la guía.
- ERM, PERMBU, `normality`, métodos bayesianos y los métodos nuevos de 2026: extensiones si
  hay demanda.
- Un `ForecasterHierarchical`, parámetros de jerarquía en las búsquedas de hiperparámetros
  (optimizar la métrica reconciliada) y guardar la jerarquía con el forecaster.

## 6. Fases, filas y criterio de terminado

Horas aproximadas para planificar (el equipo dedica unas 40 al mes), no un compromiso.

| Fase y fila | Contenido | Esfuerzo |
|---|---|---|
| 0 (opcional, D8) | Guía corta "skforecast + hierarchicalforecast" con M5, para medir interés | S (10 a 15 h) |
| 1. FEAT-hier-reconcile | `Hierarchy`, `aggregate`, `reconcile` con los métodos de 5.4, `residuals` desde un backtesting, no negatividad por recorte, `S` dispersa y la prueba de escala con M5 completo; tests con valores fijos y un script de paridad con hierarchicalforecast (en `dev/`, no como dependencia de los tests); página de API | L (60 a 80 h) |
| 2. FEAT-hier-backtesting | `reconcile_backtesting` con `W` de validación o de folds anteriores, métricas por agregación, guía de usuario con M5 (y energía si hay un dataset público por niveles), skill de usuario y contexto IA | M a L (40 a 50 h) |
| 3. FEAT-hier-probabilistic | Muestras conjuntas (5.7 a), reconciliación de muestras, intervalos calibrados con `bt_rec`, cobertura por agregación en la guía; decisión sobre 5.7 (b) | L (40 a 60 h) |
| 4. FEAT-hier-temporal | Jerarquías temporales y cruzadas | L (80 h o más), P4 |

Fases 1 y 2: entre 100 y 130 horas, unos 3 meses con la dedicación actual. Fases 3 y 4,
mejor como entregables con financiación, como decía la propuesta.

**Terminado en cada fase:** tests del módulo, `verify`; docstrings NumPy; página de API en
`docs/api/` y entrada en `mkdocs.yml`; `tools/ai/llms-base.txt`, una skill nueva
`skills/hierarchical-forecasting/` (o una sección de `forecasting-multiple-series`, a
decidir con el tamaño) y regeneración del contexto IA (`ai-context-sync`); nota en
`docs/releases/releases.md`.

**Validación y escaparate** (de la propuesta, ajustado):

- Paridad: el script de `dev/` compara `reconcile` con hierarchicalforecast en M5 con los
  mismos `S`, previsiones y errores; los tests fijan esos valores. El turismo australiano no
  está en los datasets de skforecast: añadirlo es opcional.
- Guía con M5: modelo global, comparación de métodos por agregación en backtesting y, en la
  fase 3, intervalos coherentes. Con un dataset público de energía por niveles (por
  ejemplo, demanda por sistemas eléctricos), una segunda guía para la formación y los
  proyectos de energía.

## 7. Decisiones (D-HIER)

| ID | Pregunta | Propuesta |
|---|---|---|
| D1 | Nombres: módulo, objeto, métodos como texto o como clases, y cómo se llama cada fila de la jerarquía | `skforecast.hierarchical`, `Hierarchy`, `method="..."` como texto, "agregación" para las filas (`aggregations=`) porque `level` ya es el id de una serie |
| D2 | Ids de los nodos agregados | Valores de las claves unidos por `"/"` (`"CA/CA_1"`) y `"total"` para la raíz, ambos configurables; error si chocan con un id de abajo |
| D3 | Método por defecto de `reconcile` | Ninguno: `method` obligatorio. La guía recomienda comparar `bottom_up`, `wls_var` y `mint_shrink` con `reconcile_backtesting`. Alternativa: `wls_var`, el más estable de lo medido (una sola fuente de datos) |
| D4 | De dónde salen los errores para `W` | De un backtesting (o una matriz ancha de errores); nunca de los residuos guardados en el forecaster |
| D5 | No negatividad | Recorte a cero de las series de abajo y nueva agregación en la fase 1; QP solo si se mide diferencia |
| D6 | Formato de salida de `aggregate` y series de distinta longitud | El mismo formato que la entrada; error si falta un hijo en una fecha, salvo `fill_value` explícito |
| D7 | Muestreo conjunto en el módulo o en los forecasters | En el módulo (5.7 a); en los forecasters solo si no basta |
| D8 | Empezar por una guía con hierarchicalforecast (fase 0) antes de implementar | Por valorar: barata y mide el interés, pero retrasa la fase 1 unas dos semanas de calendario. Si el equipo ya ha decidido hacerlo, saltarla y usar el script de paridad como base de la sección de interoperabilidad de la guía |

## 8. Riesgos

- **Escala:** `W` densa con jerarquías grandes (5.4). Se mide en la fase 1 con M5 completo.
- **Vender una mejora que en la media no se ve:** con muchos nodos abajo, la media de todos
  los nodos apenas cambia (sección 4). La guía y la comunicación se centran en coherencia y
  niveles altos, con las tablas por agregación.
- **Intervalos mal calibrados con MinT** (sección 4): por eso la fase 3 mide cobertura por
  agregación y ofrece la calibración con `bt_rec`.
- **Que crezca el alcance:** el estado del arte avanza rápido; el plan se ciñe a los
  métodos clásicos y deja los nuevos para extensiones.
- **Formato de los ids:** decidir D1 y D2 antes de publicar nada; cambiarlos después rompe el
  código de los usuarios.
- **Demanda sin medir:** no hay issues ni discusiones que lo pidan. Lo justifica la
  estrategia del equipo; D8 ofrece una forma barata de medirla.

## 9. Cómo repetir las medidas

Scripts en `scripts/` (salidas en `scripts/results/`):

```bash
python scripts/prep_m5.py <m5_daily.parquet> <bottom.parquet>
python scripts/point_and_samples.py <bottom.parquet> 0      # ventana final
python scripts/point_and_samples.py <bottom.parquet> 168    # 168 días antes
python scripts/trajectories.py <bottom.parquet> 0
python scripts/trajectories.py <bottom.parquet> 168
```

`m5_daily.parquet` es el fichero de `fetch_dataset('m5')`
(https://huggingface.co/datasets/skforecast/m5_daily, 304 MB). Necesitan `lightgbm` y
`pyarrow`. Las versiones de hierarchicalforecast, sktime y Darts de la sección 3 se
comprobaron leyendo su código fuente (ruedas de PyPI), sin ejecutarlo.

---

## Anexo A: propuesta inicial (texto original, sin cambios)

> Primero compruebo qué hay ya en skforecast sobre esto y qué ofrecen sktime, Nixtla y
> Darts, para que la propuesta parta de lo que existe.
>
> Con lo que he encontrado, la propuesta en una frase: reconciliación jerárquica integrada
> de serie con los modelos globales, el backtesting y el forecasting probabilístico de
> skforecast. Eso es justo lo que las otras librerías resuelven a medias. No he encontrado
> nada jerárquico en la documentación de skforecast; si hay algo que se me escapa, dímelo y
> lo ajusto.
>
> **1. El problema y por qué importa**
>
> Las series se organizan en niveles que tienen que sumar. Por ejemplo: total del país,
> zonas, subestaciones y puntos de suministro; o total, región, tienda y producto. Si cada
> nivel se predice por separado, las previsiones no cuadran: la suma de las zonas no da el
> total. Las empresas necesitan cifras coherentes porque cada nivel lo usa un equipo
> distinto: planificación, operación, compras.
>
> La reconciliación ajusta esas previsiones base para que sean coherentes. Los métodos
> lineales clásicos (bottom-up, top-down y los óptimos) se reducen a multiplicar las
> previsiones base por una matriz de reconciliación. Además, suele mejorar la precisión, no
> solo la coherencia.
>
> En energía hay un segundo tipo de jerarquía: la temporal (15 minutos, hora, día). Hay
> trabajo reciente que extiende la reconciliación a jerarquías temporales en el sector
> energético, incluso con datos del día solo parcialmente observados. Es justo el tipo de
> problema de los consorcios de Horizonte Europa en energía.
>
> **2. Qué ofrecen los demás**
>
> sktime: su Reconciler admite bottom-up, OLS, WLS estructural y top-down por proporciones
> de la previsión. Para MinT, que necesita datos históricos, tiene otra clase,
> ReconcilerForecaster. No he visto reconciliación probabilística en su documentación.
>
> Nixtla hierarchicalforecast: es la referencia en métodos. En puntuales tiene BottomUp,
> TopDown, MiddleOut, MinTrace y ERM. En probabilísticos tiene Normality, Bootstrap, PERMBU
> y Conformal. La jerarquía se pasa como una matriz S en dataframe más un diccionario de
> niveles (tags). También admite jerarquías temporales con casi todos los métodos.
>
> Darts: tiene bottom-up, top-down y MinT.
>
> El hueco: en todos ellos, la reconciliación es un paso aparte que el usuario tiene que
> conectar a mano con el entrenamiento, los residuos y la evaluación. En Nixtla, además, es
> otra librería distinta de la que produce las previsiones. Nadie ofrece en una sola pieza:
> un modelo global sobre toda la jerarquía, un backtesting honesto con reconciliación
> dentro de cada fold e intervalos coherentes. skforecast ya tiene todas esas piezas menos
> la propia reconciliación.
>
> **3. Por qué skforecast lo tiene más fácil que nadie**
>
> Modelo global para toda la jerarquía. ForecasterRecursiveMultiSeries puede entrenar un
> único modelo con todos los nodos (total, zonas, subestaciones), usando el nivel como
> variable. Las previsiones base salen de un solo modelo y se reconcilian después.
>
> Los residuos ya están guardados. MinT necesita la covarianza de los errores, y skforecast
> ya guarda residuos de entrenamiento y de validación (set_out_sample_residuals). No hace
> falta reentrenar nada.
>
> Probabilístico casi gratis. predict_bootstrapping genera trayectorias simuladas. Si se
> reconcilia cada trayectoria, salen distribuciones coherentes en todos los niveles, sin
> suponer normalidad. Esto es mejor que lo que ofrece sktime y está al nivel de los métodos
> de muestreo de Nixtla.
>
> Backtesting con reconciliación en cada fold. Se evalúa como se usaría en producción, sin
> fugas de información, con métricas por nivel.
>
> **4. Propuesta de API (borrador)**
>
> ```python
> from skforecast.hierarchical import Hierarchy, reconcile, MinTrace, BottomUp
> from skforecast.recursive import ForecasterRecursiveMultiSeries
>
> # 1. Definir la jerarquía desde una tabla de claves
> hierarchy = Hierarchy.from_dataframe(
>     keys,                                # columnas: zona, subestacion
>     levels=[[], ["zona"], ["zona", "subestacion"]],   # total, zona, subestación
> )
> series_all = hierarchy.aggregate(series_bottom)   # crea las series agregadas
>
> # 2. Previsiones base con un modelo global
> forecaster = ForecasterRecursiveMultiSeries(regressor=LGBMRegressor(), lags=48)
> forecaster.fit(series=series_all)
> preds = forecaster.predict(steps=24)
>
> # 3. Reconciliar
> preds_rec = reconcile(preds, hierarchy, method=MinTrace("mint_shrink"),
>                       residuals=forecaster.out_sample_residuals_)
>
> # Probabilístico: reconciliar cada trayectoria de bootstrapping
> samples = forecaster.predict_bootstrapping(steps=24, n_boot=500)
> samples_rec = reconcile(samples, hierarchy, method=MinTrace("mint_shrink"), ...)
>
> # 4. Backtesting con reconciliación dentro de cada fold y métricas por nivel
> metrics, preds_bt = backtesting_forecaster_multiseries(
>     forecaster, series_all, cv=cv, metric="mean_absolute_error",
>     reconciler=MinTrace("mint_shrink"), hierarchy=hierarchy,
> )
> ```
>
> Decisiones de diseño que propondría:
>
> Un Hierarchy explícito que guarda la matriz S (dispersa, con scipy) y las etiquetas de
> nivel. Desde el principio aceptaría jerarquías agrupadas (cruces como zona × tipo de
> cliente), no solo árboles. Con la matriz S no cuesta más y evita rehacerlo después.
>
> Funciones antes que un forecaster nuevo. reconcile() funciona con cualquier forecaster,
> incluidos los fundacionales y los estadísticos, sin tocar las clases que ya existen. Un
> ForecasterHierarchical envolvente, si hace falta, vendría después.
>
> Métodos iniciales: BottomUp, TopDown (proporciones históricas y de la previsión),
> MiddleOut y MinTrace (ols, wls_struct, wls_var, mint_shrink). Con opción de no
> negatividad, que en energía y retail es imprescindible.
>
> Sin dependencias nuevas: numpy y scipy bastan.
>
> **5. Fases y esfuerzo**
>
> He hecho la estimación en horas porque dedicáis unas 40 al mes. Tómala como una cifra
> aproximada para planificar, no como un compromiso.
>
> | Fase | Contenido | Horas aprox. |
> |---|---|---|
> | 1. MVP | Hierarchy, aggregate, reconcile con BU, TD, MiddleOut, MinT; tests; una guía | 60 a 80 |
> | 2. Evaluación | Integración en backtesting, métricas por nivel, gráficos por nivel | 40 a 60 |
> | 3. Probabilístico | Reconciliar bootstrapping y conformal sobre lo ya reconciliado | 40 a 60 |
> | 4. Temporal | Jerarquías temporales (15 min, hora, día) y cruces entre tiempo y estructura | 80 o más |
>
> Con vuestra dedicación actual, las fases 1 y 2 ocupan unos 3 o 4 meses. Las fases 3 y 4
> encajan mejor como entregables financiados.
>
> **6. Validación y escaparate**
>
> Paridad: comparar en datos de referencia (turismo australiano, M5) que los métodos dan los
> mismos números que hierarchicalforecast. Da credibilidad inmediata.
>
> Diferenciación: un notebook de energía con modelo global, reconciliación, intervalos
> coherentes y backtesting por niveles, todo con skforecast. Si encontráis un dataset
> público español por niveles o sistemas eléctricos, mejor todavía para el curso y para los
> consorcios.
>
> Material de curso: encaja directamente en la formación que dais a empresas.
>
> **7. Riesgos**
>
> Rendimiento: con jerarquías grandes (M5 tiene unas 42.000 series), la covarianza de MinT
> y la matriz S hay que tratarlas como dispersas y con estimación shrinkage desde el
> principio.
>
> Que el alcance crezca: el estado del arte avanza rápido. En 2026 han aparecido métodos que
> combinan información en la propia reconciliación y formulaciones bayesianas centradas en
> un nivel. Me ceñiría a los clásicos bien hechos y dejaría lo nuevo para extensiones.
>
> Formatos: conviene decidir pronto cómo se identifica cada nodo (ids con separador o tabla
> de claves) para no romper la API después.
