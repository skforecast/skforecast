# Plan: reconciliación jerárquica (FEAT-hier-*)

Plan para que skforecast produzca previsiones coherentes en series organizadas en
jerarquías (total, zonas, subestaciones; total, región, tienda, producto): qué condiciona
el código actual, qué se ha medido en M5, el diseño propuesto, las fases y las decisiones
abiertas.

**Estado:** plan escrito el 2026-12-13 sobre `0.28.x` (`35860b4`), sin implementar. Nada
del paquete se ha tocado. Todo lo que dice este documento sobre prioridad, alcance y
decisiones es una propuesta, por valorar.

**Filas del roadmap:** FEAT-hier-reconcile, FEAT-hier-backtesting, FEAT-hier-probabilistic
y FEAT-hier-temporal (sección 5). Decisiones: D-HIER (sección 6 de este documento).
Orden: cadena C15.

**Resumen:**

1. La coherencia entre niveles es una necesidad real, se resuelve con álgebra lineal
   (numpy y scipy, sin dependencias nuevas) y en M5 mejora entre un 7 y un 18 % el error
   del total sin empeorar el nivel de abajo.
2. Dos piezas de skforecast que parecen reutilizables no lo son tal cual: los residuos
   guardados en los forecasters no sirven para estimar la covarianza de MinT (no tienen
   fechas), y reconciliar las muestras de `predict_bootstrapping` da intervalos muy
   estrechos en los niveles agregados (cobertura del 33 al 41 % en el total, con un 80 %
   nominal), porque se muestrean de forma independiente para cada serie.
3. MinT no es automáticamente el mejor método: en M5, bottom-up y `wls_var` igualan o
   mejoran a `mint_shrink`, y `ols` empeora entre un 14 y un 25 % los niveles de abajo. Lo
   valioso es poder comparar métodos en backtesting, por nivel.
4. Propuesta: módulo propio `skforecast.hierarchical` en tres fases (reconciliación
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
proyección a mano. No hay ningún issue en GitHub que lo pida (búsqueda del 2026-12-13 con
"hierarchical" y "reconciliation"); la motivación es del equipo: formación a empresas y
proyectos de energía.

## 2. Punto de partida en el código

| Pieza | Qué hay hoy | Consecuencia para el diseño |
|---|---|---|
| Datos de ejemplo | El dataset `m5` ya trae las columnas de la jerarquía (`store_id`, `dept_id`, `cat_id`, `state_id`) | Se puede documentar con un dataset que ya existe |
| Formato de las predicciones | `ForecasterRecursiveMultiSeries`, `ForecasterDirectMultiVariate`, `ForecasterRnn` y `ForecasterFoundation` devuelven el mismo formato largo (`level`, `pred`; `pred_boot_*` en `predict_bootstrapping`) | Una función `reconcile` sobre ese formato sirve para todos, sin tocarlos |
| Residuos guardados | `in_sample_residuals_` y `out_sample_residuals_` son arrays 1D por serie, sin fechas, submuestreados con reemplazo a 10.000 valores (`_binning_in_sample_residuals`, `set_out_sample_residuals`) y, en el modo por bins, repartidos por bins. Las series no quedan alineadas en el tiempo, que es lo que necesita una covarianza | `W` se estima con una matriz de errores alineados por fecha, que ya da la salida del backtesting (columnas `level`, `fold`, `step`, `y_true`, `pred`) |
| Bootstrapping multiserie | `_recursive_predict_bootstrapping` recibe residuos muestreados con un `rng.choice` distinto para cada serie: los errores de las series son independientes. Al sumar, la varianza de los niveles agregados sale muy pequeña (sección 3) | Hace falta muestreo conjunto (la misma fecha para todas las series). Es el trabajo de la fase 3 |
| Modelo global | Un `ForecasterRecursiveMultiSeries` puede entrenarse con todos los nodos o solo con las series de abajo. Medido: los dos caminos dan resultados parecidos (sección 3) | Se documentan las dos opciones |
| Backtesting | `backtesting_forecaster_multiseries` ya tiene muchos caminos (refit, intervalos, `n_jobs`, varios forecasters) y hay otras cuatro funciones de backtesting | Una función que reconcilia la salida del backtesting por fold (`reconcile_backtesting`) sirve para todas sin tocarlas |
| Jerarquías temporales | Los forecasters de skforecast son de una frecuencia: cada nivel temporal (15 minutos, hora, día) necesitaría su forecaster y una forma de alinear índices de distinta frecuencia | Fila aparte, P4, solo con demanda o financiación |

### Alternativas consideradas

1. **Dependencia opcional de una librería externa de reconciliación** (un adaptador).
   Descartada: una dependencia externa para una función central, con su propio formato y su
   ritmo de versiones, para ahorrar unas 300 líneas de álgebra lineal. Lo difícil
   (backtesting sin fugas, muestreo conjunto, formatos) habría que hacerlo igual en
   skforecast.
2. **Un `ForecasterHierarchical` envolvente.** Después, si hace falta: obligaría a
   duplicar `fit`, `predict`, los intervalos, el guardado y las búsquedas, y no serviría
   para los forecasters ya existentes.
3. **Módulo propio de funciones (recomendada).** Lo que propone la sección 4.

## 3. Medidas en M5

**Montaje.** Ventas diarias de M5 agregadas a 70 series tienda × departamento, y una
jerarquía agrupada de 112 nodos: total (1), estado (3), tienda (10), departamento (7),
estado × departamento (21) y tienda × departamento (70). Datos desde 2013-01-01. Un
`ForecasterRecursiveMultiSeries` con LightGBM (400 árboles, `learning_rate=0.05`,
`num_leaves=63`), lags 1 a 7, 14, 21 y 28, medias móviles de 7 y 28 días,
`StandardScaler` por serie, `encoding='ordinal_category'` y día de la semana, del mes y mes
como exógenas. Test: 6 folds de 28 días sin reentrenar; validación: los 6 × 28 días
anteriores, cuyos errores estiman `W`. Dos ventanas de test: la final (del 2016-01-04 al
2016-06-19) y otra 168 días antes (del 2015-07-20 al 2016-01-03). Error: MASE con la escala
del naive estacional de 7 días en el entrenamiento, medio por nivel. Entorno: Python
3.12.3, numpy 2.5.5, pandas 3.1.2, scikit-learn 1.10.0, LightGBM 4.7.0, skforecast `0.28.x`
(`35860b4`). Cada script tarda menos de 30 segundos.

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
   bottom-up, `wls_var` y `mint_shrink`), porque la mayoría de los nodos están abajo: el
   valor está en la coherencia y en los niveles altos, y así hay que contarlo.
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

## 4. Diseño propuesto

### 4.1 Módulo y vocabulario

Módulo nuevo `skforecast.hierarchical`, solo funciones y una clase de datos; no cambia
ningún forecaster ni ninguna función de backtesting (salvo D7).

Vocabulario: en skforecast, `level` ya significa el identificador de una serie (columna
`level` de las predicciones, argumento `levels` de `predict`). Para no confundir, cada serie
de la jerarquía es un **nodo** (y su id es el `level` de skforecast) y cada fila de la
jerarquía (total, estado, tienda...) es una **agregación**. Nombres en D1.

### 4.2 `Hierarchy`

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
- Jerarquías agrupadas (cruces como zona × tipo de cliente) desde el principio: con `S` no
  cuesta más. Top-down y middle-out solo valen para árboles estrictos.
- Ids de los nodos agregados: valores de las claves unidos por un separador (`"CA"`,
  `"CA/CA_1"`, `"CA/FOODS_1"`) (D2). Error claro si un id agregado coincide con el de una
  serie de abajo o si el separador aparece en las claves.
- `Hierarchy.from_S(S_df)` para usar una matriz de agregación construida fuera de
  skforecast, y `to_frame()` para inspeccionarla.

### 4.3 `aggregate`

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

### 4.4 `reconcile`

```python
from skforecast.hierarchical import reconcile

preds = forecaster.predict(steps=28)                       # columnas: level, pred
preds_rec = reconcile(preds, hierarchy, method="wls_var", residuals=errors)
```

- **Entrada:** la salida de `predict` (`level`, `pred`), de `predict_bootstrapping`
  (`level`, `pred_boot_*`, se reconcilia cada columna) o de un backtesting (sección 4.6).
  Los cuantiles y los intervalos (`lower_bound`, `upper_bound`, `q_*`) no se pueden
  reconciliar de forma lineal: error que lo explica y remite a las muestras (4.7).
- **Salida:** el mismo formato, con todos los nodos de la jerarquía.
- **Métodos de la fase 1:** `bottom_up`; `top_down` con proporciones de la previsión y con
  proporciones históricas medias (solo árboles); `ols`, `wls_struct`, `wls_var`,
  `mint_shrink` y `mint_cov` (este último solo si hay más fechas que nodos; si no, error que
  sugiere `mint_shrink`). Middle-out, después si se pide: es top-down desde un nivel más
  bottom-up hasta él. Método como texto (`method="mint_shrink"`), al estilo de
  `method='conformal'` de skforecast, en lugar de clases (D1); sin método por defecto (D3).
- **Nodos que faltan:** bottom-up solo necesita los de abajo; los demás métodos necesitan
  todos. Error con la lista de los que faltan.
- **No negatividad** (`nonnegative=True`, imprescindible en energía y retail): D5.
  Propuesta: en la fase 1, recortar a cero las series de abajo reconciliadas y volver a
  agregar (coherente y barato); el problema cuadrático exacto con
  `scipy.optimize.lsq_linear`, solo si una medida muestra diferencia.
- **Escala.** `S` dispersa siempre. `W` densa (`mint_shrink`, `mint_cov`) cuesta `n²`:
  8 × 5.000² = 200 MB; para la jerarquía completa de M5 (42.840 nodos, 30.490 abajo) serían
  14,7 GB, imposible. Con `W` diagonal (`ols`, `wls_struct`, `wls_var`), `S' W⁻¹ S` es
  dispersa y se resuelve con `scipy.sparse.linalg` sin formar nada denso. Criterio de la
  fase 1: la jerarquía completa de M5 con los métodos diagonales en segundos y memoria
  acotada; los métodos densos, con un error claro por encima de un número de nodos.

### 4.5 Residuos para `W`

`W` necesita errores alineados por fecha (una fila por fecha, una columna por nodo). Los
residuos guardados en los forecasters no lo son (sección 2), así que salen de un
backtesting:

```python
_, bt_val = backtesting_forecaster_multiseries(forecaster, series_all, cv=cv_val, ...)
preds_rec = reconcile(preds, hierarchy, method="mint_shrink", residuals=bt_val)
```

`residuals` acepta la salida de un backtesting (se calcula `y_true - pred` y se pasa a
ancho por fecha y paso) o una matriz ancha de errores ya hecha. Errores de varios pasos
agrupados: es lo medido en la sección 3. Con folds solapados (`fold_stride < steps`) el
backtesting conserva una sola predicción por fecha (D-BUG02 del roadmap): sirve igual para
`W`, pero conviene decirlo en el docstring.

### 4.6 Backtesting con reconciliación por fold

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
  no). Se evalúa como se usaría en producción, sin fugas de información.
- Métricas por método, nodo y agregación, con las métricas de skforecast (incluidas las
  escaladas, que necesitan `y_train`). Una tabla como la de la sección 3 sale en una
  llamada; es la pieza que permite elegir método con datos.
- Funciona con la salida de `backtesting_forecaster_multiseries` y de
  `backtesting_foundation` en multiserie, sin tocarlas. Parámetros nuevos en esas
  funciones, solo si después hay demanda.
- Gráfico por agregación: opcional, al final de la fase 2 si cabe.

### 4.7 Previsiones probabilísticas coherentes

El problema medido: las muestras de `predict_bootstrapping` son independientes entre
series y reconciliarlas da intervalos agregados muy estrechos (sección 3). Dos caminos (D7):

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

### 4.8 Fuera de alcance

- Jerarquías temporales y cruzadas (FEAT-hier-temporal, P4): cada frecuencia necesita su
  forecaster y una forma de alinear índices de distinta frecuencia.
- Métodos de reconciliación más allá de los clásicos de 4.4 (por ejemplo, los que aprenden
  la matriz de reconciliación, los bayesianos o los de muestreo por permutación): extensiones
  si hay demanda.
- Un `ForecasterHierarchical`, parámetros de jerarquía en las búsquedas de hiperparámetros
  (optimizar la métrica reconciliada) y guardar la jerarquía con el forecaster.

## 5. Fases, filas y criterio de terminado

Horas aproximadas para planificar (el equipo dedica unas 40 al mes), no un compromiso.

| Fase y fila | Contenido | Esfuerzo |
|---|---|---|
| 1. FEAT-hier-reconcile | `Hierarchy`, `aggregate`, `reconcile` con los métodos de 4.4, `residuals` desde un backtesting, no negatividad por recorte, `S` dispersa y la prueba de escala con M5 completo; tests con valores fijos y un script en `dev/` que contrasta los resultados con una implementación de referencia independiente; página de API | L (60 a 80 h) |
| 2. FEAT-hier-backtesting | `reconcile_backtesting` con `W` de validación o de folds anteriores, métricas por agregación, guía de usuario con M5 (y energía si hay un dataset público por niveles), skill de usuario y contexto IA | M a L (40 a 50 h) |
| 3. FEAT-hier-probabilistic | Muestras conjuntas (4.7 a), reconciliación de muestras, intervalos calibrados con `bt_rec`, cobertura por agregación en la guía; decisión sobre 4.7 (b) | L (40 a 60 h) |
| 4. FEAT-hier-temporal | Jerarquías temporales y cruzadas | L (80 h o más), P4 |

Fases 1 y 2: entre 100 y 130 horas, unos 3 meses con la dedicación actual. Fases 3 y 4,
mejor como entregables con financiación.

**Terminado en cada fase:** tests del módulo, `verify`; docstrings NumPy; página de API en
`docs/api/` y entrada en `mkdocs.yml`; `tools/ai/llms-base.txt`, una skill nueva
`skills/hierarchical-forecasting/` (o una sección de `forecasting-multiple-series`, a
decidir con el tamaño) y regeneración del contexto IA (`ai-context-sync`); nota en
`docs/releases/releases.md`.

**Validación y documentación:**

- Corrección: los tests fijan los valores de cada método en un caso pequeño calculado a
  mano y en M5; el script de `dev/` los contrasta con una implementación de referencia
  independiente.
- Guía con M5: modelo global, comparación de métodos por agregación en backtesting y, en la
  fase 3, intervalos coherentes. Con un dataset público de energía por niveles (por
  ejemplo, demanda por sistemas eléctricos), una segunda guía para la formación y los
  proyectos de energía.

## 6. Decisiones (D-HIER)

| ID | Pregunta | Propuesta |
|---|---|---|
| D1 | Nombres: módulo, objeto, métodos como texto o como clases, y cómo se llama cada fila de la jerarquía | `skforecast.hierarchical`, `Hierarchy`, `method="..."` como texto, "agregación" para las filas (`aggregations=`) porque `level` ya es el id de una serie |
| D2 | Ids de los nodos agregados | Valores de las claves unidos por `"/"` (`"CA/CA_1"`) y `"total"` para la raíz, ambos configurables; error si chocan con un id de abajo |
| D3 | Método por defecto de `reconcile` | Ninguno: `method` obligatorio. La guía recomienda comparar `bottom_up`, `wls_var` y `mint_shrink` con `reconcile_backtesting`. Alternativa: `wls_var`, el más estable de lo medido (una sola fuente de datos) |
| D4 | De dónde salen los errores para `W` | De un backtesting (o una matriz ancha de errores); nunca de los residuos guardados en el forecaster |
| D5 | No negatividad | Recorte a cero de las series de abajo y nueva agregación en la fase 1; problema cuadrático exacto solo si se mide diferencia |
| D6 | Formato de salida de `aggregate` y series de distinta longitud | El mismo formato que la entrada; error si falta un hijo en una fecha, salvo `fill_value` explícito |
| D7 | Muestreo conjunto en el módulo o en los forecasters | En el módulo (4.7 a); en los forecasters solo si no basta |

## 7. Riesgos

- **Escala:** `W` densa con jerarquías grandes (4.4). Se mide en la fase 1 con M5 completo.
- **Vender una mejora que en la media no se ve:** con muchos nodos abajo, la media de todos
  los nodos apenas cambia (sección 3). La guía y la comunicación se centran en coherencia y
  niveles altos, con las tablas por agregación.
- **Intervalos mal calibrados con MinT** (sección 3): por eso la fase 3 mide cobertura por
  agregación y ofrece la calibración con `bt_rec`.
- **Que crezca el alcance:** el estado del arte avanza rápido; el plan se ciñe a los
  métodos clásicos y deja los nuevos para extensiones.
- **Formato de los ids:** decidir D1 y D2 antes de publicar nada; cambiarlos después rompe el
  código de los usuarios.
- **Demanda sin medir:** no hay issues ni discusiones que lo pidan. Lo justifica la
  estrategia del equipo; las visitas a la guía tras la fase 2 dirán si compensa seguir con
  la 3.

## 8. Cómo repetir las medidas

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
`pyarrow`.
