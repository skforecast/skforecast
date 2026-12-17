# PERF-ms-train-pandas3

Detalle de la fila PERF-ms-train-pandas3 de [`dev/ROADMAP.md`](../ROADMAP.md) (sección 5).
La prioridad, lo que requiere y el orden están en la fila. Este fichero se borra con la PR
que cierre la fila.

## Estado vigente (2026-12-17)

- **Dato de partida**: con las entradas de py59 (1578 series, 22 exógenas en diccionario, 3
  de texto), `create_train_X_y` pasa de 2,5 s con pandas 2 a 3,2 s con pandas 3.
- **(1) Copia de la exog**: `check_preprocess_exog_multiseries` hace una copia profunda de
  la exog de cada serie (`k: v.copy()`). Propuesta: con `PANDAS_GE_3`, `copy(deep=False)`;
  la copia profunda se queda en pandas 2.
- **(2) Nombres de columna**: `RollingFeatures.transform_batch` y
  `RollingFeaturesClassification.transform_batch` asignan la lista `self.features_names` a
  las columnas en cada llamada (una por serie) y pandas 3 construye cada vez un `Index` de
  texto Arrow. Propuesta: asignar un `pd.Index` creado una sola vez.
- **(3) Texto Arrow**: el `OrdinalEncoder` convierte cada columna de texto Arrow a `object`
  varias veces (9 conversiones para 3 columnas). Propuesta: convertirla una vez antes de
  codificar.
- **Origen y medidas**: evaluación externa de #1530 con 33 artículos de cienciadedatos.net
  (Linux, pandas 3.1.1 con `pyarrow`). Tiempos acumulados de cProfile, pandas 2 / pandas 3:
  (1) 0,20 / 0,55 s; (2) 0,16 / 0,28 s; (3) sin dato / 0,30 s. Sin perfilador la diferencia
  total es de 0,7 s, el 1 % del `fit` con LightGBM: pesa con modelos baratos y con refit en
  cada fold. cProfile infla las funciones pequeñas, así que la ganancia real de (2) serán
  decenas de ms con 1578 series.
- **Antecedente de (1)**: ya estaba visto en P3 §3.1 ("en pandas 3 CoW ya protege") y se
  dejó como estaba (recomendación 7; decisión del 2026-11-14: como rendimiento, solo los
  constructores y las 9 copias).
- **Al implementar (1)**: medir también no copiar, y ampliar
  `test_forecaster_fit_does_not_modify_series_exog_dict` (hoy solo exog numérica) con
  columnas de texto, un transformador in situ y una sola serie.
- **Al implementar (2)**: `features_names` es un atributo público,
  `RollingFeaturesClassification` lo reescribe en `fit` y un objeto guardado con una versión
  anterior no tendrá el `Index` (crearlo en el primer uso). Comprobar antes si poner nombre
  a cada `Series` evita la construcción (el `concat` puede crear el mismo `Index` desde los
  nombres).
- **Al implementar (3)**: revisar las cuatro llamadas al codificador (dos al crear las
  matrices, dos en `predict`) y que `categories_` sea idéntico con valores faltantes. Se
  solapa con la validación V1 de PERF-categorical-codes (ruta para texto).
- **Medir** con pandas 2, pandas 3 sin `pyarrow` y con él.
- **Benchmarks de la 0.28.0 (2026-12-17)**, en la CI, con estimadores triviales. Tiempo de
  `fit` con series y exog en diccionario frente a pandas 2: razón dentro de cada CPU y media
  geométrica de las CPU comunes, según se resuman las 5 repeticiones de cada ejecución con la
  media o con la mediana. Queda fuera el EPYC 9V74: sus ejecuciones con pandas 2 cayeron en
  máquinas más rápidas que las de pandas 3.

  | Series | Resumen | pandas 3 sin `pyarrow` | pandas 3 con `pyarrow` |
  |---|---|---|---|
  | De distinta longitud | Media | 1,06 | 0,91 |
  | De distinta longitud | Mediana | 1,14 | 0,78 |
  | De la misma longitud | Media | 1,04 | 1,02 |
  | De la misma longitud | Mediana | 0,81 | 1,04 |

  Con la media, los cambios son del 2 al 9 %. La mediana da cambios mayores y de signo
  opuesto en los dos casos, pero no es fiable con 5 repeticiones: las llamadas parecen
  repartirse entre dos niveles de tiempo y la mediana salta de uno a otro (causa sin
  investigar). Además, solo hay de 1 a 3 ejecuciones por CPU. No confirma el coste de
  `pyarrow` que describe esta fila (aquí la exog no tiene columnas de texto). Antes de
  optimizar, medirlo en un entorno controlado. No cambia la prioridad. Datos en
  `benchmarks/benchmark.csv` (columnas `pandas_version`, `pyarrow_version` y `cpu_model`).
- **Documentos que citaba la fila**: P3 §3.1; PREP (V1). El informe y sus scripts
  (`prof_fit.py`, `callers_setattr.py`) no están en el repositorio: pedirlos a su autor.

## Registro literal

Texto que tenía la fila el 2026-11-29, sin cambios, partido en párrafos. Es un registro
acumulado: lo posterior corrige a lo anterior y, si difiere de "Estado vigente", vale
"Estado vigente".

### Qué

Tres costes de `_create_train_X_y` de multiserie que pandas 3 con `pyarrow` encarece. Con
las entradas de py59 (1578 series, 22 exógenas en diccionario, 3 de texto),
`create_train_X_y` pasa de 2,5 s con pandas 2 a 3,2 s con pandas 3. (1)
`check_preprocess_exog_multiseries` hace una copia profunda de la exog de cada serie (`k:
v.copy()`): con `PANDAS_GE_3`, `copy(deep=False)`; la copia profunda se queda en pandas 2.
(2) `RollingFeatures.transform_batch` y `RollingFeaturesClassification.transform_batch`
asignan la lista `self.features_names` a las columnas en cada llamada (una por serie) y
pandas 3 construye cada vez un `Index` de texto Arrow: asignar un `pd.Index` creado una sola
vez. (3) El `OrdinalEncoder` convierte cada columna de texto Arrow a `object` varias veces
(9 conversiones para 3 columnas): convertirla una vez antes de codificar

### Estado

Propuesta externa del 2026-11-20 (evaluación de #1530 con 33 artículos de
cienciadedatos.net; Linux, pandas 3.1.1 con `pyarrow`), revisada ese día solo por lectura de
código: sin medir aquí. Tiempos acumulados de cProfile, pandas 2 / pandas 3: (1) 0,20 / 0,55
s; (2) 0,16 / 0,28 s; (3) sin dato / 0,30 s. Sin perfilador la diferencia total es de 0,7 s,
el 1 % del `fit` con LightGBM: pesa con modelos baratos y con refit en cada fold. Por valor:
(1), después (3), y (2) solo de paso (cProfile infla las funciones pequeñas; su ganancia
real serán decenas de ms con 1578 series). (1) ya estaba visto en P3 §3.1 ("en pandas 3 CoW
ya protege") y se dejó como estaba (recomendación 7; decisión del 2026-11-14: como
rendimiento, solo los constructores y las 9 copias).

Al implementar: en (1), medir también no copiar, y ampliar
`test_forecaster_fit_does_not_modify_series_exog_dict` (hoy solo exog numérica) con columnas
de texto, un transformador in situ y una sola serie; en (2), `features_names` es un atributo
público, `RollingFeaturesClassification` lo reescribe en `fit` y un objeto guardado con una
versión anterior no tendrá el `Index` (crearlo en el primer uso), y comprobar antes si poner
nombre a cada `Series` evita la construcción (el `concat` puede crear el mismo `Index` desde
los nombres); en (3), las cuatro llamadas al codificador (dos al crear las matrices, dos en
`predict`) y `categories_` idéntico con valores faltantes. (3) se solapa con la validación
V1 de PERF-categorical-codes (ruta para texto).

Medir con pandas 2, pandas 3 sin `pyarrow` y con él. Junto con PERF-ms-fit-small (misma
función)

### Detalle

Esta fila; P3 §3.1; PREP (V1). El informe y sus scripts (`prof_fit.py`,
`callers_setattr.py`) no están en el repositorio: pedirlos a su autor
