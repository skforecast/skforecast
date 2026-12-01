# API-public-matrices-none-category

Detalle de la fila API-public-matrices-none-category de [`dev/ROADMAP.md`](../ROADMAP.md)
(sección 5). La prioridad, lo que requiere y el orden están en la fila. Este fichero se
borra con la PR que cierre la fila.

## Estado vigente (2026-11-29)

- **Qué falta**: que `create_train_X_y` y `create_predict_X` de `ForecasterRecursive`,
  `ForecasterRecursiveClassifier`, `ForecasterDirect` y `ForecasterDirectMultiVariate`
  devuelvan la exog `category` sin gestionar (con `categorical_features=None` o con una
  lista que la omite) con sus valores, como float, que es lo que recibe el estimador. Los
  cuatro a la vez. Hoy la devuelven con su dtype, y `forecaster.estimator.predict(X_train)`,
  o SHAP sobre esa matriz, no reproduce al forecaster, porque LightGBM lee los códigos de la
  `category`.
- **Hecho en multiserie** (#1548), que sirve de modelo: una llamada a
  `_category_columns_to_values` al final de `create_train_X_y`, y en `create_predict_X` las
  columnas `category` quedan fuera de su `astype` final. `_create_train_X_y` y
  `exog_dtypes_out_` no cambian.
- **Medido** (2026-11-27, LightGBM, pandas 3.1.1, categorías 10..60): en
  `ForecasterRecursive`, la diferencia máxima entre `estimator.predict` de la matriz pública
  y el forecaster es 10,85 en entrenamiento y 3,71 en predicción. Con `'auto'` coinciden
  siempre.
- **Segundo fallo, mismo arreglo**: `create_predict_X` devuelve NaN donde el estimador
  recibe un valor que no es una categoría del entrenamiento (la exog de `predict` trae la
  columna con otras categorías o como entero, que `check_exog_dtypes` acepta), porque la
  vuelta al dtype `category` de `exog_dtypes_out_` lo pierde. Medido en
  `ForecasterRecursive`, `ForecasterDirect` y `ForecasterDirectMultiVariate` (entrenamiento
  10, 20, 30; `predict` recibe 40). `ForecasterRecursiveClassifier` tiene el mismo `astype`,
  sin ejecutar. Con backtesting y `return_predictors` no ocurre.
- **Al implementarlo**: no volver a pasar la columna convertida por `astype`. Cambia la
  salida pública, así que lleva nota de versión.
- **Sin decidir**: la propuesta está sin valorar, y su prioridad (P3) es también una
  propuesta.
- **Hallazgo aparte, sin fila propia**: con CatBoost y categóricas gestionadas (`'auto'` o
  una lista), las dos matrices públicas dan `CatBoostError`, porque esas columnas salen como
  float y CatBoost las quiere enteras (medido en la rama del arreglo con pandas, #1548, y en
  su base).

## Registro literal

Texto que tenía la fila el 2026-11-29, sin cambios, partido en párrafos. Es un registro
acumulado: lo posterior corrige a lo anterior y, si difiere de "Estado vigente", vale
"Estado vigente".

### Qué

Con `categorical_features=None` (o una lista que la omite), `create_train_X_y` y
`create_predict_X` devuelven la exog `category` sin gestionar con su dtype, pero el
estimador recibe sus valores como columna numérica: `forecaster.estimator.predict(X_train)`,
o SHAP sobre esa matriz, no reproduce lo que hace el forecaster, porque LightGBM lee los
códigos de la `category`. Pasa en todos los forecasters; en multiserie, con la PR 1 de
BUG-ms-fit-dataframe-categorical, también en la matriz de entrenamiento.

Propuesta: convertir la columna a sus valores al crear la matriz, en todos los forecasters a
la vez

### Estado

Propuesto el 2026-11-27 (revisión final de la PR 1 de BUG-ms-fit-dataframe-categorical), sin
valorar.

Medido ese día (LightGBM, pandas 3.1.1, categorías 10..60; diferencia máxima entre
`estimator.predict` de la matriz pública y el forecaster, entrenamiento / predicción):
`ForecasterRecursive` hoy, 10,85 / 3,71; multiserie en la base, 0 / 6,61; multiserie con la
rama, 10,76 / 3,91. Con `'auto'` coinciden siempre.

Descartado hacerlo solo en multiserie (Joaquín, 2026-11-27): quedaría distinto de los demás,
y cambia `exog_dtypes_out_`, que `predict` compara con los dtypes de la exog que recibe
(deducido del código, sin ejecutar). Cambia la salida pública: nota de versión. Los
docstrings de multiserie y la nota de versión de la PR 1 ya lo dicen.

**Medido el 2026-11-27 con el arreglo con pandas** (rama `fix/ms-category-exog-values`,
pandas 3.1.1, categorías 10..60, `None` y lista sin la columna; `estimator.predict` de la
matriz de `create_train_X_y` y de la de `create_predict_X`, frente al forecaster): con el
estimador entrenado con un DataFrame ya no es solo una diferencia. LightGBM da `ValueError:
train and valid dataset categorical_feature do not match`; CatBoost, `CatBoostError`
(columna `category` fuera de `cat_features`); XGBoost, con y sin `enable_categorical`, un
resultado distinto en silencio (diferencia máxima 60,7 con `None` y 38,3 con la lista),
porque lee los códigos; HistGradientBoosting coincide. En la base esa matriz sí reproducía
el modelo entrenado (era `predict` el que no). La cifra anterior de "multiserie con la rama"
es de la versión con numpy de la PR 1 (deducido: sin `pandas_categorical`, LightGBM acepta
la `category` y lee sus códigos).

**Hecho para multiserie el 2026-11-27**, en la misma PR del arreglo con pandas, #1548
(Joaquín lo reconsideró tras la revisión final, porque esa PR rompía una matriz que en la
base reproducía el modelo): `create_train_X_y` y `create_predict_X` devuelven la columna con
sus valores, como float (una llamada a `_category_columns_to_values` al final de
`create_train_X_y`, y en `create_predict_X` las columnas `category` quedan fuera de su
`astype` final; `_create_train_X_y` y `exog_dtypes_out_` no cambian). Medido:
`estimator.predict` de las dos matrices coincide con el forecaster en LightGBM, XGBoost e
HistGradientBoosting con `None` y con lista, y en CatBoost con `None`.

**Queda para los demás forecasters**, que siguen devolviendo `category`. En ellos, además,
`create_predict_X` devuelve NaN donde el estimador recibe un valor que no es una categoría
del entrenamiento (la exog de `predict` trae la columna con otras categorías o como entero,
que `check_exog_dtypes` acepta): la vuelta al dtype `category` de `exog_dtypes_out_` lo
pierde. Medido el 2026-11-27 en `ForecasterRecursive`, `ForecasterDirect` y
`ForecasterDirectMultiVariate` (entrenamiento 10, 20, 30; `predict` recibe 40,
`create_predict_X` da NaN); `ForecasterRecursiveClassifier` tiene el mismo `astype` (sin
ejecutar). Ya pasaba en la base de multiserie (15 de 45 casos con pandas 2.3.3 y 3.1.1);
arreglado en multiserie en la misma rama, sacando del `astype` las columnas `category` (las
demás conservan su dtype). Con backtesting y `return_predictors` no ocurre: la exog sale de
un único DataFrame y conserva todas las categorías. Al convertir la columna en los demás
forecasters, no volver a pasarla por `astype`.

Aparte, y ya en la base: con CatBoost y categóricas gestionadas (`'auto'` o lista) las dos
matrices públicas dan `CatBoostError`, porque esas columnas salen como float y CatBoost las
quiere enteras (medido en la base y en la rama)

### Detalle

Sesión del 2026-11-27
