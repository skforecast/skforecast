# CAT-calibrated-native

Detalle de la fila CAT-calibrated-native de [`dev/ROADMAP.md`](../ROADMAP.md) (sección 5).
La prioridad, lo que requiere y el orden están en la fila. Este fichero se borra con la PR
que cierre la fila.

## Estado vigente (2026-11-29)

- **Qué pasa**: calibrar cambia, de paso, cómo se tratan los lags. Afecta al ejemplo de la
  guía `autoregressive-classification-forecasting.ipynb`
  (`CalibratedClassifierCV(HistGradientBoostingClassifier)`).
- **Reproducido** (2026-11-24): con LightGBM, XGBoost, HGB y CatBoost, igual con pandas
  2.3.3 y 3.1.1. No tiene relación con multiserie.
- **Medido para la salida (a) de D-CALIBRATED** (2026-11-24): `CalibratedClassifierCV`
  recorta por los índices de cada fold cualquier argumento de `fit` con tantos elementos
  como filas. Con tantas columnas categóricas como filas de entrenamiento (reproducido con
  `lags=12` y 12 filas), LightGBM deja la mitad de los lags como numéricos sin avisar y
  CatBoost falla en `predict_proba`. Hace falta una guarda: repetir un índice basta y da el
  mismo modelo.
- **Otras guardas de la salida (a)**: con metadata routing activado el envoltorio rechaza el
  argumento; un CatBoost envuelto con categóricas necesita el cast a enteros también en
  `predict`; y no hay que desenvolver un `Pipeline` que esté dentro (CAT-T3).
- **Riesgo**: con LightGBM y pocas filas por categoría el modelo puede empeorar (accuracy de
  1,00 a 0,38 en una prueba sintética; sin envolver, 0,30).
- **Tests**: `test_check_categorical_support_LGBMClassifier` da por soportado el envoltorio.
- **Documentos que citaba la fila**: UTILS §4 T2 (M-17); revisión §5.7.

## Registro literal

Texto que tenía la fila el 2026-11-29, sin cambios, partido en párrafos. Es un registro
acumulado: lo posterior corrige a lo anterior y, si difiere de "Estado vigente", vale
"Estado vigente".

### Qué

`ForecasterRecursiveClassifier` con `CalibratedClassifierCV` alrededor de LightGBM, XGBoost,
HGB o CatBoost dice `use_native_categoricals=True`, pero los lags y la exog categórica
llegan al modelo interno como numéricos: calibrar cambia, de paso, cómo se tratan los lags.
Sin error ni resultados erróneos. Afecta al ejemplo de la guía
`autoregressive-classification-forecasting.ipynb`
(`CalibratedClassifierCV(HistGradientBoostingClassifier)`)

### Estado

Separado de CAT-T2 el 2026-11-25 (decisión de Joaquín). Reproducido el 2026-11-24 en las 4
familias, igual con pandas 2.3.3 y 3.1.1. No tiene relación con multiserie ni con
BUG-ms-fit-dataframe-categorical. Medido el 2026-11-24 para la salida (a) de D-CALIBRATED:
`CalibratedClassifierCV` recorta por los índices de cada fold cualquier argumento de `fit`
con tantos elementos como filas, así que con tantas columnas categóricas como filas de
entrenamiento (reproducido con `lags=12` y 12 filas) LightGBM deja la mitad de los lags como
numéricos sin avisar y CatBoost falla en `predict_proba`: hace falta una guarda (repetir un
índice basta, da el mismo modelo).

Con metadata routing activado el envoltorio rechaza el argumento. Un CatBoost envuelto con
categóricas necesita el cast a enteros también en `predict`. Con LightGBM y pocas filas por
categoría el modelo puede empeorar (accuracy 1,00 a 0,38 en una prueba sintética; sin
envolver, 0,30). Un test (`test_check_categorical_support_LGBMClassifier`) da por soportado
el envoltorio. No desenvolver un `Pipeline` que esté dentro (CAT-T3)

### Detalle

UTILS §4 T2 (M-17); revisión §5.7
