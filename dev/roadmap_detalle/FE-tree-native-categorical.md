# FE-tree-native-categorical

Detalle de la fila FE-tree-native-categorical de [`dev/ROADMAP.md`](../ROADMAP.md)
(sección 5). La prioridad, lo que requiere y el orden están en la fila. Este fichero se
borra con la PR que cierre la fila.

## Estado vigente (2026-12-17)

- **Qué hay nuevo**: scikit-learn 1.10 añade el parámetro `categorical_features` (índices,
  máscara o `"from_dtype"`) a `DecisionTreeRegressor`, `DecisionTreeClassifier`,
  `ExtraTreeRegressor`, `ExtraTreeClassifier`, `RandomForestRegressor`,
  `RandomForestClassifier`, `ExtraTreesRegressor` y `ExtraTreesClassifier`
  (scikit-learn #33354, #33972 y #34832). El valor por defecto es `None`; scikit-learn
  anuncia que pasará a `"from_dtype"` en la 1.13. skforecast pasa arrays numpy al
  estimador, así que ese cambio de valor por defecto no le afecta.
- **Qué hace hoy skforecast**: `configure_estimator_categorical_features`
  (`skforecast/utils/utils.py`) solo configura las categóricas nativas de LightGBM,
  CatBoost, XGBoost y HistGradientBoosting. Con un árbol o un bosque de scikit-learn, las
  columnas categóricas llegan con los códigos del `OrdinalEncoder` y el modelo las trata
  como numéricas (cortes por orden de código).
- **Restricciones de scikit-learn 1.10** (comprobadas el 2026-12-17 con 1.10.0):
  - `DecisionTree*` y `RandomForest*`: regresión de una salida y clasificación binaria,
    hasta 255 categorías por columna. Con tres clases, `RandomForestClassifier` falla:
    "Categorical features with splitter='best' are only supported for binary
    classification. Found 3 classes."
  - `ExtraTree*` y `ExtraTrees*`: hasta `2**24 - 1` categorías, multiclase y multisalida
    (cortes por hash aleatorio).
  - `warm_start` no se admite con categóricas.
  - Aceptan NaN en la columna categórica (los NaN del `OrdinalEncoder` de skforecast) y
    una categoría no vista en `predict` no da error.
- **Medidas** (2026-12-17; Linux, 4 CPU, Python 3.12.3, scikit-learn 1.10.0, numpy 2.5.5,
  pandas 2.3.3). Parche de prueba: sustituir `configure_estimator_categorical_features`
  en `skforecast.recursive._forecaster_recursive` por una versión que, para
  `RandomForestRegressor` y `ExtraTreesRegressor`, hace
  `estimator.set_params(categorical_features=[X_train_features_names_out_.index(c) for c in categorical_features_names_in_])`
  y deja el resto igual. Scripts no versionados.

  `bike_sharing` (`fetch_dataset`), objetivo `users`; exógenas `weather`, `hour`,
  `weekday` y `month` como `category`, más `temp`, `hum`, `windspeed` y `holiday`;
  `ForecasterRecursive` con `lags=[1, 2, 3, 23, 24, 25, 168]`; `backtesting_forecaster`
  sin refit, `steps=24`, los últimos 90 días como test; 100 árboles, `max_depth=12`,
  `min_samples_leaf=5`, `random_state=0`:

  | Estimador | MAE ordinal (actual) | MAE nativa | Tiempo actual | Tiempo nativa |
  |---|---|---|---|---|
  | `RandomForestRegressor` | 54,56 | 52,61 (−3,6 %) | 2,9 s | 3,2 s |
  | `ExtraTreesRegressor` | 53,46 | 54,94 (+2,8 %) | 1,8 s | 1,9 s |

  Datos sintéticos (3 semillas, 3000 horas, AR(1) más el efecto de una exógena de 30
  categorías con efecto aleatorio, es decir, no monótono en el código; `lags=3`; 100
  árboles, `max_depth=8`; MAE medio de predicciones a 24 pasos desde 5 orígenes): MAE de
  0,687 a 0,505 con `RandomForestRegressor` y de 1,367 a 1,034 con
  `ExtraTreesRegressor`. Es el caso más favorable posible: sirve para confirmar que el
  parche funciona, no para estimar la ganancia.
- **Lectura**: ganancia clara pero moderada con RandomForest en datos reales; con
  ExtraTrees, peor en datos reales. No basta para activarlo por defecto.
- **Falta, antes de decidir**:
  - Medir con más datasets con exógenas categóricas y, sobre todo, con
    `ForecasterRecursiveMultiSeries` y `encoding='ordinal_category'`, donde el
    identificador de la serie es una categórica (hipótesis sin medir: es donde más puede
    ganar).
  - Decidir si se activa con `categorical_features='auto'` (por defecto) o solo cuando el
    usuario lo pida. Por defecto, el mismo código daría otros resultados según la versión
    de scikit-learn instalada (el mínimo de skforecast es 1.6).
  - Decidir si entran ExtraTrees y los clasificadores. En `ForecasterRecursiveClassifier`,
    `_check_categorical_support` tendría que distinguir la clasificación binaria
    (RandomForest y DecisionTree) de la multiclase.
- **Alcance si se hace**: `configure_estimator_categorical_features`,
  `_get_estimator_categorical_set_params` y `_restore_estimator_categorical_set_params`
  (`skforecast/utils/utils.py`), con una guarda de versión (scikit-learn >= 1.10) y un
  aviso o error claro por encima de 255 categorías; los tests de los cuatro forecasters
  de regresión; la guía `categorical-features.ipynb`; `tools/ai/llms-base.txt` y las
  skills `feature-engineering` y `choosing-a-forecaster`; nota en
  `docs/releases/releases.md`.
- **Orden**: toca la misma función que CAT-T4, BUG-hgb-categorical-array y
  BUG-categorical-config-spurious-warning: después de ellos, no a la vez.
