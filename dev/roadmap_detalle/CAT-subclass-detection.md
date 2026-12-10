# CAT-subclass-detection

Detalle de la fila CAT-subclass-detection de [`dev/ROADMAP.md`](../ROADMAP.md) (sección 5).
La prioridad, lo que requiere y el orden están en la fila. Este fichero se borra con la PR
que cierre la fila.

## Estado vigente (2026-11-29)

- **Efecto**: el modelo es otro. Con CatBoost tampoco se aplica el clon de
  BUG-catboost-refit-categorical (sin efecto mientras las categóricas no lleguen como
  nativas). Mismo síntoma que CAT-T2 (el envoltorio), con otra causa.
- **Reproducido** (2026-11-25; pandas 2.3.3, CatBoost 1.2.10, LightGBM 4.7.0):
  `ForecasterRecursive` con una exog categórica y `categorical_features='auto'`. Con
  `LGBMRegressor`, `categorical_column` es `[3]` y con la subclase `None` (diferencia máxima
  de las predicciones, 2,52); con `CatBoostRegressor`, los índices categóricos son `[3]` y
  con la subclase `[]` (2,03). `_is_fitted_catboost` devuelve `False` para la subclase
  ajustada y el reajuste conserva el objeto.
- **Sin comprobar**: XGBoost y HistGradientBoosting (la misma comprobación por módulo), el
  resto de forecasters y un `Pipeline` dentro de otro (solo se mira el último paso de un
  nivel).
- **Origen**: revisión de código de BUG-catboost-refit-categorical.
- **Documentos que citaba la fila**: `dev/categorical_review/repro/subclass_detection.py`.

## Registro literal

Texto que tenía la fila el 2026-11-29, sin cambios, partido en párrafos. Es un registro
acumulado: lo posterior corrige a lo anterior y, si difiere de "Estado vigente", vale
"Estado vigente".

### Qué

La familia del estimador se reconoce por `type(estimator).__module__`, así que una subclase
definida fuera del paquete del estimador (`class MiLGBM(LGBMRegressor)` en el código del
usuario) no se reconoce: las categóricas nativas no se configuran, sin error ni aviso, y el
modelo es otro. Con CatBoost tampoco se aplica el clon de BUG-catboost-refit-categorical
(sin efecto mientras las categóricas no lleguen como nativas). Mismo síntoma que CAT-T2 (el
envoltorio), con otra causa.

Opciones: reconocer por la jerarquía de clases (`type(estimator).__mro__`) en un único
sitio, o un aviso

### Estado

Reproducido el 2026-11-25 (pandas 2.3.3, CatBoost 1.2.10, LightGBM 4.7.0, sobre la rama de
BUG-catboost-refit-categorical): `ForecasterRecursive` con una exog categórica y
`categorical_features='auto'`. Con `LGBMRegressor`, `categorical_column` es `[3]` y con la
subclase `None` (diferencia máxima de las predicciones, 2,52); con `CatBoostRegressor`, los
índices categóricos son `[3]` y con la subclase `[]` (2,03); `_is_fitted_catboost` devuelve
`False` para la subclase ajustada y el reajuste conserva el objeto.

Sin comprobar: XGBoost y HistGradientBoosting (la misma comprobación por módulo), el resto
de forecasters y un `Pipeline` dentro de otro (solo se mira el último paso de un nivel).
Hallazgo de la revisión de código de BUG-catboost-refit-categorical

### Detalle

`dev/categorical_review/repro/subclass_detection.py`
