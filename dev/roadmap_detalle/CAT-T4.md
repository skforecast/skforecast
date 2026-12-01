# CAT-T4

Detalle de la fila CAT-T4 de [`dev/ROADMAP.md`](../ROADMAP.md) (sección 5). La prioridad, lo
que requiere y el orden están en la fila. Este fichero se borra con la PR que cierre la
fila.

## Estado vigente (2026-11-29)

- **Decisión D-T4 = (a)** (2026-11-20): avisar una vez en `__init__` cuando el usuario trae
  su propia configuración categórica y `categorical_features` no es `None`, y quitar los
  avisos de `fit`; corregir la nota de la guía.
- **Segundo síntoma, que quitar los avisos de `fit` también resuelve** (reproducido el
  2026-11-26 en `ForecasterRecursive` y `ForecasterRecursiveMultiSeries`, igual en
  `origin/0.28.x`, `a7c7a869d`): con `'auto'`, una exog categórica y ninguna configuración
  propia, XGBoost e HistGradientBoosting emiten el `IgnoredArgumentWarning` en cada `fit` a
  partir del segundo, también tras `set_lags`, porque el forecaster toma por configuración
  del usuario la que él mismo escribió en el estimador en el ajuste anterior.
- **Al implementarlo**: el reset de XGBoost escribe `enable_categorical=False`, pero en
  xgboost 3.4.1 el valor por defecto es `True`, así que no devuelve el estimador a su estado
  por defecto (comprobado el 2026-11-25).
- **Coherencia de los avisos**: el aviso de esta fila recomendará
  `categorical_features=None` para conservar la configuración propia (en multiserie eso daba
  predicciones erróneas hasta #1548, NPREV §11.2), y no debe contradecir el aviso de #1548,
  que recomienda `'auto'`.
- **La guía**: la frase "will have no effect" sigue en `categorical-features.ipynb` tras
  #1548 (comprobado el 2026-11-27).
- **Visto otra vez** en NPREV §9.4.
- **Documentos que citaba la fila**: UTILS §4 T4.

## Registro literal

Texto que tenía la fila el 2026-11-29, sin cambios, partido en párrafos. Es un registro
acumulado: lo posterior corrige a lo anterior y, si difiere de "Estado vigente", vale
"Estado vigente".

### Qué

`categorical_features='auto'` sin categóricas resetea la configuración del usuario y da un
aviso falso en cada refit; la guía `categorical-features.ipynb` dice "will have no effect"

### Estado

Reproducido. D-T4 cerrada el 2026-11-20: (a), avisar una vez en `__init__` cuando el usuario
trae su propia configuración categórica y `categorical_features` no es `None`, y quitar los
avisos de `fit`; corregir la nota de la guía. Después de BUG-ms-fit-dataframe-categorical
(hecho en #1548, sección 13): el aviso recomienda `categorical_features=None` para conservar
la configuración propia, y en multiserie eso daba predicciones erróneas hasta #1548 (NPREV
§11.2).

Visto otra vez en NPREV §9.4. Al implementarlo (visto el 2026-11-24 en CAT-T2, comprobado el
2026-11-25): el reset de XGBoost escribe `enable_categorical=False`, pero en xgboost 3.4.1
el valor por defecto es `True`, así que no devuelve el estimador a su estado por defecto. A
la 0.29 en la selección de la 0.28.0 (2026-11-25); si no entra, la PR 1 de
BUG-ms-fit-dataframe-categorical, que ya edita la guía, debía corregir al menos la frase
"will have no effect" (no lo hizo: sigue en la guía tras #1548, comprobado el 2026-11-27), y
su aviso (que recomienda `'auto'`) no debe contradecir el de esta fila (que recomendará
`None`) para quien trae su propia configuración.

Reproducido el 2026-11-26 (igual en `origin/0.28.x`, `a7c7a869d`, y en la rama
`fix/ms-fit-numpy-estimator`; `ForecasterRecursive` y `ForecasterRecursiveMultiSeries`): con
`'auto'`, una exog categórica y ninguna configuración propia, XGBoost e HistGradientBoosting
emiten el `IgnoredArgumentWarning` en cada `fit` a partir del segundo, también tras
`set_lags`, porque el forecaster toma por configuración del usuario la que él mismo escribió
en el estimador en el ajuste anterior.

Quitar los avisos de `fit` (D-T4) también lo resuelve

### Detalle

UTILS §4 T4
