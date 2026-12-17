# BUG-hgb-categorical-array

Detalle de la fila BUG-hgb-categorical-array de [`dev/ROADMAP.md`](../ROADMAP.md) (sección
5). La prioridad, lo que requiere y el orden están en la fila. Este fichero se borra con la
PR que cierre la fila.

## Estado vigente (2026-11-29)

- **Causa**: `configure_estimator_categorical_features` compara el valor actual del
  estimador con el nuevo. El array puede llevar los índices o una máscara booleana. El error
  completo es `ValueError: The truth value of an array with more than one element is
  ambiguous`.
- **Cuándo no falla**: con una lista de Python, con un array de un solo elemento o con
  `categorical_features=None` en el forecaster.
- **Reproducido** (2026-11-26, pandas 2.3.3, scikit-learn 1.9.1): igual en `origin/0.28.x`
  (`a7c7a869d`) y en la rama `fix/ms-fit-numpy-estimator`. Lo encontró el revisor del plan
  de #1548.
- **Sin comprobar**: los demás forecasters (comparten la función), una lista en
  `categorical_features`, `feature_types` de XGBoost como array y la 0.27.0.
- **Documentos que citaba la fila**: Sesión del 2026-11-26.

## Registro literal

Texto que tenía la fila el 2026-11-29, sin cambios, partido en párrafos. Es un registro
acumulado: lo posterior corrige a lo anterior y, si difiere de "Estado vigente", vale
"Estado vigente".

### Qué

`HistGradientBoostingRegressor(categorical_features=np.array([...]))`, con los índices o una
máscara booleana en un array de más de un elemento, y `categorical_features='auto'` en el
forecaster: `fit` falla con `ValueError: The truth value of an array with more than one
element is ambiguous`, un error de numpy que no nombra el parámetro. Viene de comparar el
valor actual del estimador con el nuevo en `configure_estimator_categorical_features`. Con
una lista de Python, con un array de un solo elemento o con `categorical_features=None` en
el forecaster, ajusta

### Estado

Reproducido el 2026-11-26 en `ForecasterRecursiveMultiSeries` y `ForecasterRecursive`, igual
en `origin/0.28.x` (`a7c7a869d`) y en la rama `fix/ms-fit-numpy-estimator` (pandas 2.3.3,
scikit-learn 1.9.1). Lo encontró el revisor del plan de la PR 1 de
BUG-ms-fit-dataframe-categorical. Sin comprobar: los demás forecasters (comparten la
función), una lista en `categorical_features`, `feature_types` de XGBoost como array y la
0.27.0. Junto con CAT-T4 (misma función)

### Detalle

Sesión del 2026-11-26
