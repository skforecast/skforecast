# CAT-high-cardinality-warning

Detalle de la fila CAT-high-cardinality-warning de [`dev/ROADMAP.md`](../ROADMAP.md)
(sección 5). La prioridad, lo que requiere y el orden están en la fila. Este fichero se
borra con la PR que cierre la fila.

## Estado vigente (2026-11-29)

- **Casos**: un `float` continuo incluido en la lista (cada valor distinto es una categoría)
  o una exog de fechas con `'auto'` (una categoría por fecha).
- **Propuesta**: avisar por cardinalidad (número de categorías frente al número de filas),
  no por dtype, porque un `float` de valores enteros en la lista es un uso legítimo (una
  columna entera con algún NaN pasa a `float`).
- **Por decidir**: el umbral, si aplica a los cinco forecasters con `categorical_features` y
  si las fechas merecen un error en lugar de un aviso.
- **Relacionado, por valorar**: el mismo aviso cuando una columna que el usuario configura
  como categórica tiene valores negativos o muy grandes (también exige elegir un umbral).
  Viene de la fila de DOC-categorical-index-value-range, hecha en #1548.
- **Comprobado** (2026-11-26, LightGBM, pandas 2.3.3, en la rama
  `fix/ms-fit-numpy-estimator`, que no cambia este comportamiento):
  `ForecasterRecursiveMultiSeries` con `categorical_features=['x']` ajusta sin ningún aviso
  tanto si `x` es un `float` de valores enteros como si es continuo. El caso de las fechas
  con `'auto'` lo ejecutó el revisor del plan de #1548: LightGBM, XGBoost e
  HistGradientBoosting predicen sin aviso con todas las categorías desconocidas.
- **Sin comprobar**: los forecasters de una serie y qué umbral separa bien los casos reales.
- **Documentos que citaba la fila**: Sesión del 2026-11-26.

## Registro literal

Texto que tenía la fila el 2026-11-29, sin cambios, partido en párrafos. Es un registro
acumulado: lo posterior corrige a lo anterior y, si difiere de "Estado vigente", vale
"Estado vigente".

### Qué

Aviso cuando una columna que el forecaster codifica como categórica
(`categorical_features='auto'` o una lista) tiene tantas categorías que casi seguro no lo
es: un `float` continuo incluido en la lista (cada valor distinto es una categoría) o una
exog de fechas con `'auto'` (una categoría por fecha). En `predict` casi todos los valores
son categorías no vistas y el modelo predice sin aviso. Propuesta: avisar por cardinalidad
(número de categorías frente al número de filas), no por dtype, porque un `float` de valores
enteros en la lista es un uso legítimo (una columna entera con algún NaN pasa a `float`).

Por decidir: el umbral, si aplica a los cinco forecasters con `categorical_features` y si
las fechas merecen un error en lugar de un aviso

### Estado

Propuesto el 2026-11-26 (sesión de la PR 1 de BUG-ms-fit-dataframe-categorical), sin
valorar. Comprobado ese día en la rama `fix/ms-fit-numpy-estimator` (LightGBM, pandas 2.3.3;
la rama no cambia este comportamiento): `ForecasterRecursiveMultiSeries` con
`categorical_features=['x']` ajusta sin ningún aviso tanto si `x` es un `float` de valores
enteros como si es continuo. El caso de las fechas con `'auto'` lo ejecutó el revisor del
plan de esa PR (LightGBM, XGBoost e HistGradientBoosting predicen sin aviso con todas las
categorías desconocidas).

Sin comprobar: los forecasters de una serie y qué umbral separa bien los casos reales

### Detalle

Sesión del 2026-11-26
