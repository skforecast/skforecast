# BUG-catboost-cat-features-list

Detalle de la fila BUG-catboost-cat-features-list de [`dev/ROADMAP.md`](../ROADMAP.md)
(sección 5). La prioridad, lo que requiere y el orden están en la fila. Este fichero se
borra con la PR que cierre la fila.

## Estado vigente (2026-11-29)

- **Salidas para el usuario**: con una tupla (`cat_features=(0,)`) se puede. Y con un
  estimador que no esté dentro de un `Pipeline` no hace falta pasarlo, porque
  `categorical_features` ya lo configura.
- **Opciones en skforecast**: capturar ese `RuntimeError` en `__init__` y explicar las dos
  salidas, o una frase en `categorical-features.ipynb`.
- **Reproducido** (2026-11-25, CatBoost 1.2.10, scikit-learn 1.9.1): `clone` falla con la
  lista de índices y con la de nombres (`cat_features=['c']`), y funciona con la tupla y con
  un estimador ajustado con `cat_features` en `fit`. `ForecasterRecursive`,
  `ForecasterRecursiveMultiSeries` y `ForecasterDirect` fallan al crearse.
- **Origen**: visto al probar `clone` para BUG-catboost-refit-categorical. Parece
  catboost#3078 (por el título de una búsqueda, sin abrir el issue).
- **Documentos que citaba la fila**: `dev/categorical_review/repro/clone_check.py`.

## Registro literal

Texto que tenía la fila el 2026-11-29, sin cambios, partido en párrafos. Es un registro
acumulado: lo posterior corrige a lo anterior y, si difiere de "Estado vigente", vale
"Estado vigente".

### Qué

Un estimador de CatBoost con `cat_features` como lista en el constructor
(`CatBoostRegressor(cat_features=[0])`, o `cat_features=['c']`) no se puede pasar a ningún
forecaster: `__init__` clona el estimador y scikit-learn lanza `RuntimeError: Cannot clone
object`. Con una tupla (`cat_features=(0,)`) se puede. Con un estimador que no esté dentro
de un `Pipeline` no hace falta pasarlo, porque `categorical_features` ya lo configura. El
fallo está en CatBoost.

Opciones en skforecast: capturar ese `RuntimeError` en `__init__` y explicar las dos
salidas, o una frase en `categorical-features.ipynb`

### Estado

Reproducido el 2026-11-25 (CatBoost 1.2.10, scikit-learn 1.9.1): `clone` falla con la lista
de índices y con la de nombres y funciona con la tupla y con un estimador ajustado con
`cat_features` en `fit`; `ForecasterRecursive`, `ForecasterRecursiveMultiSeries` y
`ForecasterDirect` fallan al crearse. Visto al probar `clone` para
BUG-catboost-refit-categorical. Parece catboost#3078 (por el título de una búsqueda, sin
abrir el issue)

### Detalle

`dev/categorical_review/repro/clone_check.py`
