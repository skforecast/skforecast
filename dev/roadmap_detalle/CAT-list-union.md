# CAT-list-union

Detalle de la fila CAT-list-union de [`dev/ROADMAP.md`](../ROADMAP.md) (sección 5). La
prioridad, lo que requiere y el orden están en la fila. Este fichero se borra con la PR que
cierre la fila.

## Estado vigente (2026-11-29)

- **Hoy**: la lista es exacta (el docstring dice "a list of column names to be treated as
  categorical"), la codificación solo actúa sobre las columnas listadas y
  `check_exog_dtypes` no se llama (solo con `None`), así que una columna no numérica que
  queda fuera llega sin codificar a la matriz de predictores.
- **Problema 1, texto o `category` de texto fuera de la lista**: no puede ser más que
  categórica y acaba en un `could not convert string to float` del estimador. En multiserie,
  desde #1548, una `category` de texto da un `TypeError` en `fit` que nombra la columna.
- **Problema 2, `category` de enteros fuera de la lista**: no falla. En los forecasters de
  una serie entra como numérica con sus valores y sin aviso. En multiserie era el fallo de
  BUG-ms-fit-dataframe-categorical (códigos en `fit`, valores en `predict`), hecho en #1548;
  con HistGradientBoosting y una `bool` ajustaba y fallaba en `predict`, corregido en #1542.
- **Problema 3**: la lista obliga a enumerar también las columnas que `'auto'` ya detecta,
  cuando su uso real es marcar las que no detecta (un mes 1 a 12 o un id de tienda en
  `int`).
- **Propuesta**: `None`, lo gestiona el usuario (sin cambios); `'auto'`, lo detectado (sin
  cambios); lista, lo detectado más lo listado (una lista vacía equivale a `'auto'`).
- **Ventajas**: una lista incompleta deja de dar un error poco claro o un modelo distinto
  del esperado; modelo mental simple en tres niveles; para el texto no cambia ningún código
  que hoy funcione, porque hoy falla.
- **Desventajas**: una `category` de enteros fuera de la lista pasa de numérica a
  categórica, así que el modelo cambia sin aviso al actualizar en los forecasters de una
  serie (haría falta una entrada en "Before upgrading" y quizá un aviso durante una
  versión); cambia el significado documentado del parámetro y puede diferir de la convención
  de scikit-learn (la lista de HistGradientBoosting parece exacta) y de LightGBM (sin
  comprobar); y se pierde el modo mixto, en el que skforecast codifica unas columnas y un
  `Pipeline` propio las demás (con `None` sigue siendo posible gestionarlo todo uno mismo).
- **Cambios para el usuario**: quien quiera una `category` de enteros como numérica la pasa
  a `int`. Hay que actualizar los docstrings de los cinco forecasters, la guía
  `categorical-features.ipynb`, `llms-base.txt` y los skills.
- **Alternativa**: mantener la lista exacta y lanzar en `fit` un error claro que nombre las
  columnas no numéricas que quedan fuera. Es más explícita y no cambia modelos, pero da un
  error por algo que skforecast puede resolver.
- **Estado de la propuesta**: lo anterior es el razonamiento del 2026-11-24, no un análisis
  cerrado.
- **Qué mirar en la valoración**: reproducir cada caso en los cinco forecasters con pandas 2
  y 3 (los del problema 1 se reprodujeron el 2026-11-19; el de HistGradientBoosting, el
  2026-11-24); la convención de scikit-learn y de LightGBM; una `category` de booleanos, que
  `'auto'` no detecta porque `is_bool_dtype` la da por booleana (deducido del código, sin
  ejecutar); el efecto de `transformer_exog`; cuántos tests fijan el comportamiento actual;
  y si hace falta un ciclo de aviso.
- **Efecto en otras filas**: con (a), el aviso de `category` sin gestionar quedaría solo
  para `None` y el error de texto fuera de la lista sobraría; esa parte está en
  CAT-list-incomplete. No sustituye a la conversión de la `category` de enteros de
  PERF-exog-float-matrix (#1542), que sigue haciendo falta con `None`.
- **Versión**: si se elige (a), no entra en la 0.28.0, porque cambia modelos sin aviso en los
  forecasters de una serie, y con ISSUE-1508 antes. La 0.28.0 llevaría el aviso de
  CAT-list-incomplete como preaviso.

## Registro literal

Texto que tenía la fila el 2026-11-29, sin cambios, partido en párrafos. Es un registro
acumulado: lo posterior corrige a lo anterior y, si difiere de "Estado vigente", vale
"Estado vigente".

### Qué

Que una lista en `categorical_features` signifique "las columnas que detecta `'auto'` más
las de la lista": sirve para forzar la inclusión, no para excluir. Hoy la lista es exacta
(el docstring dice "a list of column names to be treated as categorical"), la codificación
solo actúa sobre las columnas listadas y `check_exog_dtypes` no se llama (solo con `None`),
así que una columna no numérica que queda fuera llega sin codificar a la matriz de
predictores.

**Problema que trata de resolver:** (1) texto o `category` de texto fuera de la lista: no
puede ser más que categórica y acaba en un `could not convert string to float` del
estimador; en multiserie falla en `predict` (BUG-ms-fit-dataframe-categorical, hecho en
#1548: si es una `category` de texto, ahora es un `TypeError` en `fit` que nombra la
columna); (2) `category` de enteros fuera de la lista: no falla, en los forecasters de una
serie entra como numérica con sus valores y sin aviso, y en multiserie es el bug P1 (códigos
en `fit`, valores en `predict`); con HistGradientBoosting y una `bool` ajustaba y fallaba en
`predict` (corregido en PERF-exog-float-matrix, #1542); (3) la lista obliga a enumerar
también las columnas que `'auto'` ya detecta, cuando su uso real es marcar las que no
detecta (un mes 1 a 12 o un id de tienda en `int`).

**Propuesta:** `None`, lo gestiona el usuario (sin cambios); `'auto'`, lo detectado (sin
cambios); lista, lo detectado más lo listado (una lista vacía equivale a `'auto'`).

**Ventajas:** una lista incompleta deja de dar un error poco claro o un modelo distinto del
esperado; modelo mental simple en tres niveles; para el texto no cambia ningún código que
hoy funcione, porque hoy falla.

**Desventajas:** una `category` de enteros fuera de la lista pasa de numérica a categórica,
así que el modelo cambia sin aviso al actualizar en los forecasters de una serie (haría
falta una entrada en "Before upgrading" y quizá un aviso durante una versión); cambia el
significado documentado del parámetro y puede diferir de la convención de scikit-learn (la
lista de HistGradientBoosting parece exacta) y de LightGBM (sin comprobar); se pierde el
modo mixto, en el que skforecast codifica unas columnas y un `Pipeline` propio las demás
(con `None` sigue siendo posible gestionarlo todo uno mismo).

**Cambios para el usuario:** quien quiera una `category` de enteros como numérica la pasa a
`int`; hay que actualizar los docstrings de los cinco forecasters, la guía
`categorical-features.ipynb`, `llms-base.txt` y los skills.

**Alternativa:** mantener la lista exacta y lanzar en `fit` un error claro que nombre las
columnas no numéricas que quedan fuera (más explícita y sin cambio de modelos, pero da un
error por algo que skforecast puede resolver)

### Estado

Propuesto por Joaquín el 2026-11-24, sin valorar: lo anterior es el razonamiento de ese día,
no un análisis cerrado.

**Antes de implementarlo hay que valorarlo de nuevo**, con los casos reproducidos, para
entender bien qué problemas resuelve, sus ventajas, sus desventajas y qué cambia para el
usuario. Qué mirar: reproducir cada caso en los cinco forecasters con pandas 2 y 3 (los
casos (1) vienen de BUG-ms-fit-dataframe-categorical, hecho en #1548, reproducidos el
2026-11-19; el de HistGradientBoosting, el 2026-11-24); la convención de scikit-learn y de
LightGBM; una `category` de booleanos, que `'auto'` no detecta porque `is_bool_dtype` la da
por booleana (deducido del código, sin ejecutar); el efecto de `transformer_exog`; cuántos
tests fijan el comportamiento actual; y si hace falta un ciclo de aviso.

Cambia los puntos (2) y (7) de BUG-ms-fit-dataframe-categorical (D-NP2 = (a')): el aviso de
`category` sin gestionar quedaría solo para `None` y el error de texto fuera de la lista
sobraría. Desde el 2026-11-25 esa parte está en CAT-list-incomplete y la PR 1 de esa fila ya
no espera a la decisión. Si se elige (a), no entra en la 0.28.0 (cambia modelos sin aviso en los
forecasters de una serie, justo antes de publicar) y con ISSUE-1508 antes; la 0.28.0
llevaría el aviso de CAT-list-incomplete como preaviso.

No sustituye a la conversión de la `category` de enteros de PERF-exog-float-matrix, que
sigue haciendo falta con `None`
