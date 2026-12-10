# API-categorical-list-all-category

Detalle de la fila API-categorical-list-all-category de [`dev/ROADMAP.md`](../ROADMAP.md)
(sección 5). La prioridad, lo que requiere y el orden están en la fila. Este fichero se
borra con la PR que cierre la fila.

## Estado vigente (2026-11-29)

- **Idea**: la lista sería "`'auto'` más las numéricas que yo añada". Resolvería de paso el
  texto fuera de la lista (QW-exog-text-not-managed-warning).
- **Por qué se descartó para #1548**: no la simplifica (la conversión existe por `None`, y
  la función y sus tres llamadas se quedan igual) y rompe configuraciones que hoy son
  correctas.
- **Medido** (2026-11-27, pandas 3.1.1): en multiserie, una lista que omite una `category`
  `0..5` ya es coherente y numérica en LightGBM, XGBoost, HistGradientBoosting y Ridge, y
  con #1548 da los mismos números. En `ForecasterRecursive` y `ForecasterDirect`, una lista
  que omite una `category` entera da el mismo MAE que con la columna como entero (etiquetas
  `0..5` y 10..60).
- **A quién limita**: poco y con salida fácil (`astype(int)`): una ordinal guardada como
  `category` que se quiere numérica, datos de parquet con muchas `category`, un
  `transformer_exog` que devuelve `category`.
- **Coste**: es un cambio que rompe código sin un bug detrás, así que lleva nota en "Before
  upgrading". El `DataTypeWarning` de multiserie de #1548 hace de versión suave.
- **Documentos que citaba la fila**: Sesión del 2026-11-27.

## Registro literal

Texto que tenía la fila el 2026-11-29, sin cambios, partido en párrafos. Es un registro
acumulado: lo posterior corrige a lo anterior y, si difiere de "Estado vigente", vale
"Estado vigente".

### Qué

Que una lista en `categorical_features` tenga que incluir todas las columnas no numéricas de
la exog (o, al menos, todas las de dtype `category`): la lista sería "`'auto'` más las
numéricas que yo añada", y una columna no numérica fuera de ella, un error claro. Resolvería
de paso el texto fuera de la lista (QW-exog-text-not-managed-warning). Tendría que ir en
todos los forecasters a la vez

### Estado

Planteado por Joaquín el 2026-11-27 durante el arreglo con pandas de
BUG-ms-fit-dataframe-categorical, y descartado para esa PR: no la simplifica (la conversión
existe por `None`, y la función y sus tres llamadas se quedan igual) y rompe configuraciones
que hoy son correctas. Medido ese día (pandas 3.1.1): en multiserie, una lista que omite una
`category` `0..5` ya es coherente y numérica en LightGBM, XGBoost, HistGradientBoosting y
Ridge, y con el arreglo da los mismos números; en `ForecasterRecursive` y
`ForecasterDirect`, una lista que omite una `category` entera da el mismo MAE que con la
columna como entero (etiquetas `0..5` y 10..60).

Limita poco y con salida fácil (`astype(int)`): una ordinal guardada como `category` que se
quiere numérica, datos de parquet con muchas `category`, un `transformer_exog` que devuelve
`category`. Es un cambio que rompe código sin un bug detrás: nota en "Before upgrading". En
esa PR, el `DataTypeWarning` de multiserie hace de versión suave

### Detalle

Sesión del 2026-11-27
