# BUG-ms-exog-none-bool

Detalle de la fila BUG-ms-exog-none-bool de [`dev/ROADMAP.md`](../ROADMAP.md) (sección 5).
La prioridad, lo que requiere y el orden están en la fila. Este fichero se borra con la PR
que cierre la fila.

## Estado vigente (2026-11-29)

- **Matiz**: con todas las series presentes, la `bool` no se codifica como categórica.
- **Mismo patrón en `predict` con pandas 2** (REV28 §8): si a una serie le faltan columnas o
  no tiene exog, el `pd.concat` de `_create_predict_inputs` da un `FutureWarning` y un
  `DataTypeWarning` espurio (una `int` pasa a `object`). Con pandas 3, valores idénticos y
  sin avisos.
- **Caso de aceptación** (2026-11-24, revisión de PERF-exog-float-matrix, #1542; reproducido
  con pandas 3.1.1): con exog `bool` + `Int64` con NA en las filas a predecir y un
  diccionario al que le falta una serie, `predict` sigue lanzando `TypeError: float()
  argument must be ... not 'NAType'`, porque la `bool` pasa a `object` y `_exog_to_numpy`
  deja la tabla como está. Con las dos series en el diccionario, o con float + `Int64`, ya
  predice.
- **Documentos que citaba la fila**: NPREV §5 (I8) y §9.6; REV28 §8.

## Registro literal

Texto que tenía la fila el 2026-11-29, sin cambios, partido en párrafos. Es un registro
acumulado: lo posterior corrige a lo anterior y, si difiere de "Estado vigente", vale
"Estado vigente".

### Qué

Multiserie: si una serie no tiene exog, las columnas `int` pasan a `float64` y una `bool` a
`object`; con `categorical_features='auto'` la `bool` se codifica entonces como categórica
(con todas las series presentes, no), y con `None` LightGBM falla en `fit`

### Estado

Reproducido el 2026-11-19. Relacionado con ISSUE-1509. Mismo patrón en `predict` con pandas
2 (REV28 §8): si a una serie le faltan columnas o no tiene exog, el `pd.concat` de
`_create_predict_inputs` da un `FutureWarning` y un `DataTypeWarning` espurio (una `int`
pasa a `object`); valores idénticos y sin avisos con pandas 3. Caso de aceptación añadido el
2026-11-24 (revisión de PERF-exog-float-matrix, #1542, reproducido con pandas 3.1.1): con
exog `bool` + `Int64` con NA en las filas a predecir y un diccionario al que le falta una
serie, `predict` sigue lanzando `TypeError: float() argument must be ... not 'NAType'`,
porque la `bool` pasa a `object` y `_exog_to_numpy` deja la tabla como está; con las dos
series en el diccionario, o con float + `Int64`, ya predice

### Detalle

NPREV §5 (I8) y §9.6; REV28 §8
