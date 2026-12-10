# CAT-list-incomplete

Detalle de la fila CAT-list-incomplete de [`dev/ROADMAP.md`](../ROADMAP.md) (sección 5). La
prioridad, lo que requiere y el orden están en la fila. Este fichero se borra con la PR que
cierre la fila.

## Estado vigente (2026-11-29)

- **Forecasters**: `ForecasterRecursive`, `ForecasterRecursiveClassifier`,
  `ForecasterDirect` y `ForecasterDirectMultiVariate`.
- **Punto 2, el aviso**: una `category` que `categorical_features` no gestiona entra hoy
  como numérica sin avisar.
- **Punto 7, el error**: una `category` de texto fuera de la lista da hoy el `could not
  convert string to float` del estimador.
- **Según D-CAT-LIST**: con (a), solo el aviso, como preaviso del cambio de CAT-list-union,
  que no entra en la 0.28.0; con (b), el error para toda columna no numérica fuera de la lista; con
  (c), el aviso y el error.
- **Reutiliza** el texto del aviso y del error de #1548 para multiserie
  (`_category_columns_to_values`, en `utils`).
- **Con ella**: MAINT-exog-shallow-copy-note, que toca los mismos ficheros.
- **Documentos que citaba la fila**: Sección 13, BUG-ms-fit-dataframe-categorical (#1548);
  los puntos (2) y (7), en la fila retirada (`git show c5340253d:dev/ROADMAP.md`).

## Registro literal

Texto que tenía la fila el 2026-11-29, sin cambios, partido en párrafos. Es un registro
acumulado: lo posterior corrige a lo anterior y, si difiere de "Estado vigente", vale
"Estado vigente".

### Qué

Lo que queda de BUG-ms-fit-dataframe-categorical después de su PR 1, que depende de
D-CAT-LIST: en los forecasters de una serie (`ForecasterRecursive`,
`ForecasterRecursiveClassifier`, `ForecasterDirect` y `ForecasterDirectMultiVariate`), el
aviso de una `category` que `categorical_features` no gestiona (punto 2; hoy entra como
numérica sin avisar) y el error claro para una `category` de texto fuera de la lista (punto
7; hoy, `could not convert string to float` del estimador).

Según la decisión: con (a), solo el aviso, como preaviso del cambio de CAT-list-union, que
no entra en la 0.28.0; con (b), el error para toda columna no numérica fuera de la lista; con (c), el
aviso y el error. Con ella, MAINT-exog-shallow-copy-note (toca los mismos ficheros)

### Estado

Separado de BUG-ms-fit-dataframe-categorical el 2026-11-25, sin empezar. Reutiliza el texto
del aviso y del error de la PR 1 para multiserie (#1548: `_category_columns_to_values`, en
`utils`)

### Detalle

Sección 13, BUG-ms-fit-dataframe-categorical (#1548); los puntos (2) y (7), en la fila
retirada (`git show c5340253d:dev/ROADMAP.md`)
