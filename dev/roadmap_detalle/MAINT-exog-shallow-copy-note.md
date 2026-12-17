# MAINT-exog-shallow-copy-note

Detalle de la fila MAINT-exog-shallow-copy-note de [`dev/ROADMAP.md`](../ROADMAP.md)
(sección 5). La prioridad, lo que requiere y el orden están en la fila. Este fichero se
borra con la PR que cierre la fila.

## Estado vigente (2026-11-29)

- **Dónde están**: `fit` y `predict` de Recursive, Classifier, Direct y DMV, y `predict` de
  multiserie. Es la copia que se hace cuando no hay `transformer_exog`. Los comentarios
  explican que asignar las columnas codificadas las sustituye.
- **El riesgo**: con `exog.loc[:, cols] = ...`, pandas 2 escribe en los arrays del usuario
  sin aviso; pandas 3 no los toca por CoW, y con columnas categóricas o de texto da
  `TypeError`.
- **Qué añadir**: a los 9 comentarios, una frase como "Keep the `exog[cols] = ...` form:
  `exog.loc[:, cols] = ...` writes into the user's arrays with pandas 2", y decirlo en el
  docstring de `test_predict_does_not_modify_exog_with_categorical_features`.
- **Comprobado** (2026-11-23): con esa mutación fallan los tests
  `test_predict_does_not_modify_exog_with_categorical_features`, 10 de 20 con pandas 2 (exog
  del usuario modificada) y 20 de 20 con pandas 3 (`TypeError`).
- **Orden**: si MAINT-train-exog-helper va antes, los comentarios de `fit` de los
  forecasters de una serie quedan en un solo sitio.
- **Documentos que citaba la fila**: Revisión de #1502 del 2026-11-23 (scripts no
  versionados).

## Registro literal

Texto que tenía la fila el 2026-11-29, sin cambios, partido en párrafos. Es un registro
acumulado: lo posterior corrige a lo anterior y, si difiere de "Estado vigente", vale
"Estado vigente".

### Qué

Los 9 comentarios de la copia superficial de `exog` antes de codificar las categóricas sin
`transformer_exog` (`exog.copy(deep=False)`, de #1502: `fit` y `predict` de Recursive,
Classifier, Direct y DMV, y `predict` de multiserie) explican que asignar las columnas
codificadas las sustituye, pero no avisan de que la garantía depende de la forma `exog[cols]
= ...`: con `exog.loc[:, cols] = ...`, pandas 2 escribe en los arrays del usuario sin aviso
(pandas 3 no los toca por CoW, y con columnas categóricas o de texto da `TypeError`).

Añadir a los 9 comentarios una frase como "Keep the `exog[cols] = ...` form: `exog.loc[:,
cols] = ...` writes into the user's arrays with pandas 2", y decirlo en el docstring de
`test_predict_does_not_modify_exog_with_categorical_features`

### Estado

Sin empezar. Solo comentarios, sin efecto hoy: con esa mutación fallan los tests
`test_predict_does_not_modify_exog_with_categorical_features`, 10 de 20 con pandas 2 (exog
del usuario modificada) y 20 de 20 con pandas 3 (`TypeError`), comprobado el 2026-11-23. Va
en la próxima PR que toque esos ficheros. Si MAINT-train-exog-helper va antes, los
comentarios de `fit` de los forecasters de una serie quedan en un solo sitio

### Detalle

Revisión de #1502 del 2026-11-23 (scripts no versionados)
