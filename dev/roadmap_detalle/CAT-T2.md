# CAT-T2

Detalle de la fila CAT-T2 de [`dev/ROADMAP.md`](../ROADMAP.md) (sección 5). La prioridad, lo
que requiere y el orden están en la fila. Este fichero se borra con la PR que cierre la
fila.

## Estado vigente (2026-11-29)

- **Alcance**: solo `TransformedTargetRegressor`. La parte de `CalibratedClassifierCV` es
  CAT-calibrated-native.
- **Reproducido** (2026-11-24): en LightGBM, XGBoost, HGB y CatBoost y en los 4 forecasters
  de regresión, igual con pandas 2.3.3 y 3.1.1.
- **Prioridad**: bajada a P4 por Joaquín el 2026-11-25, porque `transformer_y` cubre el caso
  de uso.
- **Diseño** (prototipado el 2026-11-24, sin implementar): un helper privado con lista
  blanca que desenvuelve el envoltorio, elegido también por una revisión independiente. El
  duck typing se descartó porque cada envoltorio tendría que reenviar los argumentos de
  `fit`, conservar las columnas y no validar `X`.
- **Costes medidos de configurar el estimador de dentro**: cambia el modelo de quien hoy
  envuelve un boosting, a veces a peor (LightGBM con unas 30 filas por categoría: MAE de
  1,02 a 5,99, cuando sin envolver ya da 6,23); con metadata routing activado el envoltorio
  lanza `UnsetMetadataPassedError` (hace falta una guarda); y el reset de la configuración
  propia del usuario (CAT-T4) alcanzaría al estimador de dentro, que hoy no toca.
- **Si se hace**: no desenvolver un `Pipeline` que esté dentro (CAT-T3), y CAT-T4 tiene que
  cubrir los envueltos.
- **Mismo caso, deducido del código y sin ejecutar**: los demás meta-estimadores
  (`BaggingRegressor`, `VotingRegressor`, `StackingRegressor`, `MultiOutputRegressor`)
  tampoco se reconocen, así que su estimador interno recibe las categóricas con su
  codificación ordinal, sin aviso.
- **Documentos que citaba la fila**: UTILS §4 T2; revisión §5.7.

## Registro literal

Texto que tenía la fila el 2026-11-29, sin cambios, partido en párrafos. Es un registro
acumulado: lo posterior corrige a lo anterior y, si difiere de "Estado vigente", vale
"Estado vigente".

### Qué

Las categóricas nativas no llegan al estimador dentro de `TransformedTargetRegressor` (los
helpers de categóricas no lo desenvuelven): la exog categórica llega como numérica, sin
error ni aviso. Reducido el 2026-11-25 a `TransformedTargetRegressor`; la parte de
`CalibratedClassifierCV` es CAT-calibrated-native

### Estado

Reproducido el 2026-11-24 en las 4 familias (LightGBM, XGBoost, HGB y CatBoost) y en los 4
forecasters de regresión, igual con pandas 2.3.3 y 3.1.1.

**Prioridad bajada por Joaquín el 2026-11-25**: `transformer_y` cubre el caso de uso, así
que deja de ser requisito de BUG-ms-fit-dataframe-categorical (consecuencia aceptada en esa
fila). Diseñado y prototipado el 2026-11-24, sin implementar: un helper privado con lista
blanca que desenvuelve el envoltorio (elegido también por una revisión independiente; el
duck typing se descartó porque cada envoltorio tendría que reenviar los argumentos de `fit`,
conservar las columnas y no validar `X`).

Costes medidos de configurar dentro: cambia el modelo de quien hoy envuelve un boosting, a
veces a peor (LightGBM con unas 30 filas por categoría: MAE 1,02 a 5,99, lo que ya da sin
envolver, 6,23); con metadata routing activado el envoltorio lanza
`UnsetMetadataPassedError` (hace falta una guarda); y el reset de la configuración propia
del usuario (CAT-T4) alcanzaría al estimador de dentro, que hoy no toca. Si se hace: no
desenvolver un `Pipeline` que esté dentro (CAT-T3), y CAT-T4 tiene que cubrir los envueltos.

Mismo caso, deducido del código y sin ejecutar: los demás meta-estimadores
(`BaggingRegressor`, `VotingRegressor`, `StackingRegressor`, `MultiOutputRegressor`) tampoco
se reconocen, así que su estimador interno recibe las categóricas con su codificación
ordinal, sin aviso

### Detalle

UTILS §4 T2; revisión §5.7
