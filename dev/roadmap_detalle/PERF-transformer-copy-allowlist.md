# PERF-transformer-copy-allowlist

Detalle de la fila PERF-transformer-copy-allowlist de [`dev/ROADMAP.md`](../ROADMAP.md)
(sección 5). La prioridad, lo que requiere y el orden están en la fila. Este fichero se
borra con la PR que cierre la fila.

## Estado vigente (2026-11-29)

- **Por qué se copia**: protege de los transformadores que escriben en su entrada o la
  devuelven tal cual. `StandardScaler()`, con su `copy=True`, ya copia dentro de
  `check_array`.
- **Idea**: una lista de tipos exactos de scikit-learn que se sabe que no escriben en su
  entrada con `copy=True` (`StandardScaler`, `MinMaxScaler`, `RobustScaler`...), con el
  mismo criterio de "tipo exacto, no subclase" de `_transform_numpy_fast_path`.
- **Qué valorar antes**: qué tipos entran y cómo se verifica cada uno, las versiones de
  scikit-learn, el mantenimiento de la lista y los tests de no modificación por tipo.
- **Medido** (2026-11-23; Linux, Python 3.12.3, numpy 2.5.5, scikit-learn 1.9.1; actual
  frente a sin copia, mínimo de 3 procesos): `transform_dataframe` aislada, 200.000 x 10, de
  1,4 a 2,0 veces el tiempo (se ahorraría la mitad). En flujos reales, de 0 a 5 % (`fit` con
  Ridge y HGBR, 200 `predict`, backtesting sin refit) y 12 % en `create_train_X_y`
  multiserie (200 x 2000, 5 exógenas) solo con pandas 2, la versión que se retirará. Memoria
  pico de `fit`, sin cambio.
- **Descartado en #1504**: copiar según `transformer.copy`, porque no protege de
  transformadores propios que declaren `copy=True` y escriban.
- **Documentos que citaba la fila**: Revisión de #1504 del 2026-11-23 (scripts no
  versionados).

## Registro literal

Texto que tenía la fila el 2026-11-29, sin cambios, partido en párrafos. Es un registro
acumulado: lo posterior corrige a lo anterior y, si difiere de "Estado vigente", vale
"Estado vigente".

### Qué

Desde #1504, `transform_numpy`, `transform_series` y `transform_dataframe` copian siempre su
entrada cuando hay transformador (protege de los que escriben en ella o la devuelven tal
cual). Con los escaladores habituales esa copia es redundante: `StandardScaler()`, con su
`copy=True`, ya copia dentro de `check_array`. Idea: no copiar con una lista de tipos
exactos de scikit-learn que se sabe que no escriben en su entrada con `copy=True`
(`StandardScaler`, `MinMaxScaler`, `RobustScaler`...), con el mismo criterio de "tipo
exacto, no subclase" de `_transform_numpy_fast_path`.

**Baja prioridad: valorar en detalle si merece la pena antes de hacerla** (qué tipos entran
y cómo se verifica cada uno, versiones de scikit-learn, mantenimiento de la lista, tests de
no modificación por tipo)

### Estado

Sin empezar. Medido el 2026-11-23 (Linux, Python 3.12.3, numpy 2.5.5, scikit-learn 1.9.1;
actual frente a sin copia, mínimo de 3 procesos): `transform_dataframe` aislada, 200.000 x
10, de 1,4 a 2,0 veces el tiempo (se ahorraría la mitad); en flujos reales, de 0 a 5 %
(`fit` con Ridge y HGBR, 200 `predict`, backtesting sin refit) y 12 % en `create_train_X_y`
multiserie (200 x 2000, 5 exógenas) solo con pandas 2, la versión que se retirará; memoria
pico de `fit` sin cambio.

La PR #1504 descartó copiar según `transformer.copy` (no protege de transformadores propios
que declaren `copy=True` y escriban)

### Detalle

Revisión de #1504 del 2026-11-23 (scripts no versionados)
