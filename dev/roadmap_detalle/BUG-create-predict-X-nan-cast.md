# BUG-create-predict-X-nan-cast

Detalle de la fila BUG-create-predict-X-nan-cast de [`dev/ROADMAP.md`](../ROADMAP.md)
(sección 5). La prioridad, lo que requiere y el orden están en la fila. Este fichero se
borra con la PR que cierre la fila.

## Estado vigente (2026-11-29)

- **`predict` no falla**: funciona con un estimador que acepta NaN, y recibe NaN.
- **Reproducido** (2026-11-24, HistGradientBoosting, pandas 2.3.3 y 3.1.1; hallazgo de la
  revisión de PERF-exog-float-matrix, #1542): ajustar con una float y una `bool` (o `int64`)
  y predecir con un ausente en esa columna.
- **Desde cuándo**: ya ocurría antes de #1542 (`1f30b0580`) con una columna `object`
  (entrenada como `bool`) o float (entrenada como `int64`) con NaN. Con #1542 se alcanza
  también con columnas nullable (`boolean`, `Int64`) con `pd.NA`, que antes daban el
  `TypeError` de `NAType`.
- **Multiserie**: con `bool` también sale `True`; con `int64` no falla, devuelve float64 con
  NaN.
- **Sin ejecutar**: Classifier y DMV hacen la misma conversión según el código.
- **Opción**: convertir a un dtype que conserve el ausente (float o nullable) cuando la
  columna tiene NaN, como ya hace multiserie con los enteros.

## Registro literal

Texto que tenía la fila el 2026-11-29, sin cambios, partido en párrafos. Es un registro
acumulado: lo posterior corrige a lo anterior y, si difiere de "Estado vigente", vale
"Estado vigente".

### Qué

`create_predict_X` convierte los predictores al dtype de entrenamiento y enseña valores que
el modelo no recibió cuando la exog de `predict` tiene un valor ausente en una columna
entrenada como `bool` o `int`: con `bool`, el ausente sale como `True`; con `int64`, lanza
`IntCastingNaNError`. `predict` funciona con un estimador que acepta NaN, y recibe NaN

### Estado

Reproducido el 2026-11-24 en Recursive y Direct con HistGradientBoosting, pandas 2.3.3 y
3.1.1 (hallazgo de la revisión de PERF-exog-float-matrix, #1542): ajustar con una float y
una `bool` (o `int64`) y predecir con un ausente en esa columna. Ya ocurría antes de esa PR
(`1f30b0580`) con una columna `object` (entrenada como `bool`) o float (entrenada como
`int64`) con NaN; con PERF-exog-float-matrix se alcanza también con columnas nullable
(`boolean`, `Int64`) con `pd.NA`, que antes daban el `TypeError` de `NAType`.

Multiserie: con `bool` también sale `True`; con `int64` no falla, devuelve float64 con NaN.
Classifier y DMV hacen la misma conversión según el código (sin ejecutar). Opción: convertir
a un dtype que conserve el ausente (float o nullable) cuando la columna tiene NaN, como ya
hace multiserie con los enteros. Antes de arreglarlo, decidir qué dtype se devuelve
