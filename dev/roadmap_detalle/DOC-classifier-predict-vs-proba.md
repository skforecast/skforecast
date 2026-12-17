# DOC-classifier-predict-vs-proba

Detalle de la fila DOC-classifier-predict-vs-proba de [`dev/ROADMAP.md`](../ROADMAP.md)
(sección 5). La prioridad, lo que requiere y el orden están en la fila. Este fichero se
borra con la PR que cierre la fila.

## Estado vigente (2026-11-29)

- **Cuándo divergen**: con un estimador cuyo `predict` no es el `argmax` de `predict_proba`
  (`SVC(probability=True)`, que calibra con Platt): 11 de 30 pasos en el ejemplo.
- **Efecto en el backtesting**: la columna `pred`, que sale de `predict_proba`, no coincide
  con `forecaster.predict`.
- **Reproducido** (2026-11-24): igual en 0.27 y 0.28, con pandas 2.3.3 y 3.1.1.
- **Documentos que citaba la fila**: Revisión de #1514.

## Registro literal

Texto que tenía la fila el 2026-11-29, sin cambios, partido en párrafos. Es un registro
acumulado: lo posterior corrige a lo anterior y, si difiere de "Estado vigente", vale
"Estado vigente".

### Qué

`ForecasterRecursiveClassifier`: `predict` usa `estimator.predict` en la recursión y
`predict_proba` el `argmax` de las probabilidades. Con un estimador cuyo `predict` no es ese
`argmax` (`SVC(probability=True)`, que calibra con Platt), las clases divergen (11 de 30
pasos en el ejemplo) y la columna `pred` del backtesting, que sale de `predict_proba`, no
coincide con `forecaster.predict`. Nota en los docstrings de `predict`, `predict_proba` y el
backtesting

### Estado

Reproducido el 2026-11-24 (igual en 0.27 y 0.28, pandas 2.3.3 y 3.1.1). Con LR, árboles,
boosting y `CalibratedClassifierCV` coinciden

### Detalle

Revisión de #1514
