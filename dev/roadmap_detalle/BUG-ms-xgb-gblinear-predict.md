# BUG-ms-xgb-gblinear-predict

Detalle de la fila BUG-ms-xgb-gblinear-predict de [`dev/ROADMAP.md`](../ROADMAP.md) (sección
5). La prioridad, lo que requiere y el orden están en la fila. Este fichero se borra con la
PR que cierre la fila.

## Estado vigente (2026-11-29)

- **Error**: `ValueError: data did not contain feature names, but the following fields are
  expected: lag_1, ...`, en `predict`, bootstrapping y conformal, con `encoding`
  `'ordinal'`, `'onehot'` y `None`. Con `'ordinal_category'` falla antes, en `fit`, con un
  `XGBoostError` (gblinear no admite categóricas).
- **Dónde no falla**: `ForecasterRecursive` y `ForecasterDirect` funcionan con gblinear, y
  multiserie con el booster por defecto.
- **Causa probable, sin comprobar**: el estimador de multiserie se entrena con un DataFrame
  (con nombres) y predice con numpy; gblinear no admite `inplace_predict` y va por
  `estimator.predict`, que valida los nombres.
- **Reproducido** (2026-11-28, XGBoost 3.4.1): en `0.28.x`, 24 de 24 llamadas de multiserie
  de la batería de BUG-predict-readonly-wrapped-catboost (#1551), con pandas 2.3.3 y 3.1.1.
  Igual en la 0.27.0 instalada (pandas 2.3.3), así que no es una regresión de #1548.
- **Documentos que citaba la fila**: `dev/categorical_review/repro/ms_xgb_gblinear.py`.

## Registro literal

Texto que tenía la fila el 2026-11-29, sin cambios, partido en párrafos. Es un registro
acumulado: lo posterior corrige a lo anterior y, si difiere de "Estado vigente", vale
"Estado vigente".

### Qué

`ForecasterRecursiveMultiSeries` con `XGBRegressor(booster='gblinear')`: `predict` y el
resto de métodos de predicción (bootstrapping, conformal) dan `ValueError: data did not
contain feature names, but the following fields are expected: lag_1, ...` con `encoding`
`'ordinal'`, `'onehot'` y `None`; con `'ordinal_category'` falla antes, en `fit`, con un
`XGBoostError` (gblinear no admite categóricas). `ForecasterRecursive` y `ForecasterDirect`
funcionan con gblinear, y multiserie con el booster por defecto.

Causa probable, sin comprobar: el estimador de multiserie se entrena con un DataFrame (con
nombres) y predice con numpy; gblinear no admite `inplace_predict` y va por
`estimator.predict`, que valida los nombres

### Estado

Sin empezar. Reproducido el 2026-11-28 con XGBoost 3.4.1: en `0.28.x`, 24 de 24 llamadas de
multiserie de la batería de BUG-predict-readonly-wrapped-catboost (#1551), con pandas 2.3.3
y 3.1.1; igual en la 0.27.0 instalada (pandas 2.3.3), así que no es una regresión de #1548.
Uso improbable; nadie lo ha reportado

### Detalle

`dev/categorical_review/repro/ms_xgb_gblinear.py`
