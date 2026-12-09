# BUG-found-exog-dtype-mismatch

Detalle de la fila BUG-found-exog-dtype-mismatch de [`dev/ROADMAP.md`](../ROADMAP.md)
(sección 3). La prioridad, lo que requiere y el orden están en la fila. Este fichero se
borra con la PR que cierre la fila.

## Estado vigente (2026-12-09)

- **Qué pasa**: en `predict`, `FoundationModel._check_exog_columns`
  (`skforecast/foundation/_foundation_model.py`) compara, serie a serie, los nombres de las
  columnas de la exog futura con los del histórico, pero no su dtype. Una columna puede
  llegar al adaptador con texto en el histórico y números en los valores futuros, o al
  revés. Cada adaptador decide por el dtype si una columna es numérica, a su manera, así
  que el resultado depende del adaptador.
- **Qué hace cada adaptador** (medido el 2026-12-09 con pandas 2.3.3 y 3.1.1, mismo
  resultado en los dos; a través de `FoundationModel.fit` y `predict` con los backends
  falsos de los tests, sin ejecutar ningún backend real):

  | Adaptador | Texto en el histórico, números en el futuro | Números en el histórico, texto en el futuro |
  |---|---|---|
  | Timestral | `ValueError: could not convert string to float: 'a'`, de NumPy, sin el nombre de la columna | Sin aviso: la columna entera se codifica como categórica y cada número del histórico es una categoría |
  | ci-proto | El mismo `ValueError` de NumPy | Sin aviso: lo mismo que Timestral |
  | Chronos-2 | Sin aviso: el histórico se envía como `object` y el futuro como `float32` | Sin aviso: el histórico como `float32` y el futuro como `object` |
  | TimeH2O | Sin aviso: una sola columna `object` con etiquetas y números mezclados | Sin aviso: lo mismo |
  | ChakraTS | Sin aviso: todo se convierte a texto (`'a'`, `'b'`, `'1.0'`, `'2.0'`) | Sin aviso: lo mismo |
  | TimesFM 3.0, TS-ICL, T0, Nori | `ValueError` con el nombre de la columna ("supports only numeric covariates. Column 'c' has dtype ...") | El mismo `ValueError` |
  | TabICL, TabPFN-TS | El adaptador reenvía la columna futura tal cual, sin error | Lo mismo |

  Está sin comprobar qué hace el backend real con lo que recibe sin aviso (Chronos-2,
  TimeH2O, ChakraTS, TabICL y TabPFN-TS). TiRex-2 está sin medir. Moirai-2 y TimesFM 2.5 no
  usan covariables.
- **Por qué Timestral y ci-proto se comportan así**: deciden si una covariable conocida es
  categórica por el dtype de sus valores futuros (`_is_categorical`). Si el futuro es
  numérico, convierten también el histórico a float, y el texto falla en NumPy; si el
  futuro es texto, codifican juntos el histórico y el futuro.
- **Propuesta, por valorar**: validarlo una vez en `FoundationModel`, junto a
  `_check_exog_columns`, y no en cada adaptador (regla de los adaptadores finos,
  `.claude/rules/foundation.md`). Para cada columna presente en el histórico y en la exog
  futura de una serie, un `ValueError` con el nombre de la serie y el de la columna cuando
  una parte es numérica o booleana y la otra no. Está sin prototipar.
- **Por decidir**:
  - Si es un error o un aviso. Un error cambia el comportamiento de quien hoy pasa una
    columna así a Chronos-2, TimeH2O o ChakraTS sin que nada falle.
  - Qué cuenta como la misma clase de dtype: numérica o booleana frente al resto, que es
    la regla de `_is_categorical`, o también distinguir `category` de texto.
  - Qué hacer con una columna que solo tiene ausentes en una de las dos partes: su dtype
    (`float64` u `object`) depende de cómo se haya construido, no de lo que representa.
- **Por qué requiere BUG-found-bool-exog-nan**: mientras una exog `bool` con una marca
  temporal ausente pase a `object`, esta validación daría un error falso (histórico `bool`
  y futuro `object`, o al revés).
- **Prioridad**: P3 es una propuesta, por valorar. El caso necesita que el usuario pase la
  misma columna con dos clases de dtype; con datos coherentes no hay resultado erróneo. Lo
  que se gana es un mensaje que oriente en dos adaptadores y no codificar una mezcla sin
  aviso en otros tres.
- **Origen**: revisión final del adaptador ci-proto (PR externa #1532, 2026-12-09).
- **Relacionado**: FOUND-adapter-helpers trata los helpers de covariables de los
  adaptadores, entre ellos `_is_categorical`.

## Reproducción

Con Timestral y ci-proto y los backends falsos de sus tests (los otros adaptadores se
prueban igual, con su falso de `fixtures_adapters.py`):

```python
import sys
import pandas as pd
from skforecast.foundation import FoundationModel
from skforecast.foundation.tests.tests_foundation_models import fixtures_adapters as fx

sys.modules["torch"] = fx.FakeTorch   # los adaptadores importan torch en predict

idx = pd.date_range("2024-01-01", periods=6, freq="D")
idx_future = pd.date_range("2024-01-07", periods=2, freq="D")
y = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], index=idx, name="y")
text = ["a", "b", "a", "b", "a", "b"]
numbers = [1.0, 2.0, 1.0, 2.0, 1.0, 2.0]
cases = {
    "texto en el histórico, números en el futuro": (text, [1.0, 2.0]),
    "números en el histórico, texto en el futuro": (numbers, ["a", "b"]),
}
models = {
    "mistralai/Timestral-28M": fx.FakeTimestralForecaster,
    "ContinuousIntelligence/ci-proto": fx.FakeCIprotoForecaster,
}
for model_id, fake_cls in models.items():
    for case, (history, future) in cases.items():
        model = FoundationModel(model_id, model=fake_cls())
        model.fit(series=y, exog=pd.DataFrame({"c": history}, index=idx))
        try:
            model.predict(steps=2, exog=pd.DataFrame({"c": future}, index=idx_future))
            print(model_id, "|", case, "-> sin error ni aviso")
        except ValueError as e:
            print(model_id, "|", case, "-> ValueError:", e)
```
