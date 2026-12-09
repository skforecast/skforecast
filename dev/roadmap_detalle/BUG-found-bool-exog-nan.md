# BUG-found-bool-exog-nan

Detalle de la fila BUG-found-bool-exog-nan de [`dev/ROADMAP.md`](../ROADMAP.md) (sección 3).
La prioridad, lo que requiere y el orden están en la fila. Este fichero se borra con la PR
que cierre la fila.

## Estado vigente (2026-12-09)

- **Qué pasa**: `FoundationModel` alinea la exog de cada serie con `reindex`: el histórico
  en `align_context_exog` (`skforecast/foundation/_utils.py`) y los valores futuros en
  `_prepare_future_exog` (`skforecast/foundation/_foundation_model.py`). Si a la exog le
  falta una marca temporal, la fila que se añade se rellena con NaN y una columna `bool` de
  NumPy pasa a dtype `object` (`[True, False, nan, True]`). Los adaptadores deciden por el
  dtype si una columna es numérica, así que dejan de tratarla como booleana.
- **Qué hace cada adaptador con esa columna** (medido el 2026-12-08 con pandas 2.3.3 y
  3.1.1, mismo resultado en los dos; se llama al conversor de cada adaptador con la columna
  ya reindexada, sin ejecutar el backend):

  | Adaptador | Función | Resultado |
  |---|---|---|
  | Chronos-2 | `_to_covariate_array` | La devuelve como `object`, sin aviso. Según el docstring del adaptador, Chronos-2 lee una columna que no es numérica como categórica |
  | Timestral | `_is_categorical` | `True`: la codifica como categórica, sin aviso |
  | ChakraTS | `_to_covariate_array` | Texto (`['True', 'False', None, 'True']`): `yhatmodels` la codifica como categórica, sin aviso |
  | ci-proto | `_is_categorical` | `True`: la envía como códigos de categoría, sin aviso (medido el 2026-12-09) |
  | TimesFM 3.0 | `_to_covariate_array` | `ValueError` ("supports only numeric covariates. Column 'promo' has dtype object") |
  | TS-ICL | `_to_covariate_array` | El mismo `ValueError` |
  | TiRex-2 | `_to_covariate_array` | El mismo `ValueError` |
  | T0 | `_to_float_array` | El mismo `ValueError` |
  | Nori | `_to_float_array` | El mismo `ValueError` |
  | TimeH2O | `_bool_to_float` | Correcto: `float64` `[1.0, 0.0, nan, 1.0]` |

  El mensaje del `ValueError` pide codificar las covariables categóricas, que no es lo que
  el usuario tiene que arreglar. TabICL y TabPFN-TS están sin comprobar. Moirai-2 y TimesFM
  2.5 no usan covariables.
- **Extremo a extremo**, comprobado solo con ChakraTS y el backend falso de sus tests
  (`FakeChakraTS`), a través de `FoundationModel.fit` y `predict`: con una marca ausente en
  la exog futura, la covariable conocida se envía entera como texto, también su parte
  histórica; con una marca ausente en la exog de `fit`, se envían como texto la covariable
  pasada y la conocida. `yhatmodels` codifica el texto con la media de la serie por
  categoría, en lugar de usar 0 y 1, así que el pronóstico cambia según haya o no un
  ausente.
- **Extremo a extremo con ci-proto** (2026-12-09, pandas 2.3.3 y 3.1.1, con el backend
  falso de sus tests, `FakeCIprotoForecaster`): con una marca ausente en la exog de `fit`,
  una covariable solo pasada se envía como códigos de categoría (`[0, 1, nan, 0, 1, 0]`
  en lugar de `[1, 0, nan, 1, 0, 1]`), y una covariable conocida se envía bien, como
  números, porque ese adaptador decide por el dtype de los valores futuros; con una marca
  ausente en la exog futura, la covariable conocida se envía entera como códigos de
  categoría, también su parte histórica. El backend codifica cada categoría con la media
  de la serie, así que el pronóstico cambia según haya o no un ausente.
- **Cuándo no pasa**: cuando no falta ninguna marca temporal, y cuando la columna tiene el
  dtype anulable `boolean` de pandas, que se conserva tras el `reindex` y que todos los
  adaptadores convierten a float con NaN (lo cubre `test_covariate_arrays.py`).
- **Propuesta, por valorar**: arreglarlo una vez en `FoundationModel`, no en cada
  adaptador. Después de cada `reindex`, convertir a `float64` las columnas `object` que
  solo contienen booleanos y ausentes
  (`pd.api.types.infer_dtype(col, skipna=True) == "boolean"`), que es la regla de
  `TimeH2OAdapter._bool_to_float`. Con eso todos los adaptadores reciben 0, 1 y NaN, y la
  rama `object` de `_bool_to_float` deja de hacer falta (FOUND-adapter-helpers trata ese
  método). Está sin prototipar y sin medir su coste.
- **Por decidir**:
  - Qué hacer con una columna `object` que solo tiene ausentes, que es lo que queda de una
    booleana cuando ninguna de sus marcas cae en el contexto. `_bool_to_float` la convierte
    también (`infer_dtype` devuelve `"empty"`), pero en `FoundationModel` no se sabe si la
    columna original era booleana o de texto.
  - Cómo se anuncia: en Chronos-2 y Timestral cambia el pronóstico de quien hoy tiene este
    caso (la columna pasa de categórica a numérica), así que va en "Fixed" de la nota de
    versión con esa advertencia.
- **Prioridad**: P2 es una propuesta, por valorar. El caso necesita una exog booleana de
  NumPy a la que además le falte alguna marca temporal: resultado distinto sin aviso en
  cuatro adaptadores y un error visible, con un mensaje que no orienta, en cinco.
- **Origen**: revisión del adaptador ChakraTS (2026-12-08). Se propone no copiar
  `_bool_to_float` en ese adaptador y arreglarlo aquí, por la regla de los adaptadores
  finos (`.claude/rules/foundation.md`).
- **Relacionado**: BUG-ms-exog-none-bool e ISSUE-1509 son el mismo síntoma (una `bool` que
  pasa a `object`) en los forecasters multiserie de machine learning. No comparten código
  con este. BUG-found-exog-dtype-mismatch (validar que una columna tiene la misma clase de
  dtype en el histórico y en los valores futuros) requiere este arreglo: sin él, una `bool`
  con una marca ausente daría un error falso.

## Reproducción

Con ocho de los diez adaptadores de la tabla (el de ChakraTS,
`ChakraTSAdapter._to_covariate_array`, se llama igual que el de Chronos-2, y el de
ci-proto, `CIprotoAdapter._is_categorical`, igual que el de Timestral):

```python
import pandas as pd
from skforecast.foundation._adapters import (
    ChronosAdapter, NoriAdapter, T0Adapter, TimeH2OAdapter, TimesFM3Adapter,
    TimestralAdapter, TiRex2Adapter, TSICLAdapter,
)

idx = pd.date_range("2024-01-01", periods=4, freq="D")
col = pd.Series([True, False, True], index=idx[[0, 1, 3]], name="promo")
reindexed = col.reindex(idx)   # lo que hace FoundationModel con una marca ausente
print(col.dtype, "->", reindexed.dtype, reindexed.tolist())

converters = {
    "Chronos-2": ChronosAdapter._to_covariate_array,
    "TimesFM 3.0": TimesFM3Adapter._to_covariate_array,
    "TS-ICL": TSICLAdapter._to_covariate_array,
    "TiRex-2": TiRex2Adapter._to_covariate_array,
    "T0": T0Adapter._to_float_array,
    "Nori": NoriAdapter._to_float_array,
    "Timestral": TimestralAdapter._is_categorical,
    "TimeH2O": TimeH2OAdapter._bool_to_float,
}
for name, converter in converters.items():
    try:
        print(name, "->", converter(reindexed))
    except ValueError as e:
        print(name, "-> ValueError:", e)
```
