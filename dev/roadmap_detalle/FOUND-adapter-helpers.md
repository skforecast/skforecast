# FOUND-adapter-helpers

Detalle de la fila FOUND-adapter-helpers de [`dev/ROADMAP.md`](../ROADMAP.md) (sección 3).
La prioridad, lo que requiere y el orden están en la fila. Este fichero se borra con la PR
que cierre la fila.

## Estado vigente (2026-12-02)

- **Qué es**: un PR propio, posterior al del adaptador TimeH2O (FOUND-timeh2o), que unifica
  código repetido en los adaptadores sin cambiar la API pública. Al implementar TimeH2O se
  decidió (Joaquín, 2026-12-01) escribir primero el adaptador sin tocar código compartido ni
  otros adaptadores, y valorar después qué partes comunes se unifican. Hacerlo o no es una
  propuesta, por valorar.
- **Candidato 1, el aviso de covariables constantes en el contexto**:
  `TimestralAdapter._warn_if_constant_known_covariates` y
  `TimeH2OAdapter._warn_if_constant_known_covariates` aplican la misma regla (la columna
  tiene un único valor en el contexto y algún valor futuro es distinto) y lanzan un
  `FeatureOutOfRangeWarning`. Difieren en tres cosas: las columnas que miran (Timestral, las
  que no son categóricas; TimeH2O, las que son numéricas después de pasar por
  `_bool_to_float`), la comparación (TimeH2O compara en float32, como su backend) y el
  mensaje. Un helper común necesitaría dos parámetros, `is_numeric` y `message`.
- **Por decidir en el candidato 1**: si un helper con esos dos parámetros compensa frente a
  dos métodos cortos. Centralizarlo en `FoundationModel`, con un atributo del contrato que
  active la comprobación, solo tendría sentido si aparece un tercer backend con el mismo
  problema: con el checkpoint tiny de TimeH2O, que ignora las covariables, daría falsas
  alarmas, porque `FoundationModel` no lo sabe antes de cargar los pesos.
- **Punto de partida ya probado**: el commit `d37bfe084` guarda, en
  `dev/timeh2o_adapter/research_timeh2o_adapter.md`, un helper compartido en `_utils.py`
  que sustituía también al método de Timestral (bloques `shared_utils` y `timestral` de su
  sección 4, y nueve tests en su sección 8). Pasaba los 75 tests de Timestral sin tocarlos.
  Dos cosas de ese helper no deben volver: el umbral `max_deviation`, que ya no hace falta,
  y un predicado por defecto propio de TimeH2O (`_is_number_like`); `is_numeric` tiene que
  ser obligatorio y cada adaptador pasa el suyo.
- **Cambios de comportamiento en Timestral con ese helper** (leídos en el código, sin
  ejecutar; los dos con entradas anómalas): con una columna de texto en el contexto y
  numérica en el futuro, el método actual avisa y después falla al convertir el texto, y el
  helper no avisa; con un infinito en un contexto por lo demás constante, el método actual
  no avisa y el helper sí.
- **Candidato 2, `_validate_predict_kwargs`**: hay cuatro copias (`TimesFM3Adapter`,
  `TimestralAdapter`, `TiRex2Adapter` y `TimeH2OAdapter`). Las de TimesFM 3.0 y Timestral
  son idénticas; la de TiRex-2 tiene otro mensaje de error ("TiRex2Adapter predict_kwargs
  cannot include adapter-managed arguments: [...]"), así que unificarlas cambia el mensaje
  de un adaptador publicado y su test.
- **Coste del aviso de TimeH2O** (medido el 2026-12-02 con pandas 3.1.1, en CPU): unos 70
  microsegundos por columna y serie, y unos 0,5 milisegundos si la columna es booleana con
  ausentes (dtype `object`). Siempre cuesta menos que construir las filas de covariables
  (`_build_future_covariates`). Si se unifica, una mejora posible es reutilizar las filas
  que ese método ya convierte, para no llamar dos veces a `_bool_to_float`.
- **Candidato 3, el exog de tipo `pd.Series` en los adaptadores**: `FoundationModel` convierte
  siempre un exog `pd.Series` en `DataFrame` antes de llamar al adaptador (`align_context_exog`
  para el histórico y `_prepare_future_exog` para el futuro), pero el contrato de
  `_AdapterBase` (`_adapter_base.py`) declara `context_exog` y `exog` como
  `dict[str, pd.DataFrame | pd.Series | None]`, y ocho adaptadores conservan ramas que
  convierten una `Series` con `to_frame()`: `ChronosAdapter._build_chronos_input`,
  `TimesFM3Adapter._build_covariates`, `T0Adapter._build_future_covariates`,
  `TSICLAdapter._build_tsicl_input`, `NoriAdapter._featurize`, `TimestralAdapter`
  (`_categorical_columns`, `_build_covariates` y `_warn_if_constant_known_covariates`),
  `TiRex2Adapter._build_covariates` y `TimeH2OAdapter` (`_build_future_covariates` y
  `_warn_if_constant_known_covariates`). Comprobado el 2026-12-02 interceptando `fit` y
  `predict` de todos los adaptadores: en los 1254 tests de `skforecast/foundation/tests/`
  ninguno recibe una `Series` como `context_exog` o `exog`. Propuesta, por valorar: el
  contrato pasa a `pd.DataFrame | None` y se quitan esas ramas. Sin revisar una a una: si
  `NoriAdapter._featurize` y la rama de `exog[series_name]` de T0 reciben el exog del
  contrato o un objeto construido dentro del adaptador. Las conversiones de columnas sueltas
  (`col_data`, `values`) no forman parte de este candidato. La revisión de los tests de
  TimeH2O (parte 2 de FOUND-timeh2o) lo dejó aquí a propósito, en lugar de cambiar ocho
  adaptadores en el PR de TimeH2O.
- **Otros candidatos**: los que aparezcan al revisar el adaptador TimeH2O junto a los demás
  se apuntan aquí.
