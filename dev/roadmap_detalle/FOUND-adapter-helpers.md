# FOUND-adapter-helpers

Detalle de la fila FOUND-adapter-helpers de [`dev/ROADMAP.md`](../ROADMAP.md) (sección 3).
La prioridad, lo que requiere y el orden están en la fila. Este fichero se borra con la PR
que cierre la fila.

## Estado vigente (2026-12-28)

- **Qué es**: un PR propio, posterior al del adaptador TimeH2O (FOUND-timeh2o), que unifica
  código repetido en los adaptadores sin cambiar la API pública. Al implementar TimeH2O se
  decidió (Joaquín, 2026-12-01) escribir primero el adaptador sin tocar código compartido ni
  otros adaptadores, y valorar después qué partes comunes se unifican. Hacerlo o no es una
  propuesta, por valorar, salvo la parte 1.
- **Parte 1, decidida por Joaquín el 2026-12-28** (candidato 2): una función común de claves
  reservadas en `foundation/_utils.py`, en una PR propia que va antes de FOUND-plan-04 y
  FOUND-plan-05. Es una comprobación simple, que cada adaptador llama con su conjunto de
  claves y con el nombre del parámetro, porque tiene cuatro usos: `predict_kwargs` (los
  cinco adaptadores de hoy, y Chronos-2 y Chronos-3 en FOUND-plan-05),
  `forecast_config_kwargs` de TimesFM 2.5 (FOUND-plan-04), `model_kwargs` de TabPFN-TS
  (FOUND-plan-08) y `model_kwargs` del resto (FOUND-model-kwargs). Un solo mensaje, el de
  los cuatro adaptadores que ya coinciden ("`predict_kwargs` cannot include [...]. These
  arguments are managed internally by XAdapter."): cambian el de TiRex-2 y su test. Los
  candidatos 1, 3, 4 y 5 siguen como propuesta, por valorar, para después de los planes.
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
- **Candidato 2, `_validate_predict_kwargs`**: hay cinco copias (`TimesFM3Adapter`,
  `TimestralAdapter`, `TiRex2Adapter`, `TimeH2OAdapter` y `ChakraTSAdapter`). Las de
  TimesFM 3.0 y Timestral son idénticas, y la de ChakraTS es igual a la de Timestral
  salvo el nombre del adaptador (comparadas el 2026-12-08); la de TiRex-2 tiene otro
  mensaje de error ("TiRex2Adapter predict_kwargs cannot include adapter-managed
  arguments: [...]"), así que unificarlas cambia el mensaje de un adaptador publicado y
  su test. Solape con los planes de foundation (triaje del 2026-12-09,
  `dev/foundation_adapters_review/TRIAJE.md`, sección 11): T25-P4 de FOUND-plan-04
  (`forecast_config_kwargs` de `TimesFM25Adapter`) y CHR-P8 de FOUND-plan-05
  (`predict_kwargs` de `ChronosAdapter`) añaden una validación gemela cada uno. Decidido el
  2026-12-28: esta parte va antes (parte 1, arriba) y los planes usan la función común.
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
- **Candidato 4, los nombres internos de los helpers de covariables** (inventario del
  2026-12-08, leído del código con `ast`, al revisar el adaptador ChakraTS, #1581). Los
  adaptadores hacen lo mismo con nombres distintos:
  - Convertir una columna a un array numérico: `_to_covariate_array` (Chronos-2, TimesFM
    3.0, TS-ICL, TiRex-2 y ChakraTS) y `_to_float_array` (T0, Nori y Timestral). El
    argumento se llama `col_data` en todos menos en TiRex-2 (`values`).
  - Construir las covariables de una serie: `_build_covariates` (TimesFM 3.0, Timestral,
    TiRex-2 y ChakraTS), `_build_future_covariates` (T0 y TimeH2O), `_build_chronos_input`,
    `_build_tsicl_input` y `_featurize` (Nori).
  - Los argumentos con las columnas de cada tipo: `past_only_cols` y `fut_cols` (TimesFM
    3.0 y Timestral, también en `_categorical_columns` y
    `_warn_if_constant_known_covariates`) y `past_cols` y `future_cols` (TiRex-2 y
    ChakraTS).

  Propuesta, por valorar: elegir un nombre por concepto y renombrar al unificar el código
  de los candidatos 1 a 3, en el mismo PR, porque ese PR ya toca esas funciones en todos los
  adaptadores. Los tests llaman a estos helpers por su nombre (`test_covariate_arrays.py` y
  el fichero de tests de cada adaptador), así que cambian con ellos.
- **Fuera del candidato 4**: `_load_pipeline` (Chronos-2) y `_load_module` (Moirai-2), que
  en los otros once adaptadores es `_load_model`, y los atributos `_pipeline`, `_module` y
  `_forecast_obj`, que en los otros es `_model`. Siguen al nombre del parámetro público del
  constructor (`pipeline`, `module`, `model`), que es API pública, y un atributo de
  instancia renombrado cambia el estado de los forecasters guardados. Sin comprobar: si
  `save_forecaster` guarda esos atributos (QW-05 trata los pesos en el estado).
- **Candidato 5, la conversión de booleanos de TimeH2O** (añadido el 2026-12-12): desde
  #1596, `FoundationModel.predict` entrega como float las columnas `object` con solo
  booleanos y ausentes (`align_exog_dtypes` en `foundation/_utils.py`). La rama de
  `TimeH2OAdapter._bool_to_float` para columnas `object` solo se usa ya con una columna sin
  ningún valor en el histórico ni en el futuro, y cuando se llama al adaptador
  directamente, como hacen sus tests. Propuesta, por valorar: quitar esa rama o dejarla
  solo para la columna sin valores.
- **Otros candidatos**: los que aparezcan al revisar el adaptador TimeH2O junto a los demás
  se apuntan aquí.
