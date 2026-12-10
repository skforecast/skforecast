# FOUND-past-only-exog

Detalle de la fila FOUND-past-only-exog de [`dev/ROADMAP.md`](../ROADMAP.md) (sección 3).
La prioridad, lo que requiere y el orden están en la fila. Este fichero se borra con la PR
que cierre la fila.

La fila sustituye desde el 2026-12-10 a QW-02 (aviso cuando se ajusta con exog y `predict`
no la recibe) y a FE-02 (`past_only_exog` en `backtesting_foundation`), y resuelve la
decisión D-QW02. Las dos propuestas originales están en R27, secciones 2 y 3 (ver las
abreviaturas del roadmap).

## Estado vigente (2026-12-10)

- **Qué pasa hoy**: el papel de una covariable no se declara en ningún sitio.
  `FoundationModel._check_exog_columns` lo deduce en cada `predict`, serie a serie: una
  columna que está en la exog histórica y en la exog futura es conocida a futuro; una que
  está en la histórica y falta en la futura es solo pasada. De ahí salen tres defectos:
  - **Olvido sin aviso.** Con los siete adaptadores que admiten covariables solo pasadas
    (`supports_past_only_covariates=True`: Chronos-2, TimesFM 3.0, TS-ICL, Timestral,
    TiRex-2, ChakraTS y ci-proto), olvidar la exog en `predict`, entera o una parte de sus
    columnas, no da error ni aviso. Medido en R27 con Chronos-2 small: los días con
    promoción salen en 10,08 y 10,03 sin la exog futura y en 15,08 y 15,27 con ella. Con
    los adaptadores que no las admiten, las columnas se ignoran con un
    `IgnoredArgumentWarning`.
  - **El backtesting no puede evaluar covariables solo pasadas.** `_backtesting_foundation`
    corta la exog histórica y la futura de cada fold del mismo DataFrame, así que todas las
    columnas llegan como conocidas a futuro. Medido en R27 con Chronos-2 small: MAE 1,186
    con la columna como futura frente a 2,919 con el bucle manual que la trata como solo
    pasada; como solo pasada mejora un 6 % frente a descartarla (3,104).
  - **Un aviso sin declaración no se puede afinar**: o salta también para quien usa las
    covariables solo pasadas a propósito, o deja pasar olvidos.
- **Qué se hace**: el papel se declara una vez y lo leen `predict`, el backtesting y las
  búsquedas. Toda columna de la exog es conocida a futuro, como en los forecasters de
  machine learning, salvo las que se declaran solo pasadas:

  ```python
  forecaster = ForecasterFoundation(
      FoundationModel(
          "autogluon/chronos-2-small",
          past_only_exog=["ventas_competidor"],   # se observa a posteriori
      )
  )
  forecaster.fit(series=y, exog=exog_train)   # promo, festivo, ventas_competidor

  forecaster.predict(steps=7, exog=exog_futura)                 # correcto, sin aviso
  forecaster.predict(steps=7, exog=exog_futura[["festivo"]])    # aviso: falta 'promo'
  forecaster.predict(steps=7)                                   # aviso: faltan 'promo' y 'festivo'
  ```

- **Decisiones (Joaquín, 2026-12-10)**. En cada una se eligió la opción que se describe;
  las alternativas descartadas van entre paréntesis.

  | Nº | Qué se decide | Decisión |
  |---|---|---|
  | 1 | Dónde se declara | En el constructor de `FoundationModel`, que es donde está toda la lógica de la exog y que se usa también sin forecaster. `ForecasterFoundation` lo expone como propiedad de solo lectura. Tiene que estar en `get_params` y `set_params`: `ForecasterFoundation` y `deepcopy_forecaster` clonan el modelo con `get_params()`, que hoy devuelve solo los parámetros del adaptador. (Descartado: en `ForecasterFoundation`, que obligaría a añadir además un argumento al `predict` de `FoundationModel`.) |
  | 2 | Una columna declarada llega en la exog futura | Sus valores futuros se retiran en `FoundationModel.predict`, en todas las rutas y sin aviso; queda documentado. Así se puede pasar un único DataFrame con todas las columnas y el backtesting no necesita retirarlas por su cuenta. Las columnas declaradas se muestran en el `repr`, para que una declaración equivocada se vea. (Descartado: `IgnoredArgumentWarning` en cada `predict`, o `ValueError`.) |
  | 3 | Una columna olvidada: está en el histórico, no está declarada y falta en la exog futura | `MissingExogWarning`, y se sigue prediciendo como hoy: la columna se usa como solo pasada si el adaptador lo admite y se ignora si no. Es la misma categoría en todos los adaptadores, con el texto adaptado según `supports_past_only_covariates`; en los que no las admiten sustituye al `IgnoredArgumentWarning` actual. El mensaje dice las columnas y las series, y las dos salidas: pasar los valores futuros o declarar la columna. (Descartado: `ValueError`, y anunciar que el aviso será un error en una versión posterior.) |
  | 4 | De dónde lee el backtesting la declaración | Solo del forecaster. `backtesting_foundation` y `bayesian_search_foundation` no reciben ningún argumento nuevo: se evalúa el forecaster tal como está configurado. (Descartado: un argumento `past_only_exog` en esas funciones, que era la propuesta de FE-02.) |
  | 5a | Formato del argumento | `past_only_exog: str \| list[str] \| None`, por defecto `None`. Los nombres valen para todas las series; con una exog distinta por serie, cada serie aplica los que tenga. (Descartado: un `dict` por serie.) |
  | 5b | Un nombre declarado que no existe | `ValueError` si un nombre no está en la exog histórica de ninguna serie, también cuando no se pasa ninguna exog. Se comprueba en `fit`, en `predict` cuando se pasa `context` y una vez al empezar el backtesting; no en el constructor, que no tiene datos. No se comprueba en los adaptadores con `allow_exog=False` (Moirai-2 y TimesFM 2.5), que ya ignoran toda la exog con su aviso. |
  | 5c | Columnas declaradas en un adaptador que no admite covariables solo pasadas | `IgnoredArgumentWarning` en el constructor de `FoundationModel` y en `set_params` cuando cambia `past_only_exog`. Los clones no lo repiten: `FoundationModel` define `__sklearn_clone__`. No hay aviso en cada `predict` ni al empezar el backtesting. Un forecaster cargado de disco no avisa, porque no pasa por el constructor. |
  | 6 | Versión y orden | Entra en la 0.28.0, como segunda tarea de foundation: después del helper de versión de FOUND-plan-02 y de FOUND-plan-03, y antes de la sección 3.1 de FOUND-plan-02 y de BUG-found-bool-exog-nan (cadena C14 del roadmap). Si el prototipo descubre un problema de diseño, pasa a la versión siguiente. |

- **Lo que no cambia**: una columna de la exog futura sin histórico sigue dando
  `ValueError`. El aviso de la columna olvidada solo sale en la ruta del usuario
  (`check_inputs=True`); en el backtesting no puede darse, porque la exog histórica y la
  futura de cada fold tienen las mismas columnas.
- **Ficheros que toca** (leído en el código el 2026-12-10, sin prototipo):
  - `skforecast/foundation/_foundation_model.py`: `__init__`, `get_params`, `set_params`,
    `__sklearn_clone__` (nuevo), `_check_exog_columns`, `predict`, `fit` y las dos
    representaciones.
  - `skforecast/foundation/_forecaster_foundation.py`: la propiedad y las representaciones.
  - `skforecast/model_selection/_validation.py`: solo la comprobación de nombres al empezar
    `backtesting_foundation` (decisión 5b).
  - Tests de `skforecast/foundation/tests/` y de `backtesting_foundation` y
    `bayesian_search_foundation`.
  - Documentación y contexto de IA: docstrings, `skills/foundation-forecasting/`
    (`SKILL.md` y `references/adapters-common.md`, que hoy documentan el silencio),
    `tools/ai/llms-base.txt`, la guía de usuario de foundation y la nota de versión (un
    argumento nuevo y un aviso que cambia de categoría).
- **Sin comprobar, por resolver al implementar**:
  - Que `sklearn.base.clone` use `__sklearn_clone__` con `FoundationModel`, que no hereda
    de `BaseEstimator` (scikit-learn lo admite desde la 1.3; el mínimo de skforecast es
    1.6).
  - Que la declaración sobreviva al `set_params` de cada candidato de
    `bayesian_search_foundation`: necesita un test.
  - Si `past_only_exog`, al estar en `set_params`, debe poder entrar en el espacio de una
    búsqueda. Sin valorar.
  - El coste de retirar las columnas declaradas en cada fold. Sin medir.
  - Qué adaptadores rechazan NaN en la exog futura. Lo habitual es que la columna solo
    pasada llegue con NaN en el horizonte: hay que retirarla antes de cualquier
    comprobación de ausentes.
  - Cuántos tests actuales predicen sin exog futura después de un `fit` con exog: pasarán
    a emitir el aviso. R27 contaba seis parametrizaciones que reescribir en
    `test_check_exog_columns.py`.
  - El esfuerzo (S a M) es una lectura del código.
- **Sin decidir**: si el aviso de la columna olvidada pasa alguna vez a error. Se decidió
  que sea un aviso y no anunciar un error futuro; cambiarlo después es una decisión nueva.
- **Relacionado**:
  - BUG-found-bool-exog-nan y la sección 3.1 del plan de FOUND-plan-02 cambian también
    `FoundationModel.predict`: van después, seguidas y no en paralelo (cadena C14).
  - BUG-found-exog-dtype-mismatch amplía la misma comprobación de columnas.
  - BUG-04: su diseño (anexo A del roadmap) usa también `__sklearn_clone__` en
    `FoundationModel`.
  - ISSUE-1131 (exógenas as-of): esta fila cubre la parte de foundation.
  - En los forecasters de machine learning, una columna que falta en la exog de `predict`
    da `ValueError` en los de una serie y `MissingExogWarning` en los multiserie
    (`check_predict_input`, en `skforecast/utils/utils.py`).
