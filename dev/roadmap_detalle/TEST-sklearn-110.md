# TEST-sklearn-110

Detalle de la fila TEST-sklearn-110 de [`dev/ROADMAP.md`](../ROADMAP.md) (sección 2). La prioridad,
lo que requiere y el orden están en la fila. Este fichero se borra con la PR que cierre la
fila.

## Estado vigente (2026-12-15)

- **Qué pasa**: con scikit-learn 1.10.0 fallan 15 tests de `0.28.x` (`401e89999`). Con la
  1.9.1 y el resto del entorno igual, esos mismos ficheros pasan enteros (220 tests). No se
  ha encontrado ningún error en el código de skforecast: lo que hay que adaptar son los tests.
- **Por qué importa para la 0.28.0**: `pyproject.toml` pide `scikit-learn>=1.6`, sin límite
  superior, y `unit-tests.yml` instala `.[test]`. Las celdas que reciban la 1.10 fallarán en
  la PR de la versión a `main`.

### Los 15 tests, por causa

1. **`copy=False` ya no modifica un DataFrame (11 tests).** `check_array` con `copy=False`
   copia siempre la entrada si pandas usa Copy-on-Write (pandas 3, o pandas 2 con la opción
   activada; scikit-learn #35469). Medido con pandas 3.1.2: `LinearRegression(copy_X=False)`,
   `StandardScaler(copy=False)` y `SimpleImputer(copy=False)` modifican el DataFrame con la
   1.9.1 y no con la 1.10.0; los arrays de numpy se modifican con las dos. Tests:
   - `recursive/tests/tests_forecaster_recursive_multiseries/test_fit.py`:
     `test_fit_ValueError_when_estimator_modifies_X_train_in_place` (6 casos).
   - `utils/tests/tests_utils/test_check_in_place_fit.py`:
     `test_check_in_place_fit_ValueError_when_estimator_modifies_X` (4 casos) y
     `test_check_in_place_fit_no_error_when_imputer_fills_NaN_in_place`.

   **Arreglo propuesto, sin probar**: que el estimador de los tests escriba él mismo en `X`
   (una clase pequeña del propio test), para no depender de la versión de scikit-learn ni de
   la de pandas. La alternativa es condicionarlos a las dos versiones: no basta la de
   scikit-learn, porque con pandas 2 sin Copy-on-Write la entrada se sigue modificando.
   **`_check_in_place_fit` no se quita**: hace falta con scikit-learn anterior a la 1.10, con
   pandas 2, con arrays de numpy y con estimadores de terceros.
2. **`CalibratedClassifierCV` da otras probabilidades (2 tests).** Con `method="sigmoid"`
   convierte `predict_proba` a logits antes de calibrar (scikit-learn #34313), y eso cambia
   también la clase predicha. Test:
   `recursive/tests/tests_forecaster_recursive_classifier/test_fit.py`,
   `test_fit_and_predict_when_Pipeline_nested_with_CalibratedClassifierCV` (2 casos).
   **Arreglo propuesto**: valores esperados según la versión de scikit-learn. La comparación
   con la categórica ya codificada, que es lo que el test quiere proteger, no depende de ella.
3. **`LogisticRegression` ya no acepta `penalty` (1 test).** Además, `C`, `dual` e
   `intercept_scaling` quedan obsoletos, `alpha` sustituye a `C` y `solver` pasa a valer
   `'auto'` por defecto. Test:
   `recursive/tests/tests_forecaster_recursive_classifier/test_set_params.py`,
   `test_set_params_sklearn_1_8_or_greater`. **Arreglo propuesto**: limitarlo a las versiones
   1.8 y 1.9, y añadir otro para la 1.10 con `l1_ratio` y `alpha`.
   `test_set_params_sets_is_fitted_to_false` usa `C`: pasa, pero conviene cambiarlo.
4. **Redondeo con XGBoost (1 test).** Una de las seis métricas es 0.3187309503555298 y se
   espera 0.3187309939: diferencia relativa de 1,4e-7, con una tolerancia de 1e-7. Test:
   `model_selection/tests/tests_search/test_bayesian_search_forecaster.py`,
   `test_bayesian_search_forecaster_OneStepAheadFold_when_Pipeline_and_categorical_features[XGBRegressor]`.
   El origen exacto no está localizado. **Arreglo propuesto**: `rtol=1e-6`.

### Para hacerlo

- Rama propia desde `0.28.x` (por ejemplo `fix/tests-sklearn-1.10`). Solo cambia tests, así
  que no necesita nota de versión.
- Comprobar los ficheros tocados con scikit-learn 1.9 y 1.10, y con pandas 2 y 3: la CI tiene
  una celda con `pandas<3`.
- Se puede probar otra versión sin tocar el entorno con
  `pip install --no-deps --target <carpeta> "scikit-learn==1.9.1"` y `PYTHONPATH=<carpeta>`.

### Sin comprobar

- Con la 1.10 se han ejecutado `recursive`, `direct`, `preprocessing`, `utils` y
  `test_bayesian_search_forecaster.py` (4.829 pasados, 15 fallos, 21 omitidos). En una sesión
  en la nube, también `tests_search` y `feature_selection`, sin más fallos por esta causa.
  Faltan el resto de `model_selection` (backtesting), `stats`, `metrics`, `drift_detection`,
  `deep_learning` y `foundation`.
- La 1.10 con pandas 2: lo dicho arriba sale de las notas de scikit-learn, no de una prueba.
- Si la documentación o las skills usan `penalty` o `C` de `LogisticRegression`.
- **Entorno de las pruebas**: Python 3.14.3, pandas 3.1.2, numpy 2.5.5, scipy 1.18.1 y
  xgboost 3.4.1.
