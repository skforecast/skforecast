# Prueba de actualización: forecasters guardados con la versión anterior

Scripts de la prueba hecha a mano el 2026-12-17 antes de publicar la 0.28.0, y punto de
partida de TEST-release-upgrade-load ([`dev/ROADMAP.md`](../ROADMAP.md), sección 2). Esta
carpeta se borra con la PR que cierre esa fila.

- `common.py`: datos sintéticos (una serie diaria, tres series y exógenas con columnas
  `float`, `bool` y `category`) y cinco forecasters ajustados: `ForecasterRecursive` con
  LightGBM, `RollingFeatures` y `StandardScaler`; `ForecasterDirect` con `Ridge` e
  intervalos `conformal`; `ForecasterRecursiveMultiSeries` con LightGBM; `ForecasterStats`
  con `Arima` estacional y `Ets`; y `ForecasterEquivalentDate`. Cada uno con sus llamadas
  de predicción y los backends en los que se guarda (skops no admite `ForecasterStats`).
- `save_previous.py <carpeta>`: con la versión anterior, guarda cada forecaster (joblib y
  skops) y sus predicciones como arrays de numpy (`.npz`), no como objetos de pandas, que
  no se pueden leer entre pandas 2 y 3.
- `load_new.py <carpeta>`: con la versión nueva, carga cada fichero (`trusted=True` en
  skops), compara sus predicciones con las guardadas, lo vuelve a ajustar y compara también
  con un forecaster nuevo ajustado con la versión nueva.

Cómo se repitió (los dos entornos con las mismas versiones de las dependencias, salvo
skforecast; el nuevo, desde TestPyPI sin dependencias, como el workflow):

```bash
uv venv venv-prev --python 3.12
uv pip install --python venv-prev/bin/python "skforecast[stats]==0.27.0" "pandas>=2.3,<3" lightgbm skops
uv venv venv-new --python 3.12
uv pip install --python venv-new/bin/python --no-deps --index-url https://test.pypi.org/simple/ "skforecast==0.28.0.dev7"
uv pip install --python venv-new/bin/python <dependencias de pyproject.toml> "statsmodels>=0.14.6,<0.16" lightgbm "skops>=0.14"

cd dev/release_upgrade_test
../../venv-prev/bin/python save_previous.py files
../../venv-new/bin/python load_new.py files    # una vez con pandas 3 y otra con pandas<3
```

Resultado (2026-12-17, 0.27.0 frente a 0.28.0.dev7, Python 3.12, numpy 2.5.5,
scikit-learn 1.10.0, LightGBM 4.7.0, skops 0.16.0; pandas 3.1.2 y 2.3.3): todos los ficheros
cargan, predicen lo mismo que con la 0.27.0 (tolerancia relativa 1e-7) y se vuelven a
ajustar; un forecaster nuevo ajustado con la 0.28.0 también predice lo mismo. Solo aparece
el `SkforecastVersionWarning` esperado.
