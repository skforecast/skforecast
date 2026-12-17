# TEST-release-upgrade-load

Detalle de la fila TEST-release-upgrade-load de [`dev/ROADMAP.md`](../ROADMAP.md)
(sección 2). La prioridad, lo que requiere y el orden están en la fila. Este fichero se
borra con la PR que cierre la fila.

## Estado vigente (2026-12-17)

- **Qué falta**: un job nuevo en `.github/workflows/publish-pypi.yml` que compruebe que los
  forecasters guardados con la última versión publicada cargan y predicen con la wheel que
  se va a publicar. Sin empezar.
- **Cuándo**: al principio de un ciclo, no con una versión a punto de salir. Cualquier
  cambio en `publish-pypi.yml` o en `tools/release/` mueve la cabeza de la rama de la versión y obliga a repetir el ensayo en
  TestPyPI.
- **Hecho a mano el 2026-12-17** (0.27.0 frente a 0.28.0.dev7 de TestPyPI, con pandas 3 y
  con pandas 2.3): sin ninguna diferencia. Los scripts, cómo se ejecutaron y el resultado
  están en [`dev/release_upgrade_test/`](../release_upgrade_test/README.md).

## Propuesta de diseño (por valorar)

- **Dónde**: un job en `publish-pypi.yml` que, como `smoke-test`, necesita `build` y del
  que depende `publish`, así que una release que rompe la carga no llega al índice. Corre
  en el ensayo de TestPyPI y en la release.
- **Por qué no en los tests unitarios con ficheros guardados en el repositorio**: un pickle
  guardado con unas versiones de scikit-learn o LightGBM no tiene por qué cargar con las
  mínimas (`unit-tests-min-deps.yml`), así que fallaría por causas ajenas a skforecast, y
  habría que regenerar los ficheros en cada versión.
- **Cómo**: dos entornos con las mismas dependencias. En uno, la última versión publicada
  en PyPI (se lee del índice, no se escribe a mano) guarda los forecasters; en el otro, la
  wheel de `build` los carga. A diferencia de `smoke-test`, hacen falta dependencias
  opcionales: `statsmodels` (para `ForecasterStats`), `lightgbm` y `skops`.
- **Cuándo falla**: solo si un fichero no carga, no predice o no se puede volver a ajustar.
  Las diferencias de predicción no bloquean, porque a veces son intencionadas (en la 0.28.0
  cambian resultados con categóricas): van como aviso al resumen del run, para cotejarlas
  con "Before upgrading" de las notas de la versión.
- **Qué no incluir**: la comparación entre un forecaster ajustado de cero con la versión
  nueva y con la anterior, que cambia a propósito en muchas versiones y daría falsas
  alarmas. Los scripts de la carpeta la hacen; en el job se quitaría.
- **Mantenimiento**: el script de guardado corre con la API de la versión anterior, así que
  se limita a lo estable (los cinco forecasters de la prueba, con joblib y skops). Una
  versión que rompa a propósito los modelos guardados (como la 0.22.0 y la 0.23.0, con su
  aviso "Serialized models incompatibility") necesita poder saltarse el job o adaptarlo.
- **Tiempo estimado**: de 3 a 5 minutos por run (dos entornos y cinco forecasters
  pequeños), sin medir en GitHub Actions.
