# FOUND-nori-package-features: que el paquete prepare las fechas de Nori

## Estado vigente (2026-12-31)

- **Bloqueado**: el módulo de fechas de `synthefy` (`synthefy.nori_ts`) importa `ArrayManager`,
  que pandas 3 eliminó. La issue Synthefy/synthefy-nori#194 está abierta desde el 2026-10-31, sin
  respuesta, y la versión 10.0.0 conserva ese `import`. Nori funciona hoy con pandas 3, y el cambio
  quitaría algo que los usuarios ya tienen sin corregir ningún error. Aplazado por Joaquín el
  2026-12-31.
- **Se desbloquea** cuando `synthefy` publique una versión en la que
  `import synthefy.nori_ts.tsfeatures` funcione con pandas 3. No hace falta esperar a `gluonts`: la
  0.17.0 declara `pandas<3`, pero lo que usa Nori de ella funciona con pandas 3.1.1. Su rama `dev`
  ya acepta pandas 3 (awslabs/gluonts#3387, 2026-12-18, sin publicar).
- **Por qué hacerlo**: Nori es el único adaptador que construye variables de fecha en skforecast;
  TabICL y TabPFN-TS lo dejan a su paquete. Es una decisión de diseño (D27): no depende de la
  precisión en ningún conjunto de datos.
- **Qué se delega**: solo la preparación de las fechas, con `FeatureTransformer` y los generadores
  de `synthefy.nori_ts.tsfeatures`, que son código copiado de TabPFN-TS. El adaptador sigue
  llamando a `NoriRegressor`.
- **Por qué no `NoriTSForecaster` completo**: su pronóstico puntual es siempre la mediana, así que
  se perdería `point_estimate`, y lo que espera de su argumento `client=` cambió entre `synthefy` 8
  y 10.
- **Modelo de referencia (D28)**: espera a este cambio, para repetir el benchmark de Nori una sola
  vez. Se ejecuta con `Synthefy/Nori` y `Synthefy/Nori-1-5`, se publican los dos, y Nori-1-5 pasa a
  ser `representative_model_id` si no sale peor. Los casos que Nori completó en el benchmark actual
  suman 3,8 horas, y descartó otros por pasar de 30 minutos. Va en una PR aparte.

## Diseño

- **Parámetros**: `temporal_features` sustituye a `add_calendar_features` y `n_fourier_terms`, que
  se quitan sin deprecación (decidido por Joaquín el 2026-12-31). `None` equivale a
  `[RunningIndexFeature(), CalendarFeature(), AutoSeasonalFeature()]`. Quien los desactivaba usa
  `temporal_features=[RunningIndexFeature()]`.
- **Fechas sin valor de la serie**: se eliminan antes de crear las variables, como hacen TabICL y
  TabPFN-TS. El índice de tiempo cuenta filas y el hueco desaparece; las variables de calendario
  siguen siendo las de cada fecha. `AutoSeasonalFeature` puede detectar periodos falsos: con un
  hueco de 50 valores en 300 encontró 24 y 500, en lugar de solo 24.
- **Covariables**: fuera del paquete y en las primeras columnas, el orden de `NoriTSForecaster`.
  Así no se sobrescriben las que se llaman como una variable generada (`year`), y se conserva el
  tratamiento de los NaN de #1650. A cambio, un generador propio del usuario no las ve.
- **`RangeIndex`**: fechas diarias sintéticas desde 2000-01-01, con aviso, como en TabICL y
  TabPFN-TS.
- **Zona horaria**: el paquete rechaza las fechas con zona, que Nori acepta hoy. Se quita
  conservando la hora local, con el helper común de FOUND-plan-07.
- **Instalación**: `synthefy-nori[forecasting]>=0.26`, que añade `datasets`, `gluonts` y
  `statsmodels`. El `ImportError` se lanza antes de descargar los pesos.
- **Sin parches**: no se modifica pandas desde skforecast ni se mantienen dos preparaciones según
  la versión de pandas, que darían pronósticos distintos con el mismo código.
- **Notas de versión**: cambian las predicciones, dos parámetros y la instalación: "Before
  upgrading".

## Comprobaciones del 2026-12-31

Python 3.13, `synthefy-nori` 0.27.0, `synthefy` 8.0.0 (su código de fechas es idéntico al de la
10.0.0), `gluonts` 0.17.0 y pandas 3.1.1. Salvo la primera, simulan en memoria el arreglo del
`import`.

| Comprobación | Resultado |
|---|---|
| Importar `synthefy.nori_ts` con pandas 3.1.1, sin el arreglo | `ImportError`: `ArrayManager` |
| Matrices del diseño frente a las de `NoriTSForecaster`, con covariables | Idénticas con frecuencias `h`, `D`, `W-SUN`, `MS` y `15min` |
| Cuantiles con el modelo real (6M, CUDA, 256 valores, una covariable) | Diferencia máxima 0,0 |
| Coste de crear las variables con 4096 valores | 56 ms por serie |
| Dependencias de skforecast con `synthefy-nori[forecasting]` (solo resueltas con `uv`) | pandas 2.3.3 en Python 3.11 a 3.14 |

Sin comprobar: Nori-1-5, varias series, fechas repetidas en un cambio de hora, `predict_interval` y
el backtesting con este diseño; y qué error da el backend con `temporal_features=[]` y sin
covariables.

## Medidas del 2026-12-27

MAE con Nori 6M, 300 valores de contexto y sin exógenas (CPU, Python 3.12.3, `synthefy-nori`
0.27.0, `synthefy` 10.0.0, pandas 2.3.3). Son pocas ventanas: sirven para informar, no para
decidir. "Hora cíclica" añade a la preparación actual el seno y el coseno de la hora (dos
armónicos); se descartó porque amplía lo que mantiene skforecast.

| Serie | Ventanas | Preparación actual | Actual + hora cíclica | Paquete |
|---|---|---|---|---|
| Bicis, por horas | 9 | 63,5 | 55,8 | 52,5 |
| Electricidad (Victoria), por horas | 9 | 273,6 | 237,6 | 284,1 |
| Ventas, diarias | 10 | 3,64 | no aplica | 3,68 |
