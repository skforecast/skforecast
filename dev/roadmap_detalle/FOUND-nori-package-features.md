# FOUND-nori-package-features: que el paquete prepare las fechas de Nori

## Estado vigente

- **Por qué**: Nori es el único adaptador que construye variables de calendario en skforecast;
  TabICL y TabPFN-TS lo dejan a su paquete. El criterio aceptado por Joaquín el 2026-12-27 (D27)
  es que skforecast no haga lo que el paquete ya sabe hacer, ni parchee sus limitaciones.
- **Qué se delega**: solo la preparación de las fechas, con `FeatureTransformer` y los
  generadores de `synthefy.nori_ts.tsfeatures`. El adaptador sigue llamando a `NoriRegressor`, así
  que se conservan `point_estimate="mean"`, los pesos locales y `nori_config`. Con
  `NoriTSForecaster` completo se perderían. Comprobado en una ventana: la mediana es idéntica a la
  de `NoriTSForecaster` (diferencia 0,0).
- **Parámetros**: `temporal_features`, como en TabICL y TabPFN-TS, sustituye a
  `add_calendar_features` y `n_fourier_terms`. Falta decidir si estos pasan antes por una
  deprecación.
- **Instalación**: hay que añadir `synthefy[forecasting]`, que trae `datasets`, `gluonts` y
  `statsmodels`. Son dependencias de quien use Nori, no de skforecast.
- **pandas 2**: esa parte del paquete falla al importarse con pandas 3 (`synthefy` 10.0.0 importa
  `ArrayManager`), y `gluonts` exige `pandas<3`. TabPFN-TS tiene la misma limitación, ya
  documentada: se documenta igual. A diferencia de `uni2ts` con numpy 2, aquí no basta con ignorar
  el aviso de pip.
- **Notas de versión**: cambian las predicciones, dos parámetros públicos y la instalación, así
  que va en "Before upgrading".
- **Modelo de referencia (D28)**: al cambiar las predicciones hay que repetir el benchmark de
  Nori. Se ejecuta con `Synthefy/Nori` y con `Synthefy/Nori-1-5`, se publican los dos, y Nori-1-5
  pasa a ser `representative_model_id` si no sale peor. Los casos que Nori completó en el benchmark
  actual suman 3,8 horas, y descartó otros por pasar de 30 minutos.
- **Sin comprobar**: series con `RangeIndex` (el paquete necesita fechas), covariables, varias
  series y Nori-1-5 con la preparación del paquete.
- Prioridad (P3) propuesta, por valorar.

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
