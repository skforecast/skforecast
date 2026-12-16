# STUDY-direct-residuals-by-step

Detalle de la fila STUDY-direct-residuals-by-step de [`dev/ROADMAP.md`](../ROADMAP.md) (sección 5). La prioridad,
lo que requiere y el orden están en la fila. Este fichero se borra con la PR que cierre la
fila.

## Estado vigente (2026-12-15)

- **Causa**: `fit` concatena los residuos de los modelos de todos los pasos antes de
  agruparlos por bins. Los bins separan por valor predicho, no por paso.
- **Medida**: serie horaria simulada (tendencia, ciclo diario y paseo aleatorio), 1.500
  observaciones de entrenamiento, 24 lags, 24 pasos, residuos in-sample e intervalo nominal
  del 90 %, evaluado en un origen de cada 16 horas:

  | Forecaster y método | Cobertura, paso 1 | Cobertura, paso 24 | Ancho, paso 24 / paso 1 |
  |---|---|---|---|
  | Direct, bootstrapping | 93,5 % | 73,5 % | 1,05 |
  | Direct, conformal | 96,1 % | 75,5 % | 1,00 |
  | Recursive, bootstrapping | 85,8 % | 79,4 % | 1,42 |
  | Recursive, conformal | 89,0 % | 64,5 % | 1,00 |

- **Límites de la medida**: una sola serie, simulada, y residuos in-sample.
- **Documentado en parte**: la guía de conformal y la visión general de los métodos
  probabilísticos avisan de que el intervalo conformal no crece con el horizonte, y la
  visión general dice que el de bootstrapping se ensancha en los recursivos. Ninguna dice
  que en los directos no lo hace.
- **Falta**: medir residuos por paso, in-sample y out-of-sample, en series reales. Cada paso
  tendría menos residuos por bin, y cambian los intervalos y la estructura de
  `in_sample_residuals_` y `out_sample_residuals_`. Una salida válida es no cambiar el
  código y añadir una frase a la guía.
- **Relación**: el aviso de infracobertura está descartado (sección 12 del roadmap).
- **Entorno de las pruebas**: `0.28.x` (`b0ea8967c`), pandas 3.1.2, numpy 2.5.5 y
  `LinearRegression`. Sin probar con pandas 2.
