# BUG-ms-weighted-average-nan

Detalle de la fila BUG-ms-weighted-average-nan de [`dev/ROADMAP.md`](../ROADMAP.md) (sección 4).
La prioridad, lo que requiere y el orden están en la fila. Este fichero se borra con la PR
que cierre la fila.

## Estado vigente (2026-12-28)

- **Qué pasa**: la descripción completa y la reproducción del 2026-11-27 están en la fila.
  Aquí van las decisiones y las medidas del 2026-12-28.
- **Arreglo**: dejar fuera de `weighted_average` los niveles con la métrica NaN, como hace
  `average`, en `_calculate_metrics_backtesting_multiseries` y en
  `_calculate_metrics_one_step_ahead_multiseries`. También lo usa `backtesting_foundation`,
  y `weighted_average` es la primera agregación por defecto de las búsquedas multiserie y de
  `bayesian_search_foundation`.
- **Decidido por Joaquín el 2026-12-28**: MASE y RMSSE se ponderan con los puntos que entran
  en cada métrica, no con `n_evaluated`, que cuenta también los puntos sin escala que la
  métrica deja fuera. Solo cambia resultados donde hoy ya sale el aviso de puntos sin
  escala. Va como corrección en las notas de versión, y el docstring pasa a decir "ponderado
  por los puntos que entran en cada métrica". Los recuentos ya se calculan para el aviso.
- **Reproducido el 2026-12-28** en `0.29.x` (Python 3.13, pandas 3.1.1; tres series de 120
  días, `steps=5`, `initial_train_size=100`, Ridge, sin refit), con una serie constante:
  MASE por nivel 1,017, 1,741 y NaN; `average` 1,379, `pooling` 1,379 y `weighted_average`
  NaN.
- **Medida del peso** (mismo caso, con la tercera serie a cero hasta el último fold: 5 de
  sus 20 puntos tienen escala, y su MASE es 24,09 y su RMSSE 5,00). Es un caso construido
  para que se note. Script no versionado.

  | Métrica | Peso `n_evaluated` | Peso puntos usados | `pooling` |
  |---|---|---|---|
  | MASE | 8,949 | 3,903 | 3,903 |
  | RMSSE | 2,564 | 1,752 | 2,123 |

- **Por qué**: con el peso de los puntos usados, el `weighted_average` de MASE coincide
  siempre con `pooling`, como ya ocurre hoy cuando no hay puntos sin escala. Una serie que
  empieza a tener valores distintos tiene una escala muy pequeña y errores escalados muy
  grandes; con `n_evaluated` ese valor entra con el peso completo.
