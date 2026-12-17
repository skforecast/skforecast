# MAINT-crps-quantiles-exact

Detalle de la fila MAINT-crps-quantiles-exact de [`dev/ROADMAP.md`](../ROADMAP.md)
(sección 4). La prioridad, lo que requiere y el orden están en la fila. Este fichero se
borra con la PR que cierre la fila.

## Estado vigente (2026-12-09)

- **Qué es**: `skforecast.metrics.crps_from_quantiles` construye la función de
  distribución por interpolación lineal entre los cuantiles e integra el cuadrado de su
  diferencia con el escalón del valor real con la regla del trapecio, en una malla de
  1000 puntos equiespaciados entre el cuantil más bajo y el más alto. El integrando salta
  en el valor real, que casi nunca cae en un punto de la malla, así que el resultado
  tiene un error del orden del paso de la malla.
- **Propuesta, por valorar**: calcular la integral exacta. Con la interpolación lineal,
  el integrando es un polinomio de grado 2 en cada tramo entre cuantiles: basta partir el
  tramo que contiene el valor real y sumar la fórmula cerrada de cada tramo. Cambia los
  valores que devuelve la función (en las cifras de abajo) y el ejemplo de su docstring
  (de 0,4634331 a 0,4633333). Sin prototipo en el paquete y sin medir el tiempo.
- **De dónde sale**: la FAQ `faq/probabilistic-forecasting-crps-score` compara la función
  con `properscoring.crps_quadrature` y decía que el equipo estaba validando la
  implementación. En la rama `docs/search-landing-links` la página explica la
  diferencia; si la función pasa a ser exacta, hay que reejecutar el cuaderno y
  reescribir ese párrafo.
- **Medido el 2026-12-09** (Python 3.14.3, numpy 2.5.5, scipy 1.18.1, skforecast 0.28.0),
  contra la integral exacta de la distribución interpolada, calculada con la fórmula
  cerrada por tramos:

  | Caso | `crps_from_quantiles` | Exacto | Error relativo |
  |---|---|---|---|
  | Ejemplo de la FAQ (23 cuantiles, valor real 3,0) | 1,731728 | 1,73425 (`properscoring`: 1,7342500002) | 0,15 % |
  | Ejemplo del docstring (3 cuantiles) | 0,4634331 | 0,4633333 | 0,02 % |
  | Predicción normal, 3 cuantiles (0,1; 0,5; 0,9), 5000 casos | | | mediana 0,03 %, máximo 0,14 % |
  | Predicción normal, 5 cuantiles, 5000 casos | | | mediana 0,06 %, máximo 0,20 % |
  | Predicción normal, 99 cuantiles, 5000 casos | | | mediana 0,09 %, máximo 0,28 % |
  | 20.000 casos aleatorios (3 a 30 cuantiles y niveles sin estructura) | | | máximo 1,1 %; error absoluto máximo, 0,00058 veces el rango de los cuantiles |

  En los casos de predicción normal, el valor real se sortea de la misma distribución.
- **Lectura** (de quien lo midió): el error es pequeño frente a las diferencias entre
  modelos que se suelen comparar con el CRPS, y no cambia de signo de forma sistemática,
  así que no es un resultado erróneo; el arreglo es barato y quita una discrepancia que
  la documentación tiene que explicar.
- **Sin comprobar**: `crps_from_predictions` no tiene este error (su malla son las
  propias predicciones y el valor real, y coincide con `properscoring`, `CRPS` y
  `pymc-marketing` hasta el decimal 14 en la FAQ). No se ha mirado quién llama a
  `crps_from_quantiles` dentro del paquete.
