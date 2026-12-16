# DOC-foundation-benchmark-sizes

Detalle de la fila DOC-foundation-benchmark-sizes de [`dev/ROADMAP.md`](../ROADMAP.md) (sección 8).
La prioridad, lo que requiere y el orden están en la fila. Este fichero se borra con la PR
que cierre la fila.

## Estado vigente (2026-12-16)

- **Qué es**: una propuesta, por valorar, para añadir a "Details" de la página "Benchmark of
  foundation models" una tabla plegada con todos los tamaños de los modelos que tienen varios.
  Responde a si compensa usar uno mayor: error, tiempo, memoria y parámetros de cada uno.
- **Por qué no en la tabla principal**: un modelo con más filas tiene más opciones de quedar
  primero. La página muestra un tamaño por modelo (Javier, 2026-12-16).
- **Condición**: todos los modelos con varios tamaños, no solo los de un proveedor.
- **Qué está medido** (en `benchmarks/foundation_models/results/`, y `summarize.py` no lo lleva a
  los resúmenes): `chronos-3-tiny`, `mini`, `small` y `base`; `chronos-2-small` y `chronos-2`.
  Reducción del error frente al seasonal naive, 32 casos con la serie sola:

  | Modelo | Parámetros | Reducción del error |
  |:--|--:|--:|
  | `amazon/chronos-3-tiny` | 25M | 35,0 % |
  | `amazon/chronos-3-mini` | 46M | 37,3 % |
  | `amazon/chronos-3-small` | 156M | 39,6 % |
  | `amazon/chronos-3-base` | 473M | 39,4 % |
  | `autogluon/chronos-2-small` | 28M | 33,4 % |
  | `amazon/chronos-2` | 119M | 34,2 % |

- **Qué falta por medir**: `mistralai/Timestral-5M`, `Timestral-123M` y `Timestral-209M`;
  `h2oai/timeh2o-v1-tiny` (pide cuenta); y `amazon/chronos-3-large` (1.500 millones de
  parámetros, sin comprobar si cabe en un portátil de 16 GB).
- **Cómo**: añadirlos a `models.tsv` detrás del primero de su entorno, que es el que muestra
  la página, ejecutar `static`, `count_parameters.py` y `summarize.py`, que necesita un resumen
  nuevo con todos los tamaños.
