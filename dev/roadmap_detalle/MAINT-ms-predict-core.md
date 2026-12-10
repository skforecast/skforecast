# MAINT-ms-predict-core

Detalle de la fila MAINT-ms-predict-core de [`dev/ROADMAP.md`](../ROADMAP.md) (sección 5).
La prioridad, lo que requiere y el orden están en la fila. Este fichero se borra con la PR
que cierre la fila.

## Estado vigente (2026-11-29)

- **Por qué**: `_create_predict_inputs` mezcla la validación, la alineación de la exog y las
  matrices; `_recursive_predict` pide un DataFrame del que solo usa los valores; y los
  atajos de MSPERF (comparaciones `identical`, cachés por `id`) viven dentro porque hoy se
  valida y alinea en cada llamada.
- **Origen**: era el paso 1 de PERF-backtesting-ms-fast-path.
- **Requisitos ya hechos**: PERF-exog-float-matrix (#1542) y
  BUG-ms-fit-dataframe-categorical (#1548, que no tocó `predict`), para que el núcleo herede
  una conversión de la exog común y correcta.
- **Antes de empezar**: esbozar las firmas de las tres etapas para comprobar que simplifica
  y no solo reparte la complejidad.
- **Documentos que citaba la fila**: NPREV §8 y §10.5.

## Registro literal

Texto que tenía la fila el 2026-11-29, sin cambios, partido en párrafos. Es un registro
acumulado: lo posterior corrige a lo anterior y, si difiere de "Estado vigente", vale
"Estado vigente".

### Qué

Partir el `predict` de `ForecasterRecursiveMultiSeries` en validar, preparar y un núcleo
numpy, sin cambio de comportamiento (antes, paso 1 de PERF-backtesting-ms-fast-path). Por
calidad, no por tiempo: `_create_predict_inputs` tiene unas 420 líneas, mezcla la
validación, la alineación de la exog y las matrices, y la usan cuatro métodos;
`_recursive_predict` pide un DataFrame del que solo usa los valores; los atajos de MSPERF
(comparaciones `identical`, cachés por `id`) viven dentro porque hoy se valida y alinea en
cada llamada

### Estado

Lectura de código, sin prototipo. Después de PERF-exog-float-matrix (hecho, #1542) y
BUG-ms-fit-dataframe-categorical (hecho, #1548; no tocó `predict`), para que el núcleo
herede una conversión de la exog común y correcta. Esbozar antes las firmas de las tres
etapas para comprobar que simplifica y no solo reparte la complejidad. Red de seguridad: las
baterías de identidad de MSPERF

### Detalle

NPREV §8 y §10.5
