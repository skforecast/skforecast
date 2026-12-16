# DOC-foundation-benchmark-data

Detalle de la fila DOC-foundation-benchmark-data de [`dev/ROADMAP.md`](../ROADMAP.md) (sección 8).
La prioridad, lo que requiere y el orden están en la fila. Este fichero se borra con la PR
que cierre la fila.

## Estado vigente (2026-12-11)

- **Qué es**: una propuesta, por valorar, para ampliar los datos de la página "Benchmark of
  foundation models" (`benchmarks/foundation_models/`, hecha en #1618). Javier
  pidió apuntarla como posible mejora el 2026-12-11. No entra en la 0.28.0.
- **Qué datos usa hoy** (contado el 2026-12-16 en `benchmarks/foundation_models/data/cases.json`):
  - Suite `static`: 31 casos del estudio del selector de forecaster, con datasets
    de `skforecast.datasets`. No se eligieron para este benchmark: se reutilizan para tener
    LightGBM, AutoARIMA y AutoETS en los mismos casos sin volver a ejecutarlos. 14 diarios,
    5 mensuales, 6 horarios, 4 trimestrales y 2 semanales; 21 de una serie y 10 de varias.
  - Suite `fresh`: 71 series públicas descargadas hasta el 2026-11-30 (visitas de 40
    artículos de Wikipedia, temperatura de 20 ciudades y la demanda eléctrica de España),
    cada una con una ventana de test en 2022 y otra en 2026.
- **Puntos débiles**:
  - 8 de los 31 casos se evalúan con 48 observaciones o menos (los trimestrales, con 12 o
    20) y cuentan lo mismo que un caso horario con 672. El intervalo de la tabla principal
    ya recoge ese ruido (remuestrea los casos), pero no lo quita.
  - Varios datasets están casi seguro en el entrenamiento de los modelos (M4, M5, ETT,
    turismo de Australia, `air_passengers`). Es una suposición razonable, no un dato: los
    corpus de entrenamiento no se han comprobado.
  - La suite `fresh` tiene tres fuentes y solo frecuencias diaria y horaria, sin ventas ni
    demanda intermitente.
  - Ningún caso por debajo de la hora ni con horizontes largos.
  - Cinco casos de una serie se solapan con otro de varias: `m5_store_daily`,
    `bdg2_one_building` y `air_quality_pm25_hourly` son una de las series del grupo, y
    `public_transport_madrid` y `tourism_total_quarterly`, la suma del suyo. Se dejan porque
    predecir una serie y un grupo son problemas distintos. `h2o_monthly`, la misma serie y
    el mismo test que `h2o_exog_monthly`, se quitó en #1618 (`DUPLICATED_CASES` en
    `summarize.py`).
  - Solo 10 casos con variables conocidas de antemano, que es donde más se diferencian los
    modelos (en el piloto, de -34 % a +23 % de error según el caso y el modelo).
- **Propuesta, por orden de lo que más aportaría**:
  1. Ampliar la suite `fresh` a más dominios y frecuencias. Es la parte que no tienen los
     otros benchmarks y la más estrecha. Las fuentes tienen que ser públicas, sin cuenta y
     con datos recientes, como las tres actuales (`fresh_data.py`).
  2. Añadir casos con variables conocidas de antemano. fev-bench tiene tareas con
     covariables que servirían, aceptando su riesgo de fuga.
- **Por qué no usar GIFT-Eval o fev-bench enteros**: los proveedores entrenan y ajustan sus
  modelos con ellos (GIFT-Eval marca qué modelo declara fuga y NX-AI publica pesos de
  TiRex-2 aparte para evaluarse ahí), ya tienen tabla pública, y piden horas de GPU. Lo que
  esta página tiene y esas tablas no es el mismo código para todos, los modelos clásicos en
  los mismos casos y los datos posteriores a los pesos.
- **Cuándo encajaría**: al repetir el benchmark en una versión menor (la idea
  del plan de la página es repetirlo en cada una), que ya obliga a descargar los meses
  nuevos de `fresh`.
- **Sin comprobar**: qué fuentes públicas concretas se añadirían y sus condiciones de uso;
  cuántas tareas de fev-bench tienen covariables y si sus licencias permiten usarlas así;
  cuánto tiempo de ejecución añade cada ampliación.
