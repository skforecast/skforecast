# FOUND-model-kwargs: opciones de carga comunes en los adaptadores

## Estado vigente

- FOUND-plan-08 crea `model_kwargs` en `TabPFNAdapter` (D17). Esta fila lo lleva después, en
  una PR propia, a los adaptadores cuyo paquete tenga opciones de carga que recibir. Un
  adaptador sin ninguna no lo lleva: un parámetro que se acepta y no hace nada confunde.
- Alcance y nombre aceptados por Joaquín el 2026-12-27. `model_kwargs` son las opciones con las
  que se carga el modelo; `predict_kwargs`, las de cada predicción.
- Reglas comunes:
  - `ValueError` si incluye algo que ya controla el adaptador (por ejemplo, el dispositivo).
  - `ValueError` si incluye `token`: se guardaría en el archivo de `save_forecaster`. Para eso
    está la variable de entorno `HF_TOKEN`.
  - Cambiarlo con `set_params` vuelve a cargar el modelo.
- Con `revision`, un usuario puede fijar la versión de los pesos (D7).

| Adaptadores | Qué recibiría |
|---|---|
| TabPFN-TS | `compile`, `num_workers_per_gpu`, `max_featurize_rows` (en FOUND-plan-08) |
| TiRex-2 | `compile` y otras opciones de GPU |
| TimesFM 2.5 | `torch_compile` |
| Chronos-2, Chronos-3, TimesFM 3, TimeH2O y ChakraTS | `revision`, entre otras |
| ci-proto | Ya tiene un parámetro `revision` propio: decidir si se mantiene |
| Nori y TabICL | No lo necesitan: `nori_config` cumple esa función, y la clase de TabICL no tiene más opciones |
| Moirai, T0, Timestral y TS-ICL | Por comprobar |

- Sin comprobar: la tabla sale de leer las firmas de carga de los paquetes el 2026-12-27; no se
  ha probado ninguna opción a través de un adaptador, y ninguna de GPU.
- La prioridad (P3) es una propuesta, por valorar.
