# FOUND-gc-before-load

Detalle de la fila FOUND-gc-before-load de [`dev/ROADMAP.md`](../ROADMAP.md) (sección 3).
La prioridad, lo que requiere y el orden están en la fila. Este fichero se borra con la PR
que cierre la fila.

## Estado vigente (2026-12-14)

- **Qué es**: llamar a `gc.collect()` justo antes de que un adaptador cargue pesos.
  Joaquín decidió el 2026-12-12 esperar a BUG-04, porque se contaba con que creara un
  punto de carga común. BUG-04 se hizo en #1601 sin él: los 14 adaptadores guardan el
  backend en `_model`, pero siguen 13 cargadores con tres nombres (`_load_model`;
  `_load_pipeline` en Chronos; `_load_module` en Moirai). Hacerlo hoy son 13 llamadas a
  una función auxiliar de `_utils.py`, o un punto de carga nuevo en `_AdapterBase`. La
  prioridad P3 es una propuesta, por valorar.
- **Alternativa descartada en el plan de BUG-04**: compartir con los clones también el
  backend que carga el propio adaptador, no solo el del usuario. Evitaría las cargas de
  `deepcopy_forecaster` y, con ellas, las copias que retiene el ciclo, pero cambia el
  comportamiento de todos los usuarios (los clones dejan de ser independientes).
- **Qué cubre**: los ciclos de referencias que crea un backend entre el modelo y sus
  propios objetos, que solo libera el recolector de basura. El caso conocido es TimesFM 2.5:
  `TimesFM_2p5_200M_torch.compile()` guarda en `self.compiled_decode` una función que
  referencia al propio modelo (timesfm 3.0.1 y 3.0.2). Con FOUND-timesfm25-recompile (#1597), el
  camino que dispara skforecast (`set_params` en cada trial de una búsqueda) ya no carga
  pesos; quedan los forecasters nuevos creados en un bucle por el usuario, la copia que
  `deepcopy_forecaster` crea en cada búsqueda y suelta al terminar, y una búsqueda con
  `model_id` en el espacio de búsqueda.
- **Gravedad medida (2026-12-12, Windows, CPU, Python 3.13.18, torch 2.14.1, timesfm
  3.0.2)**: no es una fuga sin límite, el recolector libera las copias con retraso. Con 8
  forecasters nuevos seguidos, las copias vivas fueron 1, 2, 3, 1, 2, 3, 4, 2 (pico de 4,
  unos 0,9 GB cada una). El informe original (macOS, Python 3.14.3) daba 1, 2, ..., 8. Un
  caso sintético con el mismo ciclo se comporta igual en 3.13.18 y 3.14.7 (pico de 12, 4 o
  1 según los objetos temporales creados por iteración), así que la diferencia no parece
  ser la versión de Python sino la carga del proceso: con muchos objetos de larga vida (un
  notebook con muchas librerías) la colección completa es más rara y el pico crece.
- **Coste medido**: `gc.collect()` tarda unos 100 ms por carga aquí (60 ms en el Mac del
  informe), frente a 1 a 1,4 s de cargar los pesos de TimesFM 2.5 desde la caché. Con el
  parche en caliente, las copias vivas quedan en 1 en los dos caminos.
- **Medición de FOUND-timesfm25-recompile (#1597, mismo entorno)**: `bayesian_search_foundation`
  con 10 trials sobre `context_length` (64 a 512) pasa de 10 cargas de pesos y 25,5 s a 1
  carga y 16,0 s, con la misma tabla de resultados; recompilar el mismo modelo tarda unos
  0 ms y da predicciones idénticas bit a bit.
- **Sin comprobar**: GPU (donde el pico de copias vivas importa más: 4 copias son unos
  3,5 GB de VRAM); un modelo precargado por el usuario (no debería afectarle: `gc.collect()`
  solo libera lo inalcanzable); los demás adaptadores, salvo lo que dice el informe
  original (Chronos-2 small, TimesFM 3.0, T0 y TiRex-2 liberan al momento; Moirai tiene un
  ciclo de `save_hyperparameters` de Lightning que el recolector limpia a tiempo).
- **Descartado**: poner `model.compiled_decode = None` al soltar el modelo. Es específico
  de un backend y rompería un modelo precargado que el usuario siga usando.
- **Aguas arriba**: el arreglo en `timesfm` sería que `_compiled_decode` no capture `self`
  (o que lo capture con `weakref`). No se ha abierto issue; preguntar antes.
- **Test**: depende del momento en que actúa el recolector; hay que desactivarlo con
  `gc.disable()` y usar un backend falso con el mismo ciclo (un `compile()` que guarde una
  función que referencie al modelo). No existe todavía: los tests de
  FOUND-timesfm25-recompile solo cuentan cargas y compilaciones.
