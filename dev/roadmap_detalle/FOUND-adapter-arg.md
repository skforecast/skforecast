# FOUND-adapter-arg

Detalle de la fila FOUND-adapter-arg de [`dev/ROADMAP.md`](../ROADMAP.md) (sección 3).
La prioridad, lo que requiere y el orden están en la fila y en la cadena C3. Este fichero
se borra con la PR que cierre la fila.

## Estado vigente (2026-12-13)

- **Qué es**: un argumento `adapter` en `FoundationModel` (nombre o clase) para elegir el
  adaptador a mano, en lugar de por el prefijo de `model_id`, y así cargar checkpoints
  locales o de repositorios propios: `FoundationModel("./chronos2-ft", adapter="chronos")`.
  La propuesta original está en el anexo A del roadmap.
- **Defectos del diseño del anexo A**, encontrados en la revisión independiente de #1600.
  El plan tiene que resolverlos antes de empezar:
  1. Siete adaptadores comprueban el prefijo de `model_id` en su propio `__init__` con
     `_validate_model_id_prefix`: ChakraTS, ci-proto, TimeH2O, TimesFM 2.5, TimesFM 3,
     Timestral y TiRex-2. Una ruta local falla ahí aunque se pase `adapter`. El anexo A
     dice que el diseño sirve "sin más" en TimesFM 2.5 y 3, Timestral y TiRex-2: no es así.
     Comprobado en el código.
  2. `FoundationModel.__sklearn_clone__` crea el clon con `type(self)(**params)`, y el
     `__init__` vuelve a elegir el adaptador por el prefijo. `adapter` tiene que estar en
     `get_params` para que lo conserve el clon que crean `backtesting_foundation` y las
     búsquedas. Comprobado en el código.
  3. El aviso de licencia (`_warn_if_non_commercial`, que busca `model_id` por prefijo en
     `_MODEL_LICENSES`) y `get_model_info` (que llama a `_resolve_adapter`) también van por
     prefijo: con una ruta local, el aviso no sale y `get_model_info` da `ValueError`.
     Comprobado en el código; falta decidir qué deben hacer con `adapter`.
  4. No sirve para TabICL, TabPFN-TS, Nori ni TS-ICL, que leen los pesos de su
     configuración y no de `model_id` (anexo A).
- **Requisito de #1600**: con el adaptador elegido a mano, aplicar también
  `_check_model_id_supported` (tabla `_UNSUPPORTED_MODEL_IDS`). Que un repositorio no se
  pueda cargar no depende de cómo se eligió el adaptador. Los patrones de la tabla empiezan
  por el espacio de nombres del proveedor, así que no coinciden con una ruta local.
- **Esfuerzo**: M, por los cuatro puntos anteriores (estimación de la revisión de #1600;
  antes, S a M).
- **Orden y prioridad (propuestas, por valorar)**: BUG-04 está hecho (#1601): un modelo
  afinado en memoria se pasa con `FoundationModel(model_id, model=...)`. Esta fila queda
  como funcionalidad nueva para cargar un checkpoint desde disco o desde un repositorio
  propio: P3. `__sklearn_clone__` ya pasa `model` al clon; con `adapter` en `get_params`,
  esa línea no cambia.

## Registro

- 2026-11-11: propuesta en la revisión R28 (anexo A del roadmap).
- 2026-12-12: propuesta, por valorar, de hacerla antes que BUG-04. La sustituye la del
  2026-12-13, en la cadena C3.
- 2026-12-14: BUG-04 hecho en #1601, antes que esta fila.
