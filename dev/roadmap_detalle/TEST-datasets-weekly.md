# TEST-datasets-weekly

Detalle de la fila TEST-datasets-weekly de [`dev/ROADMAP.md`](../ROADMAP.md) (sección 2).
La prioridad, lo que requiere y el orden están en la fila. Este fichero se borra con la PR
que cierre la fila.

## Estado vigente (2026-12-17)

- **Qué falta**: un workflow que ejecute cada semana, y a mano (`workflow_dispatch`), el
  test de regresión de los datasets:
  `SKFORECAST_TEST_DATASETS=1 pytest skforecast/datasets/tests/tests_datasets/test_fetch_dataset_all_datasets.py -q`.
  Hoy no corre en CI (descarga unos 175 MB) y la skill `/release-publish` pide lanzarlo a
  mano antes de cada versión. Sin empezar.
- **Cuándo**: después de publicar la 0.28.0, en la rama de la 0.29.0.
- **Pasado a mano el 2026-12-17** sobre `92ef518e9` (cabeza de `0.28.x` en el ensayo de
  TestPyPI): 30 tests, 17 s en local.

## Propuesta (por valorar)

- **Por qué semanal y no en `publish-pypi.yml`**: los datasets viven en otro repositorio
  de GitHub, que cambia sin que cambie skforecast, y un fallo allí afecta a los usuarios en
  ese momento, no al publicar. Un run semanal lo detecta antes, y un fallo de red puntual
  no bloquea una publicación.
- **Al hacerlo**: cambiar la condición previa de `.claude/skills/release-publish/SKILL.md`
  ("The regression test of the datasets ran on this version") por "el último run semanal
  está en verde, o se lanza a mano sobre la rama de la versión", y el comentario de
  cabecera del test, que dice que se ejecute a mano.
- **Detalles**: una sola versión de Python y de pandas basta (el test comprueba la forma,
  la frecuencia y los avisos de cada dataset, no el entorno); conviene reintentar una
  descarga fallida antes de dar el test por fallido, como hace la comprobación de
  metadatos de Hugging Face (`ebac41392`).
