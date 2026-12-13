# DEP-tensorflow-extra-all

Detalle de la fila DEP-tensorflow-extra-all de [`dev/ROADMAP.md`](../ROADMAP.md) (sección 2).
La prioridad, lo que requiere y el orden están en la fila. Este fichero se borra con la PR que
cierre la fila.

## Estado vigente (2026-12-13)

- **Sin empezar.** Requiere la decisión D-TF (sección 10): (a) quitar `tensorflow` del extra
  `all`, o (b) mantenerlo una versión más con `<2.23` y anunciar la retirada. Propuesta: (a).
- **Sustituye a MAINT-tensorflow-223**, que esperaba a TensorFlow 2.22 final para subir el
  límite a `<2.23`. La 2.22.0 se publicó en PyPI el 2026-11-30 y admite Python 3.10 a 3.14,
  así que, si se elige (b), aquel trabajo sigue siendo válido: subir el límite, quitar el
  marcador `python_version < "3.14"` de `pyproject.toml` y los `skipif` de Python 3.14 de los
  tres tests de TensorFlow.
- **Qué cambia para el usuario con (a)**: hoy `pip install skforecast[all]` instala keras,
  tensorflow y torch; como Keras usa TensorFlow por defecto, esos usuarios entrenan con TF
  aunque la documentación use torch. Sin TF, quien no fije `KERAS_BACKEND` recibe el
  `ImportError` de skforecast (QW-keras-backend-msg), que debe decir cómo usar torch. Por eso
  esta fila va después de QW-keras-backend-msg o en su misma PR. Lleva nota de versión.
- **Sin cambiar**: el código de `ForecasterRnn` sigue funcionando con TensorFlow (solo tiene
  una rama específica, para torch), y no se propone retirar ese soporte mientras Keras lo
  tenga. El límite `keras<4.0` protege de un cambio del backend por defecto en Keras 4.

## Contexto (comprobado el 2026-12-13)

- **TensorFlow**: según la prensa especializada, Google anunció con la 2.22 que deja de
  añadir funcionalidades; solo publicará correcciones críticas, parches de seguridad y
  soporte de nuevas versiones de Python, sin fecha de fin, y recomienda Keras 3, JAX y
  PyTorch. El anuncio oficial no se pudo leer desde la sesión en que se escribió esta fila.
  Las notas oficiales de la 2.22 (`RELEASE.md` de la rama `r2.22`) confirman: Python 3.10 a
  3.14, TensorBoard deja de instalarse por defecto y se exige `keras>=3.12`.
- **Keras**: la 3.16.0 (2026-12-03) y la rama `master` mantienen `_BACKEND = "tensorflow"` en
  `keras/src/backend/config.py`. La primera importación de Keras crea `~/.keras/keras.json`
  con `"backend": "tensorflow"`, y ese fichero manda después (salvo `KERAS_BACKEND`), así que
  un cambio futuro del valor por defecto no llegaría a las instalaciones existentes. No se
  ha encontrado ningún anuncio de ese cambio.
- **skforecast**: CI, los benchmarks y los notebooks ejecutados de la documentación ya usan
  torch (`KERAS_BACKEND: torch` en los workflows). TensorFlow solo aparece en el extra
  `all`, en el mensaje del `ImportError`, en los tests de MAINT-rnn-backend-tests y en textos
  de la documentación (DOC-keras-backend-install).
