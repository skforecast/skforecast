# DOC-keras-backend-install

Detalle de la fila DOC-keras-backend-install de [`dev/ROADMAP.md`](../ROADMAP.md) (sección
8). La prioridad, lo que requiere y el orden están en la fila. Este fichero se borra con la PR
que cierre la fila.

## Estado vigente (2026-12-13)

- **Sin empezar.** Va en la misma PR que QW-keras-backend-msg. Contexto en
  DEP-tensorflow-extra-all.
- **Qué cambiar** (líneas de esta fecha; buscar por el texto):
  - `docs/quick-start/how-to-install.md`, sección "Deep Learning": decir que el extra
    `deeplearning` instala keras sin backend, recomendar torch (con el índice de CPU de
    PyTorch para quien no tenga GPU) y cómo fijar `KERAS_BACKEND`, también con
    `~/.keras/keras.json`. No se propone añadir torch al extra: sus ruedas con CUDA ocupan
    varios GB en Linux, y es mejor que el usuario elija entre CPU y GPU.
  - `docs/user_guides/forecasting-with-deep-learning-rnn-lstm.ipynb`, celda 7 (markdown):
    pone `"tensorflow"` como ejemplo de `KERAS_BACKEND` y de `keras.json`; ponerlo con
    `"torch"` y decir que TensorFlow solo recibe correcciones desde la 2.22. Solo texto: las
    salidas ya son de torch y no hace falta volver a ejecutarlo.
  - Docstring de `ForecasterRnn` (`skforecast/deep_learning/_forecaster_rnn.py`): "JAX,
    TensorFlow, or PyTorch" y la descripción de `keras_backend_`; poner torch primero.
  - `tools/ai/llms-base.txt` y `skills/deep-learning-forecasting/SKILL.md` (línea 20:
    "`pip install skforecast[deeplearning]` (installs keras)"): ninguno menciona
    `KERAS_BACKEND`, así que un agente que los siga genera código que falla al importar.
    Añadir la instalación de un backend y `os.environ['KERAS_BACKEND'] = 'torch'` antes de
    importar keras. Después, regenerar el contexto de IA (skill `ai-context-sync`).
- **Fuera de esta fila**: `docs/user_guides/comparing-forecasting-models.ipynb` ya fija
  `KERAS_BACKEND = "torch"` (solo nombra `'tensorflow'` en un comentario de opciones).
