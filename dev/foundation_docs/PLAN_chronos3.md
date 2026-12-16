# De Chronos-2 a Chronos-3 en la documentación: plan

Escrito el 2026-12-16, en la rama `docs/foundation-user-guides-restructure`, después de
traer `origin/0.28.x` con `Chronos3Adapter` (#1613). Continúa
[`PLAN.md`](PLAN.md): misma rama, misma PR, versión 0.28.0.

**Estado (2026-12-16).** Las siete fases están hechas en la rama. Falta abrir la PR.

**Qué pidió Javier.** Que Chronos-3 sustituya a Chronos-2 como modelo de ejemplo en toda la
documentación, aunque la mejora fuese pequeña: es el más moderno y el que la gente busca.
Chronos-2 se queda donde se listan modelos (benchmark, catálogo), porque sigue funcionando.
Y sin asteriscos: ni "because we are on a Mac" ni "Chronos-3 doesn't allow...".


## 1. Recomendación en corto

1. **Un solo modelo de ejemplo en todas partes: `amazon/chronos-3-small`** (156M de
   parámetros, 311 MB, Apache-2.0). En el piloto es el de menor error, y funciona en CPU.
2. **Antes de tocar la documentación, arreglar el adaptador en Mac.** Con
   `chronos-forecasting` 3.0.0, el último publicado, Chronos-3 falla en cualquier Mac con Apple
   Silicon y los argumentos por defecto. Se resuelve en el código, sin avisos en las guías.
3. **Todo se puede ejecutar en el Mac.** No hace falta ninguna sesión cloud: el estudio del
   selector, que era el candidato, se resuelve recalculando solo la columna de Chronos
   (sección 4, fase 3).
4. **Las conclusiones se reescriben después de medir**, no antes: hay frases del selector, de
   la portada y de la guía comparativa que pueden dejar de ser ciertas.


## 2. Qué ha medido el piloto

32 casos de la suite `static` del benchmark, en CPU (Apple M5), con los argumentos por
defecto. Error: MASE dividido por el del naive estacional, media geométrica; menor es mejor.
La diferencia es contra `chronos-2-small`, el modelo de ejemplo actual, con un intervalo del
95 % que remuestrea los casos.

| Modelo | Pesos | Error | Diferencia | Gana en | Error con covariables (10 casos) | Segundos (32 casos) | Memoria |
|:--|--:|--:|:--|--:|--:|--:|--:|
| `chronos-2-small` (actual) | 110 MB | 0,666 | | | 0,697 | 39 | 1,6 GB |
| `chronos-2` | | 0,658 | −1,3 % | 22 de 32 | 0,676 | 80 | 2,2 GB |
| `chronos-3-tiny` | 50 MB | 0,650 | −2,5 % [−9, 4] | 18 de 32 | 0,631 | 34 | 2,2 GB |
| `chronos-3-mini` | 93 MB | 0,627 | −5,8 % [−12, 0,4] | 23 de 32 | 0,595 | 52 | 2,9 GB |
| **`chronos-3-small`** | 311 MB | **0,604** | **−9,4 % [−16, −2]** | **28 de 32** | **0,563** | 143 | 4,8 GB |
| `chronos-3-base` | 947 MB | 0,606 | −9,1 % [−16, −2] | 26 de 32 | sin medir | 295, en la GPU del Mac | 8,3 GB |

- **La mejora que anuncia Amazon se confirma en nuestros casos**, y con `small` es clara. Es
  además el menor error de todo el benchmark publicado (el mejor hasta ahora: TimeH2O, 0,608),
  aunque la distancia con TimeH2O es mínima.
- **Por qué `small`**: es el tamaño más pequeño cuya mejora no se explica por la elección de los
  casos (el intervalo excluye el cero). `tiny` equivale en tamaño al modelo actual y apenas
  mejora; `base` pesa el triple que `small` y no lo supera.
- **El coste es asumible**: un script como el del selector tarda 1,2 s con dos hilos, con los
  pesos ya descargados. Es unas 3,7 veces más lento que el modelo actual en los 32 casos, y la
  descarga es el triple.
- **En la animación de la portada** (MAE): LightGBM 5,30; Chronos-2 5,86; `chronos-3-small`
  4,00, con una cobertura del 89 % para un intervalo del 80 %. `tiny` (6,42) empeora al modelo
  actual y `mini` (5,34) queda como LightGBM. **Cambia el ganador.**
- Quitar los dos posprocesos caros (`symmetric_averaging`, `context_upsampling`) reduce el
  tiempo a la mitad (71 s) pero sube el error a 0,629. Se dejan los valores por defecto.
- En un caso `small` es peor que el naive. Con Chronos-2 no pasaba en ninguno, y el selector
  presume de ello: esa frase hay que cambiarla.

**Límites.** Elegimos `small` con los mismos casos que publica el benchmark, así que su
resultado está algo favorecido; por eso se publican también los otros tamaños (D3). Las series
públicas pueden estar en el entrenamiento de Chronos-3: la suite `fresh` lo mide en la fase 2.


## 3. El fallo en Mac

`TypeError: Cannot convert a MPS Tensor to float64`, dentro de `chronos-forecasting` 3.0.0, con
`device_map="auto"` (el valor por defecto) o `"mps"`. Con `"cpu"` funciona. Está corregido
en su rama principal (PR #567, 2026-12-14), pero sin publicar. Comprobado con esa rama: los
cuatro tamaños probados, de `tiny` a `base`, funcionan en la GPU del Mac.

**Propuesta**: en `Chronos3Adapter`, si `device_map="auto"`, no hay CUDA y la versión instalada
es anterior a la 3.0.1, cargar en CPU. `TSICLAdapter` ya hace algo parecido (su `"auto"` no
elige MPS). Cuando el usuario instale la 3.0.1, `"auto"` volverá a usar la GPU del Mac sin que
toquemos nada. Se supone que la 3.0.1 incluirá el arreglo: hay que comprobarlo cuando salga.

Se documenta solo en el docstring del adaptador. Si la 3.0.1 sale antes que la 0.28.0, la
alternativa es exigir `chronos-forecasting>=3.0.1` y borrar esta excepción.


## 4. Fases

Cada fase acaba con sus comprobaciones y un commit local, si Javier lo pide. Las fases 2, 3 y 4
no dependen entre sí, pero la 5 y la 6 citan sus resultados.

### Fase 1. Adaptador (hecha)

- [x] CPU con `"auto"` en Mac hasta la 3.0.1 (sección 3), con sus tests.
- [x] `default_model_id`: de `chronos-3-tiny` a `chronos-3-small` (D2), con los tests que lo
      leen. `tools/foundation_compat/adapters.toml` sigue con `tiny`: la CI descarga menos.
- [x] `foundation_catalog.yml`: `small` pasa a ser el primer id (el hook lo exige).
- [x] `adapter-chronos3.md`: viñetas con el formato de esta rama (covariables, valores
      ausentes, series con distintas covariables, series en lote). Lo que se afirme sobre NaN y
      lotes se comprueba antes con el modelo real.
- [x] Ejemplos de docstrings: `_forecaster_foundation.py:46`, `_model_info.py:204`,
      `_chronos3.py`, `_search.py:2706` (añadir Chronos-3).

### Fase 2. Benchmark (hecha)

- [x] `models.tsv`: `tiny`, `mini`, `small` y `base` (D3), en un entorno `chronos3`. Los tres
      Chronos-2 se quedan como están, sin repetir: el piloto, ya con la 3.0.0, dio el mismo
      resultado publicado para `chronos-2-small`.
- [x] Las cuatro ejecuciones de siempre: `static`, `static --context 2048`, `static --exog` y
      `fresh`; después `summarize.py`.
- [x] Quitar `NOT_MEASURED` de `foundation_benchmark.py` y revisar lo que el hook y la página
      dan por hecho: "plus two more checkpoints of Chronos-2", cómo etiqueta un modelo con
      varios tamaños, y si las gráficas aguantan cuatro filas más.
- [x] Fuga de datos: comparar 2022 y 2026 en `fresh` también para Chronos-3. No conocemos su
      fecha de corte; si no se puede afirmar nada, no se afirma.
- [x] Script del final de la página: `amazon/chronos-3-small`. README del benchmark.

Resultado (2026-12-16, en CPU). Error relativo al naive, 32 casos y 10 con covariables:
`small` 0,604 y 0,563; `base` 0,606 y 0,541; `mini` 0,627 y 0,595; `tiny` 0,650 y 0,631.
`small` es el primero con la serie sola y `base` con covariables; entre los dos, y con TimeH2O,
el intervalo incluye el cero. Ningún tamaño dejó casos sin ejecutar. Cambios que no estaban
previstos:

- **La página muestra un tamaño por modelo** (Javier, 2026-12-16): con cuatro de Chronos-3
  parecía que lo patrocinábamos, y tenía cuatro oportunidades de quedar primero. Se ven
  `chronos-3-small` y `chronos-2-small`; `chronos-2-synth`, solo como referencia en la prueba
  de datos recientes. Las mediciones de los otros tamaños se quedan en `results/`: justifican
  la elección de `small`.
- Columna nueva "Parameters" en la tabla de modelos y en los puntos de la gráfica: "small" no
  significa lo mismo en Chronos-2 (28M) y en Chronos-3 (156M). Los cuenta
  `count_parameters.py` en el modelo que hace la predicción.
- **Los nombres van sin tamaño** (Javier, 2026-12-16): "Chronos-3", como en el catálogo. La
  variante es siempre el `model_id`, debajo del nombre en la tabla y las tarjetas, y al pasar el
  ratón en la gráfica. Excepciones: "ChakraTS-OS-10M" (lo pide su licencia) y "Chronos-2 synth".
  Una tabla con todos los tamaños queda propuesta en DOC-foundation-benchmark-sizes.
- Datos recientes: 8 de los 12 modelos de la tabla cambiaron sus pesos después de que
  empezara la ventana de 2026. La página decía que esos datos eran posteriores a la mayoría de
  los pesos; ahora da la cuenta y dice que para ellos la prueba aclara menos. Solo el
  intervalo de T0 queda por encima de cero, por poco.

- **Repaso de coherencia en el resto de la documentación** (Javier, 2026-12-16): el catálogo
  va por descargas en Hugging Face, con las familias juntas (el criterio y las cifras, en la
  cabecera de `foundation_catalog.yml`; la página no lo menciona), y el menú de la API, en orden
  alfabético; el catálogo da el error como el benchmark ("39.6%
  less error") y los parámetros de cada tamaño. Un solo nombre por modelo, el del catálogo:
  "Moirai 2.0" y "T0", no "Moirai-2" ni "TFC-T0".

### Fase 3. Selector "Which forecaster should I use?" (hecha)

**Sin repetir el estudio de 2 h 15 min.** `rules_runs.csv` guarda el error de LightGBM, ARIMA y
ETS en las 61 pruebas, y solo cambia la columna de Chronos. He comparado los errores de
Chronos-2 del estudio (Linux) con los de este Mac: coinciden hasta el tercer decimal en las 33
pruebas con la historia completa. Las otras 25 comparables recortan la historia, que el
benchmark no hace, y tres más no están en él: se ejecutarán con `study.py`.

- [x] `study.py` y `cases.py`: ejecutar solo el modelo foundation en las 61 pruebas, y
      `rules.py`: combinarlo con lo ya guardado. Validación: primero con Chronos-2, que debe
      reproducir la columna publicada.
- [x] Vigilar los empates: lo guardado está redondeado a tres decimales, y con Chronos-2 eso ya
      cambia un dataset de ganador (7 de 10 en vez de 8 de 10 en "varias series").
- [x] Nombre, `model_id`, tamaño de descarga y licencia en **una sola constante** de
      `finder.py`, y columnas neutras en los CSV (`foundation` en vez de `Chronos-2`). El
      próximo cambio de modelo será una línea. Incluye la expresión regular de `finder.js`.
- [x] Reescribir las frases según el resultado. Según el piloto (aproximado), LightGBM dejaría
      de ganar con variables conocidas (Chronos por delante en 7 de 7, hoy 5 de 7), ARIMA
      ganaría en 1 de 8 (hoy 4 de 8) y ya no sería cierto que Chronos nunca queda por debajo del
      naive. `build.py` falla si una frase no se sostiene, pero la del naive está escrita a
      mano: hay que calcularla.
- [x] Conservar el tono: LightGBM sigue siendo la opción que el usuario entrena y explica.
- [x] Regenerar página, `finder-data.json`, skill `choosing-a-forecaster` y
      `first_comparison.ipynb`; ejecutar los scripts generados. Revisar el workflow
      `forecaster-finder.yml` y que el notebook instale bien en Colab.

Resultado (2026-12-16, en CPU, 7 minutos). La validación con Chronos-2 reproduce las 61 cifras
publicadas, sin diferencias al tercer decimal.

| Tipo de datos | Chronos-2 por delante | Chronos-3 small por delante |
|:--|--:|--:|
| Una serie, nada conocido | 14 de 16 | 15 de 16 |
| Una serie, variables conocidas | 5 de 7 | 7 de 7 |
| Varias series | 8 de 10 | 8 de 10 |

ARIMA le gana en 1 de 8 (antes 4). LightGBM con búsqueda, en 2 de 33 (antes 7). Queda por
debajo del baseline en un caso, `m4_daily` (1,05), y la página lo dice con la cuenta calculada.
No hay empates. Las variables conocidas solo hasta hoy siguen sin dar una ganancia clara.

- Cambiar de modelo es ahora editar `MODEL` en `finder.py` y ejecutar `study.py --foundation`,
  `rules.py` y `build.py`.
- Los scripts instalan `"chronos-forecasting>=3.0"`: con una versión 2 ya instalada, `pip` no
  la actualizaba.
- Pendiente de la fase 5: la frase de la página "as two of the three in Comparing forecasting
  models do" depende de ese notebook.

### Fase 4. Portada, README e imágenes para compartir

- [x] `generate_home_data.py` y `select_model_configs.py` con `small`; regenerar
      `home-data.json`. LightGBM y ARIMA no deben cambiar: si cambian, parar y mirar por qué.
- [x] `home.js` (97, 208, 433), `home.html` (42, 92, 122, 173) y
      `docs/animations/foundation-models.html` (144, 162).
- [x] Regenerar con `make_social_card.mjs` la imagen del README y la de redes; cambiar en
      `README.md` el texto alternativo, el pie, el ejemplo y la lista de modelos.
- [x] Capturas en claro, oscuro y móvil.

Resultado (2026-12-16): MAE Chronos-3 4,0, LightGBM 5,3, ARIMA 11,5. Lo que salió al regenerar:

- Los scripts leían el MAE como "la última columna" y ahora la última es `n_evaluated`: se lee
  por nombre.
- El MAE de LightGBM cambiaba de 5,3 a 5,5 entre pandas 2 y 3 por el último decimal de la media
  de la temperatura: los datos se redondean a 6 decimales y vuelve a salir el 5,3 publicado.
- ARIMA pasa de 11,46 a 11,50 y sus intervalos son más estrechos: es el cambio de la selección
  automática del orden de la 0.26.0.
- Con el código actual, la validación elegiría para ARIMA solo `temp_max` (13,9 en el test). Se
  dejan las mismas tres variables para los tres modelos, se quita esa selección de
  `select_model_configs.py` y la nota de la portada lo dice así.

### Fase 5. Guías

- [x] `foundation-forecasting-models.ipynb`: modelo, textos y sección "Chronos"; reejecutar. El
      ejemplo de pesos propios pasa a ser neutro (`model="./my-weights"`), y el ajuste fino se
      queda donde ya está explicado: la sección de Chronos-2 del catálogo. Así no hay aviso.
- [x] En esa misma guía (revisión del 2026-12-16): el diagrama lleva a mano 13 recuadros de
      modelos, con otros nombres ("TabPFN"): dejar unos pocos y "and more". La introducción
      dice que Chronos usa "quantized discrete tokens": eso es del Chronos original; Chronos-2
      y Chronos-3 trabajan con *patches*.
- [x] `comparing-forecasting-models.ipynb`: quitar que `chronos-2-small` es "the default in
      skforecast" (no hay modelo por defecto) y que la versión base es `autogluon/chronos-2`
      (en el catálogo, `amazon/chronos-2`).
- [x] `comparing-forecasting-models.ipynb`: reejecutar y **revisar las conclusiones** (celdas 1,
      16, 26 y 35): hoy dice que LightGBM es el mejor en el dataset con variables exógenas.
- [x] `foundation-forecasting-with-heterogeneous-series.ipynb` (celda 12): reejecutar.
- [x] Las dos gráficas de error y tiempo según el contexto (D5).

Resultado (2026-12-16), todo ejecutado en local:

- Comparativa: Chronos-3 es el más preciso en los tres datasets (MASE 0,26, 0,54 y 0,61);
  LightGBM, el mejor de los que se entrenan. El resto de modelos da los errores de antes.
- Guía principal: el ejemplo de varias series redefinía `end_train` y la sección de longitud de
  contexto evaluaba otro periodo. Corregido: las dos secciones dan ahora el mismo error.
- Las dos gráficas de contexto son una sola figura con dos paneles (error y tiempo), con script:
  `tools/docs/figures/context_length.py`. Lleva Chronos-3, TimesFM 3.0 y TimeH2O, los tres con
  las mismas variables exógenas (TimesFM 2.5 y Moirai 2.0 no las usan, y TabICL es mucho más
  lento en CPU), con contextos de 250, 1.000 y 4.000 y la media de cuatro meses: con uno solo
  (diciembre), Chronos-3 parecía dejar de mejorar en 500.
- `choose-a-forecaster.md`: la frase de la comparativa ya no era cierta; el ejemplo es ahora
  que LightGBM gana a ARIMA en su serie mensual.

### Fase 6. Textos, skills y contexto de IA

- [x] `introduction-forecasting.md:134`, `global-forecasting-overview.md:55`,
      `how-to-install.md:84`, `funding.json`. `ai-assisted-forecasting.md` ya nombra los dos.
- [x] `page_meta.yml`: Chronos-3 en la guía, el catálogo, el benchmark y la comparativa. La
      página de API de Chronos-2 conserva ese nombre para quien lo busque.
- [x] `llms-base.txt` y skills: `foundation-forecasting` (y `adapters-common.md`),
      `baseline-forecasting`, `forecasting-single-series`, `forecasting-multiple-series`,
      `hyperparameter-optimization`, `prediction-intervals`, `complete-api-reference`. En las
      listas de modelos se quedan los dos; en los ejemplos, Chronos-3. Regenerar.

Resultado (2026-12-16): los ejemplos y las recomendaciones usan Chronos-3 y las listas de
modelos conservan los dos. Se queda en Chronos-2 el ejemplo de pesos de un *fine-tuning*
(`model="./chronos2-ft"`), que es de ese modelo. Los ejemplos de las skills se han ejecutado
con `amazon/chronos-3-small`.

### Fase 7. Cierre

- [x] Notas de la 0.28.0: ajustar la entrada de `Chronos3Adapter` y decir que las guías y el
      selector usan ahora Chronos-3. Las versiones publicadas no se tocan.
- [x] Buscar `chronos-2` en todo el repositorio: cada resto debe estar en la lista de la
      sección 5.
- [x] `verify`, construir el sitio completo, comprobar enlaces y anclas, y una revisión final.
- [x] Roadmap: `FOUND-plan-05`, `FOUND-representative-model-id`, `DOC-foundation-guides`,
      `DOC-foundation-api-split`, `DOC-notebook-img-redo`.

Resultado (2026-12-16): los restos de `chronos-2` son los de la sección 5, más
`benchmarks/forecaster_finder/cases.py` (los casos originales del estudio). Al abrir la PR:
enlaces en las notas de versión y filas del roadmap a la sección 13.

Revisión final: no se recomienda una versión de Chronos frente a la otra (Javier); la skill
marca Chronos-3 como el de uso general. La página de API de Chronos-3 muestra los métodos
heredados y el ejemplo de pesos propios de la guía ya no habla de ajuste fino, que en Chronos-3
no existe.

## 5. Dónde se queda Chronos-2

Benchmark, catálogo, su página de API, `adapter-chronos.md` (con el ajuste fino), las listas de
modelos compatibles, los tests, `foundation_compat`, las notas de versiones publicadas y los
documentos históricos de `dev/`.


## 6. Decisiones

D1 a D6, aceptadas por Javier el 2026-12-16 tal como se recomendaban.

| # | Decisión | Recomendación |
|:--|:--|:--|
| D1 | Qué tamaño usar como ejemplo | **`small`, en todas partes.** Alternativa: `mini`, con un 60 % de la mejora y un tercio de la descarga. Mezclar tamaños obliga a explicarlo |
| D2 | Qué tamaño representa al adaptador (`default_model_id`, hoy `tiny`) | **`small`**, para que catálogo, benchmark y guías coincidan. Lo fijó la #1613: conviene avisar a Joaquín |
| D3 | Qué tamaños medir en el benchmark | **`tiny`, `mini`, `small` y `base`.** Contesta a "¿qué tamaño uso?" y evita que parezca que publicamos solo el mejor. `large` (3 GB) está pensado para GPU |
| D4 | El fallo en Mac | **CPU automática hasta la 3.0.1**, en el adaptador (sección 3) |
| D5 | Las dos gráficas de longitud de contexto llevan Chronos-2 dibujado y no tienen script | **Rehacerlas con script y Chronos-3**, al final. Si se alarga, pueden quedarse: lo que muestran sigue siendo cierto |
| D6 | Renombrar `default_model_id` a `representative_model_id` (propuesta de Joaquín) | **Fuera de esta PR.** Toca los 15 adaptadores y falta decidir si hay alias. Si se quiere en la 0.28.0, en otra PR |


## 7. Riesgos

- **Sale `chronos-forecasting` 3.0.1 a mitad del trabajo.** Puede cambiar tiempos (GPU del
  Mac) y, menos probable, errores: con la rama principal, los 32 casos dieron lo mismo. Se
  anota la versión con la que se midió, como ahora.
- **La portada pasa a mostrar que un modelo sin entrenar gana a LightGBM.** Es un resultado
  real, de un solo dataset; el texto no debe generalizarlo.
- **Chronos-3 exige `torch>=2.7` y `transformers>=5.0`.** Un entorno antiguo puede no
  resolverse. Con una versión vieja de `chronos-forecasting`, el adaptador ya dice qué instalar.
- **Los posprocesos por defecto** redondean a enteros y recortan en cero según los datos. Ya
  está documentado en su ficha; al reejecutar las guías hay que mirar que no confunda.
