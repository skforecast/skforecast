# Guías de modelos foundation: análisis y propuesta de estrategia

Análisis del 2026-12-11, en la rama local `docs/foundation-user-guides-restructure` (desde
`0.28.x`, sin subir). Fila del roadmap: `DOC-foundation-guides`.

**Estado (2026-12-11).** La fase 1 está hecha en esta rama, sin subir (sección 7.1): Javier
aceptó D1 y D2 y decidió quitar ya la tabla comparativa. La fase 2 (benchmark) es la
siguiente, con sus decisiones (D3 a D8) tomadas el 2026-12-11 (sección 8). Hay dos tareas añadidas, sin hacer
(sección 7.2): el enlace de la guía a su artículo y la división de la API por adaptador.
Javier decidió que todo entra en la 0.28.0, en esta rama y en una sola PR (D9); el orden de
trabajo está en la sección 7.3. La rama incluye `origin/0.28.x` hasta la #1594. El resto del documento es el análisis
tal como se escribió antes de la fase 1, y lo que propone más allá de ella sigue siendo una
propuesta, por valorar.

**Estado (2026-12-16).** Fases 1, 2 y 3 hechas en la rama, sin PR; la 3 (la guía de series
heterogéneas, sección 7.4) está sin subir. La fase 3 original (una página por modelo) se descartó con D8.
El paso de Chronos-2 a Chronos-3 como modelo de ejemplo tiene su propio plan:
[`PLAN_chronos3.md`](PLAN_chronos3.md), en marcha.

Objetivo que fijó Javier: que quien busque modelos foundation de series temporales acabe
usando skforecast. La guía principal ha crecido con cada adaptador y preocupa que el lector
no encuentre lo que busca.

Qué hay en la rama:

| Ruta | Qué es |
|---|---|
| `dev/foundation_docs/PLAN.md` | Este documento |
| `docs/user_guides/foundation-models-catalog.md`, `tools/docs/hooks/foundation_catalog.py` y `.yml` | Fase 1: la página "Supported foundation models" y el hook que la genera (sección 7.1). Sustituyen al prototipo `dev/foundation_docs/prototype/`, que se ha borrado: está en el commit `9f5694a1c` |
| `benchmarks/foundation_models/` | Piloto del benchmark: scripts, resultados resumidos y su `README.md` |


## 1. Recomendación en corto

1. **Separar tres preguntas que hoy contesta una sola página**: cómo se usa (guía), qué
   modelos hay y cuál me sirve (catálogo) y cuál acierta más y a qué coste (benchmark). La
   guía se queda con un único modelo de ejemplo y pasa de 140 celdas a unas 55 (estimación).
2. **Una fuente por adaptador y páginas generadas**, como el selector de forecaster
   (`tools/docs/forecaster_finder/build.py`). La tabla sale de `list_adapters()`; el script de
   cada modelo, de una plantilla; sus notas, del fichero `adapter-<nombre>.md` que ya es
   obligatorio. Añadir un adaptador deja de tocar la guía.
3. **La idea de la tabla dinámica es buena, con un cambio**: el contenido de cada modelo se
   escribe entero en el HTML y el JavaScript solo filtra y muestra un bloque cada vez. Si el
   contenido lo pintara el JavaScript, ni el buscador del sitio ni Google lo verían, que es lo
   contrario del objetivo. El prototipo lo hace así.
4. **El benchmark multi-dataset es la pieza con más valor: una tabla con números, sin
   nombrar un ganador.** El piloto
   (8 modelos, 25 datasets) confirma que un dataset no dice nada: el mejor de un caso es el
   mejor global solo en el 16 % de los casos, y de los seis modelos comunes con la tabla de
   la guía, el primero allí es el último en el piloto. También dice que los cinco primeros no se distinguen entre sí, y que
   usar o no exógenas (de −34 % a +23 %) y el tiempo (11 veces) pesan más que el modelo
   (sección 5).
5. **La fuga de datos no se resuelve promediando, sino con datos posteriores a los pesos**,
   y es barato: tres API públicas sin cuenta dieron 71 series al día. Medida así, en el
   piloto no se detecta (menos de unos 3 puntos), pero los modelos están tan juntos que
   conviene dejar la comprobación a la vista.
6. **Lo que diferencia a skforecast de GIFT-Eval o fev-bench no es otro ranking de error**,
   sino lo que esos no dan: el mismo código para todos, con variables exógenas, el tiempo en
   CPU, la licencia (7 de 14 modelos restringen el uso comercial), los modelos clásicos al
   lado y el script para repetirlo con datos propios.


## 2. Diagnóstico de la guía actual

Medido sobre `docs/user_guides/foundation-forecasting-models.ipynb` en `0.28.x` (`83adf1555`).

| Parte | Celdas | Tamaño | Qué es |
|---|--:|--:|---|
| Teoría (qué es un modelo foundation, contexto) | 8 | 11 KB | Texto y dos gráficas |
| Capa de skforecast, tabla de modelos, formatos de entrada | 11 | 94 KB | La tabla HTML sola son 55 KB |
| Ejemplo completo con Chronos-2 | 26 | 415 KB | Predicción, backtesting, exógenas, multiserie |
| Longitud del contexto | 8 | 91 KB | Barrido y búsqueda bayesiana |
| "Other foundation models": 13 secciones | 83 | 270 KB | Un bloque por adaptador |
| Comparación final | 4 | 8 KB | Una tabla, un dataset |
| **Total** | **140** | **890 KB** | 26 encabezados |

- **Las 13 secciones son el mismo código.** Sus 66 celdas de código se reducen a 14 distintas
  al sustituir el `model_id` y el nombre de la variable de la métrica: cinco plantillas, con y
  sin `exog`. Lo único propio de cada sección son unas 2.200 palabras de texto (instalación,
  licencia, límites), que ya están también en
  `skills/foundation-forecasting/references/adapter-<nombre>.md`.
- **Un adaptador nuevo se escribe a mano en hasta nueve sitios de la guía**: el párrafo
  inicial, el diagrama, la tabla HTML, las notas de instalación, la lista de modelos con
  exógenas, la lista de enlaces a la API, la lista de modelos con covariables solo pasadas, su
  sección y la tabla comparativa. La PR de ci-proto (#1582) cambió 791 líneas de este
  notebook, además de la guía de series heterogéneas, la portada y `ai-assisted-forecasting.md`.
- **Las listas a mano ya se han quedado atrás**: el primer párrafo nombra 6 modelos de 14, y
  la salida guardada de `list_adapters()` muestra 13 adaptadores (falta `CIprotoAdapter`).
- **El notebook ya no se puede ejecutar de una vez.** Según las notas de la propia guía, los
  backends no caben en un entorno (`tsicl` pide torch < 2.10, `uni2ts` fija numpy 1.26,
  `gluonts` pide pandas 2), así que cada
  sección nueva se ejecuta aparte y lleva su nota de procedencia (celdas 121, 128 y 135). Las
  salidas mezclan skforecast 0.27.0 y 0.28.0, CPU y GPU, y fechas del 11 de noviembre al 8 de
  diciembre.
- **La tabla de modelos no tiene lo que más decide.** No muestra la licencia ni si hace falta
  una cuenta, y `list_adapters()` sí lo sabe: 7 de 14 restringen el uso comercial (TimesFM 3.0,
  Moirai, TabPFN-TS, TS-ICL, Timestral, TimeH2O y ChakraTS) y 3 piden cuenta o aceptar una
  licencia (TabPFN-TS, TimeH2O y ChakraTS). En cambio, 4 de sus 12 columnas (`model_id` por
  defecto, exógenas, contexto por defecto e instalación) repiten a mano lo que el código ya
  declara; hoy coinciden con él (comprobado el 2026-12-11).
- **La tabla comparativa no es una comparación justa**, aunque los números sean reales: un
  solo dataset y un mes de test; dos modelos sin exógenas junto a doce con ellas; filas
  ejecutadas en máquinas distintas (los tiempos no se pueden comparar); Timestral con su
  checkpoint mayor (209M) y no el de por defecto; y un contexto de 500 observaciones que no es
  el de por defecto de ningún modelo. Leída con la licencia al lado cambia de sentido: de los
  cinco primeros, cuatro restringen el uso comercial; los primeros que no lo restringen son
  ci-proto (2.º), TiRex-2 (6.º) y Chronos-2 small (8.º).
- **Para un buscador es una sola página**: un título ("Forecasting with foundation models") y
  una descripción para 14 modelos (`tools/docs/hooks/page_meta.yml`). Quien busca "TiRex-2
  python" o "TimesFM vs Chronos" no tiene una página que responda a eso.


## 3. Las cuatro partes de la guía, una a una

| Parte | Propuesta |
|---|---|
| Teoría | Se queda en la guía, más corta: sirve para quien llega sin contexto y es lo que la hace una página de entrada. El primer párrafo deja de enumerar modelos (enlaza al catálogo). "Impact of the context length" y "Selection of context length" se juntan en una sola sección |
| Tabla de adaptadores | Sale de la guía a una página propia generada, el catálogo (sección 4). La guía conserva una frase y el enlace, y `list_adapters()` como forma de consultarlo desde código |
| Cómo se usa | Es el cuerpo de la guía, con un solo modelo: Chronos-2 small (Apache-2.0, sin cuenta, rápido en CPU, admite exógenas conocidas y solo pasadas). Las 13 secciones se sustituyen por una: "Use another model", con el cambio de `model_id` y el enlace al catálogo |
| Comparación final | Sale de la guía a la página del benchmark (sección 5). La guía enlaza a ella y a "Comparing forecasting models" |

La URL de la guía no cambia: es la que ya enlazan la portada, el selector y las demás guías.


## 4. Idea 1: una tabla dinámica en lugar de una sección por adaptador

La idea de Javier: una tabla HTML con un script que cambie según el modelo elegido, con la
información de la ejecución guardada. Resuelve bien el problema de escala; lo que hay que
decidir es dónde vive el contenido.

| Variante | Qué ve el lector | Qué ve un buscador | Enlace a un modelo | Valoración |
|---|---|---|---|---|
| (a) El JavaScript pinta el bloque desde un JSON | Un modelo cada vez | Nada: el buscador del sitio (lunr) indexa el HTML generado, y Google no garantiza ejecutar el script | No | Descartar: esconde el contenido que queremos que se encuentre |
| (b) Todos los bloques en el HTML; el JavaScript filtra y muestra uno | Un modelo cada vez; sin JavaScript, todos seguidos | Todo | Sí (`#tirex2`) | **Propuesta para la fase 1.** Es lo que hace el prototipo |
| (c) Una página por modelo, generada de la misma fuente | Una página con título propio ("TiRex-2 forecasting in Python") | Una página por búsqueda | Sí | Propuesta para la fase 3, cuando el benchmark dé contenido propio a cada página |

El prototipo (`dev/foundation_docs/prototype/models.html`) es la variante (b): 14 modelos en
38 KB, frente a los 55 KB de la tabla actual más los 270 KB de las 13 secciones. Tiene cuatro
filtros (uso comercial, exógenas, covariables solo pasadas, sin cuenta) y, al elegir un
modelo, su instalación, su script, el error guardado en la guía actual y sus notas. Lo que
enseña sobre la fuente de cada dato:

| Dato de cada modelo | De dónde sale en la propuesta | Dónde está hoy |
|---|---|---|
| `model_id`, exógenas, covariables solo pasadas y categóricas, cuantiles, contexto por defecto, paquete, licencia, cuenta | `list_adapters()`, es decir, el código | Tabla HTML a mano (y la licencia, en ningún sitio de la tabla) |
| Nombre comercial, proveedor, enlaces | Un fichero pequeño nuevo (en el prototipo, el diccionario `EXTRA`) | Tabla HTML a mano |
| Script de ejemplo | Una plantilla, con o sin `exog` según `allow_exog` | Cinco celdas por adaptador |
| Notas (instalación, límites, licencia, problemas conocidos) | `skills/foundation-forecasting/references/adapter-<nombre>.md`, que ya es obligatorio y lo comprueba la CI | Repetidas en la guía y en ese fichero |
| Resultado (error, tiempo, fecha, versiones) | Un CSV por adaptador, escrito por el benchmark en el entorno de ese adaptador | Salidas del notebook, de máquinas y fechas distintas |

Dos piezas ya existen y evitan empezar de cero:

- `tools/docs/forecaster_finder/build.py` es el patrón: una fuente, un `build.py` que escribe
  el JSON del widget y los bloques generados de la página, y un `--check` en la CI que falla
  si la página no está al día.
- `tools/foundation_compat/run.py` ya crea con uv un entorno por adaptador desde
  `adapters.toml` y lo ejecuta en la CI cada lunes con los tres secretos (`HF_TOKEN`,
  `TABPFN_TOKEN`, `YHAT_MODELS_TOKEN`). Es la respuesta a "no caben en un entorno": el
  resultado de cada modelo se calcula en su entorno y la página se monta con los ficheros.

Lo que el prototipo no resuelve: las notas de `adapter-<nombre>.md` están escritas para un
agente (tabla de parámetros, referencias a `adapters-common.md`), y el prototipo usa en su
lugar el texto de la guía actual. Hay que decidir si la parte para personas se marca dentro
de ese fichero o vive en otro (decisión D2).


## 5. Idea 2: benchmark con muchos datasets, y la fuga de datos

Javier propone una guía nueva con el error medio en varios datasets heterogéneos y el tiempo
de ejecución, y pregunta cómo evitar que los datasets públicos, que pueden estar en el
entrenamiento de los modelos, falseen la comparación. Para contestar con datos hay un piloto
en `benchmarks/foundation_models/` (cómo repetirlo, en su `README.md`).

### 5.1 Qué midió el piloto

- **Modelos**: 8 checkpoints de 6 adaptadores, de los que se instalan sin cuenta:
  Chronos-2, Chronos-2 small, Chronos-2 synth (entrenado solo con datos sintéticos),
  TimesFM 2.5, TimesFM 3.0, TiRex-2, T0 y Moirai 2.0 small. Sin medir: TabICL, TabPFN-TS,
  Nori, TS-ICL, Timestral, TimeH2O, ChakraTS y ci-proto.
- **Configuración**: `context_length=2048` para todos, sin exógenas (y una segunda pasada con
  ellas en los 10 casos que las tienen), un portátil Apple M5 con otras aplicaciones
  abiertas, el 2026-12-11. Un proceso por modelo; TiRex-2, T0 y Moirai, cada uno en su
  entorno de uv.
- **Suite `static`**: los 32 casos sin repetir del estudio del selector de forecaster, sobre
  25 datasets de `skforecast.datasets` (horarios a trimestrales, de 1 a 304 series).
- **Suite `fresh`**: 71 series públicas descargadas hasta el 2026-11-30 sin cuenta: 40
  páginas de Wikipedia, la temperatura de 20 ciudades (diaria, y horaria en 10) y la demanda
  eléctrica de España. Cada serie se evalúa en dos ventanas de los mismos días del año: una
  de 2022 y otra de 2026.
- **Métrica**: MASE dividido por el del naive estacional del mismo caso (menos de 1 es mejor
  que el naive), con media geométrica entre casos.

### 5.2 Resultado: un dataset no dice cuál es el mejor modelo

| Modelo | MASE relativo (25 datasets) | Frente al mejor, intervalo del 95 % | Casos que gana | Peor que el naive | Segundos (32 casos) |
|---|--:|--:|--:|--:|--:|
| TimesFM 3.0 | 0,627 | | 5 | 1 | 113 |
| Chronos-2 synth | 0,659 | de −1 % a +11 % | 5 | 0 | 63 |
| Chronos-2 | 0,659 | de −1 % a +11 % | 8 | 0 | 56 |
| TimesFM 2.5 | 0,661 | de −2 % a +13 % | 7 | 3 | 355 |
| Chronos-2 small | 0,666 | de −1 % a +14 % | 1 | 0 | 50 |
| T0 | 0,688 | de +4 % a +18 % | 4 | 1 | 37 |
| Moirai 2.0 small | 0,701 | de +5 % a +20 % | 1 | 0 | 32 |
| TiRex-2 | 0,707 | de +8 % a +18 % | 1 | 1 | 59 |

- **El mejor modelo de un caso es el mejor del conjunto solo en 5 de los 32 casos (16 %).**
  La correlación de rangos entre el orden de un caso y el orden global tiene una mediana de
  0,31, y es negativa en el 19 % de los casos. Los ocho modelos ganan en algún caso.
- **Los cinco primeros no se distinguen**: el intervalo de su diferencia con el mejor incluye
  el cero. Solo T0, Moirai small y TiRex-2 quedan por detrás de forma medible, y solo en
  esta configuración.
- **La tabla de la guía no anticipa este orden.** De los seis modelos comunes, TiRex-2 es el
  primero en la tabla de la guía y el último aquí (correlación de rangos de −0,03). No son
  la misma prueba (la guía usa exógenas y un contexto de 500), pero es justo el riesgo de
  enseñar un solo dataset.
- **Con otros datos el orden vuelve a cambiar.** En la ventana de 2026 de la suite `fresh`
  los ocho modelos quedan entre 0,703 y 0,739, y T0, sexto en la tabla de arriba, es el
  primero (correlación de rangos de 0,29 entre las dos suites).

Conclusión: el promedio de muchos datasets es mucho mejor que la tabla actual, y aun así no
da para nombrar un ganador. La página enseña los números de todos los modelos, ordenados por
error, con su intervalo y una marca en los que no se distinguen del mejor. Lo que no hace
es presentar el orden como un podio.

### 5.3 Resultado: hay tres cosas que pesan más que el modelo

| Efecto | Tamaño medido |
|---|---|
| Usar un modelo foundation en lugar del naive estacional | De un 29 % a un 37 % menos de error, sin entrenar |
| Pasar o no las variables conocidas de antemano | De −34 % a +23 % según el caso y el modelo (50 pares; mejora en el 74 %, mediana −3,6 %) |
| Tiempo | De 32 a 355 segundos por los mismos 32 casos: 11 veces |
| Cambiar de un modelo foundation a otro | 13 % entre el primero y el último; 6 % entre los cinco primeros, dentro del ruido |

Esto cambia lo que la página tiene que contar. La comparación con exógenas no puede ser una
nota al pie con asterisco, como hoy: es una pista aparte. Y el tiempo y la licencia
discriminan más que el error. De ahí sale el mensaje que sí lleva al lector a skforecast:
"cuál gana lo deciden tus datos; con este script los comparas en los tuyos", que es el mismo
que ya usa el selector de forecaster.

### 5.4 Resultado: la fuga de datos, medida

Dos pruebas, las dos con Chronos-2 synth como referencia, porque no ha visto ninguna serie
real:

- **En los 25 datasets públicos**, Chronos-2 synth empata con Chronos-2, el mismo modelo
  entrenado además con datos reales (0,659 los dos). Si haber visto estos datasets diera
  ventaja, Chronos-2 debería ganar.
- **En las series recientes**, se compara cuánto empeora cada modelo de la ventana de 2022
  (que pudo estar en su entrenamiento) a la de 2026 (posterior a los pesos de tres de los
  siete modelos; los de Chronos-2, T0, TiRex-2 y TimesFM 3.0 cambiaron después de su
  inicio), y se le resta
  lo que empeora Chronos-2 synth, que solo refleja que un periodo es más difícil que otro.
  Sobre 70 series, la pérdida adicional va de −0,2 % a +2,3 % según el modelo, y el
  intervalo del 95 % incluye el cero en los siete.

Lectura: en este piloto la fuga no se detecta, con una resolución de unos 2 o 3 puntos. No
es poco: los cinco primeros modelos están separados por 6 puntos, así que una fuga de ese
tamaño bastaría para cambiar su orden. Y solo vale para estos modelos y estas fuentes.

Respuesta a la pregunta de Javier, entonces:

1. **Promediar datasets heterogéneos sí conviene, pero no es lo que resuelve la fuga.**
   Quita la suerte de un dataset (5.2). No quita un sesgo que comparten todos los datasets
   conocidos (electricidad, M4, M5 o tráfico están en casi todos los corpus de entrenamiento).
2. **Lo que la resuelve es evaluar con datos posteriores a los pesos**, y es barato: tres
   API públicas sin cuenta dieron 71 series al día. La fecha de los pesos se lee de
   Hugging Face (`HfApi().model_info(repo).last_modified`), así que cada fila puede decir
   sola si su ventana es posterior.
3. **No hay una ventana limpia para todos a la vez**: 5 de los 14 repositorios de pesos
   cambiaron en el último mes (TiRex-2, TimesFM 3.0, ci-proto, ChakraTS y TS-ICL). La marca
   tiene que ser por modelo, y el bloque se repite en cada versión con los meses nuevos.
4. **Un modelo de referencia sin datos reales en la tabla** (Chronos-2 synth) deja la
   comprobación a la vista del lector.
5. **Decirlo en la página**, como hace ya el aviso de la guía, pero con el número.

Cómo lo tratan los demás (comprobado el 2026-12-11): GIFT-Eval marca cada modelo con una
columna de fuga declarada por su autor y deja filtrar; fev-bench sustituye el resultado de
las tareas con fuga por el de Chronos-Bolt; algunos proveedores publican pesos aparte para
evaluar (`NX-AI/TiRex-2-gifteval-zs`, `NX-AI/TiRex-2-fevbench`). Ya existen tres benchmarks
con datos en vivo (Impermanent, TS-Arena y LiveHouse-TS), así que montar otro no aporta: la
propuesta es una foto por versión, no un servicio.

### 5.5 Lo que el piloto enseña sobre el coste de hacerlo

- **Es viable en CPU para los modelos rápidos**: los ocho modelos y las dos suites tardaron
  unos 25 minutos en un portátil. TabICL, TabPFN-TS y Nori, que en la guía tardan minutos
  en un solo dataset, necesitan GPU o menos casos.
- **Un entorno por adaptador funciona**, con el coste de sus dependencias: los tres entornos
  de uv se crearon en minutos, pero el módulo de casos del selector arrastra LightGBM,
  statsmodels y pyarrow. El ejecutor definitivo debería cargar los datos sin esas
  dependencias.
- **Memoria**: el piloto crea un forecaster nuevo por caso, y con TimesFM 2.5 los pesos del
  anterior no se liberan al borrarlo. La causa está en `timesfm` (3.0.1), no en skforecast:
  su `compile()` guarda en el modelo una función que lo referencia, y ese ciclo solo lo
  deshace el recolector de basura, que no llegó a pasar en 10 iteraciones seguidas (10
  copias de los pesos vivas). Ocurre igual al cambiar `context_length` con `set_params`, que
  es lo que hace `bayesian_search_foundation` en cada trial. Con Chronos-2, TimesFM 3.0, T0 y
  TiRex-2 los pesos se liberan al momento; con Moirai hay otro ciclo (de Lightning), pero el
  recolector lo deshace a tiempo. Llamar a `gc.collect()` justo antes de cargar pesos lo
  deja en una copia y cuesta 60 ms (medido el 2026-12-11). Los otros ocho adaptadores están
  sin comprobar. No se arregla en este trabajo ni se le abre fila aquí: Javier lo trata
  aparte (decidido el 2026-12-11).
  Arreglado en parte en #1597 (fusionada en la 0.28.x el 2026-12-12, fila
  `FOUND-timesfm25-recompile`): `set_params` de TimesFM 2.5 ya no descarta el modelo, lo
  recompila, así que una búsqueda sobre `context_length` carga los pesos una vez. Los
  forecasters creados en un bucle siguen dependiendo del recolector: queda en la fila
  `FOUND-gc-before-load`. El benchmark no cambia: no usa `set_params` y ya llama a
  `gc.collect()` después de cada caso, y la PR no altera las predicciones.
- **Un benchmark mide el modelo y el adaptador.** Un error en un adaptador se vería como un
  modelo malo. Antes de publicar el número de un modelo hay que comprobar que el adaptador da
  lo mismo que la llamada directa a su backend, y conviene enseñárselo al proveedor. El
  último puesto de TiRex-2 aquí es el primer candidato a esa comprobación.
- **Licencias** (lectura del 2026-12-11, no es un consejo legal): solo la de ChakraTS habla
  de publicar resultados, y lo permite citando el modelo. Las de TimesFM 3.0, TabPFN-TS y
  TS-ICL permiten "internal benchmarking" y no dicen nada de publicarlo. La de TimeH2O no se
  pudo leer (repositorio con acceso restringido).
  Leída el 2026-12-13 (texto de Javier, "H2O Model Non-Commercial Licence v1.0"): la
  cláusula 4.1 permite publicar resultados de evaluación si se identifica el modelo y la
  versión evaluada, se da la fecha, se describe el método y no se presentan de forma
  engañosa; la 1.4 cuenta el benchmarking como uso no comercial. La página lo cumple: id
  del modelo, revisión de los pesos y fecha de cada ejecución (nota plegada "Version of
  each model and date of its run"), y la sección "How it was measured". La 4.2 pide, sin
  exigirlo, avisar a legal@h2o.ai antes de publicar: decisión de Javier. Siguen sin decir
  nada de publicar las de TimesFM 3.0, TabPFN-TS y TS-ICL.
  Revisión completa del 2026-12-14 (los 16 checkpoints, texto de cada licencia descargado
  del Hub ese día; no es un consejo legal). Ninguna licencia prohíbe publicar resultados.
  - **Sin condiciones** (Apache-2.0, BSD-3-Clause): los tres checkpoints de Chronos-2,
    TimesFM 2.5, TiRex-2, T0, Nori y TabICL. Los ficheros `LICENSE` de TiRex-2 y T0 son el
    texto de Apache 2.0 sin añadidos.
  - **Moirai 2.0** (CC-BY-NC-4.0): la restricción es sobre copiar y compartir los pesos
    con fin comercial; publicar métricas no lo es.
  - **TimeH2O**: permitido de forma expresa (4.1), condiciones cumplidas. Aviso opcional
    a legal@h2o.ai (4.2).
  - **ChakraTS**: permitido de forma expresa (sección 6), pero la 5.2 obliga a citar el
    modelo con la cita de su ficha y a nombrarlo "ChakraTS-OS" con su tamaño
    ("ChakraTS-OS-10M"). Hecho el 2026-12-14: la página lo llama "ChakraTS-OS-10M"
    (`NAMES` del hook) y la nota plegada "Licenses and citations" lleva la licencia de
    cada modelo y esa cita (`CITATIONS`).
  - **TimesFM 3.0, TabPFN-TS, TS-ICL**: no hablan de publicar. Su "Non-Commercial
    Purpose" es "testing, evaluation, or research" sin fin comercial; el "internal
    benchmarking" es un ejemplo de una lista abierta ("This includes"), no un límite.
    Las restricciones son sobre uso comercial o en producción y sobre distribuir el
    modelo. Lectura: permitido mientras el benchmark no sea parte de un producto o
    servicio de pago. La de TabPFN-TS añade que no está disponible para consumidores
    (§ 13 BGB): quien la acepta declara que actúa con fines profesionales. La de TimesFM
    3.0 no da permiso para usar nombres de Google (sin excepción para describir el
    modelo); nombrarlo para identificarlo es uso descriptivo, sin logotipos.
  - **Timestral** (MIT modificada): no limita el uso ni la publicación, pero no concede
    ningún derecho si la empresa de quien lo usa, o su empleador, ingresa más de 20
    millones de dólares al mes. Resuelto (Javier, 2026-12-14): el benchmark es de
    skforecast, que no es una actividad comercial, así que el límite no se alcanza.
  - **ci-proto** (Apache 2.0 con sección 10): publicar resultados no es distribuir ni
    ofrecer un producto que use los pesos, así que la sección 10 no se aplica a la
    página. Sí podría aplicarse a skforecast como biblioteca que usa su código (frase de
    atribución en la documentación y un aviso único a contact@continuousintelligence.co.uk):
    es una cuestión del adaptador, no del benchmark. Decidido el 2026-12-14 (Javier):
    ni frase ni aviso. El adaptador lo aportó la propia Continuous Intelligence (#1532,
    desde su fork y con el CLA), con su guía y su nota de licencia y sin esa frase, y
    Joaquín ya había decidido el 2026-12-09 no plantear la duda al contribuidor. La
    frase se añadió y se quitó ese mismo día.
  - Ninguna licencia concede uso de logotipos; ni el catálogo ni el benchmark los usan.

### 5.6 Cómo sería la página

| Bloque | Contenido |
|---|---|
| Resumen | Una tabla con una fila por modelo, ordenada por error: error relativo con su intervalo, marca de los que no se distinguen del mejor, casos ganados, tiempo y uso comercial. Una gráfica de error frente a tiempo. El script para repetirlo con datos propios |
| Datasets de referencia | Los casos del estudio del selector, sin exógenas, con los modelos clásicos al lado (naive estacional, LightGBM, AutoARIMA, AutoETS) |
| Con variables conocidas de antemano | Solo los modelos que las admiten, y la diferencia con y sin ellas |
| Datos recientes | Series posteriores a los pesos, con la fecha de los pesos de cada modelo y la referencia sintética |
| Coste | Tiempo en CPU y en GPU, en la misma máquina |
| Qué puedo usar | Licencia y cuenta, desde `list_adapters()` |
| Cómo se midió | Versiones, revisión de los pesos, fecha, máquina y límites |


## 6. Cómo llegar al usuario: páginas de entrada

Qué busca cada lector y qué página le respondería. Las búsquedas son supuestos razonables,
no datos: no he tenido acceso a Search Console ni a las estadísticas del sitio (sección 9).

| Lo que busca | Página que responde | Hoy |
|---|---|---|
| "time series foundation models python", "zero-shot forecasting python" | La guía, más corta y con la teoría al principio | La guía, de 140 celdas |
| "TiRex-2 python", "TimesFM 3.0 covariates example", "chronos-2 backtesting" | Fase 1: el bloque del modelo en el catálogo (`#tirex2`). Fase 3: su página, con título propio | Una sección dentro de la guía, sin título ni descripción propios |
| "chronos vs timesfm", "best time series foundation model", "foundation model benchmark" | La página del benchmark | Una tabla al final de la guía |
| "foundation model commercial use", "apache time series foundation model" | El catálogo, con el filtro de uso comercial | Nada: la licencia no está en la tabla |
| "foundation model vs lightgbm", "are foundation models better than arima" | "Comparing forecasting models" y el benchmark, con los modelos clásicos al lado | "Comparing forecasting models" |

Cómo lo hacen proyectos comparables (comprobado en la web el 2026-12-11; qué páginas les
traen tráfico no se sabe):

- **TimeCopilot**, el más parecido: una tabla "Model Hub" (proveedor, exógenas, intervalos,
  licencia), 13 guías de una familia cada una ("Forecast Using the Chronos Family") y páginas
  de "Experiments" que repiten GIFT-Eval y fev-bench con una imagen de la tabla. No trata la
  fuga de datos ni tiene filtros.
- **Darts**: una tabla de capacidades en la portada, una página de API por modelo y un único
  notebook para todos. Sin benchmark.
- **AutoGluon**: una página "Model Zoo" y un tutorial de Chronos-2; los números los delega en
  fev-bench.
- **sktime, GluonTS, Nixtla**: referencia de API o solo su propio modelo.

Ninguno publica a la vez licencia, coste en CPU, exógenas y modelos clásicos con el mismo
código. Ese es el hueco.

Una vía fuera del sitio, sin comprobar: hay 14 proveedores, varios de ellos empresas pequeñas
que buscan difusión (NX-AI, The Forecasting Company, Synthefy, YHat Labs, Continuous
Intelligence). Una página por modelo con su resultado es algo que un proveedor puede enlazar
desde su ficha de Hugging Face o su README; una sección dentro de una guía de 140 celdas, no.


## 7. Fases propuestas

| Fase | Qué | Esfuerzo | Depende de |
|---|---|---|---|
| 1 | Catálogo generado (`tools/docs/foundation_models/build.py`, con `--check` en la CI) y guía adelgazada: fuera las 13 secciones, la tabla HTML y la tabla comparativa. No hace falta ejecutar nada: las celdas que quedan conservan sus salidas | M | D1, D2 |
| 2 | Benchmark: un ejecutor por adaptador sobre los entornos de `tools/foundation_compat`, los casos de `benchmarks/forecaster_finder` más los datos recientes, y la página generada desde los CSV | L | D3 a D7 |
| 3 | Guía de series heterogéneas: reestructurar por situación y recortar (sección 7.4). Sustituye a la fase 3 original, una página por modelo, descartada con D8 | M | D10 a D15 |
| 4 | Mantenimiento: repetir el benchmark en cada versión menor y cuando cambie un backend; añadir un adaptador pasa a ser su entrada en la fuente y una ejecución | XS por adaptador | 1 y 2 |

La fase 1 se puede hacer sola y ya resuelve el problema de tamaño. La fase 2 es la que más
puede atraer, y la que más cuesta mantener.

### 7.1 Fase 1, hecha (2026-12-11, en la rama, sin subir)

Decisiones de Javier: D1 sí (página propia), D2 las notas salen del fichero de la skill tal
cual, y la tabla comparativa se quita ya, sin esperar a la fase 2.

Qué cambia respecto a lo propuesto arriba:

- **Un hook de MkDocs en lugar de un `build.py` con `--check`.** La página
  `docs/user_guides/foundation-models-catalog.md` solo tiene un marcador;
  `tools/docs/hooks/foundation_catalog.py` lo sustituye al construir el sitio, como ya hacen
  las páginas de Examples. No se guarda nada generado en git, así que la página no puede
  quedarse atrás. Como la documentación no se construye en la CI, el mismo fichero se ejecuta
  solo (`python tools/docs/hooks/foundation_catalog.py`) para comprobar las fuentes: lo hacen
  el workflow `foundation-catalog-check.yml` y la skill `verify`.
- **Fuentes.** Capacidades, licencia, cuenta, paquete y `model_id` por defecto:
  `list_adapters()`. Notas: `skills/foundation-forecasting/references/adapter-<nombre>.md`,
  sin su título ni su primer párrafo. Nombre, proveedor, enlaces y, donde hace falta, lista
  de checkpoints y comando de instalación: `tools/docs/hooks/foundation_catalog.yml`. Un
  adaptador nuevo necesita una entrada en ese YAML; la comprobación falla si falta.
- **La página.** Tabla con cinco filtros (uso comercial, covariables, solo pasadas,
  categóricas, sin cuenta) y un modelo a la vez: instalación, script, checkpoints, enlaces y
  notas. El modelo elegido es el hash de la URL (`#tirex2`). Sin JavaScript se ven las 14
  secciones seguidas.
- **Diseño de la página, revisado el 2026-12-11** a petición de Javier (tabla plana, filtros
  que no parecían botones, fila clicable que no se entendía). Los filtros son una barra unida
  a la tabla, con chips con borde y sombra que se rellenan de naranja con una marca al
  activarse, como las opciones del selector de forecaster. La tabla tiene cabecera con fondo,
  etiquetas de estado con punto y texto (no solo color), números a la derecha y la fila del
  modelo mostrado resaltada. Las filas ya no son clicables: cada fila tiene un botón "View"
  en una columna que no se pierde al desplazar la tabla, y sobre la sección del modelo hay un
  desplegable "Model" que lo cambia en el sitio y un enlace para volver a la tabla. El índice
  lateral de la página se oculta, porque con un solo modelo a la vista marcaba el que no era.
  Contrastes calculados: 4,5:1 o más en los textos y 3:1 o más en los bordes de los
  controles, en claro y en oscuro.
- **La guía.** De 140 celdas y 890 KB a 54 celdas y 560 KB, sin ejecutar nada. Fuera las 13
  secciones por modelo, la tabla HTML, las notas de instalación y la tabla comparativa; las
  listas de modelos escritas a mano (los que admiten exógenas, los de covariables solo
  pasadas, los enlaces a la API de cada adaptador) son ahora enlaces al catálogo. La salida
  guardada de `list_adapters()` estaba un adaptador por detrás y se ha rehecho.

Comprobado: el sitio se construye sin avisos; en Chrome, los filtros, la selección por
fila, por enlace directo y por el índice lateral, la vuelta atrás, la versión sin JavaScript
y la vista estrecha; en la guía, ningún enlace interno roto.

Lo que queda escrito a mano o sin comprobar:

- El diagrama de la guía ("Internal Model Adapters") sigue teniendo una caja por familia de
  modelos escrita a mano.
- Los scripts del catálogo salen de una plantilla. Es el mismo código que la guía ejecutaba
  para cada modelo (mismo dataset, `context_length=500`, con `exog` si el modelo lo admite).
  Ejecutados tal cual 6 de los 14 (Chronos-2, TimesFM 2.5, TimesFM 3.0, TiRex-2, Moirai 2.0
  y T0; el de Chronos-2 da los valores guardados en la guía). Los otros ocho no se han
  ejecutado: piden un entorno por adaptador, que es lo que monta la fase 2. El hook sí
  comprueba que ninguna línea pase de 88 caracteres.
  **Decidido el 2026-12-13 (Javier): no se ejecutan.** El benchmark ya ha ejecutado esos
  ocho modelos en su entorno, con sus argumentos por defecto, en 32 casos y con exógenas
  en 10, y la plantilla es la misma que funcionó con los otros seis. Queda sin comprobar
  el `predict` con `interval=[0.1, 0.9]` de la plantilla en esos ocho adaptadores.
- El catálogo no enseña ningún resultado. Los números vuelven con la fase 2.
- Dos notas de instalación que solo estaban en la guía (uv para Moirai, y `gluonts`, que
  baja pandas a 2.3 con Moirai y TabPFN-TS) se han llevado a `adapter-moirai.md` y
  `adapter-tabpfn.md`.
- En las notas de versión, cinco enlaces de 0.27.0 y 0.28.0 que apuntaban a secciones
  borradas apuntan ahora al catálogo.


### 7.2 Tareas añadidas (2026-12-11), sin hacer

Pedidas por Javier desde otra sesión, la que revisó qué páginas y artículos están
desaprovechados (#1593, fusionada, y #1594). Los datos de analytics y de Search Console son
privados: ninguna cifra de visitas, clics o impresiones va al repositorio, a un commit ni a
una PR.

**T1. Enlace de la guía a su artículo.** Paso 5 de la sección 7.3. **Resuelto el 2026-12-11: no se añade el enlace** (Javier). Leído el artículo entero (descargado, 11 secciones): es la guía tal como era antes de adelgazarla. Lo único que tiene y la guía no es cada modelo ejecutado sobre un dataset y una comparación con ese único dataset; lo primero lo cubren los scripts del catálogo y lo segundo contradice la página del benchmark. Con el criterio de la #1594, no añade nada que enlazar.

- Qué: una sola frase en `docs/user_guides/foundation-forecasting-models.ipynb` (la guía de
  entrada; el catálogo no la lleva) que enlace a "Forecasting with foundation models",
  `https://cienciadedatos.net/documentos/py79-forecasting-with-foundation-models.html`: sin
  `www` (responde con un 301), con `.html` y la versión en inglés.
- Por qué: la guía no tiene ningún enlace a cienciadedatos.net (comprobado con `grep` el
  2026-12-11, tampoco el catálogo) y el artículo comparte con ella más o menos un tercio
  del texto (dato de Javier, medido antes de adelgazar la guía).
- Criterio, el de la #1594: una guía enlaza a su artículo solo si el artículo añade algo, y
  la frase dice qué añade. Leer el artículo antes de escribirla y nombrar lo que la guía no
  cubre; nada de "ver también". Si la guía ya lo cubre todo, no se añade y se le dice a
  Javier. La guía tiene ahora 54 celdas en lugar de 140, así que la comparación hay que
  hacerla con la guía como queda, no con la de antes.
- Formato: como `forecasting-ets.ipynb`, `categorical-features.ipynb` y, en la #1594,
  `forecasting-sarimax-arima.ipynb`.
- Es solo texto: no se vuelve a ejecutar el notebook. Comprobar con
  `python tools/docs/execute_notebooks/execute_notebooks.py --check user_guides/foundation-forecasting-models.ipynb`.
- Sin comprobar: si el artículo compara modelos con un solo dataset. Si lo hace, la frase
  no lo presenta como la respuesta a "cuál es el mejor": el piloto midió que un dataset no
  lo dice (sección 5.2).

**T2. `DOC-foundation-api-split`, con el nombre de cada modelo en los títulos.** Paso 1 de
la sección 7.3.

- La fila está en la sección 8 de `dev/ROADMAP.md` y el detalle en
  `dev/roadmap_detalle/DOC-foundation-api-split.md` (entraron con la #1593). No se duplica
  la fila aquí.
- Cuándo: en esta rama (D9), no en una rama `docs/foundation-api-split` aparte como decía
  el encargo original. Sigue siendo obligatorio que entre antes de publicar la 0.28.0.
- El encargo completo (una página de la API por adaptador, conservar la URL
  `api/FoundationModel` y sus anclas, grupo en el menú, enlaces que actualizar,
  comprobación contra `_ADAPTER_REGISTRY`) lo tiene Javier en un prompt aparte: **hay que
  pedírselo al empezar**.
- Añadido que no está en la fila ni en ese prompt: cada página de adaptador lleva en
  `tools/docs/hooks/page_meta.yml` un título y una descripción con el nombre del modelo tal
  como lo busca la gente (Chronos, TimesFM, Moirai, TabPFN...), no con el nombre de la
  clase. Motivo: hoy la documentación no aparece en las búsquedas que incluyen el nombre de
  un modelo, y estas páginas son la ocasión de corregirlo. Respetar las reglas del
  principio de `page_meta.yml` (longitudes, textos únicos, sin rayas ni comillas dobles) y
  pasar `python tools/docs/hooks/page_meta.py`.
- Lo que esta rama cambia respecto al detalle de la fila (medido aquí el 2026-12-11):
  - El catálogo enlaza a la API de cada adaptador: 14 enlaces que salen de una sola línea,
    la constante `API` de `tools/docs/hooks/foundation_catalog.py`. El detalle de la fila
    no los cuenta porque es anterior.
  - La guía ya no tiene enlaces con ancla a los adaptadores (eran 2): ahora enlaza al
    catálogo. En `docs/releases/releases.md` quedan 15 con ancla a un adaptador.
  - El nombre público de cada modelo ya está escrito, una vez, en
    `tools/docs/hooks/foundation_catalog.yml` (`name`). Propuesta: que los títulos de
    `page_meta.yml` usen esos mismos nombres, y que la comprobación de "cada adaptador de
    `_ADAPTER_REGISTRY` tiene su página" se añada a la que ya hace
    `python tools/docs/hooks/foundation_catalog.py` (y su workflow) en lugar de crear otra.
  - Propuesta: cada página de adaptador empieza con una frase y el enlace a su bloque del
    catálogo (`user_guides/foundation-models-catalog.html#chronos`), y el catálogo enlaza
    a la página. Quien busca "TimesFM python" quiere un ejemplo que funcione, y una página
    de API solo tiene el docstring de una clase que el usuario no instancia.
- Choca con la fase 3 (una página por modelo, D8): serían tres sitios por modelo (bloque
  del catálogo, página de la API y página propia) compitiendo por la misma búsqueda, y
  `page_meta.yml` exige textos únicos. D8 se decide después de T2, no antes.

### 7.3 Orden de trabajo

Paso 1 hecho el 2026-12-11, sin subir: `docs/api/adapters/<nombre>.md` (14 páginas, en
minúsculas y con el mismo nombre que la referencia de la skill), tabla de adaptadores
generada en `api/FoundationModel.md`, que pasa de 1.862 KB a 344 KB, y comprobación en
`tools/docs/hooks/foundation_catalog.py`. Lo que queda de ese paso: que Javier apruebe los
14 títulos y descripciones de `page_meta.yml`, y, en el cierre, mover la fila
`DOC-foundation-api-split` a la sección 13 del roadmap con el número de la PR y borrar su
fichero de detalle. Sin nota de versión, salvo que Javier la pida.

Decisión de Javier (2026-12-11): todo entra en la 0.28.0 y sale a la vez, en esta rama y en
una sola PR. Las fases de la tabla de arriba son bloques de trabajo, no entregas. El orden
es una propuesta, por valorar:

| Paso | Qué | Por qué en ese lugar | Necesita de Javier |
|---|---|---|---|
| 1, hecho (2026-12-11) | T2: una página de la API por adaptador, con el nombre del modelo en el título | Es pequeña, no depende del benchmark y fija las URL a las que enlazarán el catálogo y la página del benchmark. Quita el único aviso del build (`api/FoundationModel.html`, 1,82 MB) | Su prompt con el encargo completo |
| 2, hecho (2026-12-11) | Decidir D8 (¿una página por modelo?) | Decidido: no se hace; el resultado de cada modelo va a su bloque del catálogo | |
| 3 | Fase 2: el benchmark (ejecutores, entornos por adaptador, ejecución y página) | Es lo más largo y lo único con tiempo de máquina. Los 8 scripts del catálogo que faltaban no se ejecutan (decidido el 2026-12-13, ver sección 7.1) | D3 a D7 |
| 4 | Resultado de cada modelo en el catálogo (lo que queda de la fase 3) y enlaces entre guía, catálogo y benchmark | Depende de los pasos 2 y 3 | |
| 5, resuelto (2026-12-11) | T1: la frase con el enlace al artículo | No se añade: el artículo no aporta nada que la guía, el catálogo y el benchmark no cubran | |
| 6 | Cierre: notas de versión, roadmap (filas a la sección 13 y borrar el detalle de `DOC-foundation-api-split`), `verify`, fusionar `origin/0.28.x` otra vez y abrir la PR | | Subir la rama y abrir la PR |

Paso 3, en curso el 2026-12-11 (sin commit hasta que haya resultados):

- Hecho: `benchmarks/foundation_models/` pasa de piloto a benchmark (`benchmark.py`,
  `prepare_data.py`, `envs.py`, `models.tsv`, `run.sh`, `run_all.sh`, `summarize.py`,
  `README.md`); los 14 entornos de uv en `envs/` (14 GB, fuera de git); prueba corta de los
  16 modelos (3 casos), todos funcionan, también TabPFN-TS, ChakraTS y TimeH2O con los
  tokens del Mac de Javier; la página `docs/user_guides/foundation-models-benchmark.md` y
  su hook `tools/docs/hooks/foundation_benchmark.py`; la línea "Benchmark" de cada bloque
  del catálogo; la comprobación en el workflow y en `verify`; nota de versión.
- En ejecución desde las 19:55 del 2026-12-11, en segundo plano y en este orden: naive,
  `./run_all.sh static`, `fresh`, `static --exog` y `static --context 2048`, con los límites
  por defecto de `benchmark.py` (1800 segundos por caso y 12 GB de memoria; lanzados con
  `zsh -ic` para que hereden los tokens). Un caso que pasa de un límite queda en
  `*.skipped.csv` y cuenta como el naive estacional.
- Primera ejecución, parada a las 2 horas (sus resultados, para comparar, en
  `results_run1` del scratchpad de la sesión): 13 modelos terminaron `static`. Lo que se
  cambió al relanzar:
  - El control de memoria miraba el tamaño residente del proceso principal. No veía los
    procesos hijos ni la memoria comprimida, y en macOS ese tamaño baja cuando falta
    memoria. Ahora suma la huella física (`ri_phys_footprint`) del árbol de procesos y
    guarda el pico de cada caso (columna `memory_gb`).
  - Límite de tiempo de 600 a 1800 segundos: con 600, ci-proto dejaba 6 casos fuera (y un
    séptimo se quedó a 4 segundos). En los 26 que corrió es el segundo de 13 (0,601,
    igualado con otros dos); con esos 6 contados como el naive, el octavo (0,661).
- TabICL corre en un solo proceso (decidido por Javier el 2026-12-11; `one_process`
  de `benchmark.py`): sin GPU de NVIDIA su paquete arranca hasta 8 procesos, uno por serie,
  cada uno con una copia del modelo, y en el Mac de 16 GB los casos de 4 o más series pasan
  de 12 GB. Es la única excepción a "argumentos por defecto" y solo cambia el tiempo; la
  página lo dice. El problema para los usuarios está en la fila FOUND-tabicl-workers del
  roadmap.
- TabPFN-TS, igual desde el 2026-12-12 (`one_process` de `benchmark.py`): su paquete hace
  lo mismo (`CPUParallelWorker`, 8 procesos por defecto) y con los valores por defecto
  dejaba 9 casos de `static` y 6 de `fresh` sin medir por memoria. Se aplicó el criterio
  que Javier decidió para TabICL, sin preguntarle de nuevo; `static` y `fresh` de TabPFN-TS
  se repiten al acabar la ejecución principal (tarea en cola). Nori no reparte las series
  en procesos: sus casos sin medir son por tiempo.
- Terminado el 2026-12-13 a las 00:58: las cuatro pasadas de los 16 modelos. Los errores de
  la segunda ejecución son idénticos a los de la primera en todos los casos comunes.
- Otro fallo del arnés, visto al repetir TabPFN-TS con un proceso: un caso que falla por
  memoria de la GPU de Apple (`TabPFNMPSOutOfMemoryError`) deja unos 10 GB ocupados en el
  proceso, y los casos siguientes fallaban por herencia (8 saltados, entre ellos
  `m5_store_daily` y `madrid_4_modes`, que solos se miden). Ahora un caso que falla después
  de otros se reintenta en un proceso nuevo y solo ahí se da por perdido, como ya hacía el
  límite de memoria; tras cualquier fallo se sigue en un proceso nuevo. TabPFN-TS se repitió
  entero con su contexto por defecto (`static`, `--exog`, `fresh`); ningún otro modelo tenía
  casos saltados por error.
- Casos sin medir, definitivos (tabla "Not measured" de la página): ci-proto 2 de `static`
  y 2 grupos de `fresh` por tiempo; Nori 3 de `static`, 1 con contexto 2048 y 3 grupos de
  `fresh` por tiempo; TabICL 5 de `static` por memoria; TabPFN-TS los mismos 5 por memoria
  de la GPU, y `wiki_daily` de `fresh` por tiempo. Con contexto 2048, ci-proto, TabICL y
  TabPFN-TS miden los 32 casos: la página lo dice con una frase generada.
- Cambios en el resumen y en la página al ver los números finales:
  - Un caso sin medir cuenta como el naive también en la tabla de variables conocidas y en
    la de datos recientes (antes cada modelo se promediaba sobre sus casos, y TabPFN-TS
    salía el primero con 7 de 10). Las celdas llevan "(27 of 32 cases)".
  - Columna "Peak memory (GB)" en la tabla de coste (añadida sin preguntar, por si Javier
    la quiere quitar).
  - Prueba de fuga: fuera los modelos sin todas las series (ci-proto, Nori, TabPFN-TS). El
    intervalo de T0 queda por encima de cero por muy poco (+0,1 % a +4,6 %); la frase
    generada dice que, con 12 intervalos, uno así puede ser azar.
  - "4 of the other 15 models cannot be told apart from the first one" (antes contaba al
    primero).
- Hook registrado en `mkdocs.yml`; el sitio se construye sin avisos; página revisada en
  Chrome (tablas sin desbordar, anclas de los 25 enlaces correctas).
- Por comentar con Javier: `h2o_monthly` y `h2o_exog_monthly` son la misma serie contada
  dos veces entre los 32 casos (vienen así del estudio del selector).
- Decidido durante el trabajo: la predicción puntual es la mediana para todos (es lo que
  usa `backtesting_foundation` con `quantiles`), una sola pasada por caso; sin gráfica de
  error frente a tiempo, porque los tiempos son de un portátil con dispositivos distintos;
  los adaptadores no se comparan con la llamada directa a su backend (el de TiRex-2 es una
  traducción directa de la llamada, la comparación no diría nada) y la página lo dice.
- Rediseño de la página (2026-12-13, con Javier): la primera versión tenía demasiadas
  tablas y columnas. Decisiones:
  - Una sola métrica en toda la página: reducción del error en % frente a la referencia
    (más alto es mejor), y los casos como recuentos ("30 of 32").
  - Sí hay gráfica de error frente a tiempo (se revierte la decisión anterior), con un
    selector de referencia (naive estacional o LightGBM) y una casilla de variables
    exógenas. Los ejes son los mismos en las tres vistas y la nota de la máquina
    (constante `MACHINE` del hook) va bajo la gráfica. `summarize.py` escribe para ello
    `summary_static_with_exog.csv`.
  - Tarjetas "Where to start" elegidas por regla, tabla "All the models" con la etiqueta
    "≈ 1st", gráfica de las variables exógenas, y el resto en notas plegadas con el mismo
    estilo de tabla.
  - `autogluon/chronos-2-synth` solo aparece en las notas plegadas: es la referencia de la
    prueba de fuga, no un modelo que elegir.
  - Prueba de fuga: no se señala a ningún modelo (sin etiquetas ni color, filas en el
    orden de la tabla principal), porque la métrica es propia. `summary_fresh.csv` gana
    las columnas `change` y `groups`.
  - Estilos y script propios de la página: `docs/stylesheets/foundation-benchmark.css`,
    `docs/javascripts/foundation-benchmark.js`, `docs/overrides/foundation-benchmark.html`.

Después de cada paso la rama queda publicable (el sitio se construye y las comprobaciones
pasan). Así, si el benchmark se alarga más que la fecha de la versión, se puede publicar lo
hecho hasta el paso 2 y dejar el resto para la siguiente: con una sola PR la 0.28.0 espera
al paso 3, que es de tamaño L. La fase 4 (repetir el benchmark en cada versión menor) queda
para después de publicar.


### 7.4 Fase 3: la guía de series heterogéneas (hecha el 2026-12-16, en la rama)

Guía: `docs/user_guides/foundation-forecasting-with-heterogeneous-series.ipynb`. Pedida por
Javier: el mismo análisis que se hizo con la guía principal, con lo aprendido desde entonces.
Las fases 1 y 2 no la tocaron. Medido sobre `c297dd67b`.

**Qué hay hoy.** 22 celdas y unas 4.470 palabras: 17 pantallas de escritorio y 29 de móvil.

| Parte | Celdas | Palabras | Para quién es |
|---|--:|--:|---|
| Introducción e "In short" | 3 | 540 | Usuario |
| Datos | 7 | 260 | Usuario |
| Predicción y backtesting | 8 | 610 | Usuario |
| "How it works" y alineación y agrupación | 3 | 1.120 | Sobre todo, quien escribe un adaptador |
| Referencia por backend | 1 | 1.930 | Mezcla: datos por modelo y detalles internos |

Más de dos tercios del texto (3.050 palabras) explica cómo funciona skforecast por dentro.

**Lo que está bien y se queda.** El ejemplo (cinco series que reúnen todos los casos), la
tabla "In short" y las reglas del backtesting. Ejecutada entera en una copia con el código de
la rama: sin errores, y las predicciones y métricas guardadas coinciden (cambian a partir de
la sexta cifra). La tabla de capacidades coincide con los atributos de los 14 adaptadores.

**Hallazgos**, por gravedad:

| # | Dónde | Problema |
|---|---|---|
| H1 | Predicción y backtesting | Pasa `air_temperature` y `wind_speed` como conocidas en el horizonte. En el backtesting, cada ventana ve el tiempo que hizo de verdad: es el error que la guía principal enseña a evitar con `past_only_exog`, y la propia guía usa esas dos columnas como ejemplo más abajo |
| H2 | Referencia por backend | Tabla de 14 filas y 13 notas a mano. La mitad de la tabla (exógenas, solo pasadas, categóricas) ya está en el catálogo. Lo propio (qué hace cada modelo con los NaN, y si el lote cambia la predicción) no lo está: 8 de las 14 referencias no dicen nada de los NaN |
| H3 | Toda la guía | Un adaptador nuevo obliga a tocar hasta ocho listas. Ya se han quedado atrás: la lista de `model_id` del código tiene 13 de 14 (falta Moirai) |
| H4 | "How it works" | Describe `supports_nan_in_series=False` en tres sitios, y ningún adaptador lo usa. Dice que un backend rechaza los NaN, e "In short" que todos los aceptan: lo primero es del regresor de Nori, y su adaptador ya quita esas filas |
| H5 | Enlaces | Ninguno al catálogo ni al benchmark |
| H6 | Nombres | "TFC-T0", "Synthefy Nori" y "Moirai-2"; en el catálogo, "T0", "Nori" y "Moirai 2.0". Tres títulos distintos para la página (H1, menú y buscador), y el del menú ocupa tres líneas |
| H7 | Código | Datos con `read_csv` a una URL de `main` en vez de `fetch_dataset` (`demo_multi_series` y `demo_multi_series_exog` existen). `context_length=500` no hace nada: la serie más larga tiene 366 observaciones (mismo resultado sin él). El repr guardado es anterior a la línea `Past-only exogenous` |
| H8 | Predicción | Dice que las exógenas futuras de `id_1002` están vacías porque la serie terminó. Es falso: llegan hasta diciembre. Se pierden al partir todas las series por la misma fecha, y sus predicciones cambian hasta un 3,4 % |
| H9 | Backtesting | Dice que un fold en el que no se puede predecir ninguna serie avisa siempre. Solo avisa si la serie tiene valores en el test y ninguno en su contexto. Tampoco explica `n_evaluated` |

**Cuánto pesa H1.** Mismo backtesting de la guía, con `autogluon/chronos-2-small` en CPU
(Python 3.14.3, pandas 3.1.2). MAE agregado (`pooling`), más bajo es mejor:

| Variables exógenas | MAE | Frente a la guía |
|---|--:|--:|
| Las cuatro conocidas a futuro (la guía hoy) | 295,0 | |
| Tiempo como solo pasadas (`past_only_exog`) | 305,8 | +3,7 % |
| Solo las de calendario | 299,8 | +1,6 % |
| Ninguna | 290,5 | -1,5 % |

La métrica publicada es algo optimista, y en este dataset las exógenas no mejoran el error.
Es un solo dataset de cinco series: sirve para corregir el ejemplo, no para concluir nada
sobre las exógenas (para eso está el benchmark).

**Fuera de skforecast.** Dos búsquedas el 2026-12-15 no encontraron ningún tutorial que junte
longitudes distintas, covariables por serie y NaN. Es poca evidencia, pero apunta a que el
tema merece página propia. Qué busca la gente sigue sin comprobar (sección 9).

**Segunda vuelta a la estructura (2026-12-15).** La primera propuesta era un recorte que
conservaba el orden. Al releer la guía entera, el problema de fondo es el orden: cada regla
se cuenta donde toca por tema interno, no por situación, y se repite. La agrupación por
columnas exógenas aparece en seis sitios (sin contar las notas por modelo), la ventana toda
NaN en cinco, y las reglas del backtesting en dos listas seguidas, una general y otra
aplicada al ejemplo.

| Estructura | A favor | En contra |
|---|---|---|
| A. Recortar y mantener el orden | Poco trabajo | Las repeticiones vuelven a crecer |
| **B. Por situación de la serie (propuesta)** | Cada regla una vez, junto a la serie del ejemplo que la muestra; es como busca el lector y como está hecha la guía equivalente de los modelos globales | Reescribir casi todo el texto |
| C. Unirla a la guía principal | Una página menos | Alarga la guía que se acaba de adelgazar, y se pierde la URL propia |
| D. Por modelo | Útil si el modelo ya está elegido | Es el catálogo |

**Propuesta: estructura B.** El código del ejemplo se conserva, con los cambios de H1 y H7.
De unas 4.470 palabras a unas 2.000 (estimación, sin borrador):

1. Introducción de un párrafo e "In short": una línea por situación, con enlace a su apartado.
2. "Libraries and data": el código, la gráfica y la tabla de las cinco series, más lo que sí
   se exige a todas (mismo tipo de índice y misma frecuencia).
3. "Fit and predict": una sola llamada para las cinco series.
4. "What happens with each series", con tres apartados: longitudes y fechas de fin distintas
   (`id_1001`, `id_1002`, `id_1004`); valores faltantes (`id_1003`); exógenas distintas en
   cada serie (`id_1000`, `id_1003`). Cada uno: qué hace skforecast y qué hacer tú.
5. "Backtesting": el código y una sola lista de reglas, ya aplicadas a las cinco series.
6. "Using another model": qué cambia de un modelo a otro (covariables, categóricas y las tres
   formas de tratar los NaN: como faltante, interpolar o quitar la fila), sin lista de
   modelos, con enlace al catálogo y al benchmark.
7. Anexo "How skforecast prepares the data": pasos de alineación y agrupación, y tabla de
   errores y avisos. Corto y sin nombres de modelos, así que un adaptador nuevo no lo toca.

**Por qué un anexo de reglas y no de modelos.** La primera propuesta dejaba la alineación solo
en `adapters-common.md`, pero ese fichero es de la skill y no una página de la documentación:
el lector de la web perdía esas reglas. Los datos por modelo son el caso contrario: casi todos
están ya en el catálogo, y un anexo aquí sería otra lista a mantener. Los que faltan (NaN y
efecto del lote) van a su `adapter-<nombre>.md`, en un punto "Missing values" y otro "Series
in a batch", y salen solos en el catálogo.

Antes de borrar, comprobar frase a frase que no se pierde nada.

**Trabajo.** M. Hay que volver a ejecutar el notebook (unos 30 segundos en el Mac, solo
necesita Chronos-2) y regenerar los ficheros de contexto de IA. Nota de versión: la entrada
de las guías de foundation ya existe; solo se amplía.

Orden: H1 y H7 (código y ejecución), referencias de los adaptadores, texto con la estructura nueva,
títulos, y una lectura final como lector medio, como en el benchmark.

**Hecha (2026-12-16, en la rama, sin subir).** Con la estructura B y la misma URL: de 4.470 a
1.776 palabras. H8 y H9 se encontraron al escribirla. Los datos por modelo (NaN y series en un
lote) están en las 14 referencias, y de ahí salen en el catálogo; vienen de la guía anterior y
de mediciones previas, no se han vuelto a ejecutar los 14 modelos. En `adapter-timesfm3.md` se
quitó una frase que contradecía lo medido. El título del buscador no cambia: ya ocupa los 42
caracteres que caben. El fallo del formato largo está en el roadmap (BUG-07).


## 8. Decisiones abiertas

| ID | Pregunta | Propuesta |
|---|---|---|
| D1 | ¿El catálogo es una página propia o un widget dentro de la guía? | **Decidida (2026-12-11): página propia**, en "Foundation Models", con la variante (b) de la sección 4 |
| D2 | ¿Dónde viven las notas de cada adaptador para personas? | **Decidida (2026-12-11): el fichero `adapter-<nombre>.md` de la skill, mostrado tal cual**, sin bloque marcado ni texto aparte |
| D3 | ¿Con qué contexto se mide cada modelo? | **Decidida (2026-12-11):** tabla principal con el contexto por defecto de `FoundationModel(model_id)`, que es lo que obtiene un usuario, más una columna con un contexto común (2048) en los datasets de referencia |
| D4 | ¿Qué métricas? | **Decidida (2026-12-11), como estaba propuesta:** MASE relativo al naive estacional (media geométrica) con su intervalo, casos peores que el naive, una métrica probabilística con los cuantiles 0,1 a 0,9 (comunes a todos) y el tiempo |
| D5 | ¿En qué máquina y con qué frecuencia? | **Decidida (2026-12-11):** el Mac de Javier (Apple M5, 16 GB, sin GPU de NVIDIA), con el dispositivo que elige cada backend, anotado por modelo. Los tiempos se presentan como orden de magnitud de un portátil, con una nota en la página y en el script. Una sesión en la nube no mejora la comparación (sin GPU, CPU compartida). La pasada con GPU de NVIDIA queda para más adelante |
| D6 | ¿Se publican los números de los modelos con licencia restrictiva? | **Decidida (2026-12-11):** entran los 14, salvo que una licencia prohíba publicar resultados (leer antes la de TimeH2O). Los tres que piden cuenta se miden con los tokens del Mac de Javier (`TABPFN_TOKEN`, `YHAT_MODELS_TOKEN` y la sesión de Hugging Face, con las condiciones de TimeH2O aceptadas). El que no se pueda medir sale en la página como no medido, con el motivo |
| D7 | ¿Entran los modelos clásicos (naive estacional, LightGBM, AutoARIMA, AutoETS)? | **Decidida (2026-12-11): sí**, en el bloque de datasets de referencia, con los resultados del estudio del selector, sin volver a ejecutarlos |
| D8 | ¿Una página por modelo? | **Decidida (2026-12-11): no se hace.** Cada modelo tiene ya su bloque en el catálogo y su página de la API, con el nombre del modelo en el título; una tercera página repetiría el catálogo. El resultado del benchmark de cada modelo va a su bloque del catálogo. Se puede retomar si las páginas de la API no aparecen en las búsquedas por nombre de modelo |
| D9 | ¿Se fusiona esta rama con la fase 1 y T1, o espera a la fase 2? | **Decidida (2026-12-11): todo en esta rama y en una sola PR**, también T2, y todo sale con la 0.28.0. Orden en la sección 7.3 |
| D10 | ¿Qué se hace con la tabla y las notas por modelo de la guía de series heterogéneas? | **Decidida (2026-12-16).** quitarlas y llevar a cada referencia (y así al catálogo) lo que solo está ahí. Alternativas: un anexo por modelo en la guía, escrito a mano o generado con un hook. Se pierde comparar de un vistazo qué hace cada modelo con los NaN |
| D11 | ¿El ejemplo trata el tiempo como no conocido a futuro? | **Decidida (2026-12-16).** sí, con `past_only_exog`. La métrica empeora (de 295,0 a 305,8) y el texto dice por qué es la correcta |
| D12 | ¿Cuánto se cuenta de cómo funciona por dentro? | **Decidida (2026-12-16).** en el cuerpo, solo lo que cambia lo que hace el usuario; las reglas completas, en un anexo corto sin nombres de modelos. Corrige la primera propuesta, que las dejaba solo en `adapters-common.md`, que no es una página de la documentación |
| D13 | ¿Título y menú? La URL no cambia | **Decidida (2026-12-16):** menú "Series with different lengths, exogenous variables and missing values", en paralelo a la guía de los modelos globales, y H1 "Foundation models with series of different lengths, exogenous variables and missing values" |
| D14 | ¿Entra en esta PR o va después? | **Decidida (2026-12-16):** en esta PR, como el resto (D9). H1 es un error de método en una página publicada, y la rama ya toca las 14 referencias |
| D15 | ¿Qué estructura? | **Decidida (2026-12-16).** por situación de la serie (B), reescribiendo casi todo el texto y conservando el código. Alternativa: recortar y mantener el orden (A) |


## 9. Sin comprobar y límites

- **Qué busca la gente.** No he tenido acceso a Search Console ni a las estadísticas del
  sitio. La tabla de búsquedas de la sección 6 es un supuesto; conviene mirarlo antes de la
  fase 3.
- **Ocho adaptadores sin medir** (TabICL, TabPFN-TS, Nori, TS-ICL, Timestral, TimeH2O,
  ChakraTS y ci-proto), entre ellos los cuatro primeros de la tabla de la guía. Las
  conclusiones de la sección 5 sobre el orden y la fuga valen para los ocho checkpoints
  medidos.
- **Configuración del piloto.** Un contexto de 2048 para todos (no el de por defecto de cada
  modelo), sin exógenas en la tabla principal y una sola ejecución. Los tiempos son de un
  portátil con otras aplicaciones abiertas y con el dispositivo que eligió cada backend: sirven
  para el orden de magnitud, no para compararlos al segundo.
- **La prueba de fuga** compara 2022 con 2026, cuatro años en los que las series también
  cambian (las visitas a Wikipedia, por ejemplo). La referencia sintética corrige que un
  periodo sea más difícil, pero no un cambio que afecte de forma distinta a cada modelo. No
  sé qué series contiene el entrenamiento de cada modelo: la prueba mide el efecto, no la
  causa. La demanda de España, una sola serie, queda fuera del intervalo.
- **La fecha de los pesos** es la del último cambio del repositorio en Hugging Face, que
  también cambia al editar la ficha. Para la página habría que leer la fecha del fichero de
  pesos.
- **El prototipo** reutiliza el texto de la guía y no ejecuta los scripts que genera, salvo
  el de Chronos-2, que ejecuté y da los valores guardados en la guía. La versión real debe
  ejecutar cada uno en el entorno de su adaptador, como hace el selector con los suyos.
- **Licencias.** La lectura de la sección 5.5 es de un agente sobre el texto público, no un
  consejo legal, y la de TimeH2O no se pudo leer.
- **Indexación.** Que un buscador indexe mejor el contenido escrito en el HTML que el que
  pinta un script es la práctica habitual, pero no lo he medido en este sitio.
