# Forecasting jerárquico y reconciliación en skforecast: estudio

- **Fecha**: 2026-12-28; métodos, forma, nombres y declaración de la jerarquía de la primera versión acordados el 2026-12-29 (secciones 2.2, 2.3, 4.2, 5.6, 6 y 7). Revisado ese mismo día por cuatro revisores independientes; los cambios que salieron de ahí, en el anexo C.
- **Estado**: propuesta, por valorar. No se ha implementado nada en el paquete.
- **Código de skforecast leído**: rama `0.29.x`, commit `4079deedb` (versión 0.29.0 en desarrollo).
- **Experimento**: scripts y registros en [experimento/](experimento/) (copia de lo ejecutado en la sesión; ver el anexo A).

**Cómo leer las marcas.** Cada afirmación relevante lleva una de estas tres:

- **[M]** medido o ejecutado en esta sesión (números del experimento, comportamiento comprobado en el código de skforecast).
- **[F]** comprobado en una fuente que se enlaza (código de otra librería en el tag indicado, documentación, artículo). La lectura de las otras librerías y de la literatura la hicieron cuatro subagentes; no he repetido cada comprobación, salvo las que llevan además [M].
- **[E]** estimación u opinión mía, sin medida que la respalde.

**Alcance acordado con el equipo (2026-12-28).** Si la reconciliación se incorpora, será una implementación propia, sin dependencias nuevas. Las opciones (a) y (e) de la sección 4 se estudiaron y quedan descartadas; se conserva su análisis, con lo que se midió.

**Vocabulario.** En skforecast, `level` y `levels` ya significan "serie" (el identificador de una serie en los forecasters multiserie). Para no confundir, aquí "nodo" es una serie de la jerarquía (base o agregada), "serie base" es una del nivel más desagregado y "nivel de agregación" es un conjunto de nodos (por ejemplo, todas las tiendas). Notación: `n` nodos, `m` series base, `n_a = n - m` nodos agregados, `T` observaciones, `S` matriz de suma (`n x m`). "Nodo" es solo un término de este documento: la API y la documentación hablarán de "series base", "series agregadas" y "nivel de agregación" (sección 6.1).

---

## 1. Resumen y recomendación

### 1.1 Recomendación

**Incorporar la reconciliación jerárquica, pero como una pieza pequeña e independiente de los forecasters: una clase reconciliadora que actúa sobre las predicciones (post-proceso), una función para declarar la jerarquía y construir los agregados, y una guía de usuario. Sin dependencias nuevas. No construir un forecaster jerárquico ni delegar en otra librería.** Es la opción (c) de la sección 4, por fases (sección 6).

**Métodos de la primera versión** (acordados el 2026-12-29): bottom-up, OLS, WLS estructural, WLS por varianza, MinT shrink y top-down por proporciones predichas, más `non_negative`, que por defecto evita predicciones negativas en las series que nunca lo han sido. Se eligen por su uso, por lo que ofrecen las demás librerías y por su encaje en skforecast, no solo por la precisión medida aquí en dos datasets (sección 2.3).

Los motivos, con los datos que los sostienen:

1. **El núcleo es barato y no añade dependencias.** Un prototipo de unas 200 líneas con numpy y scipy (ya en el núcleo) reproduce a hierarchicalforecast 1.5.3 con una diferencia relativa máxima de 1,2e-8 en bottom-up, OLS, WLS estructural, WLS por varianza y MinT shrink [M]. El descarte de la 0.27.0 estimó un esfuerzo L; eso vale para un forecaster jerárquico, no para este núcleo, que estimo en M [E].
2. **Funciona con jerarquías grandes, también con MinT shrink.** Con la jerarquía completa de M5 (42 840 nodos), el prototipo reconcilia 28 pasos en 5,4 s (OLS, WLS) y 7,1 s (MinT shrink, sin construir la covarianza `n x n`), con un pico de 2,9 a 3,2 GB [M]. Las implementaciones densas de sktime, darts y hierarchicalforecast necesitan para ese tamaño varias matrices de 10 a 15 GB [F][E]; en una subjerarquía de 15 300 nodos, la densa de hierarchicalforecast tarda de 16 a 72 s con 7 a 9 GB, frente a 0,4 a 0,8 s y 0,5 GB [M]. Su variante dispersa es más rápida que el prototipo en WLS estructural (2,2 s), pero no tiene MinT shrink, falla en WLS por varianza con las series sin ventas de M5 y su OLS no llega a la solución exacta [M] (sección 5.5).
3. **La alternativa de "una guía con hierarchicalforecast" no resuelve el problema y se descarta.** Lo he ejecutado: acepta las predicciones de skforecast y da los mismos números [M]. A cambio el usuario escribe unas 25 líneas de adaptación, tiene que reconstruir a mano los valores ajustados in-sample (skforecast no los expone alineados), instala una extensión compilada más `qpsolvers` (LGPL-3) y `clarabel`, y sigue sin tener reconciliación dentro del backtesting, que hierarchicalforecast tampoco resuelve [F].
4. **El resultado ya encaja con las salidas actuales.** `backtesting_forecaster_multiseries` devuelve `level`, `fold`, `step`, `y_true` y `pred` en formato largo: sus 8 500 predicciones se reconcilian en 9 ms y el error por nivel de agregación sale de un `groupby` [M]. `ForecasterFoundation.predict` devuelve el mismo formato [M].

Lo que la recomendación **no** promete, y que la guía y la documentación deberían decir con claridad:

- **La reconciliación garantiza coherencia (que los niveles sumen), no más precisión.** En turismo, MinT shrink cambia el MASE medio de los niveles un -4,7 % con un LightGBM global con diferenciación, un +0,6 % con el mismo modelo sin diferenciación y un +5,8 % con un ETS por nodo; en el nivel más alto, de -13 % a +34 %. En M5 mejora el RMSSE medio un 5,2 % y empeora el del total un 9,6 % [M]. La literatura reciente tampoco da un signo fijo: con modelos globales de ML, los cambios publicados van de alrededor de un -10 % a un +12 %, según el modelo base y el método [F: R10, R11] (sección 2.2).
- **Los intervalos de predicción actuales no se pueden reconciliar tal cual.** Reconciliar muestra a muestra el `predict_bootstrapping` actual deja la cobertura del intervalo del 80 % en el total en 0,10 (anchura del 26 % de la original), porque los residuos se muestrean de forma independiente por serie [M]. La primera versión los rechaza con un error y la guía enseña a construirlos a partir de los errores de un backtesting ya reconciliado, con `ConformalIntervalCalibrator` (sección 6.6). El bootstrap conjunto (medido: conserva la cobertura de la base) queda para la fase 3.

### 1.2 Revisión del descarte de la 0.27.0

El descarte (`git show 402be62d6:dev/roadmap_0.27.0/work/lens_competitors.md`) daba tres motivos. Revisados uno a uno:

| Motivo del descarte | Qué dicen los datos hoy |
|---|---|
| Sin demanda en los issues | **Sigue siendo cierto** [M]. Búsqueda con 23 consultas cortas en issues (15 de ellas también en pull requests), abiertos y cerrados, y 8 en discusiones: una sola petición explícita, la discusión #569 (2023-10-12: "Is there a way to perform hierarchical forecasting (top down) to get sales at store level"), una mención en la #546 (2023-09-18, "hierarchy is not of immediate concern") y una de pasada en el issue #1084. Ningún issue pide reconciliación. La evidencia nueva es la del equipo, que no puedo contrastar aquí. |
| Esfuerzo L | **Depende de la opción.** L para un forecaster jerárquico (opción d). M para la clase reconciliadora y la función de jerarquía (opción c) [E], apoyado en que el prototipo son unas 200 líneas y coincide con la referencia [M]. |
| hierarchicalforecast puede consumir las predicciones de skforecast; como mucho, una guía | **Cierto, con matices** [M][F]. Funciona con pandas 3.1.1 y da los mismos números, pero pide los valores ajustados in-sample en formato largo (que skforecast no expone), no reconcilia dentro de una validación cruzada, y su versión densa no cabe en memoria con jerarquías del tamaño de M5. |

Lo que cambia la conclusión no es la demanda medible (no la hay en el repositorio), sino que el coste real del núcleo es menor de lo que se supuso y que la vía de la guía tiene más fricción de la que parecía. Descartada esa vía, la elección es entre una implementación propia y mantener el descarte.

### 1.3 Qué decide el equipo

La lista completa está en la sección 7. La forma, los nombres y la declaración de la jerarquía están acordados. La primera versión es solo post-proceso; la integración con el backtesting llega en la fase 2 (sección 6.5). La decisión abierta que condiciona el resto es si la evidencia de demanda justifica una API nueva o se mantiene el descarte.

---

## 2. Métodos

### 2.1 Tabla comparativa

La columna "Coste" resume lo que hay que construir o resolver. La columna "Fase" es la propuesta de la sección 6.

| Método | Qué problema resuelve | Datos que necesita | Coste con jerarquías grandes | Cuándo mejora a las predicciones base (literatura) | Fase |
|---|---|---|---|---|---|
| **Bottom-up** | Coherencia sumando las predicciones de las series base | Predicciones base de las series base | Un producto disperso: 0,01 s en M5 [M] | No pierde información, pero el nivel base es ruidoso o intermitente [F: R1, R2]. En turismo con ARIMA empeora al total un 22 % de RMSE [F: R3]. Con LightGBM global en M5 mejora el nivel superior [F: R11]. En este estudio: de -16 % a +104 % en el total según el modelo base (turismo) y +67 % en M5 [M] | 1 |
| **Top-down, proporciones históricas** (media de proporciones o proporción de medias; Gross y Sohl 1990) | Repartir la predicción del total | Predicción del total e historia de las series base | Trivial [M] | Fiable en niveles agregados y con conteos bajos; sesgado aunque la base no lo sea [F: R2]. Empeora los niveles medio y bajo [F: R11]. El reparto no es único en jerarquías agrupadas [F: R1]. En este estudio: de +11 % a +72 % en los niveles inferiores de turismo; en M5, de -21 % a +18 % según el nivel [M] | 2, si se pide |
| **Top-down, proporciones predichas** (Athanasopoulos et al. 2009) | Igual, con proporciones que cambian en el horizonte | Predicciones base de todos los nodos | Trivial; bucle por nivel | "Tends to work better than other top-down methods"; sigue siendo sesgado [F: R2]. Solo jerarquías estrictas | 1 |
| **Middle-out** | Bottom-up por encima de un nivel medio y top-down por debajo | Predicciones de ese nivel y proporciones | Trivial | Solo jerarquías estrictas [F: R2]. Sin evidencia cuantitativa leída | 2 |
| **OLS** (Hyndman et al. 2011) | Combinar las predicciones de todos los niveles por proyección ortogonal | Solo predicciones base y `S` | Un sistema `n_a x n_a`: 5,4 s y 2,9 GB en M5 [M] | Nunca peor que la base en pérdida cuadrática agregada [F: R1]. Ignora la escala de cada nivel [F: R2]. Turismo: de -1 % a -4 % arriba, +1,5 % en la base [F: R3]. Aquí: de -2,1 % a +2,8 % de media en turismo y -0,3 % en M5, con muchos negativos [M] | 1 |
| **WLS estructural** | Ponderar por el número de series base que agrega cada nodo | Solo predicciones base y `S` | Igual que OLS [M] | Útil sin residuos; rendimiento "surprising" porque no estima nada [F: R1]. Aquí: de -3,0 % a +8,6 % en turismo y -0,3 % en M5 [M] | 1 |
| **WLS por varianza** | Ponderar por la varianza del error de cada nodo | Un vector de varianzas: residuos in-sample a un paso por nodo (no hace falta que estén alineados) | Igual que OLS [M]. En M5 con `MinTraceSparse`: 179 a 197 s [F: R10] | Con LightGBM en M5, MASE de 1,476 a 1,321; con AutoETS, marginal [F: R10]. Aquí: de -4,2 % a +16,3 % en turismo y +9,1 % en M5 [M]. Valor por defecto de fable y de hts [F: R32, R33] | 1 |
| **MinT, covarianza muestral** | GLS con la covarianza completa de los errores | Matriz de residuos `T x n` alineada en el tiempo | Covarianza `n x n` | Mala estimación, singular si `n > T` [F: R1]. Aquí: singular (rango 51 con `T = 52`, `n = 425`); falla también en hierarchicalforecast [M] | Fuera |
| **MinT shrink** (Wickramasuriya et al. 2019) | Igual, encogiendo la covarianza hacia su diagonal | Matriz de residuos `T x n` alineada en el tiempo | Denso: covarianza `n x n` (14,7 GB en M5). Con la forma de bajo rango del prototipo, solo `n_a x n_a`: 7,1 s y 3,2 GB en M5 [M] | El mejor en turismo con ARIMA (hasta -12 % de RMSE) [F: R3]; "volatile [...] especially for short time series" [F: R1]. Aquí: de -4,7 % a +5,8 % en turismo y -5,2 % en M5 [M] | 1 |
| **ERM** (Ben Taieb y Koo 2019) | Aprender la matriz de reconciliación por regresión, sin exigir insesgadez | Predicciones de origen rodante y observados | Regresión de alta dimensión; 80,9 TiB pedidos con 14 690 series en hierarchicalforecast [F: issue #163] | Gana con modelos base mal especificados; muy malo con series cortas (CRPS 0,589 frente a 0,114 de bottom-up en Tourism) [F: R7, R13] | Fuera |
| **No negativa** (Wickramasuriya, Turlach y Hyndman 2020) | OLS y MinT dan negativos aunque la base sea positiva | Lo mismo que el método de partida | Un problema cuadrático por paso; alternativa barata: poner a cero y volver a sumar [F: R1] | Corrige el dominio, no la precisión. Aquí: OLS da 17 885 predicciones negativas de 853 720 en M5 [M] | 1 (poner a cero y volver a sumar); la exacta, si se pide |
| **Probabilística** (muestras e intervalos coherentes) | Distribuciones que sumen entre niveles | Gaussiana: la covarianza. Bootstrap: trayectorias conjuntas. PERMBU: residuos y jerarquía estricta. Conformal: calibración | Gaussiana: fórmula cerrada. Bootstrap: una proyección por muestra | La revisión de 2024 deja abierto si mejora la cobertura respecto a la base [F: R1]. Reconciliar cuantiles directamente no es correcto en general [F: R1]. Aquí: ver la sección 5.4 [M] | 3 |
| **Jerarquías temporales** (THieF, 2017) | Coherencia entre frecuencias de una misma serie (día, semana, mes) | Un modelo por frecuencia | Matrices pequeñas | Mejora en todos los niveles, más en el anual [F: R14] | 3, si se pide |
| **Cross-temporal** | Coherencia entre series y frecuencias a la vez | Todas las series en todas las frecuencias | La dimensión se multiplica | Los métodos óptimos suelen quedar por debajo de heurísticas en dos pasos [F: R1] | Fuera |
| **End-to-end** (HierE2E, HINT) | Entrenar una red con la coherencia en la pérdida | Entrenamiento conjunto | El de la red | Referencia en artículos; sin evidencia de uso en producción encontrada [F: R7, R8] | Fuera |

### 2.2 Qué se usa de verdad

**Competición M5** [F: R4, preprint del artículo]. Solo se enviaban las 30 490 series base y el resto se obtenía sumando, así que la coherencia era bottom-up por construcción. Ninguno de los cinco primeros reconcilió formalmente: el 1.º promedió modelos LightGBM que predicen series base; el 2.º ajustó las predicciones base con multiplicadores tomados de predicciones de los niveles superiores (una alineación de arriba abajo); el 3.º promedió 43 redes sobre series base. Los organizadores escriben que muchos equipos intentaron reconciliar y no lo lograron, "probably due to size of the dataset, the complexity of the underlying hierarchy, and other present limitations (non-negative forecasts and additional computational cost)". En la competición de incertidumbre, el 3.º declara que no usó reconciliación [F: R6].

**Valores por defecto de las librerías** [F]. No hay consenso:

| Librería | Método por defecto | Fuente |
|---|---|---|
| fabletools 0.8.0, `min_trace()` | `wls_var` | R32 |
| hts 6.0.3, `forecast.gts()` | combinación óptima con pesos `wls` | R33 |
| sktime 1.3.0, `ReconcilerForecaster` | `mint_shrink` | sección 3 |
| sktime 1.3.0, `Reconciler` (antigua) | `bu` | sección 3 |
| darts 0.48.1, `MinTReconciliator` | `ols` | sección 3 |
| hierarchicalforecast 1.5.3 | ninguno: `method` es obligatorio | sección 3 |
| Azure AutoML | proporciones históricas hacia abajo y suma hacia arriba | R29 |
| BigQuery ML `ARIMA_PLUS` | sin confirmar: la documentación habla de reconciliar cada serie con su agregada, sin nombrar el método | R30 |

En los 21 notebooks de ejemplo de hierarchicalforecast, los más usados son `BottomUp` (18 notebooks), `MinTrace` con `mint_shrink` (unos 12) y con `ols` (unos 10); `TopDown` aparece en 5; `mint_cov`, `emint` y ERM regularizado, en ninguno [F: recuento sobre el tag v1.5.3].

**Benchmarks publicados** [F: R7, R8]. En los cinco datasets habituales (Labour, Traffic, Tourism, Tourism-L, Wiki), MinT frente a bottom-up va de un 3 % peor (Tourism) a un 35 % mejor (Wiki) en CRPS. Esas tablas no incluyen la predicción base sin reconciliar.

**Industria** [F]. La revisión de 2024 afirma, sin referencia, uso en Amazon, IBM, H&M, Volkswagen y otros, e implementaciones en SAP, SAS y ForecastPro [R1]. bol.com usa en producción una pérdida jerárquica dentro de LightGBM, no un post-proceso, y la mide de un 5 a un 30 % mejor que MinT shrink y WLS por varianza [R12]. Zalando deja la relación jerárquica "for future work" [R28].

**Cuándo no ayuda** [F]:

- Cada elemento estimado de la matriz de pesos añade incertidumbre: explica el buen resultado de WLS estructural y la inestabilidad de MinT [R1].
- Con LightGBM local, MinT empeora el MASE medio de 1,055 a 1,100. Con los dos LightGBM globales de ese artículo, uno queda casi igual (de 0,829 a 0,825) y el otro mejora un 8 % (de 0,932 a 0,857), y un 10,5 % con bottom-up (0,834) [R11, tabla 1, preprint].
- Según el propio equipo de Nixtla, la reconciliación "redistributes error rather than consistently reducing it"; bottom-up con LightGBM empeora un nivel de 1,149 a 5,694 [R10, preprint].
- Los árboles globales predicen muy por debajo del total si no se escala cada serie [R41, preprint sin revisión]. En la misma línea, lo medido aquí: el mismo LightGBM global (ya con escalado por serie) pasa de un MASE de 2,17 a 1,35 en el total al añadir `differentiation=1` [M].

**Uso en código público** [M, 2026-12-29]. Porcentaje de repositorios de GitHub que llaman a cada método, contando cada repositorio una vez y sin forks ni copias de las propias librerías:

| Método | hierarchicalforecast (72 repositorios) | fable (49) | hts (26) |
|---|---|---|---|
| Bottom-up | 72 % | 63 % | 58 % |
| MinT shrink | 50 % | 63 % | 42 % (incluye la covarianza muestral) |
| OLS | 50 % | 55 % | 12 % |
| Top-down, cualquier variante | 46 % | 33 % | 42 % |
| WLS por varianza | 12 % | 39 % (es el valor por defecto) | 27 % |
| WLS estructural | 21 % | 16 % | 8 % |
| Middle-out | 17 % | 22 % | 19 % |
| ERM | 14 % | no lo ofrece | no lo ofrece |
| No negativa | 7 % | no la ofrece | 8 % |

En top-down, las proporciones predichas son la variante más usada: 27 repositorios de hierarchicalforecast frente a 10 con las históricas, y los 11 de hts. Son también el valor por defecto de fable [F: R2]. Las muestras son pequeñas y muchos repositorios parten de los tutoriales de cada librería, lo que infla los métodos que salen en ellos.

**Preguntas de usuarios** [M, 2026-12-29]. De 153 preguntas de Stack Overflow, Cross Validated y Data Science sobre predicción jerárquica (clasificadas por expresiones regulares, sin revisión manual), 54 mencionan MinT o la combinación óptima, 34 bottom-up, 29 top-down, 22 variables exógenas, 12 intervalos, 8 middle-out, 4 la no negatividad y 2 las jerarquías temporales. En skforecast, la única petición explícita (#569) es de top-down.

**Comparaciones publicadas con datos de retail**. Tampoco dan un ganador:

- M5 con LightGBM [F: R12, tabla 4]: toda reconciliación de predicciones base queda peor que bottom-up en el RMSE sobre todas las series. En este estudio, bottom-up es la peor (sección 5.5): depende de la calidad del modelo del nivel base.
- Un minorista portugués [F: R43]: MinT shrink mejora las predicciones base de ARIMA entre un 1,7 y un 3,7 %; WLS por varianza "performed well almost always", y WLS estructural dio "poor forecasts, especially at the lower levels of aggregation".
- Ventas de Walmart por tienda y departamento [F: R44, preprint]: top-down por proporciones históricas empeora un 62 % el RMSE del nivel de departamento.
- 3 049 productos de M5 [F: R11, tabla 1]: con LightGBM global, el mejor es bottom-up o MinT según las variables del modelo, y top-down es el peor en las dos variantes.

No encontré ninguna encuesta a empresas sobre qué método usan. De la revisión sobre cadenas de suministro [R45] solo se pudo leer el resumen.

**Lectura** [E]. Los cuatro métodos más usados son bottom-up, MinT shrink, OLS y top-down. Los productos comerciales se quedan en los clásicos (bottom-up, top-down y middle-out; sección 3). ERM, PERMBU, la optimización de scores y los métodos end-to-end están implementados en alguna librería, pero casi solo aparecen en artículos y tutoriales.

### 2.3 Cuáles cubrir primero

Acordado el 2026-12-29, a partir de tres criterios: uso (sección 2.2), presencia en otras librerías (sección 3) y encaje en skforecast (sección 4.1).

| Orden | Método | Por qué | Encaje en skforecast |
|---|---|---|---|
| 1 | Bottom-up | El más usado; referencia con la que comparar | Directo: solo las predicciones de las series base; las agregadas no hay que predecirlas |
| 1 | OLS | De los más usados; no estima nada | Directo: predicciones de todos los nodos |
| 1 | WLS estructural | Misma fórmula que OLS con otros pesos; sin residuos; buen resultado en la revisión de 2024 [F: R1] | Directo, igual que OLS |
| 1 | No negatividad (`non_negative`) | Problema real en demanda (sección 5.5); poner a cero las series base y volver a sumar es un método publicado [F: R1] | Directo. En top-down se aplica antes de repartir; en los demás, al final (sección 5.6) |
| 2 | MinT shrink | El segundo más usado y el que más mejora cuando funciona | Necesita residuos alineados en el tiempo; se obtienen de un backtesting (sección 4.1) |
| 2 | WLS por varianza | Valor por defecto de fable y de hts; "performed well almost always" en retail [F: R43] | Comparte la fórmula con OLS y los residuos con MinT shrink: casi no añade código |
| 3 | Top-down, proporciones predichas | Uso alto; es lo que pide la discusión #569; "tends to work better than other top-down methods" [F: R2] | Es otro algoritmo, sin prototipo todavía. Solo jerarquías estrictas: con una cruzada (región y motivo de viaje) el reparto no es único y debe dar un error claro. Las reglas, en la sección 6.1 |

Salvo bottom-up, todos necesitan la predicción de todos los nodos, también la del total: el total real solo se conoce en el pasado. Es lo mismo que hacen hierarchicalforecast, sktime, darts y fable [F, código].

El orden es el de las PR de la fase 1 (sección 6.3). MinT shrink va antes que top-down porque se usa algo más, sirve también para jerarquías cruzadas y ya está prototipado y contrastado.

**Después**:

- **Middle-out**: barato una vez hecho top-down.
- **Intervalos coherentes**: los mencionan 12 de las 153 preguntas de usuarios; las muestras coherentes necesitan el bootstrap conjunto (sección 5.4). Mientras tanto, intervalos por serie con la receta de la sección 6.6.
- **Top-down por proporciones históricas**, si se pide: menos usado, con otra entrada (la historia de las series) y el peor en los niveles inferiores.

WLS por varianza estaba en esta lista y pasó al bloque de MinT shrink tras la revisión. El motivo para dejarlo fuera era que quedaba por detrás de MinT shrink en los cuatro casos medidos, pero eso es con residuos in-sample. Con los de un backtesting, que son los de la fase 1, gana uno cada vez (sección 5.8).

**Fuera**: covarianza muestral sin shrinkage (singular en cuanto `n > T`), ERM, jerarquías temporales y cross-temporales (salvo demanda) y end-to-end.

---

## 3. Comparativa de librerías

Versiones leídas: **hierarchicalforecast 1.5.3** (2026-09-24), **sktime 1.3.0** (2026-11-08) y **darts 0.48.1** (2026-10-16), cada una clonada en su tag [F]. Los enlaces apuntan al fichero en ese tag; los números de línea son de esa versión.

Abreviaturas de los enlaces: HF = `https://github.com/Nixtla/hierarchicalforecast/blob/v1.5.3/hierarchicalforecast/`, SK = `https://github.com/sktime/sktime/blob/v1.3.0/sktime/`, DA = `https://github.com/unit8co/darts/blob/0.48.1/darts/`.

| | hierarchicalforecast 1.5.3 | sktime 1.3.0 | darts 0.48.1 |
|---|---|---|---|
| **Licencia** | Apache-2.0 ([LICENSE](https://github.com/Nixtla/hierarchicalforecast/blob/v1.5.3/LICENSE)) | BSD-3-Clause ([LICENSE](https://github.com/sktime/sktime/blob/v1.3.0/LICENSE)) | Apache-2.0 ([LICENSE](https://github.com/unit8co/darts/blob/0.48.1/LICENSE)) |
| **Dependencias que añade** | numpy, pandas>=2.1, scikit-learn>=1.2, matplotlib, narwhals>=2.0, `qpsolvers[clarabel]` (qpsolvers es LGPL-3), utilsforecast>=0.2.12 ([pyproject.toml](https://github.com/Nixtla/hierarchicalforecast/blob/v1.5.3/pyproject.toml#L23-L31)). Núcleo numérico en una extensión C++ compilada (pybind11, Eigen, OpenMP) desde la 1.5.0; no usa numba. Sin wheel para macOS x86_64 | Núcleo: joblib, numpy, packaging, pandas, scikit-base, scikit-learn, scipy. La parte jerárquica solo añade `cvxpy` para la variante no negativa ([_optimal.py#L266](https://github.com/sktime/sktime/blob/v1.3.0/sktime/transformations/hierarchical/reconcile/_optimal.py#L266-L271)) | Las del paquete (18, entre ellas statsmodels, xarray, shap, pyod, numba). La reconciliación solo usa numpy ([reconciliation.py](https://github.com/unit8co/darts/blob/0.48.1/darts/dataprocessing/transformers/reconciliation.py#L12-L23), 264 líneas) |
| **Métodos** | `BottomUp`, `TopDown` (proporciones predichas, media de proporciones, proporción de medias), `MiddleOut`, `MinTrace` (`ols`, `wls_struct`, `wls_var`, `mint_cov`, `mint_shrink`, `emint`), `ERM` (`closed`, `reg`, `reg_bu`), variantes dispersas `BottomUpSparse`, `TopDownSparse`, `MiddleOutSparse`, `MinTraceSparse` (solo `ols`, `wls_struct`, `wls_var`), no negatividad ([methods.py](https://github.com/Nixtla/hierarchicalforecast/blob/v1.5.3/hierarchicalforecast/methods.py)) | Dos generaciones. Antigua (2022): `Reconciler` con `bu`, `ols`, `wls_str`, `td_fcst`. Nueva (2025): `BottomUpReconciler`, `TopdownReconciler` (`td_fcst`, `td_share`), `MiddleOutReconciler`, `OptimalReconciler` (OLS, WLS estructural o una matriz propia), `NonNegativeOptimalReconciler`. `ReconcilerForecaster` añade `mint_cov`, `mint_shrink`, `wls_var` ([reconcile.py#L156](https://github.com/sktime/sktime/blob/v1.3.0/sktime/forecasting/reconcile.py#L156-L170)). Sin top-down por proporciones históricas (issue #4550) ni ERM | `BottomUpReconciliator`, `TopDownReconciliator` (proporción de medias), `MinTReconciliator` (`ols`, `wls_struct`, `wls_var`, `mint_cov`, `wls_val`). Sin `mint_shrink`, sin no negatividad (issues #1065 y #2014, abiertos desde 2022 y 2023), sin middle-out ni ERM |
| **Cómo se declara la jerarquía** | Matriz de suma `S_df` (una fila por nodo, una columna por serie base, densa o dispersa con `SMatrix`) y `tags` (`dict` de nivel a identificadores). `aggregate(df, spec)` las construye desde un DataFrame largo con columnas de atributos: `spec` es una lista de listas de columnas; los nodos se nombran uniendo valores con "/" ([utils.py#L176](https://github.com/Nixtla/hierarchicalforecast/blob/v1.5.3/hierarchicalforecast/utils.py#L176-L185)). Admite jerarquías agrupadas | `MultiIndex` de filas `(nivel_1, ..., nivel_k, tiempo)`. `Aggregator` añade los agregados con la etiqueta `__total` ([aggregate.py#L131](https://github.com/sktime/sktime/blob/v1.3.0/sktime/transformations/hierarchical/aggregate.py#L131-L153)). No se puede pasar una matriz de suma. **Solo árboles estrictos**: sin jerarquías agrupadas (la de M5 no es expresable) | Atributo `hierarchy` de `TimeSeries`: `dict` de componente a lista de padres ([timeseries.py#L3419](https://github.com/unit8co/darts/blob/0.48.1/darts/timeseries.py#L3419-L3457)). Admite jerarquías agrupadas. **Los agregados deben existir ya** como componentes: no hay función que los construya (#1135, aparcado). No se puede pasar una matriz de suma |
| **Punto del flujo** | Post-proceso puro: `HierarchicalReconciliation(reconcilers).reconcile(Y_hat_df, tags, S_df, Y_df)` ([core.py#L492](https://github.com/Nixtla/hierarchicalforecast/blob/v1.5.3/hierarchicalforecast/core.py#L492-L510)). Acepta cualquier DataFrame largo con `unique_id`, `ds` y una columna por modelo; no exige que venga de Nixtla. Devuelve una columna por modelo y reconciliador | Tres: transformador con `inverse_transform` en un pipeline (`OptimalReconciler() * forecaster`), post-proceso sobre predicciones (`Reconciler().fit_transform(preds)`) y envoltorio del forecaster (`ReconcilerForecaster`), el único que estima la covarianza de MinT; `OptimalReconciler` acepta una ya calculada | Transformador de datos aplicado a las predicciones: `MinTReconciliator(method).fit(train)`, `.transform(pred)` |
| **Residuos para MinT** | Los aporta el usuario: `Y_df` largo con `y` y los valores ajustados en una columna con el nombre del modelo ([core.py#L736](https://github.com/Nixtla/hierarchicalforecast/blob/v1.5.3/hierarchicalforecast/core.py#L736-L745)) | El envoltorio ajusta el forecaster y predice in-sample ([reconcile.py#L236](https://github.com/sktime/sktime/blob/v1.3.0/sktime/forecasting/reconcile.py#L236-L241)); falla con modelos globales de reducción (issue #6068, abierto) | Los aporta el usuario como una serie de residuos |
| **Intervalos** | Sí: `intervals_method` `normality` (por defecto), `bootstrap`, `permbu`, `conformal`; devuelve muestras coherentes con `num_samples` ([probabilistic_methods.py](https://github.com/Nixtla/hierarchicalforecast/blob/v1.5.3/hierarchicalforecast/probabilistic_methods.py)). `normality` necesita columnas `-lo-` y `-hi-` en la predicción base | No de forma válida. `ReconcilerForecaster` declara `capability:pred_int: False` ([reconcile.py#L111](https://github.com/sktime/sktime/blob/v1.3.0/sktime/forecasting/reconcile.py#L111)). En pipeline, cada cuantil se reconcilia como si fuera una predicción puntual | Si la predicción trae muestras, aplica la misma proyección a cada una; no hay método probabilístico propio (#1105, abierto desde 2022). Las predicciones por cuantiles y las conformal pierden la jerarquía |
| **Validación** | Sin soporte: `reconcile` no conoce la columna `cutoff`; hay que iterar a mano por cada origen (un mantenedor lo plantea como futuro en el issue #454). `evaluate(df, metrics, tags)` da métricas por nivel ([evaluation.py#L10](https://github.com/Nixtla/hierarchicalforecast/blob/v1.5.3/hierarchicalforecast/evaluation.py#L10-L22)) | La mejor integrada: al ser parte del estimador, `evaluate` y `ForecastingGridSearchCV` reconcilian en cada fold y el método es un hiperparámetro. Las métricas van por nodo (`multilevel="raw_values"`), no por nivel | Sin soporte: `historical_forecasts` no reconcilia; bucle manual y `backtest(historical_forecasts=...)`. Las métricas van por componente |
| **Jerarquías grandes** | Denso por defecto: `MinTrace` construye `W` (`n x n`, también en `ols`), `J` y `P` ([methods.py#L1342](https://github.com/Nixtla/hierarchicalforecast/blob/v1.5.3/hierarchicalforecast/methods.py#L1342-L1412)). `MinTraceSparse` resuelve con `bicgstab(atol=1e-5)`, sin comprobar el código de salida ([methods.py#L1691](https://github.com/Nixtla/hierarchicalforecast/blob/v1.5.3/hierarchicalforecast/methods.py#L1691-L1754)), y no tiene `mint_shrink`. Issues #425, #261, #163, #178 sobre memoria y tiempo | Todo denso, con bucles de Python y pandas; matrices replicadas por instante ([_optimal.py#L126](https://github.com/sktime/sktime/blob/v1.3.0/sktime/transformations/hierarchical/reconcile/_optimal.py#L126-L132)). Sin issues de rendimiento | Todo denso: invierte `W` (`n x n`) con `np.linalg.inv` aunque sea diagonal ([reconciliation.py#L241](https://github.com/unit8co/darts/blob/0.48.1/darts/dataprocessing/transformers/reconciliation.py#L241-L262)) |
| **Temporal** | `aggregate_temporal` y `reconcile(temporal=True)`, solo con métodos sin residuos; cross-temporal en dos pasos | No (issues #3778 y #6996, abiertos) | No |
| **Exógenas de los agregados** | El usuario elige la función de cada variable: `aggregate(..., exog_vars={"precio": "mean"})`. Si no la indica, no se agregan ([utils.py#L179](https://github.com/Nixtla/hierarchicalforecast/blob/v1.5.3/hierarchicalforecast/utils.py#L176-L199)) | `Aggregator` suma todas las columnas ([aggregate.py#L136](https://github.com/sktime/sktime/blob/v1.3.0/sktime/transformations/hierarchical/aggregate.py#L136)), y `ReconcilerForecaster` lo aplica también a `X`. Issue #7938, abierto desde 2025-03: temperaturas de 600 a 700 en el total | No agrega ni series ni covariables: lo aporta el usuario |
| **Estado** | Activo: 783 estrellas, unas 211 000 descargas al mes en PyPI (2026-12-28) | Activo, pocos mantenedores en esta parte; bugs de corrección abiertos en el camino principal (#12164, #11809) | Estable y sin evolución: ningún método nuevo desde 2023 |

**Otras librerías, en breve** [F: R39 y repositorios]:

- **fable / fabletools (R)**, 0.5.0 y 0.8.0, GPL-3, activos. Es el diseño de referencia: `aggregate_key()` declara la jerarquía y agrega cada variable con la expresión que escribe el usuario (`precio = mean(precio)`), `reconcile()` se aplica a los modelos ajustados y devuelve distribuciones reconciliadas. La versión en desarrollo sustituye `min_trace()` por `reconcile_mint()`.
- **hts (R)**, 6.0.3, GPL (>= 2): retirado en favor de fable.
- **FoReco (R)**, 1.3.1, GPL-3, activo: el más completo en temporal y cross-temporal. Dos precedentes de este diseño: acepta "in-sample residuals or validation errors" para la covarianza y ofrece poner a cero y volver a sumar (`nn = "sntz"`). **FoRecoPy**, 0.1.1, MIT: nuevo, depende de jax.
- **gluonts**, 0.17.0, Apache-2.0: **delega la reconciliación clásica en hierarchicalforecast** (`gluonts.ext.hierarchicalforecast`). Es el precedente de la opción (e).
- **scikit-hts** (0.5.12, MIT, sin publicaciones desde 2021) y **pyhts** (0.2.0, BSD-3, desde 2022): abandonadas.
- **aeon**: sin reconciliación. La versión 1.0 sustituyó el módulo de forecasting heredado de sktime por uno nuevo, y su referencia de API no incluye ninguna clase para esto [F: R51].
- **statsforecast, mlforecast, pytimetk, autogluon.timeseries**: nada propio. AutoGluon lo dice en su FAQ: "does not support features such as hierarchical forecasting".
- **bayesRecon / bayesreconpy** (LGPL >= 3 y MIT): reconciliación probabilística por condicionamiento, también para conteos.

- **ETNA** [F: R49, código de la rama `master`]: bottom-up y top-down por proporciones históricas; top-down solo admite datos no negativos.
- **Greykite**, 1.1.0, BSD-2 [F: R50, código]: `bottom_up`, `ols`, `mint_sample` (covarianza muestral) y una transformación propia.

**Qué métodos ofrece cada librería** [F]:

| Librería | Bottom-up | Top-down | Middle-out | OLS | WLS estr. | WLS var. | MinT shrink | No negativa |
|---|---|---|---|---|---|---|---|---|
| hierarchicalforecast | Sí | Sí | Sí | Sí | Sí | Sí | Sí | Sí |
| sktime | Sí | Sí | Sí | Sí | Sí | Sí | Sí | Sí |
| fable (R) | Sí | Sí | Sí | Sí | Sí | Sí | Sí | No |
| hts (R, retirada) | Sí | Sí | Sí | Sí | Sí | Sí | Sí | Sí |
| darts | Sí | Sí | No | Sí | Sí | Sí | No | No |
| ETNA | Sí | Sí | No | No | No | No | No | No |
| Greykite | Sí | No | No | Sí | No | No | No | Parcial (límite inferior en su método propio) |

**Productos comerciales** [F]: SAS Visual Forecasting (R46) y frePPLe (R48) documentan bottom-up, top-down y middle-out; Forecast Pro (R47, leído en fragmentos) usa bottom-up por defecto, ofrece top-down y pone a cero los negativos al repartir.

**Lo que enseña la comparativa** [E]:

1. Las tres librerías reconcilian como **post-proceso de las predicciones**. sktime ofrece además el envoltorio, y es su parte más frágil (issues abiertos sobre los residuos, los nodos `__total` y los modelos globales).
2. **Ninguna de las tres resuelve bien la validación**, salvo sktime, a costa del envoltorio. Reconciliar en cada fold es la pieza que más valor diferencial daría a skforecast.
3. **La declaración por columnas de atributos** (hierarchicalforecast, fable) es la única que cubre jerarquías agrupadas y además construye los agregados. Los formatos de sktime y darts dejan fuera casos habituales (M5, o agregados que el usuario no tiene).
4. **El tamaño importa**: las tres son densas por defecto. La forma dispersa de hierarchicalforecast es aproximada y no cubre MinT shrink.
5. hierarchicalforecast es la única con reconciliación probabilística real. Es también la que más dependencias arrastra.

---

## 4. Opciones para skforecast

### 4.1 Encaje: lo que hay y lo que falta

Leído en el código del commit `4079deedb`; los comportamientos marcados [M] se han ejecutado.

**Qué forecasters pueden dar las predicciones base**

| Forecaster | Sirve para dar predicciones de todos los nodos | Qué falta |
|---|---|---|
| `ForecasterRecursiveMultiSeries` | Sí, es la vía natural: un modelo global para los 425 nodos de turismo (0,7 s de ajuste) o los 42 840 de M5 (235 s de ajuste, 6,3 s para predecir 28 pasos) [M]. `predict` devuelve formato largo (`level`, `pred`) | (1) Residuos in-sample alineados en el tiempo y en la escala original (ver abajo). (2) Las series agregadas las construye el usuario. (3) Con escalas muy distintas entre niveles hace falta `transformer_series`, y con tendencia, `differentiation` [M] |
| `ForecasterDirectMultiVariate` | Mal encaje: predice **una** serie (`level`) usando las demás como predictores. Haría falta un forecaster por nodo, cada uno con las `n` series de entrada | No lo propondría como base para jerarquías [E] |
| `ForecasterStats` | Sí, un forecaster por nodo en un bucle del usuario: 425 nodos con `Ets(m=4, model="ZZZ")` en 14 a 18 s con 8 procesos [M] | No hay envoltorio "un modelo por serie" (los modelos locales de stats en multiserie están entre los descartes de la 0.27.0). Los residuos y los valores ajustados están en el estimador (`forecaster.estimators_[0].in_sample_residuals_`, `fitted_values_`), no en el forecaster: `ForecasterStats.in_sample_residuals_` es siempre `None` [M] |
| `ForecasterFoundation` | Sí: multiserie, `predict` en el mismo formato largo (`level`, `pred`) [M: leído, no ejecutado con un modelo] | No tiene residuos in-sample (zero-shot). Solo métodos sin residuos, o residuos fuera de muestra de `backtesting_foundation` |
| Un forecaster de una serie por nodo (`ForecasterRecursive`, `ForecasterDirect`) | Sí, con un bucle del usuario | Lo mismo que `ForecasterStats`: sin envoltorio; residuos sin índice |
| `ForecasterRnn` | Sin revisar | |

**Residuos para MinT y WLS por varianza**

Lo que MinT necesita es una matriz `T x n` de errores a un paso, alineada en el tiempo entre nodos y en la escala original. En `ForecasterRecursiveMultiSeries` hoy existe `in_sample_residuals_` (con `fit(store_in_sample_residuals=True)`), pero [M]:

- Es un `dict` de arrays de numpy **sin índice temporal**, uno por serie.
- Está en la **escala transformada** (después de `transformer_series` y de `differentiation`), no en la original.
- Si una serie tiene más de 10 000 residuos se guarda una muestra aleatoria con reemplazo de 10 000, que pierde el orden (`_binning_in_sample_residuals`).
- **Con `encoding=None` no hay residuos por serie**, solo la mezcla `_unknown_level`. Lo encontré al fallar el primer ajuste de M5.

Tres salidas, todas probadas [M]:

1. **Reconstruirlos con la API pública**: `create_train_X_y`, `estimator.predict(X_train)` e `inverse_transform` por serie. Son unas 12 líneas y coinciden con los residuos guardados multiplicados por la escala (diferencia máxima 1,9e-12).
2. **Usar los guardados**, multiplicados por `transformer_series_[serie].scale_`: vale si el transformador es lineal, las series tienen la misma longitud y menos de 10 000 observaciones, y `encoding` no es `None`. Es lo que usé en M5.
3. **Usar residuos fuera de muestra del backtesting**: `y_true - pred` de la salida de `backtesting_forecaster_multiseries` ya viene alineado por fecha y serie y en la escala original, para cualquier forecaster. Con 24 trimestres de calibración da prácticamente lo mismo que los residuos in-sample: -4,3 % frente a -4,2 % (WLS por varianza) y -3,8 % frente a -4,7 % (MinT shrink) en el MASE medio de turismo.

**La fase 1 usa la tercera** (acordado el 2026-12-29): no toca los forecasters y vale para cualquiera que tenga backtesting. Con forecasters de una sola serie hay que unir antes las salidas y añadir la columna `level`, que `backtesting_forecaster` no devuelve. A cambio, el usuario ejecuta ese backtesting con suficientes fechas. El DataFrame ancho de residuos se admite también, para quien los calcule por su cuenta.

WLS por varianza solo necesita una varianza por nodo, así que le sirven residuos sin alinear.

**Qué supone usar errores de backtesting** (añadido tras la revisión):

- Un backtesting con `steps=4` mezcla errores de 1 a 4 pasos, no solo de uno. Se estima así una covarianza media del horizonte, y se usa la misma para todos los pasos. Es defendible, porque es el horizonte que se quiere predecir [E], pero la guía debe pedir el **mismo `steps`** que en la predicción real.
- Los errores de un mismo fold están correlacionados: 24 fechas informan menos que 24 errores independientes.
- Con **folds solapados** (`fold_stride` menor que `steps`) hay varios errores por serie y fecha. La matriz de residuos lleva una fila por par (`fold`, fecha), no por fecha.

**Backtesting y búsquedas**

- `backtesting_forecaster_multiseries` no tiene ningún punto donde intervenir entre la predicción y la métrica: las métricas se calculan sobre las predicciones base.
- Sí devuelve lo necesario para reconciliar después: formato largo con `level`, `fold`, `step`, `y_true` y `pred`. Para los métodos sin residuos la proyección es fija, así que todos los folds se reconcilian de una vez: 9 ms para 8 500 predicciones, y las predicciones base del backtesting son idénticas a las de un bucle manual (diferencia 0,0) [M].
- Lo que **no** se puede hacer hoy sin un bucle propio: (1) MinT con residuos in-sample de cada fold, porque el forecaster ajustado en cada fold no se devuelve; (2) que las búsquedas (`grid_search_forecaster_multiseries`, `bayesian_search_forecaster_multiseries`) elijan hiperparámetros por la métrica de las predicciones reconciliadas; (3) métricas que necesitan `y_train` (MASE, RMSSE) sobre las reconciliadas, que hay que recalcular a mano.
- Métricas por nivel de agregación: hoy `metrics_levels` da una fila por serie y tres agregados (`average`, `weighted_average`, `pooling`) sobre todas. No hay agregación por grupos de series; con la salida larga es un `groupby` [M].

**Intervalos de predicción**

| Método actual | ¿Se puede reconciliar? |
|---|---|
| `predict_bootstrapping` (muestras) | La proyección se puede aplicar a cada muestra, pero **el resultado es incorrecto** con el muestreo actual: los residuos se sortean de forma independiente para cada serie (`rng.choice` por nivel en `predict_bootstrapping`), se pierde la dependencia entre series y la varianza de los agregados se hunde. Medido: cobertura del 80 % nominal en el total de 0,50 (base) a 0,10 (MinT), anchura del 26 % [M]. Con un bootstrap **conjunto** (el mismo instante para todos los nodos) la cobertura queda como la de la base y las muestras son coherentes [M] |
| Conformal (por defecto en backtesting) | No hay muestras: da un intervalo simétrico por serie. Reconciliar los extremos no es correcto [F: R1]. Sí se puede recalcular el margen con los errores de las predicciones ya reconciliadas (secciones 5.4 y 6.6) [M]. Existe un método publicado de conformal para jerarquías [F: R16], sin evaluar aquí |
| `predict_quantiles`, `predict_dist` | Se calculan a partir de las mismas muestras de bootstrapping: mismo problema |
| `ForecasterStats.predict_interval` | Intervalos analíticos por serie. La vía sería la gaussiana (covarianza reconciliada), no evaluada aquí |
| `ForecasterFoundation.predict_quantiles` | Cuantiles por serie, sin muestras conjuntas: no reconciliables de forma correcta |

**Declaración de la jerarquía con los formatos de series actuales**

skforecast acepta series en ancho (DataFrame, una columna por serie), en largo (DataFrame con `MultiIndex`) y como `dict`. Ninguno lleva información de la jerarquía. Lo que haría falta es una función que reciba las series base más sus atributos y devuelva (1) todas las series, base y agregadas, en un formato que los forecasters ya aceptan y (2) un objeto con la matriz de suma y los niveles. El formato largo es el que mejor encaja, porque los atributos suelen estar ya como columnas (en `australia_tourism`: `Region`, `State`, `Purpose`; en `m5`: `item_id`, `dept_id`, `cat_id`, `store_id`, `state_id`) [M].

Dos limitaciones [E]: series base con fechas de inicio distintas (el agregado no está definido donde falta una hija; en la primera versión será un error, sección 6.1) y variables exógenas de los nodos agregados. Las exógenas hacen falta al entrenar y al predecir, no al reconciliar, y solo si son propias de cada serie: las comunes (calendario) valen para todas. No hay una regla general para agregarlas (sección 6.7).

Si a un nodo agregado le faltan las exógenas, `ForecasterRecursiveMultiSeries` avisa (`MissingExogWarning`) y las rellena con NaN: funciona con un estimador que admita NaN (`HistGradientBoostingRegressor`) y falla al entrenar con uno que no (`LinearRegression`) [M].

**Dependencias**

El núcleo de skforecast es numpy, pandas, scikit-learn, scipy, optuna, joblib, numba, tqdm y rich. Lo que añade cada opción:

| Opción | Dependencias nuevas |
|---|---|
| (a) guía con hierarchicalforecast | Ninguna en skforecast. El usuario instala hierarchicalforecast, utilsforecast, qpsolvers (LGPL-3), clarabel y la extensión compilada |
| (b), (c), (d) implementación propia | **Ninguna**: numpy y `scipy.sparse` bastan para los métodos de la fase 1: lo están en el prototipo [M] todos menos top-down por proporciones predichas, que son sumas y divisiones [E]. La no negatividad exacta se puede hacer con `scipy.optimize` (`lsq_linear` o `nnls`), sin solver externo [E]; darts sigue esa vía en su PR #3403 [F] |
| (e) dependencia opcional | Un extra `skforecast[hierarchical]` con todo lo de (a) |

### 4.2 Las opciones, con boceto de API

Los nombres y argumentos de `aggregate_series` y de la clase de la opción (c) son los acordados el 2026-12-29; los del resto de bocetos son provisionales. Todos parten de los mismos datos:

```python
from skforecast.datasets import fetch_dataset
data = fetch_dataset("australia_tourism").reset_index()
# largo: date_time, Region, State, Purpose, Trips
```

#### (a) Solo una guía de usuario con hierarchicalforecast

**Descartada** por los costes que se listan al final de este apartado. Se conserva el análisis.

Sin código nuevo en el paquete: una guía de usuario que enseñe a pasar las predicciones de skforecast a esa librería. El flujo se ejecutó en el experimento con la jerarquía de turismo y da el mismo resultado que el prototipo (sección 5.3) [M]. Para los métodos que usan residuos (`wls_var`, `mint_shrink`) pide además los valores ajustados in-sample, que skforecast no devuelve: hay que reconstruirlos con `create_train_X_y`, `estimator.predict` e `inverse_transform`.

- **Ventajas**: coste mínimo (S); cero mantenimiento de álgebra; acceso inmediato a todo el catálogo de hierarchicalforecast, incluida la reconciliación probabilística; sirve para medir el interés (visitas a la guía) antes de comprometer una API.
- **Costes**: unas 25 líneas de adaptación entre formatos; los valores ajustados in-sample son un obstáculo real; sin reconciliación dentro del backtesting; el usuario asume dependencias con extensión compilada y una LGPL; con jerarquías grandes hay que saber elegir las variantes dispersas; la guía depende de la API de un tercero que ha cambiado (retirada de `HierarchicalEvaluation`, paso de numba a C++, `OptimalCombination` deprecada) [F].

#### (b) Una función de post-proceso sobre las predicciones

```python
from skforecast.reconciliation import aggregate_series, reconcile_predictions

series, hierarchy = aggregate_series(
    data               = data,                   # largo, con los atributos como columnas
    freq               = "QS",
    series_id          = ["State", "Region", "Purpose"],   # identifica cada serie base
    index              = "date_time",
    values             = "Trips",
    aggregation_levels = [["State"], ["Purpose"], ["State", "Region"],
                          ["State", "Purpose"]],           # el total se añade solo
)
# series: dict con las 425 series, listo para el forecaster
# hierarchy: objeto con la matriz de suma (dispersa), los nodos y los niveles

forecaster.fit(series=series)
predictions = forecaster.predict(steps=4)                         # level, pred
predictions = reconcile_predictions(
    predictions, hierarchy=hierarchy, method="wls_struct"
)                                                                 # level, pred (coherentes)

# Con residuos: un DataFrame ancho (fechas x nodos) o la salida de un backtesting
predictions = reconcile_predictions(
    predictions, hierarchy=hierarchy, method="mint_shrink", residuals=backtest_predictions
)
```

- **Ventajas**: la API más pequeña posible; sin estado; vale para cualquier forecaster, para la salida del backtesting y para `ForecasterFoundation`.
- **Costes**: recalcula los pesos en cada llamada (con MinT es lo caro); una sola función acumula argumentos según se añadan métodos (`residuals`, `non_negative`, parámetros del shrinkage); no hay objeto que guardar o pasar a otras funciones (por ejemplo, al backtesting en una fase posterior).

#### (c) Una clase reconciliadora con `fit` y `transform`, aparte de los forecasters

```python
from skforecast.reconciliation import aggregate_series, HierarchicalReconciler

series, hierarchy = aggregate_series(data=data, ...)       # como en (b)

forecaster.fit(series=series)
predictions = forecaster.predict(steps=4)

reconciler = HierarchicalReconciler(method="wls_struct")    # non_negative="auto"
reconciler.fit(hierarchy=hierarchy)                        # calcula los pesos una vez
# wls_var y mint_shrink piden además `residuals`: salida de backtesting (y_true, pred) o
# DataFrame ancho (fechas x nodos). Con ellos, no evaluar en esos folds (sección 6.5)

predictions_rec = reconciler.transform(predictions)        # mismo formato que la entrada

# El mismo objeto sirve para lo que tenga columnas level y pred:
metrics, backtest_predictions = backtesting_forecaster_multiseries(forecaster, series, cv, metric)
backtest_rec = reconciler.transform(backtest_predictions)           # todos los folds
# Error por nivel de agregación (nombre propuesto, sección 7)
errors = hierarchy.calculate_metrics(backtest_rec, metric="mean_absolute_error")
```

- **Ventajas**: separa lo caro (estimar los pesos) de lo barato (proyectar); el objeto ajustado se reutiliza en predicciones, folds y muestras; es el patrón de scikit-learn y el de `ConformalIntervalCalibrator` en `skforecast.preprocessing`; se puede pasar más adelante a `backtesting_forecaster_multiseries(..., reconciler=reconciler)` sin cambiar su API; vale para cualquier forecaster.
- **Costes**: algo más de superficie que (b) (clase, atributos ajustados, `__repr__`, guardado); el usuario sigue haciendo dos pasos (predecir y reconciliar); hasta la fase 2, los residuos in-sample alineados los prepara el usuario o salen del backtesting.

#### (d) Un forecaster o envoltorio jerárquico

```python
from skforecast.reconciliation import ForecasterHierarchical

forecaster = ForecasterHierarchical(
    forecaster = ForecasterRecursiveMultiSeries(estimator=LGBMRegressor(), lags=8),
    aggregation_levels = [["State"], ["Purpose"], ["State", "Region"], ...],
    method     = "mint_shrink",
)
forecaster.fit(data=data, values="Trips")       # construye agregados, ajusta, guarda residuos
predictions = forecaster.predict(steps=4)       # ya coherentes
metrics, preds = backtesting_forecaster_multiseries(forecaster=forecaster, ...)
```

- **Ventajas**: la experiencia más simple para el usuario; reconcilia en cada fold y en las búsquedas sin tocar nada más; los residuos se resuelven por dentro.
- **Costes**: esfuerzo L. Hay que replicar o delegar toda la interfaz de un forecaster (`predict_interval`, `predict_bootstrapping`, `set_params`, `create_train_X_y`, guardado y carga, `__repr__`), registrarlo en las funciones de `model_selection`, que deciden por el nombre del tipo, y decidir qué forecasters puede envolver. Cada método probabilístico del forecaster interno tendría que definirse de nuevo (ver 4.1). Es la parte que más problemas da en sktime (issues #6068, #4750, #11809) [F]. Y obliga a la jerarquía a pasar por una sola forma de entrenar, cuando el usuario puede querer un modelo por nivel o una mezcla de forecasters.

#### (e) Una dependencia opcional que delega en hierarchicalforecast

**Descartada**: añade dependencias y acoplamiento para ahorrar unas 200 líneas de álgebra. Se conserva el análisis.

```python
# pip install skforecast[hierarchical]
from skforecast.reconciliation import HierarchicalReconciler

reconciler = HierarchicalReconciler(method="mint_shrink", backend="hierarchicalforecast")
reconciler.fit(hierarchy=hierarchy, residuals=residuals)
predictions_rec = reconciler.transform(predictions)   # por dentro: renombrar, reconcile, deshacer
```

- **Ventajas**: sin álgebra que mantener; todo el catálogo de la otra librería; hay precedente (gluonts) [F].
- **Costes**: skforecast mantiene igualmente la API, los adaptadores de formato, los tests y la guía, y se acopla a una API ajena con cambios recientes; el álgebra que se ahorra son unas 200 líneas [M]; hereda el límite de memoria de la versión densa y la aproximación de la dispersa; sigue sin resolver los residuos ni el backtesting, que son el trabajo real.

#### (f) Opción añadida: (c) más dos ganchos en el núcleo

Es (c) con dos cambios pequeños fuera del módulo nuevo, en una segunda fase:

```python
# 1. Reconciliar dentro del backtesting: las métricas y las búsquedas ven lo reconciliado
metrics, preds = backtesting_forecaster_multiseries(
    forecaster=forecaster, series=series, cv=cv, metric="mean_absolute_error",
    reconciler=HierarchicalReconciler(method="wls_struct").fit(hierarchy=hierarchy),
)
# metrics: una fila por nodo, más una fila por nivel de agregación

# 2. Residuos in-sample alineados, en la escala original, desde el forecaster
residuals = forecaster.get_in_sample_residuals(series=series)    # DataFrame fechas x series
```

Consigue casi todo lo que aporta (d) (reconciliar en cada fold, métricas por nivel, búsquedas sobre lo reconciliado) sin crear un tipo de forecaster. El segundo gancho es útil también fuera de las jerarquías (diagnóstico de residuos, que hoy no tienen índice).

### 4.3 Comparación

| | (a) guía | (b) función | (c) clase | (d) envoltorio | (e) delegar | (f) clase + ganchos |
|---|---|---|---|---|---|---|
| Esfuerzo [E] | S | M | M | L | M | M, y una L |
| Dependencias nuevas | 0 (el usuario, 4) | 0 | 0 | 0 | extra con 4 | 0 |
| Cualquier forecaster | Sí | Sí | Sí | Solo los envueltos | Sí | Sí |
| Jerarquías tipo M5 | Solo variantes dispersas | Sí [M] | Sí [M] | Sí | Solo dispersas | Sí |
| Reconciliar en cada fold | Bucle manual | Después del backtesting, sin MinT por fold | Igual que (b) | Sí | Bucle manual | Sí |
| Búsquedas sobre lo reconciliado | No | No | No | Sí | No | Sí |
| Intervalos coherentes | Sí (los de la otra librería) | No | Fase 3 | Hay que definirlos | Sí | Fase 3 |
| Superficie de API que mantener | Ninguna | 2 funciones | 1 función, 1 clase, 1 objeto | 1 forecaster completo | 1 clase y adaptadores | (c) más 2 argumentos |
| Riesgo principal | Fricción; API ajena | Se queda corta pronto | Usuario en dos pasos | Coste y fragilidad | Acoplamiento | Tocar el backtesting |
| Estado | Descartada | Posible | Recomendada | Descartada para la primera versión | Descartada | Segunda fase de (c) |

---

## 5. Resultados del experimento

### 5.1 Montaje

- **Máquina**: Intel Core Ultra 9 185H (16 núcleos, 22 hilos), 68 GB de RAM, Windows 11, conectada a la corriente.
- **Versiones** [M]: Python 3.13.18, skforecast 0.29.0 (commit `4079deedb`), numpy 2.5.5, pandas 3.1.1, scikit-learn 1.9.1, scipy 1.18.1, numba 0.68.0, lightgbm 4.7.0, hierarchicalforecast 1.5.3, utilsforecast 0.2.17, qpsolvers 4.14.0, clarabel 0.11.1, narwhals 2.28.0.
- **Prototipo**: [experimento/hrec.py](experimento/hrec.py), solo numpy y scipy. Usa la forma con restricciones, `y_rec = y - W C' (C W C')^-1 C y` con `C = [I, -A]`, que solo resuelve un sistema `n_a x n_a`. Para MinT shrink en jerarquías grandes tiene una variante que no construye la covarianza `n x n`: aprovecha que es diagonal más una matriz de rango `T`, y calcula la intensidad del shrinkage con matrices `T x T`.
- **Datos**: `australia_tourism` (80 trimestres, 304 series base, 425 nodos en 6 niveles: total, 8 estados, 4 motivos, 76 regiones, 32 estado por motivo, 304 región por motivo; jerarquía agrupada) y `m5` (1 969 días, 30 490 series base, 42 840 nodos en los 12 niveles de la competición).

### 5.2 Turismo: error por nivel frente a las predicciones base

Cinco orígenes (entrenamiento con 60, 64, 68, 72 y 76 trimestres), horizonte de 4 trimestres. MASE con la escala del naive estacional (periodo 4) en el entrenamiento de cada origen, media de las series de cada nivel y de los cinco orígenes. Tres modelos base, todos con skforecast:

- **LGBM global**: `ForecasterRecursiveMultiSeries`, `LGBMRegressor(n_estimators=200, learning_rate=0.05)`, 8 lags, `encoding="ordinal"`, `transformer_series=StandardScaler()`. Sin ajuste de hiperparámetros.
- **LGBM global con diferenciación**: el mismo con `differentiation=1`.
- **ETS por nodo**: `ForecasterStats(Ets(m=4, model="ZZZ"))`, un modelo por nodo.

Residuos in-sample a un paso de cada origen para WLS por varianza y MinT shrink. Top-down con la media de proporciones históricas.

**LGBM global con diferenciación** (MASE; entre paréntesis, cambio frente a la base) [M]

| Nivel | Base | Bottom-up | Top-down | OLS | WLS estr. | WLS var. | MinT shrink |
|---|---|---|---|---|---|---|---|
| Total | 1,345 | 1,129 (-16,1 %) | 1,345 (0,0 %) | 1,312 (-2,5 %) | 1,202 (-10,7 %) | 1,170 (-13,0 %) | 1,169 (-13,1 %) |
| Estado | 1,181 | 1,155 (-2,2 %) | 1,671 (+41,5 %) | 1,212 (+2,6 %) | 1,152 (-2,5 %) | 1,149 (-2,8 %) | 1,139 (-3,6 %) |
| Motivo | 1,146 | 1,088 (-5,1 %) | 1,973 (+72,2 %) | 1,175 (+2,5 %) | 1,126 (-1,8 %) | 1,109 (-3,3 %) | 1,103 (-3,7 %) |
| Región | 1,006 | 0,994 (-1,2 %) | 1,294 (+28,6 %) | 1,027 (+2,1 %) | 0,991 (-1,5 %) | 0,986 (-2,0 %) | 0,979 (-2,7 %) |
| Estado x motivo | 1,060 | 1,062 (+0,2 %) | 1,486 (+40,2 %) | 1,142 (+7,7 %) | 1,064 (+0,4 %) | 1,048 (-1,1 %) | 1,045 (-1,4 %) |
| Región x motivo (base) | 0,947 | 0,947 (0,0 %) | 1,052 (+11,2 %) | 1,004 (+6,1 %) | 0,953 (+0,6 %) | 0,942 (-0,5 %) | 0,939 (-0,8 %) |
| **Media de niveles** | **1,114** | 1,063 (-4,6 %) | 1,470 (+32,0 %) | 1,145 (+2,8 %) | 1,081 (-3,0 %) | 1,067 (-4,2 %) | **1,062 (-4,7 %)** |

**LGBM global sin diferenciación** [M]

| Nivel | Base | Bottom-up | Top-down | OLS | WLS estr. | WLS var. | MinT shrink |
|---|---|---|---|---|---|---|---|
| Total | 2,174 | +14,5 % | 0,0 % | +0,4 % | +6,4 % | +9,5 % | +5,7 % |
| Estado | 1,595 | +4,6 % | +18,0 % | -3,2 % | -0,8 % | +1,9 % | -0,9 % |
| Motivo | 1,830 | +9,0 % | +22,6 % | -1,0 % | +0,8 % | +3,5 % | 0,0 % |
| Región | 1,110 | 0,0 % | +20,6 % | -0,3 % | -2,0 % | -1,3 % | -2,6 % |
| Estado x motivo | 1,289 | +2,6 % | +21,8 % | +3,4 % | -1,2 % | +0,3 % | -1,6 % |
| Región x motivo (base) | 0,958 | 0,0 % | +11,0 % | +5,8 % | +0,7 % | -0,3 % | -0,7 % |
| **Media de niveles** | **1,493** | +6,6 % | +14,7 % | +0,4 % | +1,2 % | +3,2 % | +0,6 % |

**ETS por nodo** [M]

| Nivel | Base | Bottom-up | Top-down | OLS | WLS estr. | WLS var. | MinT shrink |
|---|---|---|---|---|---|---|---|
| Total | 1,183 | +103,9 % | 0,0 % | +4,6 % | +40,0 % | +58,6 % | +34,0 % |
| Estado | 1,224 | +29,2 % | +35,9 % | -9,6 % | +3,7 % | +11,7 % | +0,7 % |
| Motivo | 1,146 | +58,4 % | +68,0 % | -2,6 % | +11,9 % | +24,4 % | +10,1 % |
| Región | 1,024 | +3,4 % | +26,7 % | -7,8 % | -6,9 % | -3,1 % | -7,4 % |
| Estado x motivo | 1,082 | +11,5 % | +37,5 % | -1,9 % | -2,0 % | +0,8 % | -3,5 % |
| Región x motivo (base) | 0,931 | 0,0 % | +13,2 % | +5,8 % | +0,8 % | -1,8 % | -3,3 % |
| **Media de niveles** | **1,098** | +36,6 % | +30,7 % | -2,1 % | +8,6 % | +16,3 % | +5,8 % |

Con RMSSE las conclusiones son las mismas: MinT shrink cambia la media de niveles un -5,4 % (LGBM con diferenciación), un -0,8 % (LGBM sin ella) y un +4,1 % (ETS). Las tablas completas están en los registros.

Tiempo de reconciliar un origen (425 nodos, 4 pasos; mediana de los cinco orígenes): prototipo, de 0,1 a 1,2 ms en los métodos sin covarianza y de 21 a 31 ms en MinT shrink; hierarchicalforecast (densa), de 0,3 a 0,5 ms en bottom-up, de 31 a 99 ms en OLS y WLS y de 65 a 72 ms en MinT shrink [M].

**Lectura** [M], salvo donde se indica:

1. **No hay un método que gane siempre.** El mejor es MinT shrink con el LGBM diferenciado (-4,7 %), OLS con ETS (-2,1 %) y ninguno con el LGBM sin diferenciar (todos entre +0,4 % y +14,7 %).
2. **El signo es estable entre orígenes dentro de cada modelo, pero cambia entre modelos.** MinT shrink mejora la media de niveles en 5 de 5 orígenes con el LGBM diferenciado y la empeora en 5 de 5 con ETS.
3. **Los niveles bajos casi siempre mejoran un poco con MinT (de -0,7 % a -7,4 %); el riesgo está arriba.** En el total, el efecto va de -13 % a +34 %. Con ETS, la suma de las series base predice mal el total (bottom-up +104 %): en los últimos años de la muestra hay una tendencia que los modelos de las series base, más ruidosas, no recogen y el del total sí; la reconciliación arrastra el total hacia esa suma [E para la causa].
4. **Top-down por proporciones históricas es el peor en los niveles inferiores** en los tres casos (de +11 % a +72 %).
5. **Mejorar el modelo base importa más que reconciliar.** Añadir `differentiation=1` baja el MASE medio de 1,493 a 1,114 (-25 %); la mejor reconciliación sobre cualquiera de los dos, menos de un 5 %.
6. **Negativos.** De 6 080 predicciones de series base, quedan por debajo de cero: con el LGBM diferenciado, 193 (OLS), 42 (WLS estructural), 3 (MinT shrink), 1 (WLS por varianza y bottom-up, que hereda una base negativa); con ETS, entre 22 y 52 según el método (37 ya en la base).
7. **Covarianza.** Con 51 a 68 residuos y 425 nodos, la intensidad del shrinkage sale entre 0,63 y 0,77, y la covarianza muestral es singular (`mint_cov` falla en el prototipo y en hierarchicalforecast).

Es un dataset, cinco orígenes y modelos sin ajustar: sirve para ver que el efecto depende del modelo base, no para ordenar los métodos.

### 5.3 Coincidencia numérica con hierarchicalforecast

Mismas entradas (predicciones base, matriz de suma, valores observados y ajustados in-sample) al prototipo y a `BottomUp`, `MinTrace(method=...)` de hierarchicalforecast 1.5.3; máximo sobre los cinco orígenes y los tres modelos base [M]:

| Método | Diferencia absoluta máxima | Diferencia relativa máxima |
|---|---|---|
| Bottom-up | 3,3e-11 | 1,3e-15 |
| OLS | 1,8e-11 | 1,2e-11 |
| WLS estructural | 2,5e-11 | 2,8e-12 |
| WLS por varianza | 2,2e-11 | 3,1e-14 |
| MinT shrink | 1,7e-8 | 1,2e-8 |

Los valores reconciliados llegan a unos 30 000, así que 1,7e-8 es precisión de máquina tras resolver el sistema. Por la API pública (`HierarchicalReconciliation.reconcile` con DataFrames largos) el resultado es el mismo (diferencia máxima 4,5e-9) [M].

No comparado: top-down. `TopDown(method="average_proportions")` lanza `ValueError: Top-down reconciliation requires strictly hierarchical structures` con la jerarquía agrupada de turismo [M].

Todo lo anterior resta la media a los residuos de MinT shrink, como hierarchicalforecast. skforecast hará lo mismo (decisión 12, sección 5.8).

Detalles que hay que respetar para coincidir [M][F]: `wls_var` usa la media de los residuos al cuadrado sin centrar, más 2e-8; `mint_shrink` usa covarianza con `ddof=1`, estandariza con la desviación más 2e-8 y aplica el shrinkage a la matriz de correlaciones (Schäfer y Strimmer); `MinTraceSparse(method="wls_var")` usa otra definición (`nanvar` con `ddof=1`) y no coincide con la versión densa de la misma librería.

### 5.4 Integración con backtesting e intervalos (turismo, LGBM con diferenciación)

**Backtesting** [M]. `backtesting_forecaster_multiseries` con `TimeSeriesFold(steps=4, initial_train_size=60, refit=True)` tarda 4,1 s (5 folds, 425 series) y sus predicciones base son idénticas a las del bucle manual. Reconciliar las 8 500 predicciones de la salida con WLS estructural tarda 9 ms. Error absoluto medio por nivel calculado desde esa salida:

| Nivel | MAE base | MAE reconciliado | Cambio |
|---|---|---|---|
| Total | 1 169,9 | 1 046,5 | -10,6 % |
| Estado | 191,4 | 180,5 | -5,7 % |
| Motivo | 329,2 | 321,6 | -2,3 % |
| Región | 35,6 | 35,1 | -1,4 % |
| Estado x motivo | 63,7 | 62,7 | -1,5 % |
| Región x motivo (base) | 14,4 | 14,4 | -0,1 % |

**Residuos fuera de muestra** [M]. Pesos estimados con los residuos `y_true - pred` de un backtesting de calibración sobre los 24 trimestres anteriores a cada origen (de 4,6 a 6,6 s por origen), frente a los residuos in-sample. MASE, cambio frente a la base:

| | WLS var., in-sample | WLS var., fuera de muestra | MinT shrink, in-sample | MinT shrink, fuera de muestra |
|---|---|---|---|---|
| Total | -13,0 % | -13,2 % | -13,1 % | -11,8 % |
| Media de niveles | -4,2 % | -4,3 % | -4,7 % | -3,8 % |

**Residuos de los mismos folds que se evalúan** [M]. Es el error fácil de cometer en la fase 1: hacer un backtesting, estimar con él los pesos de MinT shrink y medir el error en esos mismos folds. Cambio del MASE medio de los niveles frente a la base, con los cinco orígenes de la sección 5.2 (20 fechas de residuos):

| Residuos usados | LGBM con diferenciación | LGBM sin diferenciación | ETS por nodo |
|---|---|---|---|
| Los cinco folds, incluido el evaluado | -10,1 % | +0,7 % | +12,3 % |
| Los otros cuatro folds | -4,4 % | +2,5 % | +14,3 % |
| In-sample de cada origen (sección 5.2) | -4,7 % | +0,6 % | +5,8 % |

Incluir el fold evaluado mejora el resultado entre 1,8 y 5,7 puntos que no son reales. La segunda fila solo sirve para aislar el efecto: usa folds posteriores al evaluado y cuatro fechas menos por estimación. En el nivel total la diferencia es menor y no siempre favorece a la primera fila. Con más fechas de residuos el efecto debería ser menor [E]; no se ha medido. Script: `exp_same_folds.py`.

**Intervalos** [M]. Intervalo del 80 % (cuantiles 0,1 y 0,9), 500 muestras, cobertura empírica sobre los cinco orígenes. "Independiente" es `predict_bootstrapping` tal como está (residuos in-sample, sin bins). "Conjunto" es un bootstrap hecho en el experimento: para cada muestra y paso se sortea un instante y se suma a la predicción puntual el residuo de **todos** los nodos en ese instante.

| Nivel | Base, independiente | MinT shrink sobre independiente | Base, conjunto | Bottom-up sobre conjunto | MinT shrink sobre conjunto |
|---|---|---|---|---|---|
| Total | 0,50 | **0,10** | 0,50 | 0,70 | 0,55 |
| Estado | 0,69 | 0,34 | 0,65 | 0,68 | 0,62 |
| Motivo | 0,71 | 0,38 | 0,68 | 0,73 | 0,64 |
| Región | 0,73 | 0,58 | 0,69 | 0,71 | 0,68 |
| Estado x motivo | 0,70 | 0,49 | 0,68 | 0,68 | 0,67 |
| Región x motivo (base) | 0,75 | 0,71 | 0,71 | 0,71 | 0,69 |

Anchura del intervalo reconciliado con MinT respecto a la base: con muestras independientes, del 26 % (total) al 89 % (base); con muestras conjuntas, del 89 % al 95 %.

Lectura: (1) reconciliar las muestras actuales da intervalos coherentes pero demasiado estrechos arriba; no debe ofrecerse así. (2) Con muestras conjuntas, la reconciliación conserva la cobertura de la base, ni la mejora ni la estropea, en línea con la cuestión abierta de la literatura [F: R1]. (3) Todas las coberturas quedan por debajo del 0,80 nominal, también las de la base: es el efecto conocido de usar residuos in-sample de un modelo de boosting, ajeno a la reconciliación. El total solo tiene 20 puntos (5 orígenes por 4 pasos), así que sus cifras son ruidosas.

**Intervalos conformal sobre las predicciones reconciliadas** [M]. En cada origen se reconcilia la salida de un backtesting sobre los 24 trimestres anteriores, se mide el error absoluto de cada serie y se toma como margen el valor que cubre el 80 % (el error número `ceil((n + 1) * 0,8)`, de menor a mayor). Cobertura empírica en los 4 trimestres siguientes, cinco orígenes:

| Nivel | Base | Bottom-up | OLS | WLS estr. | WLS estr., `ConformalIntervalCalibrator` | MinT shrink, mismas fechas | MinT shrink, fechas separadas |
|---|---|---|---|---|---|---|---|
| Total | 0,70 | 0,80 | 0,70 | 0,65 | 0,65 | 0,65 | 0,80 |
| Estado | 0,73 | 0,78 | 0,75 | 0,74 | 0,71 | 0,68 | 0,81 |
| Motivo | 0,74 | 0,80 | 0,70 | 0,75 | 0,71 | 0,71 | 0,81 |
| Región | 0,77 | 0,78 | 0,77 | 0,76 | 0,75 | 0,72 | 0,82 |
| Estado x motivo | 0,74 | 0,76 | 0,74 | 0,75 | 0,72 | 0,72 | 0,81 |
| Región x motivo (base) | 0,77 | 0,77 | 0,76 | 0,76 | 0,74 | 0,72 | 0,83 |

Lectura: (1) con bottom-up, OLS y WLS estructural la cobertura queda cerca de la de la base en todos los niveles, sin el hundimiento del total que da reconciliar las muestras independientes; en el total son 20 puntos, así que cada uno mueve la cifra 0,05. (2) Casi todas quedan algo por debajo de 0,80, también la base. (3) `ConformalIntervalCalibrator` usa el cuantil 0,8 sin la corrección por muestra finita, y con 24 fechas cubre hasta 0,04 menos. (4) Con MinT shrink, usar las mismas fechas para los pesos y para el margen estrecha el intervalo (anchura del 77 % al 94 % de la base). Separarlas (12 y 12) lo lleva a 0,80 a 0,83, con intervalos entre un 13 % y un 25 % más anchos que los de la base; con 12 fechas el margen es el segundo error más grande. (5) Esa cobertura de 0,80 a 0,83 se midió con la corrección por muestra finita: con `ConformalIntervalCalibrator(nominal_coverage=0.8)` y las mismas 12 fechas baja a entre 0,67 y 0,80. La receta de la sección 6.6 lleva ya la corrección (sección 5.8). Es un solo dataset y un solo modelo. Script: `exp_conformal.py`.

### 5.5 M5: jerarquía grande

**Predicciones base** [M]. Un `ForecasterRecursiveMultiSeries` para los 42 840 nodos: `LGBMRegressor(n_estimators=300, num_leaves=63)`, 10 lags, medias móviles de 7 y 28 días, `encoding="ordinal"`, `StandardScaler` por serie, últimos 400 días de entrenamiento (hasta `d_1913`), 28 pasos (el periodo de validación de la competición). Ajuste: 235 s. Predicción: 6,3 s. Sin precios, calendario ni ajuste de hiperparámetros: no es un modelo competitivo de M5, solo una base realista para medir.

**Tiempo y memoria de reconciliar 28 pasos** [M]. Cada medida en un proceso propio, sin nada más en ejecución; el tiempo es solo el de la llamada (sin cargar datos) y la memoria es el pico del proceso (0,4 GB ya ocupados por los datos en la jerarquía completa). "California" es la subjerarquía de un estado: 15 300 nodos, 12 196 series base.

Jerarquía completa de M5 (42 840 nodos, 12 350 agregados). Segundos y pico de memoria en GB; mínimo de dos ejecuciones en el prototipo, una en hierarchicalforecast:

| Método | Prototipo | hierarchicalforecast, dispersa | Diferencia máxima entre ambos |
|---|---|---|---|
| Bottom-up | 0,011 s, 0,6 GB | 1,7 s, 0,6 GB (`BottomUpSparse`) | 0 |
| Top-down (media de proporciones) | 0,011 s, 0,6 GB | no ejecutado | |
| OLS | 5,4 s, 2,9 GB | 4,0 s, 0,6 GB | **40,7** (relativa 9,9): la dispersa no llega a la solución |
| WLS estructural | 5,4 s, 2,9 GB | 2,2 s, 0,7 GB | 4,6e-10 |
| WLS por varianza | 5,8 s, 2,9 GB | **error**: "needs covariance matrix to be positive definite" | |
| MinT shrink | 7,1 s, 3,2 GB (bajo rango) | no existe en la variante dispersa | |

La versión densa de hierarchicalforecast (`MinTrace`) no se ejecutó con la jerarquía completa: necesita la matriz de pesos `n x n` (14,7 GB) y otras dos de `m x n` (10,4 GB cada una), además de la matriz de suma densa [E a partir del código, F]; el propio equipo de Nixtla informa de que el sistema operativo mató ese proceso [F: R10].

Subjerarquía de California (15 300 nodos, 3 104 agregados), donde la versión densa sí cabe:

| Método | Prototipo | hierarchicalforecast, densa | hierarchicalforecast, dispersa |
|---|---|---|---|
| Bottom-up | 0,003 s, 0,5 GB | 0,4 s, 3,4 GB | 1,7 s, 0,5 GB |
| OLS | 0,43 s, 0,5 GB | 16,4 s, 7,2 GB (dif. 1,9e-10) | 2,3 s, 0,5 GB (**dif. 13,5**) |
| WLS estructural | 0,42 s, 0,5 GB | 17,0 s, 7,6 GB (dif. 1,1e-10) | 1,9 s, 0,5 GB (dif. 2,1e-10) |
| WLS por varianza | 0,46 s, 0,5 GB | 18,5 s, 7,6 GB (dif. 1,2e-10) | error |
| MinT shrink | 0,79 s, 0,5 GB (bajo rango); 13,0 s, 9,8 GB (covarianza densa) | 72,4 s, 9,4 GB (dif. 4,9e-8; relativa 9,4e-11) | no existe |

"Dif." es la diferencia absoluta máxima con el prototipo. Lectura [M]:

1. **El prototipo coincide con la versión densa de hierarchicalforecast también a esta escala**, con entre 40 y 90 veces menos tiempo y unas 15 veces menos memoria, porque no construye matrices `n x n`.
2. **La variante dispersa de hierarchicalforecast es rápida, pero no es equivalente.** En WLS estructural coincide. En OLS se aleja de la solución exacta (resuelve con `bicgstab` y tolerancia fija, sin comprobar la convergencia [F]) y devuelve el doble de predicciones negativas (38 917 frente a 17 885). En WLS por varianza falla porque hay series con varianza cero (productos sin ventas en la ventana). No ofrece MinT shrink.
3. **MinT shrink a escala M5 es viable** con la forma de bajo rango (7,1 s), y coincide con la covarianza densa (diferencia relativa 1,5e-14 en California).
4. **Las series degeneradas son el caso difícil.** La primera versión de la variante de bajo rango devolvía predicciones incoherentes en M5 por las series con varianza cero; hizo falta un suelo en las varianzas (el mismo `2e-8` que usa hierarchicalforecast) y escalar el sistema. Es el tipo de caso que los tests tienen que cubrir.

**Error por nivel** [M]. RMSSE (escala del naive a un paso en la ventana de entrenamiento), media sin ponderar de las series de cada nivel; 34 series sin ventas en la ventana quedan fuera. No es el WRMSSE de la competición, que pondera por ventas. Un solo origen.

| Nivel (nodos) | Base | Bottom-up | Top-down | OLS | WLS estr. | WLS var. | MinT shrink |
|---|---|---|---|---|---|---|---|
| Total (1) | 0,472 | +66,8 % | 0,0 % | +7,5 % | +17,4 % | +47,2 % | +9,6 % |
| Estado (3) | 0,559 | +40,9 % | +6,4 % | +3,4 % | +8,7 % | +27,3 % | +2,0 % |
| Tienda (10) | 0,610 | +34,0 % | +18,0 % | +5,8 % | +9,1 % | +22,2 % | -0,7 % |
| Categoría (3) | 0,691 | +17,0 % | -16,0 % | -23,2 % | -18,3 % | +0,4 % | -27,2 % |
| Departamento (7) | 0,911 | -1,7 % | -21,3 % | -10,6 % | -15,2 % | -5,6 % | -17,9 % |
| Estado x categoría (9) | 0,579 | +37,0 % | +12,8 % | +3,7 % | +6,0 % | +21,6 % | -2,1 % |
| Estado x departamento (21) | 0,793 | +12,4 % | -2,6 % | +5,8 % | -0,5 % | +7,3 % | -4,6 % |
| Tienda x categoría (30) | 0,644 | +23,9 % | +15,4 % | +5,2 % | +4,8 % | +13,6 % | -4,3 % |
| Tienda x departamento (70) | 0,777 | +10,4 % | +5,1 % | +5,7 % | +1,2 % | +6,1 % | -4,0 % |
| Producto (3 049) | 0,854 | +1,8 % | +9,5 % | -0,4 % | -1,1 % | 0,0 % | -2,5 % |
| Producto x estado (9 147) | 0,826 | +0,6 % | +5,5 % | +0,2 % | -0,4 % | -0,1 % | -1,1 % |
| Producto x tienda, base (30 490) | 0,810 | 0,0 % | +2,6 % | 0,0 % | -0,4 % | -0,4 % | -0,6 % |
| **Media de niveles** | **0,711** | +16,7 % | +2,1 % | -0,3 % | -0,3 % | +9,1 % | **-5,2 %** |
| Predicciones base negativas (de 853 720) | 338 | 338 | 0 | 17 885 | 12 309 | 490 | 7 823 |

Lectura [M], salvo donde se indica:

1. **MinT shrink es el único que mejora con claridad la media (-5,2 %)**, y aun así empeora el total (+9,6 %) y los estados (+2,0 %). OLS y WLS estructural redistribuyen el error: mejoran categoría y departamento, donde la base era mala, y empeoran total, estado y tienda, donde era buena; la media no cambia (-0,3 %).
2. **Bottom-up empeora todos los niveles agregados (+16,7 % de media).** Es lo que usaron los ganadores de M5, pero con modelos del nivel base mucho mejores que este [E].
3. **WLS por varianza empeora (+9,1 %)**, al contrario que en el resultado publicado por Nixtla con LightGBM [F: R10]. No he investigado la causa; el modelo base y los residuos son distintos.
4. **Los negativos son un problema real en demanda**: OLS deja el 2,1 % de las predicciones del nivel base por debajo de cero, y MinT shrink, el 0,9 %.

### 5.6 No negatividad: poner a cero y volver a sumar

Medido el 2026-12-29 sobre las predicciones ya reconciliadas: las series base negativas pasan a cero y los agregados se recalculan sumando. El resultado es coherente por construcción. Es el método que FoReco llama `sntz` [F]. **En top-down no se puede hacer al final**, porque el total dejaría de ser el predicho: se aplica antes de repartir (secciones 5.8 y 6.1). Se muestran los métodos con más negativos [M]:

| Caso | Método | Predicciones base negativas | Error medio de niveles frente a la base, antes | Después | Cambio del total predicho |
|---|---|---|---|---|---|
| Turismo, LGBM | OLS | 1,43 % | +0,38 % | -0,04 % | +0,02 % |
| Turismo, LGBM con diferenciación | OLS | 3,17 % | +2,79 % | +1,96 % | +0,05 % |
| Turismo, ETS | OLS | 0,86 % | -2,10 % | -2,25 % | +0,01 % |
| M5, LGBM | OLS | 2,09 % | -0,28 % | -0,47 % | +0,10 % |
| M5, LGBM | WLS estructural | 1,44 % | -0,28 % | -0,31 % | +0,05 % |
| M5, LGBM | MinT shrink | 0,92 % | -5,18 % | -5,37 % | +0,10 % |

- El error medio de los niveles no empeora en ninguna de las 24 combinaciones de caso y método.
- El error del total en M5 empeora unas décimas con algunos métodos (OLS, de +7,5 % a +7,7 %; WLS estructural, de +17,4 % a +17,6 %) y mejora con MinT shrink (de +9,6 % a +9,2 %): quitar negativos sube siempre la suma.
- Cuesta unos 15 ms en M5.

No se ha comparado con el método exacto.

**La reconciliación crea negativos que el modelo no predijo** [M]. Predicciones de series base negativas en turismo, de 6 080 por caso:

| Modelo base | Sin reconciliar | OLS | WLS estructural | MinT shrink |
|---|---|---|---|---|
| LGBM | 0 | 87 | 7 | 0 |
| LGBM con diferenciación | 1 | 193 | 42 | 3 |
| ETS | 37 | 52 | 22 | 29 |

**Valor por defecto: `"auto"`** (acordado el 2026-12-29; antes se había acordado `False`). Las opciones:

- **`"auto"`**: limita a cero las series base sin ningún valor negativo en la historia que recibe `aggregate_series`. Las demás no se tocan.
- **`True`**: limita todas las series base.
- **`False`**: ninguna; queda el resultado exacto de la fórmula.

Los motivos [E]: el uso habitual es con magnitudes que no pueden ser negativas (ventas, demanda, visitantes); el error medio no empeoró en ningún caso medido; y las series que sí pueden serlo (beneficios, saldos, flujos netos) suelen tener negativos en su historia, así que no se tocan. `True` por defecto borraría valores correctos sin que se note. Ni turismo ni M5 tienen negativos en su historia, así que `"auto"` da en ellos lo mismo que la tabla del principio.

Lo que se acepta a cambio:

- Una serie que es negativa por primera vez queda en cero sin aviso. La documentación debe decirlo junto al argumento, y el reconciliador guarda qué series limita, para poder consultarlo. No se avisa en cada llamada: saltaría casi siempre en el caso normal.
- El signo se mira en todos los datos que recibe `aggregate_series`, también en las fechas que luego se evalúan en un backtesting. Es una fuga de información pequeña, que la documentación debe mencionar.
- También corrige los negativos del propio modelo, así que `bottom_up` puede no coincidir con la suma de las predicciones originales.
- hierarchicalforecast lo trae desactivado (`nonnegative=False`) y sktime lo ofrece como método aparte [F]. Para comparar resultados con otras librerías hay que usar `non_negative=False`.

### 5.7 Límites del experimento

- Dos datasets; en turismo, cinco orígenes; en M5, uno solo. Modelos base sin ajustar.
- No se ha medido: no negatividad exacta, la precisión de top-down por proporciones predichas (solo se ha comprobado el cálculo, sección 5.8), middle-out, jerarquías temporales, `ForecasterFoundation` como base, series con longitudes distintas ni variables exógenas.
- Los tiempos de turismo son de una sola ejecución de cada script; los de M5 se midieron con un proceso por método.
- La variante dispersa de hierarchicalforecast se midió con una sola ejecución por método, y su tiempo incluye la primera llamada del proceso.
- El bootstrap conjunto del experimento suma residuos a un paso a la predicción puntual, sin propagarlos por la recursión como hace `predict_bootstrapping`.

### 5.8 Comprobaciones añadidas tras la revisión

Hechas el 2026-12-29 con `exp_review.py` [M].

**Restar o no la media a los residuos de MinT shrink.** Las fuentes no coinciden: el artículo original (R3), fable, hts y FoReco no la restan; hierarchicalforecast y sktime, sí [F]. Cambio del error medio de los niveles frente a la base (MASE en turismo, RMSSE en M5):

| Caso | Residuos | Restando la media | Sin restarla |
|---|---|---|---|
| Turismo, LGBM con diferenciación | Backtesting, 24 fechas | -3,8 % | **-4,2 %** |
| Turismo, LGBM | Backtesting, 24 fechas | +1,9 % | **+1,2 %** |
| Turismo, LGBM con diferenciación | In-sample | -4,7 % | -4,7 % |
| Turismo, LGBM | In-sample | **+0,6 %** | +0,7 % |
| Turismo, ETS por nodo | In-sample | **+5,8 %** | +6,1 % |
| M5, LGBM | In-sample | **-5,2 %** | -1,5 % |

En el total de M5 el cambio pasa de +9,6 % a +22,6 %, aunque la media de los residuos del total es solo de 0,09 desviaciones típicas. No restarla gana por poco con errores de backtesting, que son los de la fase 1, y pierde por más en la jerarquía grande. M5 tiene un solo origen y no se ha medido con errores de backtesting, así que la evidencia no es definitiva. **Se resta la media** (decisión 12).

**WLS por varianza con errores de backtesting.** -4,3 % con el LGBM diferenciado (MinT shrink restando la media: -3,8 %) y +3,7 % sin diferenciar (MinT shrink: +1,9 %).

**Suelo de las varianzas.** El `2e-8` fijo depende de las unidades: con los mismos datos divididos entre 100 000, el total reconciliado de un ejemplo pequeño pasa de 30,64 a 32,06. Con un suelo relativo (`2e-8` por la varianza media de las series) no cambia, y en M5 da el mismo resultado que el fijo.

**Top-down y negativos.** Total 230; A = 120 con hijos -10 y 100; B = 100 con hijos 50 y 60. Poner a cero después de repartir deja el total en 243,94; hacerlo antes lo deja en 230.

**Receta de intervalos.** Cobertura con `ConformalIntervalCalibrator` (nominal 0,80), tal cual y con la cobertura ajustada de la sección 6.6. MinT shrink, aquí, sin restar la media:

| Nivel | WLS estr., 24 fechas | Ajustada | MinT shrink, 12 y 12 fechas | Ajustada |
|---|---|---|---|---|
| Total | 0,65 | 0,65 | 0,80 | 0,80 |
| Estado | 0,71 | 0,74 | 0,67 | 0,81 |
| Motivo | 0,71 | 0,75 | 0,79 | 0,81 |
| Región | 0,75 | 0,76 | 0,73 | 0,82 |
| Estado x motivo | 0,72 | 0,75 | 0,73 | 0,81 |
| Región x motivo (base) | 0,74 | 0,76 | 0,73 | 0,83 |

**Un solo margen para todo el horizonte.** Simulación con errores que crecen con el horizonte (paseo aleatorio, 4 pasos, nominal 0,80): la cobertura es 0,95 en el paso 1 y 0,68 en el 4. Con el margen de un backtesting de un paso, 0,49 en el paso 4.

---

## 6. Recomendación

### 6.1 Alcance de una primera versión (fase 1)

Un módulo nuevo, `skforecast.reconciliation`, con tres piezas y un método para las exógenas (`aggregate_exog`, sección 6.7). El nombre describe lo que hace y sigue valiendo si más adelante se añaden jerarquías temporales.

1. **`aggregate_series(data, freq, series_id, index, values, aggregation_levels, fill_value=None)`**: recibe las series base en formato largo, con sus atributos como columnas, y devuelve todas las series (base y agregadas) en un `dict` de nombre a serie, más un objeto jerarquía con la matriz de suma dispersa, los nombres de las series y los niveles de agregación. Admite jerarquías agrupadas. Las reglas, abajo.
2. **`HierarchicalReconciler`**: `fit(hierarchy, residuals=None)` y `transform(predictions)`, los mismos nombres que `ConformalIntervalCalibrator`, que también ajusta predicciones ya hechas. `fit` devuelve `self`, para poder encadenarlo; el del calibrador devuelve `None`. `method` es obligatorio, sin valor por defecto (decisión 5): `bottom_up`, `ols`, `wls_struct`, `wls_var`, `mint_shrink` o `top_down` (proporciones predichas, solo jerarquías estrictas). Si falta o no es válido, el error lista los métodos y dice cuáles necesitan residuos. `non_negative="auto"` pone a cero las predicciones negativas de las series base que nunca han sido negativas y vuelve a sumar; admite también `True` y `False` (sección 5.6). `residuals`, solo para `wls_var` y `mint_shrink`, admite la salida de un backtesting (`y_true`, `pred`) o un DataFrame ancho (fechas por nodos). `transform` acepta lo que devuelven `predict` y los backtesting (columnas `level` y `pred`, con `fold` si existe) y devuelve el mismo formato. Necesita la predicción de todas las series y, si falta alguna, el error dice cuáles; con `bottom_up` basta con las series base, y si llegan también las agregadas no se usan. (hierarchicalforecast exige siempre todas; `BottomUpReconciler` de sktime trabaja solo con las base [F].)
3. **Error por nivel de agregación**: una utilidad pequeña que da, para cada nivel, la media de la métrica de sus series. Con folds solapados cuenta cada fecha una vez, la del último fold, como el backtesting. Las métricas que necesitan `y_train` dan un error en la fase 1.

**Reglas de `aggregate_series`** (acordadas el 2026-12-29):

- **Argumentos**: `freq`, `series_id`, `index`, `values` y `fill_value` se llaman y se ordenan como en `reshape_series_long_to_dict`; aquí `series_id` admite además una lista de columnas. Identifica las series base, así que `aggregation_levels` solo lleva los niveles agregados.
- **Total**: se añade siempre, con el nombre `"Total"`.
- **Nombres**: los valores de las columnas unidos con `/` (`Victoria/Melbourne`), siempre como texto. Si dos series acaban con el mismo nombre, error. Pasa siempre con códigos enteros en dos columnas (tienda 1 y artículo 1): el error dice qué columnas chocan y propone añadir un prefijo a los valores (`store_1`, `item_1`).
- **Atributos**: cada serie base tiene un solo valor en cada atributo. Si aparece con dos (un producto en dos categorías), error. También si un atributo tiene valores ausentes o si un nivel está repetido (`["State", "Purpose"]` y `["Purpose", "State"]`).
- **Fechas**: todas las series base deben tener las mismas fechas. Si falta alguna, error que diga qué series son. Con `fill_value` (por ejemplo, 0 en ventas), las fechas que faltan se rellenan con ese valor entre la primera y la última fecha del conjunto. La documentación debe avisar de que eso incluye las fechas anteriores al alta de un producto. También son errores una fecha repetida en una serie, una fecha que falta en todas (sin `fill_value`) y una `freq` que no corresponde a los datos.
- **Valores ausentes**: un NaN en los valores da error, también con `fill_value`, que solo rellena fechas. Una suma normal los ignora y daría un total menor sin avisar.
- **Nodos con un solo hijo** (en turismo, `ACT` y `ACT/Canberra`): se conservan, como en hierarchicalforecast. Esa serie cuenta dos veces en los pesos; la documentación debe decirlo.
- **Salida**: un `dict` de series de pandas, el formato que recomiendan los forecasters multiserie. Con un DataFrame ancho, cada `fit` lanza `InputTypeWarning` [M]. Para verlo en ancho, `pd.DataFrame(series)`.
- **Signo**: el objeto jerarquía guarda qué series base no tienen ningún valor negativo, que es lo que usa `non_negative="auto"`.
- **Entrada**: solo formato largo. Quien tenga las series en ancho puede usar `reshape_series_wide_to_long(..., return_multi_index=False)` y añadir los atributos con un `merge`. El formato ancho, el `dict` y una matriz de suma propia quedan fuera hasta que alguien los pida; sin la matriz no se pueden expresar jerarquías con restas o con pesos (ingresos menos costes).

**Reglas de `HierarchicalReconciler`** (añadidas tras la revisión):

- **Unidad de trabajo**: cada par (`fold`, fecha). Si una serie repite fecha y no hay columna `fold`, error. Si a un par le falta alguna serie o tiene un NaN, error que diga cuáles.
- **Columnas**: `transform` solo acepta `level`, `fold`, `step`, `y_true` y `pred`; cualquier otra da error. Una lista de columnas prohibidas dejaría pasar casos como `loc` y `scale`, que devuelve el backtesting cuando `interval` es una distribución de scipy [M]. También quedan fuera las columnas que añade `return_predictors=True`.
- **`bottom_up` solo con series base**: la salida incluye también las agregadas, con el mismo `fold` y `step`, y con `y_true` igual a la suma de las series base si venía en la entrada.
- **Residuos**: `ols`, `wls_struct`, `bottom_up` y `top_down` los ignoran con `IgnoredArgumentWarning`; `wls_var` y `mint_shrink` dan error si faltan. Las filas con NaN no se usan. Con menos de 3 filas completas, error; no hay datos para fijar un mínimo mayor. `mint_shrink` resta la media a los residuos; `wls_var` no, como hierarchicalforecast. El suelo de las varianzas es relativo (sección 5.8).
- **`top_down`**: el reparto baja nivel a nivel, y necesita que cada nodo tenga un solo padre en el nivel anterior. Se comprueba con los datos, no con los nombres de las columnas. `non_negative` se aplica **antes** de repartir, a las series base que corresponda y a las agregadas cuyas series base cumplen todas la condición. Si después queda alguna predicción negativa, error que diga las series y proponga otro método o `non_negative=True`: con signos distintos, unos hijos que casi suman cero dan repartos enormes. Si los hijos suman cero, a partes iguales.
- **`non_negative="auto"`**: el dato de qué series nunca han sido negativas está en la jerarquía; `fit` lo convierte en la lista de series que limita, visible en el `__repr__`. Describe solo los datos recibidos: con datos nuevos hay que volver a llamar a `aggregate_series`.
- **Guardado**: la factorización del sistema ocupa 1,2 GB en M5. No se guarda con el objeto; se rehace al cargarlo.

Más: tests (sección 6.8), una guía de usuario (con turismo, incluido el aviso de que la coherencia no implica precisión, `wls_struct` como punto de partida, `transformer_series` y `differentiation` en el primer ejemplo, por las escalas tan distintas de los niveles, el aviso sobre los residuos de `mint_shrink` de la sección 6.5, los intervalos de la sección 6.6 y el flujo "backtesting, reconciliar, error por nivel"), referencia de API, contexto de IA (`llms-base.txt` y una skill) y nota de versión.

### 6.2 Lo que queda fuera de la primera versión

- Forecaster o envoltorio jerárquico (opción d).
- Intervalos y muestras coherentes. `transform` **rechaza** cualquier columna que no sea de la lista admitida (sección 6.1), con un error que explica el motivo y remite a la receta de la sección 6.6.
- Reconciliación dentro del backtesting y de las búsquedas (fase 2, sección 6.5).
- Middle-out, top-down por proporciones históricas y no negatividad exacta.
- Jerarquías temporales y cross-temporales, ERM, covarianza muestral sin shrinkage.
- Reglas automáticas para las exógenas de los nodos agregados: `aggregate_exog` pide la función de cada variable (sección 6.7).
- Series en formato ancho o `dict` y matriz de suma dada por el usuario como entrada de `aggregate_series`.

### 6.3 Fases y esfuerzo

Esfuerzos según la escala del roadmap (S: horas a un día; M: 2 a 5 días; L: más de una semana). Son estimaciones [E]. No hay un paso intermedio barato: o se hace la fase 1 o se mantiene el descarte.

| Fase | Contenido | Esfuerzo | Condición para empezar |
|---|---|---|---|
| 1a | `aggregate_series`, `HierarchicalReconciler` con bottom-up, OLS, WLS estructural y `non_negative`, y error por nivel; tests, guía, API, contexto de IA | M | Decisión 1 de la sección 7 |
| 1b | MinT shrink y WLS por varianza, con los residuos de un backtesting | S | 1a |
| 1c | Top-down por proporciones predichas, con error claro en jerarquías cruzadas | S | 1a |
| 1d | `aggregate_exog`: exógenas de las series agregadas, con la función que indica el usuario (sección 6.7) | S | 1a |
| 2 | Argumento `reconciler` en `backtesting_forecaster_multiseries` y `backtesting_foundation` (reconciliar en cada fold, métricas y búsquedas sobre lo reconciliado, filas por nivel); residuos in-sample alineados desde el forecaster; middle-out | L (antes M: son dos backtestings y todas las búsquedas multiserie) | Uso real de la fase 1 |
| 3 | Muestras coherentes (bootstrap conjunto, como opción nueva de `predict_bootstrapping`); jerarquías temporales | L | Demanda explícita |

Cada bloque de la fase 1 es una PR, y se puede publicar una versión después de cualquiera de los cuatro. 1b, 1c y 1d no dependen entre sí.

### 6.4 Riesgos

1. **Expectativas de precisión.** El usuario espera mejorar el error y puede empeorarlo (hasta +34 % en el total en el experimento). Mitigación: la guía lo dice al principio y enseña a comparar con la base por nivel.
2. **Vocabulario.** `level` ya significa "serie" en toda la API. Si la jerarquía introduce "level" con otro sentido, la confusión está asegurada. Mitigación: `aggregation_levels` como argumento y "nivel de agregación" en la documentación, nunca "level" a secas (decisión 3).
3. **Datos incompletos.** Los forecasters multiserie admiten series con longitudes distintas y con huecos; la reconciliación necesita predicciones de todos los nodos en las mismas fechas, y los agregados no están definidos donde falta una hija. La primera versión exige datos completos y falla con un error claro; `fill_value` cubre las filas que faltan en ventas.
4. **Superficie de API.** Es un área nueva, con su guía, sus tests y su contexto de IA. Si la demanda no se confirma, es mantenimiento sin retorno. Mitigación: fase 1 pequeña y fases siguientes condicionadas.
5. **Corrección numérica.** Mitigada en bottom-up, OLS, WLS estructural y MinT shrink: el prototipo coincide con la referencia, y los tests comparan con la fórmula publicada (sección 6.8). Top-down se contrastó en la revisión con hierarchicalforecast en una jerarquía pequeña de tres niveles, y las reglas para negativos están en la sección 6.1. Si las predicciones de los hijos de un nodo suman cero, se reparte a partes iguales, como hierarchicalforecast [F: `_reconcile_fcst_proportions` en `methods.py`].
6. **Escala.** El sistema `n_a x n_a` es denso: con 12 350 nodos agregados ocupa 1,2 GB; con 50 000 serían 20 GB. Para jerarquías con muchos más nodos agregados que M5 haría falta un método iterativo o disperso. No es el caso habitual (los nodos agregados suelen ser muchos menos que las series base).
7. **Dependencia de pruebas.** Los tests no deben añadir una dependencia con extensión compilada. Mitigada: los tests solo usan numpy y scipy (sección 6.8).
8. **Evaluación optimista de `mint_shrink`.** Si los residuos salen de los mismos folds donde se mide el error, el resultado parece mejor de lo que es (sección 5.4). Mitigación: el aviso y el ejemplo de la guía (sección 6.5).

### 6.5 Backtesting: qué se puede hacer en la fase 1 y qué llega en la fase 2

Acordado el 2026-12-29: la fase 1 no toca `skforecast.model_selection`. El argumento obliga a cambiar las funciones de backtesting y de búsqueda, que usan todos los usuarios de multiserie, mientras que la fase 1 puede quedarse en un módulo aislado. Añadirlo después no cambia la API de `HierarchicalReconciler`, siempre que el argumento reciba un reconciliador ya ajustado: guarda la jerarquía en `fit`, y con ella el backtesting puede volver a ajustarlo en cada fold.

| | Fase 1 | Fase 2 (argumento `reconciler`) |
|---|---|---|
| Predicciones de backtesting coherentes | Sí: `transform` sobre la salida, todos los folds de una vez | Sí, dentro del backtesting |
| Error antes y después de reconciliar, por nivel de agregación | Sí, con la utilidad de error por nivel | Sí, en las métricas que devuelve la función |
| Métricas que devuelve el backtesting | De las predicciones sin reconciliar | De las reconciliadas |
| Métricas que necesitan `y_train` (MASE, RMSSE) sobre las reconciliadas | A mano | Sí |
| Búsqueda de hiperparámetros | Optimiza las predicciones sin reconciliar | Optimiza las reconciliadas |
| Pesos de `mint_shrink` | Los mismos en todos los folds | Se pueden recalcular en cada fold |

Para `bottom_up`, `ols`, `wls_struct` y `top_down`, reconciliar después da las mismas predicciones que hacerlo en cada fold, porque no usan datos de otros folds. La diferencia está solo en las métricas y en las búsquedas.

**Aviso para la guía: residuos de `mint_shrink`.** Los folds con los que se estiman los pesos no pueden ser los mismos con los que se mide el error. El flujo correcto separa las fechas:

```python
# backtest_predictions: salida de backtesting_forecaster_multiseries
is_calibration = backtest_predictions["fold"] <= last_calibration_fold
calibration    = backtest_predictions[is_calibration]
evaluation     = backtest_predictions[~is_calibration]

reconciler = HierarchicalReconciler(method="mint_shrink")
reconciler.fit(hierarchy=hierarchy, residuals=calibration)
evaluation_rec = reconciler.transform(evaluation)      # el error se mide aquí
```

Se separa por fold, no por fecha, y la guía usa folds sin solapar. Si se solapan, hay que quitar además los folds de evaluación que comparten fechas con la calibración. Para predecir el futuro sí se pueden usar los residuos de todos los folds.

**Por decidir al empezar la fase 2**: si los pesos son fijos o se vuelven a calcular en cada fold; de dónde salen los residuos en ese segundo caso, que solo pueden ser anteriores al fold; y si las métricas devuelven también las de las predicciones sin reconciliar.

### 6.6 Intervalos: qué hace la primera versión

Acordado el 2026-12-29.

1. **`transform` da un error** si las predicciones traen intervalos, cuantiles o muestras. Proyectarlos daría un resultado incorrecto que no se nota (sección 5.4). Quien solo quiera la predicción puntual quita las columnas del intervalo y conserva `fold`.
2. **La guía enseña esta receta**, y el mensaje de error remite a ella. El margen de cada serie sale de cuánto fallaron sus predicciones ya reconciliadas, así que el del total recoge por sí solo si las series fallan a la vez. No hace falta código nuevo:

```python
import math
from skforecast.preprocessing import ConformalIntervalCalibrator

backtest_rec    = reconciler.transform(backtest_predictions)   # level, y_true, pred
predictions_rec = reconciler.transform(predictions)            # level, pred

def as_interval(df):
    # Intervalo de anchura cero: el calibrador lo ensancha hasta la cobertura pedida
    return df.assign(lower_bound=df["pred"], upper_bound=df["pred"])[
        ["level", "lower_bound", "upper_bound"]
    ]

n = backtest_rec.index.nunique()       # fechas del backtesting, con folds sin solapar
k = math.ceil((n + 1) * 0.8)           # el margen es el error número k, de menor a mayor
calibrator = ConformalIntervalCalibrator(nominal_coverage=(k - 1) / (n - 1))
calibrator.fit(
    y_true          = backtest_rec.pivot(columns="level", values="y_true"),
    y_pred_interval = as_interval(backtest_rec),
)
intervals = calibrator.transform(as_interval(predictions_rec))  # level, lower_bound, upper_bound
```

La parte del calibrador está ejecutada con la salida real de un backtesting [M]; la del reconciliador es el boceto de la sección 4.2. El valor de `nominal_coverage` corrige que el calibrador usa el cuantil sin tener en cuenta el tamaño de la muestra: con `0.8` a secas, la cobertura esperada es 0,75 con 12 fechas y 0,78 con 24. Hacen falta al menos 4 fechas. Medido en la sección 5.8.

**Límites que la guía debe decir**:

- Hace falta un backtesting con bastantes fechas; con pocas, el margen es poco fiable y la cobertura queda por debajo de la pedida.
- El margen es el mismo para todos los pasos del horizonte: si el error crece con el horizonte, sobra en los primeros pasos y falta en los últimos (sección 5.8).
- El backtesting debe usar el mismo `steps` que la predicción y folds sin solapar; con folds solapados, `pivot` falla por fechas repetidas.
- La cobertura supone que los errores futuros se parecen a los del backtesting. Con cambios de tendencia o de nivel no se cumple.
- El calibrador devuelve las filas agrupadas por serie, no en el orden de las predicciones: hay que unirlas por fecha y `level`, no por posición.
- El límite inferior puede ser negativo aunque la predicción no lo sea: `non_negative` solo actúa sobre `pred`.
- Los límites no suman entre niveles, y es lo correcto: el peor caso de cada serie no suele darse a la vez en todas.
- Con `mint_shrink`, los pesos y el margen deben salir de fechas distintas (sección 5.4).

3. **El bootstrap conjunto queda en la fase 3**, solo si alguien necesita muestras coherentes. Se sortea una fecha y se toman los residuos de todas las series en esa fecha. Pide guardar los residuos con su fecha (hoy no la tienen y se guarda una muestra a partir de 10 000), sortear fechas comunes en `predict_bootstrapping`, que puede ser una opción nueva sin cambiar el comportamiento actual, y resolver las series con historias de distinta longitud y los residuos por bins, que se eligen por el valor predicho y no por fecha.

### 6.7 Exógenas de las series agregadas

Acordado el 2026-12-29. Es el bloque 1d: un método del objeto jerarquía. El usuario elige la función de cada variable y skforecast hace el cálculo, como en hierarchicalforecast y fable (sección 3).

```python
rules = {"price": "mean", "promotion": "mean", "holiday": "max"}

exog        = hierarchy.aggregate_exog(data=data, aggregation=rules)
exog_future = hierarchy.aggregate_exog(data=data_future, aggregation=rules)   # sin la columna de la serie

forecaster.fit(series=series, exog=exog)
predictions = forecaster.predict(steps=4, exog=exog_future)
```

- **Sin función por defecto.** Si falta la de alguna variable, error. Sumar por suposición es el fallo descrito en el issue #7938 de sktime.
- **Aparte de `aggregate_series`**, porque las fechas futuras no tienen valores de la serie. `data` lleva las mismas columnas de fecha y atributos.
- **Devuelve un `dict`** de serie a DataFrame, con las series base y las agregadas, que es un formato que los forecasters multiserie ya aceptan. Comprobado con un boceto de datos sintéticos: ajuste y predicción con `LinearRegression`, sin NaN [M]. Ese boceto solo usaba variables decimales.
- **Un solo tipo de dato por variable** en todas las series, base y agregadas: el del resultado de la agregación. Con una variable entera y `mean`, las agregadas son decimales y las base enteras, y `fit` falla con `TypeError` ("different dtypes in different series") [M].
- **Funciones**: `mean`, `sum`, `max` y `min`. La media ponderada por ventas la calcula el usuario, porque las ventas futuras no se conocen.
- **No hace falta** con exógenas comunes a todas las series, ni con `bottom_up` si solo se predicen las series base.
- **Hasta que exista**, la guía explica cómo calcularlas con un `groupby`.
- **Por definir al implementarlo**: valores ausentes y variables categóricas.

La demanda: 22 de las 153 preguntas de usuarios revisadas mencionan variables exógenas (sección 2.2).

### 6.8 Tests

Acordado el 2026-12-29. Tres comprobaciones, solo con numpy y scipy:

1. **Ejemplos pequeños calculados a mano.** Dos series base con predicción 100 y 100 y un total con predicción 230:

| Método | Serie A | Serie B | Total |
|---|---|---|---|
| `bottom_up` | 100 | 100 | 200 |
| `ols` | 110 | 110 | 220 |
| `wls_struct` | 107,5 | 107,5 | 215 |
| `top_down` | 115 | 115 | 230 |

   En `top_down`, ese ejemplo no distingue el reparto proporcional del reparto a partes iguales. Hace falta otro con tres niveles e hijos distintos. Predicciones: total 130; A = 70 con hijos 30, 25 y 8; B = 35 con hijos 20 y 18; C = 12 con un hijo, 10. Resultado:

   | A | A1 | A2 | A3 | B | B1 | B2 | C y C1 |
   |---|---|---|---|---|---|---|---|
   | 77,7778 | 37,0370 | 30,8642 | 9,8765 | 38,8889 | 20,4678 | 18,4211 | 13,3333 |

2. **La fórmula de los artículos, escrita tal cual en el test**, frente a la del paquete con `non_negative=False`, en jerarquías aleatorias (también agrupadas): `S (S' W^-1 S)^-1 S' W^-1 y`. El paquete usa la forma con restricciones, que es equivalente, más rápida y con menos memoria. Para `mint_shrink`, el test calcula también la covarianza con shrinkage por separado, restando la media a los residuos, y se compara con ella la variante de bajo rango.
3. **Propiedades**: los niveles suman, y reconciliar dos veces da lo mismo que una. También con `non_negative="auto"` y `True`.

Probado con el prototipo [M]: los tres primeros métodos de la tabla dan esos valores; en 200 jerarquías agrupadas aleatorias, `ols`, `wls_struct` y `mint_shrink` coinciden con la fórmula con una diferencia relativa máxima de 1,9e-14, y las dos propiedades se cumplen con un error por debajo de 1e-14. En `mint_shrink` esa prueba usó la covarianza del propio prototipo; dos revisores la repitieron después con una covarianza escrita aparte y también coincide. El ejemplo de `top_down` está calculado con `exp_review.py`. Con series de varianza cero la coincidencia baja a 1,6e-6, y la tolerancia del test debe admitirlo.

**Casos que no deben faltar**:

- Series con varianza cero en `mint_shrink`, que fallaron en la primera versión del prototipo con M5 (sección 5.5).
- `top_down`: hijos que suman cero, total conservado con `non_negative`, error con negativos y error en jerarquías cruzadas.
- Folds solapados, filas desordenadas y series de más en la entrada de `transform`.
- NaN en los valores, en los atributos y en las predicciones; `fill_value`; códigos enteros que chocan.
- Nodos con un solo hijo.
- El mismo resultado al cambiar las unidades de los datos (`wls_var` y `mint_shrink`).
- `aggregate_exog` con variables enteras y booleanas.
- pandas 2.3 y pandas 3.
- `non_negative="auto"` con series de los dos tipos en la misma jerarquía: se limitan las que nunca han sido negativas y las otras conservan sus negativos.
- Los errores acordados: nombres repetidos, atributos incoherentes, fechas que faltan, series sin predicción, `method` ausente o no válido, e intervalos en la entrada de `transform`.
- La salida real de `predict` y de `backtesting_forecaster_multiseries`, para comprobar que se conserva el formato.

---

## 7. Decisiones que corresponden al equipo

Solo queda abierta la 1 (si se hace). El resto se cerró el 2026-12-29. La lista de métodos de la fase 1 también está acordada (sección 2.3).

1. **¿Se hace?** ¿La evidencia de demanda del equipo justifica una API nueva (fase 1), o se mantiene el descarte? Los issues no dan apoyo en ningún sentido, y no hay forma barata de medir el interés antes de comprometer la API.
2. **Forma: función (b) o clase (c).** **Cerrada**: clase separada de los forecasters (opción c), por la reutilización de los pesos y porque deja preparado el argumento del backtesting. Métodos `fit` y `transform`.
3. **Vocabulario y nombre del módulo.** **Cerrada**: módulo `skforecast.reconciliation`, clase `HierarchicalReconciler`, argumento `aggregation_levels`; en la documentación, "series base", "series agregadas" y "nivel de agregación".
4. **Declaración de la jerarquía.** **Cerrada**: columnas de atributos en formato largo, `series_id` para las series base y una lista de niveles agregados, con las reglas de la sección 6.1.
5. **Método por defecto.** **Cerrada**: ninguno, `method` es obligatorio. Ningún método gana en todos los casos medidos (secciones 5.2 y 5.5), las librerías no coinciden (sección 2.2) y es la opción reversible: añadir un valor por defecto después no rompe código, y cambiar uno publicado altera resultados sin avisar. La guía recomendará `wls_struct` como punto de partida, por comodidad y no por precisión: no necesita residuos y tiene en cuenta el tamaño de cada nivel. Aquí no supera con claridad a `ols`, y en un estudio de retail fue flojo en los niveles bajos [F: R43].
6. **De dónde salen los residuos en la fase 1.** **Cerrada**: de la salida de un backtesting o de un DataFrame que aporta el usuario, sin tocar los forecasters (sección 4.1). El método público de residuos in-sample alineados queda en la fase 2.
7. **Backtesting.** **Cerrada**: el argumento `reconciler` queda en la fase 2. Qué se puede hacer sin él, qué se pierde y qué hay que decidir entonces, en la sección 6.5.
8. **Tests.** **Cerrada**: ejemplos calculados a mano, la fórmula publicada escrita en el test y propiedades (sección 6.8). Sin dependencias nuevas ni valores guardados de otra librería.
9. **No negatividad.** **Cerrada**: la fase 1 lleva la versión sencilla, con `non_negative="auto"` por defecto: se limita a cero toda serie base que nunca ha sido negativa (sección 5.6). La exacta, con `scipy.optimize`, solo si se pide.
10. **Intervalos.** **Cerrada**: `transform` da un error si recibe intervalos, cuantiles o muestras; la guía enseña la receta con `ConformalIntervalCalibrator` (sección 6.6). El bootstrap conjunto queda en la fase 3.
11. **Series incompletas y exógenas de los agregados.** **Cerrada**: las series incompletas dan un error en la primera versión (sección 6.1); las exógenas se agregan con `aggregate_exog` y la función que indique el usuario, en el bloque 1d (sección 6.7). `fill_value` permite rellenar las fechas que faltan.
12. **MinT shrink: restar o no la media a los residuos.** **Cerrada**: se resta, como en hierarchicalforecast y sktime. Las fuentes no coinciden y las medidas tampoco (sección 5.8). En la jerarquía grande es claramente mejor, lo que se pierde en turismo es menos de un punto, y permite comparar los resultados con esas librerías.

**Propuestas de la revisión, por confirmar al empezar a programar** (no condicionan el resto):

- **Objeto jerarquía**: clase pública `Hierarchy`, con los nombres de las series base y de las agregadas, los niveles de agregación, la matriz de suma y un `__repr__`.
- **Error por nivel**: método `hierarchy.calculate_metrics(predictions, metric)`, con una fila por nivel de agregación.
- **Aviso en `transform`** si recibe `y_true` en las mismas fechas de las que salieron los pesos de `mint_shrink` o `wls_var`. Evita el error de la sección 6.5 mejor que una nota en la guía.

---

## 8. Filas en `dev/ROADMAP.md`

El roadmap recoge este estudio como propuesta, sin compromiso de hacerlo:

- **FEAT-hierarchical-reconciliation** (sección 5, "Forecasters y multiserie"): la fase 1 de la sección 6. P3 (propuesta, por valorar), esfuerzo M, bloqueada por D-HIER.
- **D-HIER** (sección 10, "Decisiones pendientes"): si se incorpora. El diseño está acordado (secciones 6 y 7).

La reconciliación jerárquica ha salido de "Otros descartes de la 0.27.0" (sección 12 del roadmap). Si el equipo decide no hacerla, vuelve a la sección 12 con el motivo, y esta carpeta se borra con sus filas.

---

## Anexo A. Reproducibilidad

Los scripts se ejecutaron fuera del repositorio; [experimento/](experimento/) guarda una copia, con sus registros de salida. Necesitan el paquete de este commit en `PYTHONPATH` y hierarchicalforecast 1.5.3 (en la sesión se instaló en una carpeta aparte con `pip install --no-deps --target`, sin tocar el entorno de desarrollo).

| Fichero | Qué hace |
|---|---|
| `hrec.py` | Prototipo: jerarquía, seis métodos (sin top-down por proporciones predichas), MinT shrink de bajo rango, siempre restando la media |
| `exp_tourism.py` | Sección 5.2 y 5.3 (argumento: `lgbm`, `lgbm_diff` o `ets`) |
| `exp_integration.py` | Sección 5.4: backtesting, `predict_bootstrapping`, API pública de hierarchicalforecast |
| `exp_joint_boot.py` | Sección 5.4: bootstrap conjunto |
| `exp_oos_resid.py` | Sección 5.4: residuos fuera de muestra |
| `exp_same_folds.py` | Sección 5.4: residuos de los mismos folds que se evalúan |
| `exp_conformal.py` | Sección 5.4: intervalos conformal sobre las predicciones reconciliadas |
| `m5_base.py`, `m5_reconcile.py`, `m5_accuracy.py` | Sección 5.5 |
| `exp_non_negative.py` | Sección 5.6 |
| `exp_review.py` | Sección 5.8 (argumento: `weights`, `insample`, `intervals`, `m5` o `small`) |
| `uso_publico.py`, `preguntas_stackexchange.py` | Sección 2.2: uso en código público y preguntas de usuarios |
| `logs/` | Salida de cada ejecución; `m5_timings.jsonl` tiene una línea por medida de la sección 5.5 |
| `README.md` | Entorno y orden de ejecución |

Búsqueda de demanda en `skforecast/skforecast` (2026-12-28), en issues abiertos y cerrados (las 15 primeras, también en pull requests): hierarchical, hierarchy, reconciliation, reconcile, reconciled, bottom-up, top-down, MinT, aggregate, aggregation, coherent, jerárquico, jerarquía, grouped series, hierarchicalforecast, temporal hierarchy, sum constraint, sum of, group level, store level, aggregated forecast, hts, nixtla. En discusiones: hierarchical, hierarchy, reconciliation, reconcile, bottom-up, top-down, aggregate, jerárquico.

## Anexo B. Referencias

Las fichas de las tres librerías se hicieron sobre los tags `v1.5.3` (hierarchicalforecast), `v1.3.0` (sktime) y `0.48.1` (darts). Las referencias bibliográficas las leyó un subagente; las marcadas con (*) solo en resumen o fragmento.

- R1. Athanasopoulos, Hyndman, Kourentzes y Panagiotelis (2024), "Forecast reconciliation: A review", International Journal of Forecasting 40(2). https://robjhyndman.com/papers/hf_review.pdf
- R2. Hyndman y Athanasopoulos, Forecasting: Principles and Practice (3.ª ed.), cap. 11. https://otexts.com/fpp3/hierarchical.html
- R3. Wickramasuriya, Athanasopoulos y Hyndman (2019), MinT, JASA 114(526). https://robjhyndman.com/papers/mint.pdf (versión de trabajo)
- R4. Makridakis, Spiliotis y Assimakopoulos (2022), "M5 accuracy competition", IJF 38(4). https://statmodeling.stat.columbia.edu/wp-content/uploads/2021/10/M5_accuracy_competition.pdf (preprint)
- R6. Nasios y Vogklis, tercer puesto de M5 Uncertainty. https://arxiv.org/abs/2310.13029
- R7. Rangapuram et al. (2021), HierE2E, ICML. https://proceedings.mlr.press/v139/rangapuram21a.html
- R8. Olivares et al. (2023), HINT. https://arxiv.org/abs/2305.07089
- R9. Olivares et al., HierarchicalForecast. https://arxiv.org/abs/2207.03517
- R10. Sprangers et al. (2026), "The Nixtlaverse" (preprint del equipo de Nixtla). https://arxiv.org/abs/2609.39741
- R11. Zhao y Abolghasemi (2024), "Local vs. Global Models for Hierarchical Forecasting" (preprint). https://arxiv.org/abs/2411.06394
- R12. Sprangers, Wadman, Schelter y de Rijke (2024), "Hierarchical forecasting at scale", IJF 40(4). https://arxiv.org/abs/2310.12809
- R13. Ben Taieb y Koo (2019), ERM, KDD. https://orbi.umons.ac.be/bitstream/20.500.12907/13384/1/2019_kdd_hts_reg.pdf
- R14. Athanasopoulos, Hyndman, Kourentzes y Petropoulos (2017), jerarquías temporales, EJOR 262(1). https://robjhyndman.com/papers/temporalhierarchies.pdf
- R16. Principato et al., "Conformal Prediction for Hierarchical Data" (*). https://arxiv.org/abs/2411.13479
- R28. Kunz et al. (Zalando). https://arxiv.org/abs/2305.14406
- R29. Azure AutoML, forecasting at scale. https://learn.microsoft.com/en-us/azure/machine-learning/concept-automl-forecasting-at-scale
- R30. BigQuery ML, series jerárquicas (*). https://docs.cloud.google.com/bigquery/docs/arima-time-series-forecasting-with-hierarchical-time-series
- R32. fabletools, `min_trace`. https://fabletools.tidyverts.org/reference/min_trace.html
- R33. hts. https://github.com/earowang/hts y https://cran.r-project.org/package=hts
- R39. PyPI y CRAN, versiones y fechas consultadas el 2026-12-28.
- R41. Islam y Mohammed (2026), "Global tree forecasters collapse at the hierarchical aggregate" (preprint sin revisión). https://arxiv.org/abs/2609.27912
- R43. Oliveira y Ramos (2019), "Assessing the Performance of Hierarchical Forecasting Methods on the Retail Sector", Entropy 21(4). https://www.ncbi.nlm.nih.gov/pmc/articles/PMC7514926/
- R44. "Hierarchical Demand Forecasting at Walmart: Evaluating Reconciliation Methods with Empirical Risk Minimisation" (preprint). https://engrxiv.org/preprint/view/6726
- R45. Babai, Boylan y Rostami-Tabar (2022), "Demand forecasting in supply chains: a review of aggregation and hierarchical approaches", IJPR 60(1) (*). https://doi.org/10.1080/00207543.2021.2005268
- R46. SAS Visual Forecasting, "Understanding Hierarchy Reconciliation". https://documentation.sas.com/api/docsets/vfug/v_021/content/n09n0cem46ddkxn18oexvpri5ht3.htm
- R47. Forecast Pro, "Reconciling the hierarchy" (*). https://www.forecastpro.com/documentation/forecast-pro-trac/working-with-hierarchies/reconciling-the-hierarchy/
- R48. frePPLe, "Middle-out forecasting". https://frepple.com/docs/current/examples/forecasting/middle-out-forecast.php
- R49. ETNA, `etna/reconciliation`. https://github.com/etna-team/etna/tree/master/etna/reconciliation
- R50. Greykite, `reconcile_forecasts.py`. https://github.com/linkedin/greykite/blob/master/greykite/algo/reconcile/convex/reconcile_forecasts.py
- R51. aeon, notas de la versión 1.0 y referencia de API de forecasting. https://github.com/aeon-toolkit/aeon/blob/main/docs/changelogs/v1.0.md y https://www.aeon-toolkit.org/en/stable/api_reference/forecasting.html

La numeración conserva la del informe bibliográfico de la sesión; faltan los números de las referencias que no se citan aquí.

## Anexo C. Revisión independiente (2026-12-29)

Cuatro subagentes revisaron el estudio por separado: metodología, implementación (con una versión de usar y tirar de los bloques 1a a 1d sobre salidas reales de skforecast), diseño y comparación con otras librerías. Los hallazgos que cambian el diseño se comprobaron después aparte: con `exp_review.py`, con un script de usar y tirar, en el código o en las fuentes.

**Se mantiene**: la arquitectura (módulo, función, clase y fases), los métodos y sus fórmulas, `method` obligatorio y `non_negative="auto"`.

**Cambia**:

- `non_negative` se aplica antes de repartir en `top_down`, y los negativos que queden dan error.
- Todo se trabaja por `fold` y fecha, para admitir folds solapados.
- Los NaN dan error; se añade `fill_value`.
- `aggregate_series` devuelve un `dict` y ordena sus argumentos como el resto de la librería.
- WLS por varianza pasa de la fase 2 al bloque 1b.
- `fit` devuelve `self`, y `transform` solo admite una lista cerrada de columnas.
- La receta de intervalos corrige el tamaño de la muestra y dice más límites.
- `aggregate_exog` iguala los tipos de dato.
- El suelo de las varianzas pasa a ser relativo.
- Queda escrito que `mint_shrink` resta la media a los residuos (decisión 12).

**Se corrige** en el texto: el "±1 %" con modelos globales, que `wls_struct` fuera "el más robusto" según la revisión de 2024, el método de BigQuery ML y varias celdas de la sección 3.

**Sin comprobar**: `ForecasterFoundation` (solo leído) y pandas 2.3.
