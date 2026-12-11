# BUG-ets-freeze-params

Detalle de la fila BUG-ets-freeze-params de [`dev/ROADMAP.md`](../ROADMAP.md) (sección 7).
La prioridad, lo que requiere y el orden están en la fila. Este fichero se borra con la PR
que cierre la fila, junto con la carpeta de sus scripts, `dev/ets_freeze_params/`.

## Estado vigente (2026-12-01)

- **El fallo**: con error o estacionalidad multiplicativos, la verosimilitud de `Ets` acepta
  niveles y predicciones a un paso no positivos, y el término `log(abs(yhat))` premia las
  predicciones cercanas a cero. El optimizador puede acabar en un modelo sin sentido. Pasa
  sobre todo al reajustar con los parámetros de suavizado de un ajuste anterior y reestimar
  solo los estados iniciales, que es lo que hace `backtesting_stats` con
  `freeze_params=True` (valor por defecto) y un `Ets` automático: predicciones del orden de
  -1e10 desde el segundo bloque. Existe desde la 0.27.0 (cuando `freeze_params` empezó a
  congelar de verdad), así que no es una regresión de la 0.28 y no bloquea su publicación.
- **Remedio para los usuarios**: `freeze_params=False`. En la batería, todos los ajustes
  degenerados salieron con `freeze_params=True`.
- **Arreglo de Javier**: commit `5f020a070` de la rama `docs/forecaster-finder` (#1550),
  descrito abajo. Arregla el fallo, pero empeora o rechaza algunos ajustes válidos de
  modelos multiplicativos con `model` fijado (batería del 2026-12-01).
- **Fuera de #1550 desde el 2026-12-10**: Joaquín decidió el 2026-12-01 que el arreglo no
  entrara en la 0.28.0, y la rama `docs/forecaster-finder` volvió a dejar el código de `Ets`
  (`_ets.py`, `_ets_base.py`, sus tests y `test_backtesting_stats.py`) como en `0.28.x`. El arreglo queda sin versión asignada,
  para decidir con Javier entre él y la propuesta en dos fases de abajo. El commit
  `5f020a070` sigue en la historia de esa rama (y en `refs/pull/1550/head` de GitHub): si
  la PR se fusiona con squash y la rama se borra, se lee desde ahí.
  QW-ets-m-over-24-silent va en el mismo commit y se retiró con él.
- **Propuesta, por valorar con Javier**: ajustar en dos fases (abajo). Sin implementar ni
  medir.

## El arreglo de `5f020a070`

Ficheros: `skforecast/stats/exponential_smoothing/_ets_base.py`, `skforecast/stats/_ets.py`,
tests en `test_ets_base.py`, `tests_ets/test_fit.py` y `test_backtesting_stats.py`, notas de
la versión, `skills/statistical-models/SKILL.md` y los `llms-full.txt` regenerados. No toca
nada de Arima ni de la página del selector. Se aplica sobre `0.28.x` (`825993364`) con dos
conflictos triviales: los tests que añadió #1556 en `test_backtesting_stats.py` y la línea
de #1556 en "Before upgrading" (conservar los dos bloques).

- `_ets_step` recibe `check_positive`. Cuando el modelo se ajusta (`_ets_likelihood`), un
  paso no es válido si, con estacionalidad multiplicativa, el nivel (con la tendencia) o el
  estado estacional no son positivos, o, con error multiplicativo, la predicción a un paso
  no es positiva. Un paso no válido da la penalización, `ETS_PENALTY = 1e10`. La simulación
  de los intervalos no lo comprueba.
- Con alpha fijo y tendencia, los estados iniciales se buscan también desde la tendencia
  de toda la serie (`trend_init='whole'`) y sin tendencia (`'flat'`), además de desde la de
  las primeras observaciones, como en R.
- `ets()` da `ValueError` si el optimizador no encuentra ningún punto válido (en
  `auto_ets`, ese candidato se salta).
- QW-ets-m-over-24-silent: `auto_ets` da `IgnoredArgumentWarning` cuando `m > 24`.

Medida de Javier en la rama (skforecast 0.28.0, numpy 2.5.5, pandas 3.1.1, numba 0.68.1),
con `Ets` automático: en `australia_tourism`, predicciones de -1e10 en 8 de las 304 series
y en 3 de 60 sintéticas; 912 reajustes, verosimilitud mejor en 34, igual en 873 y peor en
ninguno; los modelos seleccionados no cambian. Origen: revisión independiente del estudio
del selector, hallazgo H4 (`58e09f9:dev/forecaster_finder/REVISION.md`, en la historia de
la rama `docs/forecaster-finder`; si la rama se aplasta al fusionarla, citarlo por el commit
de la fusión).

## Batería del 2026-12-01: `0.28.x` frente a `5f020a070`

Python 3.13.18, numpy 2.5.5, pandas 2.3.3, scipy 1.18.1, numba 0.68.0, statsmodels 0.15.0,
Windows. Base: `825993364` exportado; rama: `825993364` con `5f020a070`. Qué mide y cómo
repetirla: [`dev/ets_freeze_params/README.md`](../ets_freeze_params/README.md).

| | Casos | Idénticos | Redondeo (\|Δ loglik\| ≤ 1e-3) | Degenerado arreglado | Mejor | Peor | `ValueError` nuevo |
|---|---|---|---|---|---|---|---|
| `fit` + `predict`, serie completa | 1.281 | 1.190 (+4 solo con el aviso de `m=52`) | 80 | 0 | 1 | 3 | 3 |
| Reajustes por bloque | 3.968 | 3.565 | 381 | 6 | 10 | 6 | 0 |
| `backtesting_stats` | 992 | 802 (+8 solo con el aviso de `m=52`) | 168 (predicciones a menos de 1e-3 relativo) | 4 | 4 | 6 | 0 |

En `backtesting_stats`, "mejor" y "peor" son las diferencias de más de 1e-3 en las
predicciones que no vienen de un ajuste degenerado; los modelos fijos dan lo mismo con
`freeze_params` True y False, así que cada caso cuenta dos veces.

- **El fallo se arregla**: 4 `backtesting_stats` de `Ets` automático con
  `freeze_params=True` tenían bloques degenerados en la base (MAE de 40,9, 74,1, 48,5 y
  3,0e7, con predicciones de hasta -1,6e8); con la rama, 12,0, 11,5, 12,7 y 1,25.
- **La selección automática no empeora en ningún caso**; cambia de modelo en un reajuste
  (MNM a MNA, con mejor verosimilitud y predicciones a 5e-5 relativo).
- **Modelos de error aditivo**: idénticos bit a bit.
- **Redondeo**: unos 460 ajustes de error multiplicativo cambian en los últimos dígitos
  (predicciones por debajo de 1e-6 relativo en la mayoría, 1e-3 como mucho): el óptimo es
  el mismo, pero el optimizador llega por otro camino porque puntos que la base visitaba
  ahora dan la penalización. La frase "The other fits are unchanged" de las notas del
  commit no es cierta.
- **Ajustes válidos que empeoran, todos con un `model` multiplicativo fijado**:

  | Serie | Modelo | Qué pasa |
  |---|---|---|
  | `q_tozero_3` | `MAA` | log-verosimilitud −5,36 |
  | `sunspots_pos` | `MAdN` | −1,97 |
  | `q_dec_14` | `MAdN` | −0,57 |
  | `q_dec_16` (bloque 1) | `MAN` | −1,93; MAE de 12,52 a 12,93 |
  | `q_dec_12` (bloque 0) | `MAN` | −1,02; MAE de 12,73 a 13,34 |
  | `d_low_2` (bloque 2) | `MAM` | −0,23; MAE de 0,343 a 0,362 |
  | `q_tozero_1`, `q_tozero_4`, `q_tozero_6` | `MAA` | la base ajusta, la rama da `ValueError` |

  Los nombres son los de `run_cases.py`. En los 9, la verosimilitud de la rama da en el
  óptimo de la base el mismo valor finito que la de la base (`atbase.py`): ese óptimo es
  válido también con el criterio nuevo, pero el optimizador no llega a él.
- **Ajustes que mejoran sin ser degenerados**: `sunspots_pos` `MAN`, +48,4 en la serie
  completa y +39,7 en un bloque (con peor MAE en ese backtest: de 47,3 a 54,4), y
  `d_low_1` `MAdM`, +0,27.
- **Notebooks de `docs/`**: ninguno usa `Ets` con `m > 24`; los que usan `Ets`
  (`forecasting-ets`, `forecasting-statistical-models`, `comparing-forecasting-models`)
  podrían cambiar en los últimos dígitos con modelos multiplicativos. No se ejecutaron.
- **Tests de la rama**: `skforecast/stats` y `test_backtesting_stats.py`, 985 passed con
  pandas 2.3.3 y con 3.1.1.

### Por qué empeoran

L-BFGS-B y Nelder-Mead buscan siguiendo los valores de la función objetivo. En la zona no
válida, la rama devuelve siempre 1e10, una meseta plana. Si los puntos de partida caen en
ella (por ejemplo, en una serie que baja hacia cero, la tendencia de las primeras
observaciones, prolongada, lleva el nivel por debajo de cero), el optimizador no sabe hacia
dónde moverse: da `ValueError`, o rodea la pared y se para en una solución válida peor.
Antes, esa zona tenía valores finitos (sin sentido, pero con pendiente) que a veces
llevaban de vuelta a la zona válida. Los arranques extra de Javier cubren solo el caso de
alpha fijo. Usarlos también con alpha libre (`variant_check.py`) recupera 3 de los 9 casos
(`q_tozero_3` `MAA`, `q_dec_12` y `q_dec_16` `MAN`), no los `ValueError` ni los `MAdN` y
`MAM`, y mantiene el arreglo: no basta.

## Qué hace R (`forecast::ets`)

Leído en el código de la rama `master` de `robjhyndman/forecast` el 2026-12-01
(`R/ets.R`, `src/etscalc.c`, `src/etsTargetFunction.cpp`); no se ejecutó R.

- Igual que skforecast 0.28.x: con error multiplicativo suma `log(fabs(f))` a la
  verosimilitud y no comprueba el signo del nivel, de los estados estacionales ni de las
  predicciones a lo largo de la serie. Solo evita dividir por casi cero (divisor menor que
  1e-10: usa 1e10).
- Devuelve `Inf` con parámetros fuera de los límites o no admisibles, con estados
  estacionales iniciales negativos en estacionalidad multiplicativa, y cuando la
  predicción no está definida (tendencia multiplicativa con pendiente negativa).
- Rechaza el error multiplicativo si algún dato es cero o negativo, como skforecast.
- `ets(y, model = fit)` mantiene alpha, beta, gamma y phi y reestima los estados
  iniciales: es el reajuste de `freeze_params`, así que en principio R tiene el mismo
  hueco (no comprobado ejecutándolo).
- Optimiza con Nelder-Mead, que no usa pendientes; la meseta de `Inf` le afecta menos que a
  L-BFGS-B.

El criterio de `5f020a070` es más estricto que el de R: los ajustes que empeoran o fallan
son ajustes que R aceptaría, y quien compare con R lo verá.

## Propuesta: ajustar en dos fases (por valorar con Javier)

1. Ajustar como en la 0.28.x (como R), sin la comprobación.
2. Comprobar el resultado con el criterio de `5f020a070`: una pasada por la serie.
3. Si es válido, se queda. Si no, ajustar con la comprobación y los arranques extra de
   Javier.

Lo que se espera (sin medir): los ajustes no degenerados, idénticos bit a bit a la 0.28.x
(sin las ~460 diferencias de redondeo, los 6 que empeoran ni los 3 `ValueError`), y el
fallo arreglado, porque esos ajustes no pasan la comprobación. Solo los degenerados se
optimizan dos veces. Coste estimado: medio día (pasar el indicador de comprobación desde
`_ets_likelihood` hasta el objetivo y su gradiente, que hoy la fijan a `True`, y la segunda
fase en `ets()`), tests de un caso igual que antes y uno degenerado corregido, y repetir
la batería esperando idénticos todos los no degenerados. Si entra, corregir las notas del
commit (la línea de "Before upgrading" pasaría a ser cierta: solo cambian los ajustes que
estaban rotos).

Alternativas valoradas: una penalización con pendiente (que crezca con la distancia a la
zona válida; sin probar, y cambiaría también los ajustes no degenerados) y los arranques
extra con alpha libre (probado, recupera 3 de 9).
