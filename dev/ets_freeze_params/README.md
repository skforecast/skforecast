# Batería de Ets: base frente a rama (BUG-ets-freeze-params)

Scripts de la comparación del 2026-12-01 entre `0.28.x` (`825993364`) y el commit
`5f020a070` de Javier (rama `docs/forecaster-finder`, #1550). Los resultados y su lectura
están en [`dev/roadmap_detalle/BUG-ets-freeze-params.md`](../roadmap_detalle/BUG-ets-freeze-params.md).
La carpeta se borra con la PR que cierre BUG-ets-freeze-params.

## Qué mide

`run_cases.py` genera 72 series (familias sintéticas, entre ellas la del fallo: trimestral
con tendencia decreciente y estacionalidad multiplicativa; semanales con `m=52`; y air
passengers, co2, El Niño, Nile y sunspots de `statsmodels`) y, para cada una:

- `fit` + `predict` con la serie completa: `Ets` automático, 14 modelos fijos (`ANN`,
  `AAN`, `AAdN`, `MNN`, `MAN`, `MAdN`, `ANA`, `AAA`, `AAdA`, `MNA`, `MAA`, `MNM`, `MAM`,
  `MAdM`) y 6 con parámetros de suavizado dados (la vía de los arranques extra con alpha
  fijo). 1.281 casos.
- `backtesting_stats` (4 bloques con reajuste, `freeze_params` True y False) del automático
  y de `ANN`, `MNN`, `AAA`, `MAN`, `MAM`, `MAdM` y `MAM` con parámetros dados. 992 casos.
- Los mismos reajustes, hechos a mano bloque a bloque (como `backtesting_stats`, copiando
  `best_params_` del primer ajuste con `freeze_params=True`), para ver en cada ajuste la
  verosimilitud y si es degenerado: con error o estacionalidad multiplicativos, alguna
  predicción a un paso no positiva, nivel final no positivo o, con estacionalidad
  multiplicativa, algún estado estacional final no positivo. 3.968 ajustes.

`Ets.model_.states` guarda solo el último vector de estados, no el camino: el criterio de
degenerado es una aproximación (no ve un nivel que cruza el cero y vuelve).

## Cómo repetirlo

Con el entorno de desarrollo, desde una carpeta de trabajo fuera del repositorio:

```bash
# Base: el paquete de la versión de referencia, exportado
git -C <repo> archive <commit_base> skforecast | tar -x -C base/
PYTHONHASHSEED=0 PYTHONPATH=base python <repo>/dev/ets_freeze_params/run_cases.py base.pkl
# Rama: el repositorio con el cambio
PYTHONHASHSEED=0 PYTHONPATH=<repo> python <repo>/dev/ets_freeze_params/run_cases.py branch.pkl

python <repo>/dev/ets_freeze_params/compare.py    # resumen y diferencias
python <repo>/dev/ets_freeze_params/fitdiff.py    # ajustes completos que cambian, por tamaño
python <repo>/dev/ets_freeze_params/folddiff.py   # reajustes por bloque, por tamaño
```

Cada ejecución tarda unos 40 minutos; las dos se pueden lanzar a la vez. El primer
renglón que imprime `run_cases.py` dice qué `skforecast` importa: compruébalo.

- `atbase.py` evalúa la verosimilitud (`_ets_likelihood`) del `skforecast` de `PYTHONPATH`
  en el óptimo que encontró la base, para los casos que empeoran: si da el mismo valor con
  la base y con la rama, ese óptimo es válido también para la rama.
- `variant_check.py` repite los casos problemáticos con otra versión del paquete en
  `PYTHONPATH` (el 2026-12-01: la rama con los arranques extra también con alpha libre,
  cambiando `if not par_free[0] and has_trend:` por `if has_trend:` en `ets()`).

Los scripts leen `base.pkl` y `branch.pkl` de la carpeta actual.
