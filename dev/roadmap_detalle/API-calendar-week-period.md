# API-calendar-week-period

Detalle de la fila API-calendar-week-period de [`dev/ROADMAP.md`](../ROADMAP.md)
(sección 6). La prioridad, lo que requiere y el orden están en la fila. Este fichero se
borra con la PR que cierre la fila.

## Estado vigente (2026-12-05)

- **Propuesta, por valorar**: cambiar el valor por defecto de `max_values['week']` de 53 a
  52 en `CalendarFeatures` y `create_calendar_features` (codificaciones `'cyclical'` y
  `'spline'`; con `'onehot'` la columna `week_53` se mantiene). Sin implementar.
- **Por qué 53 hoy**: la sección Notes del docstring de `create_calendar_features` lo
  defiende como "strictly preferable" a 52, porque con 52 la semana ISO 53 cae en la misma
  posición que la semana 1.
- **Argumento a favor de 52**: la feature representa el ciclo anual, que dura unas 52,18
  semanas. La semana ISO 53 (finales de diciembre o principios de enero) está justo entre
  la semana 52 y la semana 1 siguiente, así que con 52 solo unos días cada 5 o 6 años
  quedan una semana desplazados. Con 53, en los años de 52 semanas (el 82 %) el año ocupa
  52/53 de la circunferencia y queda un hueco entre la semana 52 y la 1 (el "phantom gap"
  del docstring, de un 12 % para `week`).
- **Medido el 2026-12-05 (error de fase)**: para cada día de 2000 a 2030, distancia
  circular entre la posición de su semana (`2π·semana/periodo`) y la posición del día en
  su año (`2π·(día del año − 1)/días del año`), quitando la rotación constante (un modelo
  la absorbe). Error medio de 2,30 días con 52 y de 2,62 con 53 (percentil 95: 5,37 y
  6,24; máximo: 7,39 y 8,99). La mayor parte del error es la resolución de una semana,
  igual con los dos periodos. Script abajo.
- **Indicio en los artículos de cienciadedatos.net** (2026-12-05, skforecast 0.27.0 y
  pandas 2.3.3, al sustituir feature_engine por `CalendarFeatures`; una sola ejecución
  con semilla, no es un benchmark):
  - py66 (ventas diarias con estacionalidad anual fuerte, LightGBM): MAPE de validación
    0,0740 con 52 y 0,0848 con 53.
  - py54 (red recurrente con exógenas, bike_sharing horario): MAE 49,7 con 52 y 66,4 con
    53, pero el early stopping para en la época 40 con 52 y en la 18 con 53. El modelo es
    muy sensible a cambios pequeños, así que no cuenta como prueba.
  - py62 (anomalías, HistGradientBoosting) y py68 (red recurrente, 1578 series diarias):
    casi sin cambios (py68: MAE 698 en los dos casos, sesgo -905 con 52 y -836 con 53).
- **`day_of_year` (366 frente a 365)**: no se propone cambiarlo. Con el mismo cálculo, 365
  tiene menos error medio (0,20 días frente a 0,29) pero más error máximo (0,87 frente a
  0,63).
- **Falta**: un benchmark con varios datasets con estacionalidad anual, varios estimadores
  y semillas, comparando 52 y 53 con codificación cíclica y spline. Si se cambia el valor
  por defecto, cambian los resultados de los usuarios que no fijan `max_values`: va al
  changelog, y hay que reescribir la sección Notes del docstring y la guía de usuario de
  las features de calendario.
- **Sin comprobar**: el efecto con `encoding='spline'` (`n_knots` por defecto es
  `max_values[feature] + 1`).

## Script del error de fase

Solo biblioteca estándar de Python.

```python
import math
from datetime import date, timedelta

days = []
d = date(2000, 1, 1)
while d <= date(2030, 12, 31):
    days.append(d)
    d += timedelta(days=1)


def circ(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


for period, feature in [(52, 'week'), (53, 'week'), (365, 'doy'), (366, 'doy')]:
    errs = []
    for d in days:
        leap = d.year % 4 == 0 and (d.year % 100 != 0 or d.year % 400 == 0)
        n_days = 366 if leap else 365
        true = 2 * math.pi * (d.timetuple().tm_yday - 1) / n_days
        value = d.isocalendar()[1] if feature == 'week' else d.timetuple().tm_yday
        errs.append(circ(2 * math.pi * value / period - true))
    mean = math.atan2(
        sum(map(math.sin, errs)) / len(errs), sum(map(math.cos, errs)) / len(errs)
    )
    dev = sorted(abs(circ(e - mean)) * 365.25 / (2 * math.pi) for e in errs)
    print(f'{feature} {period}: media {sum(dev) / len(dev):.2f}, '
          f'p95 {dev[int(0.95 * len(dev))]:.2f}, máximo {dev[-1]:.2f}')
```
