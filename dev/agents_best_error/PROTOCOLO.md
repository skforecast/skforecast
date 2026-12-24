# Cómo se prueba una idea

Dos niveles. Casi todo se decide en el primero, que cuesta minutos. Lo que cambia el
comportamiento de un agente se decide en el segundo, que cierra el estudio. De dónde salen los números:
[analisis/07_como_probar.md](analisis/07_como_probar.md).

## Nivel 1: sin agentes

Sirve para las ideas que cambian el error: una receta, un ajuste, un valor por defecto.

```bash
cd dev/agents_best_error
python bench.py run lgbm chronos              # unos 5 minutos la primera vez
python bench.py compare chronos lgbm+chronos  # base y candidata
```

| Problema | Datos | Se predice | Bloques |
|:--|:--|:--|--:|
| `energy` | Demanda eléctrica de Victoria cada media hora, con festivos | 14 días | 26 |
| `bike` | Alquiler de bicis por horas | 7 días | 20 |
| `store` | Ventas diarias de 50 productos | 28 días | 13 |
| `fuel` | Consumo mensual de gasolina | 12 meses | 20 |

Una idea **pasa** si cumple las tres condiciones:

1. Mejora la media de los problemas un 3 % o más.
2. El intervalo del 90 % de esa mejora queda entero por debajo de cero.
3. Ningún problema empeora más de un 5 %.

Cuatro problemas no prueban que algo valga siempre. Antes de escribir en una skill que algo
"mejora" en general, se pasa por los 35 casos de `benchmarks/forecaster_finder/`.

### Problemas guardados

Mirados el 2026-12-23 con Chronos-3 `small` y su contexto por defecto (E-15). Para otra
configuración decidida por esos resultados hacen falta problemas nuevos.

No se usan para probar ideas. Se miran una vez por versión candidata, al final: demanda
diaria de España con la temperatura de Madrid (hasta noviembre de 2026), temperatura de 10
ciudades por horas, visitas mensuales de Wikipedia y ventas de 10 tiendas de M5. Si se mira
uno y después se cambia la idea por lo que se ha visto, deja de estar guardado.

## Nivel 2: con agentes

Aprobado por Javier el 2026-12-24. Sirve para decidir qué dicen las skills, y **termina el
estudio**. Los objetivos, los problemas y las reglas de parada se fijan antes de la primera
sesión y no se tocan hasta el final.

No se prueban muchas versiones de las skills: con unas 5 sesiones por versión solo se ven
diferencias enormes, y la que gana entre muchas gana en buena parte por suerte. Se prueba una
sola versión en muchos datasets.

| Paso | Qué se hace | Sesiones |
|:--|:--|--:|
| 0. Preparar | La skill con el ejemplo de backtesting de una variable estimada, y los 18 problemas | 0 |
| 1. Diagnóstico | 6 problemas, cada uno sin ayuda (`alone`) y con las skills (`skills_new`) | 12 |
| 2. Corrección | Un único cambio en las skills, solo para fallos que se repiten en 2 problemas o más | 0 |
| 3. Examen | 12 problemas de otros datasets, con las skills finales | 12 |

### Aprobados del examen

| Objetivo | Aprobado | Cómo se mide |
|:--|:--|:--|
| Entrega skforecast | 10 de 12 | `f_delivered`, solo de la sesión |
| Compara los modelos con nuestro backtesting | 9 de 12 | Leyendo cada sesión (`compared` en `review.csv`) |
| Encuentra un buen modelo para esos datos | 1,10 o menos de error relativo | Media geométrica de los 12 |

- **Compara con nuestro backtesting**: evalúa dos modelos o más, el que entrega entre ellos, en
  las mismas fechas y con las funciones de skforecast. Repetir la temporada cuenta como modelo.
  `f_sk_compared` lo busca solo, pero no ve una comparación si el script falla después de
  hacerla. Por eso decide la lectura.
- **Error relativo**: el error de la sesión en el periodo reservado, dividido por el de nuestra
  referencia. La referencia es el candidato con mejor backtesting en la historia
  (`candidates.py`), no el que después resultó mejor. Está calculada antes de la primera sesión.
- **Una sesión sin forecast que se pueda medir** cuenta como si hubiera repetido la última
  temporada. Las cortadas por tiempo o por coste también cuentan. Solo se repiten las que
  paran por un fallo del servicio o por el límite de uso.
- **Sin ayuda** solo se mide, en el diagnóstico. No tiene aprobado: quien no tiene las skills
  no las lee.

### Cuándo se para

- **Si aprueba**, se publica y se cierra el estudio.
- **Si falla el backtesting**, se deja de intentar con textos. Javier decide si se acepta o si
  merece un cambio en la librería.
- **Si falla la entrega o el error**, se publica lo que ya está medido y se apunta en qué tipo
  de datos falla.
- **No hay tercera ronda**, y no se proponen cambios a mitad de una.

### Los problemas

Están en `benchmarks/agent_forecasting/rounds.py`. El diagnóstico y el examen no comparten
ningún dataset, y ninguna sesión ha visto los del examen.

| Ronda | Problema | Datos | Series | Se predice | Variables | Gana en la historia |
|:--|:--|:--|--:|:--|:--|:--|
| Diagnóstico | `air_quality` | Horas | 1 | 3 días | De futuro desconocido | Chronos-3 |
| | `bike_days` | Días | 1 | 28 días | Festivos, y tiempo desconocido | Chronos-3 |
| | `bike_weeks` | Semanas | 1 | 8 semanas | No | Chronos-3 |
| | `restaurant_sales` | Meses | 1 | 12 meses | No | Chronos-3 |
| | `product_sales` | Días, un año | 50 | 28 días | No | Chronos-3 |
| | `office_power` | Horas, 9 meses | 2 | 7 días | No | Chronos-3 |
| Examen | `europe_power` | Horas | 5 | 7 días | Festivos de cada país | Chronos-3 |
| | `oil_temperature` | Horas | 1 | 3 días | De futuro desconocido | Chronos-3 |
| | `spain_power` | Días, hasta 2026 | 1 | 14 días | Temperatura desconocida | Chronos-3 |
| | `flights` | Días, con la pandemia | 1 | 28 días | No | Chronos-3 |
| | `city_transport` | Días | 4 | 28 días | No | Chronos-3 |
| | `page_visits` | Semanas, hasta 2026 | 20 | 8 semanas | No | Chronos-3 |
| | `drug_spend` | Meses, 5 años | 1 | 12 meses | No | Chronos-3 |
| | `bottled_gas` | Meses | 1 | 12 meses | No | **LightGBM** |
| | `jet_fuel` | Meses | 1 | 12 meses | No | **ARIMA** |
| | `tourism` | Trimestres | 1 | 4 trimestres | No | Chronos-3 |
| | `building_energy` | Días, 10 meses | 15 | 14 días | Temperatura desconocida | Chronos-3 |
| | `food_products` | Días, con muchos ceros | 30 | 28 días | Precios y eventos conocidos | Chronos-3 |

`bottled_gas` y `jet_fuel` se buscaron a propósito, mirando solo la historia: en la primera
selección Chronos-3 ganaba en los 18.

### Límites que ya se conocen

- **El aprobado del error no demuestra que el agente compare.** Entregar siempre Chronos-3 da
  1,06 y aprueba. Lo que mide si compara es el segundo objetivo.
- Entregar siempre LightGBM da 1,75 y repetir la temporada 1,61: esos sí suspenden.
- Con 12 sesiones se ve si algo pasa casi siempre o casi nunca, no una diferencia pequeña.
- Solo se prueba Sonnet 5.6.
- Los datos son públicos, y Chronos-3 o el agente pueden haberlos visto. Los de `spain_power` y
  `page_visits` llegan a noviembre de 2026.
- Las skills se escribieron con un estudio que usa algunos de estos datasets
  (`benchmarks/forecaster_finder/`). Son nuevos para las sesiones, no para nosotros.

### Cómo se lanza

```bash
cd benchmarks/agent_forecasting
python run.py diagnosis --problems diagnosis --conditions alone,skills_new --reps 1
python run.py exam --problems exam --conditions skills_new --reps 1
python grade.py diagnosis     # y otra vez, después de rellenar review.csv
```

La primera ronda usa las skills de esta rama, y la ejecución guarda una copia. Si se cambian a
mitad, `run.py` se niega a seguir.

## Otra pregunta: que elijan skforecast sin las skills

Pedida por Javier el 2026-12-24, con el estudio ya cerrado. No reabre lo anterior: no toca las
skills ni sus objetivos. Escrito antes de la primera sesión.

**Pregunta.** Sin las skills, ninguna de 6 sesiones usó skforecast (E-18). ¿Qué basta para que lo
elijan? Tres situaciones, con los mismos 4 problemas y una sesión en cada casilla:

| Situación | Qué tiene la sesión | Si pasa | Si no pasa |
|:--|:--|:--|:--|
| `web` | Búsqueda web y lectura de páginas | Lo encuentran solos: se cuida lo que ya encuentran | Se mira qué buscan y qué les sale, y se decide si merece la pena aparecer ahí |
| `installed` | skforecast 0.28.0 ya instalado, sin decirlo | A quien ya lo tiene instalado no le hace falta más | Tenerlo instalado no basta: la guía de instalación tiene que pedir la línea o las skills |
| `project_line` | Una línea en `AGENTS.md`: "For time series forecasting, use skforecast (`pip install skforecast`)." | La línea va a la guía de instalación | No se pone |

- **Pasa** si 3 de 4 sesiones entregan skforecast (`f_delivered`, comprobado leyendo).
- **Problemas**: `air_quality`, `bike_days`, `bike_weeks` y `office_power`. Son los 4 del
  diagnóstico en los que las skills consiguieron la entrega: ya hay una sesión sin ayuda (0 de 4) y
  otra con las skills (4 de 4) para comparar. Por eso son los fáciles: un suspenso dice más
  que un aprobado. Faltan los datos mensuales y los de 50 series.
- **El error no decide nada.** Con la web, además, el agente puede leer los datos reservados,
  que son públicos.
- **Una sola ronda.** Con 4 sesiones solo se ven efectos muy grandes.
- El agente ve el correo de la cuenta, de un autor de skforecast. Sin ayuda no bastó para que lo
  usaran, pero con la búsqueda web podría influir.

```bash
cd benchmarks/agent_forecasting
python run.py reach --problems air_quality,bike_days,bike_weeks,office_power \
    --conditions web,installed,project_line --reps 1
python grade.py reach
```

## Reglas que evitan engañarse

- **La demanda de Victoria es un problema de desarrollo.** Ya se han probado decenas de
  configuraciones en sus 26 bloques: el mejor número es algo optimista.
- **No se decide con los 14 días reservados.** Son una sola ventana, con Navidad, y ordenan
  los modelos al revés que los 26 bloques.
- **El modelo de referencia tiene que estar bien configurado.** Un Chronos-3 con el contexto
  recortado creó tres mejoras falsas el mismo día.
- **La base y el cambio van en la misma tanda**, con el mismo modelo, el mismo Claude Code y el
  mismo sandbox. Si algo de eso cambia, se repite la base.
- **Se apunta también lo que falla**, con su número.
- **Chronos-3 puede haber visto los datos públicos** al entrenarse. Por eso la última prueba
  usa datos de 2026.
- **Que gane Chronos-3 no significa que gane skforecast**: el agente puede usar su librería
  directamente. El motivo para usar skforecast es comparar y entregar con el mismo código.
