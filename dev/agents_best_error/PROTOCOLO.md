# Cómo se prueba una idea

Dos niveles. Casi todo se decide en el primero, que cuesta minutos. Solo lo que cambia el
comportamiento de un agente llega al segundo. De dónde salen los números:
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

Sirve para las ideas que cambian lo que hace un agente: una skill, un texto del MCP, una
función nueva.

1. Se lanzan 3 sesiones con lo publicado y 3 con el cambio, intercaladas.
2. Si ninguna de las 3 nuevas llega a la etapa buscada, la idea se descarta.
3. Si alguna llega, se completan 6 y 6.
4. **Pasa** con 4 de 6 frente a 0 de 6. Con 1 de 6 en la base hacen falta 5 de 6. Con 3 y 3
   sesiones ningún resultado es concluyente.
5. **Se para antes** si la idea ya casi no puede pasar: con 2 sesiones de la base en la etapa
   buscada harían falta 6 de 6, y con 3 ya no pasa ni así. Las sesiones que quedan se gastan
   en otra pregunta.

**Con qué problema.** Por defecto `bike_rentals`: alquiler de bicis por horas, 7 días. Con
`energy_demand` una sesión dura entre 12 y 45 minutos: las largas esperan a que Chronos-3
prediga en la CPU, y lo que se quiere saber (qué librería usa y con qué evalúa) no depende de
eso. Las 3 y 3 sesiones de cada problema se suman para llegar a las 6 y 6. El límite por
sesión es de 90 minutos en los dos.

La etapa se lee sola de cada sesión: consideró skforecast, lo instaló, lo escribió, lo
ejecutó, evaluó con su backtesting y lo entregó.

El error se mira siempre junto a la adopción. Una skill que consigue que el agente copie un
modelo peor no es un éxito.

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
