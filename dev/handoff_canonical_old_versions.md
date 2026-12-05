# Traspaso: URL canónica de las versiones antiguas de skforecast.org hacia `/latest/`

## 1. Estado

- **Fecha:** 2026-12-05. **Rama:** `docs/canonical-old-versions`, creada desde `origin/0.28.x` (`511f0ef`).
- **Qué hay en la rama:** solo este fichero, en un commit subido a `origin`. No hay script, ni cambios en `tools/docs/`, ni PR.
- **`gh-pages` no se ha tocado.** Todo lo de abajo se comprobó sobre `origin/gh-pages` = `2b6b483` en un clon parcial desechable (ya no existe) y contra la web en vivo, en una sesión en la nube que trabajó en modo solo lectura.
- **Dónde sigue:** en una sesión local, con la identidad de git y las credenciales del autor. Fila del roadmap: `DOC-old-versions-canonical` ([detalle](roadmap_detalle/DOC-old-versions-canonical.md)).
- **Borrar este fichero antes de fusionar el PR.**

## 2. Objetivo y decisiones

**Problema.** `mike` publica cada versión en una carpeta de `gh-pages`, que Netlify sirve en skforecast.org. Las versiones 0.21.0 a 0.27.0 declaran el canónico en `/latest/`. Las 13 versiones 0.12.0 a 0.20.1 no: de la 0.14.0 a la 0.20.1 declaran su propia URL, y de la 0.12.0 a la 0.13.0 declaran `joaquinamatrodrigo.github.io`, un dominio que ya no existe. Según Search Console (4 jun a 5 dic 2026), más de la mitad de los clics y de las impresiones van a URL de versiones antiguas.

**Objetivo.** Que cada página de esas 13 versiones declare como canónica su página equivalente en `https://skforecast.org/latest/`, todas a la vez, cambiando solo el valor `href` de la etiqueta canónica.

**Decisiones tomadas por el autor:**

| Decisión | Motivo y alternativa descartada |
| --- | --- |
| Todo se ejecuta en local; la sesión en la nube solo deja este traspaso | Un solo entorno y una sola identidad de git; sin depender de un contenedor efímero ni del permiso de push a `gh-pages` desde la nube. Descartado: repartir el trabajo entre la nube y local. |
| Los canónicos usan minúsculas y la forma con `.html` | Netlify responde con 301 a cualquier URL con mayúsculas (`tools/docs/hooks/page_meta.py`); `latest` ya usa esa forma. |
| Si no hay equivalente real, nunca se apunta a la portada ni a otra página | Un canónico a una página distinta es una señal falsa para Google. |
| Correspondencias extra: clases de la API renombradas, `authors` y `plot-forecaster-residuals` | Mismo criterio que `forecasterautoreg` → `forecasterrecursive`. Descartado: `custom-predictors` → `window-features-and-custom-features` (documenta otra API). |
| Las páginas sin equivalente cuyo canónico es de `github.io` pasan a canónico propio en `skforecast.org`, en minúsculas | El dominio antiguo ya no existe. Es lo que ya tienen las páginas sin equivalente de la 0.14.0 en adelante. Descartado: dejarlas como están. |
| Las mayúsculas de los canónicos de 0.21.0 a 0.25.0 se corrigen con el mismo script, en un segundo commit | Hoy apuntan a `/latest/api/ForecasterRecursive.html`, que redirige con 301. Commit aparte para poder revertirlo por separado. |
| Los `sitemap.xml` de las versiones antiguas no se tocan | `robots.txt` solo declara el de `latest`, y cambiarlos rompería la garantía "solo la línea del canónico". |
| El texto del banner se corrige solo en la plantilla, en un commit aparte del PR | El banner ya publicado tiene marcado distinto según la versión; sería otra reescritura masiva. |

**Pendiente de confirmar por el autor** (propuesto, sin respuesta explícita): tratar `faq/profiling-skforecast` como "sin equivalente". Existe en `latest` (0.27.0), pero la 0.28.x la eliminó (PR 1557, `docs/releases/releases.md`), así que daría 404 en `/latest/` al desplegar la 0.28.0. La regla general propuesta: un destino solo vale si existe en `latest/` del clon y además tiene fuente en `docs/` del repositorio.

## 3. Hecho: investigación (no hay código)

### 3.1 Qué toca `mike` 2.2.0

Leído en el código del wheel 2.2.0 y confirmado con una simulación sobre el clon (rama local desechable, sin push).

| Comando | Qué escribe en el commit (`mike/commands.py`) |
| --- | --- |
| `deploy V [alias]` (l. 98-124) | Un commit de `git fast-import` sobre la punta de la rama: borra `V/` y `alias/`, añade cada fichero del build en `V/` y, con `alias_type: copy`, también en `alias/`; reescribe `versions.json` y `.nojekyll`. |
| `--update-aliases` | Solo cambia a qué versión pertenece el alias en `versions.json` (`versions.py`, `add`). La carpeta de la versión que pierde el alias no se toca. |
| `alias V A` (l. 166-217) | Borra `A/`, copia `V/` a `A/`, `versions.json`. |
| `set-default` (l. 280-302) | Solo `index.html` de la raíz. |
| `delete V` (l. 127-163) | Borra `V/` y sus alias, `versions.json`. `delete --all` borra la rama entera. |
| `retitle`, `props` | Solo `versions.json`. |

- **Sin force push:** `git_utils.push_branch` ejecuta `git push -- origin gh-pages` (`git_utils.py` l. 170-175).
- **Sin fetch:** `update_from_upstream` (l. 155-167) compara la rama local con la referencia local `origin/gh-pages`: si va por detrás la adelanta, si ha divergido aborta. Por eso hay que hacer `git fetch origin` antes de desplegar.
- **Simulación:** `deploy 9.9.9` cambió solo `9.9.9/` y `versions.json`; `deploy --update-aliases 9.9.10 latest` añadió `9.9.10/` y `latest/`; `set-default`, solo `index.html`; `alias`, solo la carpeta del alias; `delete`, solo la carpeta borrada. Los hashes de árbol de las demás carpetas de versión no cambiaron en ningún paso.

**Conclusión.** Un commit que solo modifica ficheros dentro de `0.12.0/` … `0.20.1/` no entra en conflicto de contenido con un `mike deploy` de otra versión ni puede ser sobrescrito por él. Solo puede haber una carrera de orden: el segundo push se rechaza (no fast-forward), sin pérdida de datos. Si alguien vuelve a desplegar una versión antigua, `mike` sustituye su carpeta entera; si se construye desde su tag, cuyo `mkdocs.yml` no tiene `canonical_version`, vuelve el canónico propio y hay que pasar el script otra vez (es idempotente).

### 3.2 Publicación y Netlify

- La documentación se publica con `mike deploy --push --update-aliases <versión> latest` desde un clon local. Netlify hace despliegue continuo de `gh-pages`, sin comando de build (confirmado por el autor).
- En vivo, `funding.json` y `robots.txt` son idénticos a `gh-pages` HEAD. Cabeceras `cache-control: public,max-age=0,must-revalidate` y `etag`: no hay caché que invalidar.
- Netlify reescribe al servir los `<a href>` internos a URL sin `.html` y en minúsculas (Pretty URLs), pero no toca `<link rel="canonical">`.
- GitHub no recibe estados de despliegue de Netlify: el fin del despliegue se comprueba por contenido, con `curl`.
- Sin medir: cuánto tarda un despliegue.

### 3.3 Inventario de las 13 versiones (1.060 HTML)

| Versión | HTML | Con 1 canónico | Sin canónico | Canónico actual |
| --- | --- | --- | --- | --- |
| 0.12.0 / 0.12.1 / 0.13.0 | 64 / 66 / 68 | 62 / 64 / 66 | 2 / 2 / 2 | `https://joaquinamatrodrigo.github.io/skforecast/<v>/<ruta>` |
| 0.14.0 | 70 | 68 | 2 | propia |
| 0.15.0 / 0.15.1 / 0.16.0 | 81 cada una | 79 | 2 | propia |
| 0.17.0 / 0.18.0 | 86 / 88 | 82 / 84 | 4 / 4 | propia |
| 0.19.0 / 0.19.1 / 0.20.0 | 94 cada una | 90 | 4 | propia |
| 0.20.1 | 93 | 90 | 3 | propia |

- 1.023 páginas con exactamente un canónico; ninguna con varios. Las 37 sin canónico son `404.html` y plantillas publicadas por error (`overrides/main.html`, `overrides/404.html`, `overrides/partials/outdated.html`): no se tocan.
- La etiqueta es siempre `<link rel="canonical" href="…">`, sola en su línea (la 15). Su `href` coincide byte a byte con `https://skforecast.org/<v>/<ruta del fichero>` o con `https://joaquinamatrodrigo.github.io/skforecast/<v>/<ruta del fichero>`, con las mayúsculas del nombre del fichero (comprobado en las 1.023).
- No hay `og:url`, `twitter:url`, `link rel=alternate`, JSON-LD ni `<base>` en estas versiones; `rel=prev` y `rel=next` son relativos. No hay ninguna otra etiqueta que cambiar.
- No hay páginas de redirección de `mkdocs-redirects`. `search/` y `assets/` no contienen HTML. Todo es UTF-8 sin BOM; los únicos ficheros con CRLF son plantillas de `overrides/`.
- Cada versión tiene `sitemap.xml`, `sitemap.xml.gz` y `404.html`.
- `latest` (0.27.0): 108 HTML, 100 con canónico, todos con la forma `https://skforecast.org/latest/<ruta en minúsculas>`. Las 100 URL devolvieron 200 sin redirección (`HEAD`, 1 s de pausa).

### 3.4 Correspondencias

Regla: ruta del fichero en minúsculas; si existe en `latest`, ese es el destino. Si no, la tabla de renombradas. Si tampoco, sin equivalente.

**Renombradas (21 rutas, 79 ficheros).** Revisadas por título y secciones.

| Ruta antigua | Ruta en `latest` | Versiones | Origen |
| --- | --- | --- | --- |
| `user_guides/autoregresive-forecaster.html` | `user_guides/autoregressive-forecaster.html` | 0.12.0 a 0.19.1 (11) | autor |
| `user_guides/probabilistic-forecasting.html` | `user_guides/probabilistic-forecasting-overview.html` | 0.12.0 a 0.14.0 (4) | autor |
| `api/forecasterautoreg.html` | `api/forecasterrecursive.html` | 0.12.0 a 0.13.0 (3) | autor |
| `examples/examples.html` | `examples/examples_english.html` | 0.12.0 a 0.13.0 (3) | autor |
| `user_guides/user-guides.html` | `user_guides/table-of-contents.html` | 0.12.1 a 0.13.0 (2) | autor |
| `introduction-forecasting/forecaster-parameters.html` | `quick-start/forecaster-parameters.html` | 0.12.0 (1) | autor |
| `api/sarimax.html` | `api/stats.html` | 0.12.0 a 0.18.0 (9) | autor |
| `api/model_selection_multiseries.html` | `api/model_selection.html` | 0.12.0 a 0.13.0 (3) | autor |
| `faq/time-series-differentiation.html` | `user_guides/time-series-differentiation.html` | 0.12.0 a 0.13.0 (3) | autor |
| `introduction-forecasting/forecaster-attributes.html` | `quick-start/forecaster-attributes.html` | 0.12.0 (1) | movida, mismo contenido |
| `user_guides/quick-start-skforecast.html` | `quick-start/quick-start-skforecast.html` | 0.12.0 (1) | movida, mismo contenido |
| `faq/stacking-ensemble-models-forecasting.html` | `user_guides/stacking-ensemble-models-forecasting.html` | 0.12.0 a 0.13.0 (3) | movida, mismo contenido |
| `faq/faq.html` | `faq/table-of-contents.html` | 0.12.0 a 0.13.0 (3) | movida, mismo contenido |
| `api/forecasterautoregdirect.html` | `api/forecasterdirect.html` | 0.12.0 a 0.13.0 (3) | clase renombrada |
| `api/forecastermultiseries.html` | `api/forecasterrecursivemultiseries.html` | 0.12.0 a 0.13.0 (3) | clase renombrada |
| `api/forecastermultivariate.html` | `api/forecasterdirectmultivariate.html` | 0.12.0 a 0.13.0 (3) | clase renombrada |
| `api/forecasterbaseline.html` | `api/forecasterequivalentdate.html` | 0.12.0 a 0.13.0 (3) | la página documenta `ForecasterEquivalentDate` |
| `api/forecastersarimax.html` | `api/forecasterstats.html` | 0.12.0 a 0.19.1 (11) | clase sustituida en la 0.19.0 |
| `api/model_selection_sarimax.html` | `api/model_selection.html` | 0.12.0 a 0.13.0 (3) | módulo integrado |
| `authors/authors.html` | `more/about-skforecast.html` | 0.12.0 a 0.14.0 (4) | la página nueva contiene las mismas secciones |
| `user_guides/plot-forecaster-residuals.html` | `user_guides/plotting.html` | 0.12.0 a 0.12.1 (2) | renombrada y ampliada en la 0.13.0 |

**Sin equivalente (6 rutas, 34 ficheros).**

| Ruta | Versiones | Qué se hace |
| --- | --- | --- |
| `api/forecasterautoregcustom.html` | 0.12.0 a 0.13.0 (3) | canónico propio en `skforecast.org` |
| `api/forecastermultiseriescustom.html` | 0.12.0 a 0.13.0 (3) | canónico propio en `skforecast.org` |
| `user_guides/custom-predictors.html` | 0.12.0 a 0.12.1 (2) | canónico propio en `skforecast.org` |
| `faq/profiling-skforecast.html` | 0.12.0 a 0.13.0 (3) | canónico propio en `skforecast.org` |
| `faq/profiling-skforecast.html` | 0.14.0 a 0.20.1 (10) | no se toca (ya declara su URL) |
| `user_guides/rolling_skewness.html` | 0.14.0 a 0.20.1 (10) | no se toca |
| `faq/benchmark-statistical-models.html` | 0.19.0 a 0.20.0 (3) | no se toca (convive con `faq/skforecast-benchmark`, que es otra página) |

El canónico propio es `https://skforecast.org/<v>/<ruta en minúsculas>`; las cuatro URL probadas devolvieron 200 sin redirección.

**Recuento esperado del primer commit: 1.000 ficheros** (989 hacia `/latest/`: 910 por misma ruta y 79 renombradas; 11 a canónico propio). 23 con canónico no se tocan y 37 no tienen etiqueta.

| Versión | Cambian | No se tocan | Sin etiqueta |
| --- | --- | --- | --- |
| 0.12.0 | 62 | 0 | 2 |
| 0.12.1 | 64 | 0 | 2 |
| 0.13.0 | 66 | 0 | 2 |
| 0.14.0 | 66 | 2 | 2 |
| 0.15.0, 0.15.1, 0.16.0 | 77 cada una | 2 | 2 |
| 0.17.0 | 80 | 2 | 4 |
| 0.18.0 | 82 | 2 | 4 |
| 0.19.0, 0.19.1, 0.20.0 | 87 cada una | 3 | 4 |
| 0.20.1 | 88 | 2 | 3 |

Estos recuentos salen de un prototipo de solo lectura. Si el dry run del script real no los reproduce sobre el mismo commit base, hay que parar y revisar.

### 3.5 Versiones 0.21.0 a 0.25.0 (segundo commit)

- Declaran el canónico en `/latest/`, pero con las mayúsculas del nombre del fichero en las páginas de la API. Las versiones 0.26.0 y 0.27.0 ya lo escriben en minúsculas.
- Inventariada a fondo solo la 0.21.0: 9 canónicos con mayúsculas. De la 0.22.0 a la 0.25.0 se vio una página de cada una y hay 11 rutas HTML con mayúsculas por versión: unos 53 ficheros en total, **sin confirmar**. Tampoco se ha mirado si esas versiones tienen `og:url`.
- `user_guides/rolling_skewness.html` de estas versiones declara `https://skforecast.org/latest/user_guides/rolling_skewness.html`, que da 404. No tiene equivalente: no se toca.

## 4. Pendiente

### Para el autor, antes de publicar

1. Confirmar el tratamiento de `faq/profiling-skforecast` (sección 2).
2. Exportar de Search Console el informe de Rendimiento por página (últimos 6 meses), como referencia.
3. Mirar en Search Console, en Sitemaps, si hay enviado algún `sitemap.xml` de una versión antigua y, si lo hay, quitarlo allí.
4. Avisar a Javier de que no lance `mike deploy` durante el cambio. La 0.28.0 está cerca: hacerlo antes o después, no a la vez.

### Para la sesión local, en orden

1. **Script `tools/docs/canonical_old_versions.py`** (solo biblioteca estándar):
   - recibe la ruta del clon de `gh-pages` y `--versions` (por defecto las 13; un segundo grupo para 0.21.0 a 0.25.0);
   - lee cada HTML en binario, exige exactamente una coincidencia de `<link rel="canonical" href="([^"]*)">` y sustituye solo el tramo del `href`, sin parsear ni reserializar;
   - destino: `https://skforecast.org/latest/<ruta en minúsculas>` tras la tabla de renombradas, si existe en `latest/`, si la página de `latest` se declara canónica con esa misma URL y si tiene fuente en `docs/` (`docs/<ruta>.md` o `.ipynb`; `index.html` es `docs/README.md`);
   - sin equivalente: si el canónico es de `github.io`, pasa a la URL propia en minúsculas; si ya es la URL propia, no se toca;
   - guarda: solo sustituye si el `href` actual es la URL propia (dominio nuevo o `github.io`), `https://skforecast.org/latest/<ruta>` con cualquier capitalización, o ya el destino; otro valor se informa como inesperado y el script sale con 1;
   - modo de prueba por defecto y `--apply`; informe por versión (cambiados, sin cambio, sin equivalente, sin etiqueta, inesperados); `--report` con la tabla completa en TSV;
   - `--verify-diff`: comprueba sobre `git diff` del clon que solo cambian HTML de las carpetas pedidas, una línea quitada y una añadida por fichero, ambas la del canónico, y que el fichero es idéntico al de HEAD fuera del `href`;
   - `--check-targets` (`HEAD` a cada destino, 200 sin redirección, con pausa) y `--check-published N` (canónico servido de N páginas por versión).
2. **Resto de cambios del repositorio**, en esta rama:
   - `tools/docs/robots.txt`: el comentario dice que todas las versiones declaran el canónico en `/latest/`; corregirlo (las páginas sin equivalente conservan la suya);
   - `tools/docs/site_root/README.md`: documentar el cambio único, cuándo repetirlo (redespliegue de una versión antigua; dry run tras cada versión nueva) y las páginas sin equivalente;
   - `docs/overrides/partials/outdated.html`, en un commit aparte: "This is documentation for an unstable development version" es falso en versiones antiguas; texto propuesto, "This is not the documentation of the latest stable version.";
   - `dev/ROADMAP.md`: la fila `DOC-old-versions-canonical` pasa a la sección 13 con el número del PR y se borra su fichero de detalle; lo que quede (banner de las versiones ya publicadas, revisión de Search Console a las 4 y 8 semanas) va en una fila nueva, como propuesta por valorar.
3. **`verify` y PR contra `0.28.x`** (skill `open-pr`). El PR se revisa antes de tocar `gh-pages`, pero no se fusiona todavía.
4. **Clon parcial de `gh-pages`** (unos 1,1 GB), junto al repositorio. Probado en la nube con estos comandos; el push desde un clon así no se ha probado (el README lo hace con `--depth 1` y sparse en modo cono):

   ```bash
   git clone -c core.autocrlf=false --branch gh-pages --single-branch --depth 50 --filter=blob:none --no-checkout https://github.com/skforecast/skforecast.git ../skforecast-gh-pages
   ```

   ```bash
   cd ../skforecast-gh-pages && git sparse-checkout init --no-cone && { for v in 0.12.0 0.12.1 0.13.0 0.14.0 0.15.0 0.15.1 0.16.0 0.17.0 0.18.0 0.19.0 0.19.1 0.20.0 0.20.1 latest; do echo "/$v/**/*.html"; echo "/$v/*.html"; done; } | git sparse-checkout set --no-cone --stdin && git checkout gh-pages
   ```

   No usar `git ls-tree -l` en este clon: pide el tamaño de cada blob y los descarga uno a uno.
5. **Dry run** y entrega al autor de la tabla completa y de una muestra de antes y después (2 páginas por versión más todas las renombradas).
6. **Aplicar y verificar:** `--apply`, segunda pasada con 0 cambios, `--verify-diff`, `git diff --stat` por carpeta.
7. **Simular `mike`** sobre el commit del cambio, sin push: en un proyecto mínimo de MkDocs con `alias_type: copy` y `canonical_version: latest`, con `GIT_DIR=<clon>/.git`, ejecutar `mike deploy -b sim 9.9.9` y `mike deploy -b sim --update-aliases 9.9.10 latest` sobre una rama `sim` creada en ese commit, y comparar `git rev-parse sim:<v>` con el del commit para las 13 carpetas.
8. **Commit 1 en `gh-pages`**, con el script, el SHA del repositorio usado y el recuento en el mensaje. Comprobar que `origin/gh-pages` no se ha movido. **Pedir confirmación explícita al autor antes del push** (`git push origin gh-pages`, sin force).
9. **Comprobar en vivo:** sondear una URL cambiada hasta ver el canónico nuevo (y anotar cuánto tarda), `--check-published`, y una página que no debía cambiar.
10. **Commit 2** (minúsculas de 0.21.0 a 0.25.0, ampliando el sparse checkout a esas carpetas) y **commit 3** (copiar `tools/docs/robots.txt` a la raíz), cada uno con su confirmación.
11. **Cerrar:** anotar los SHA de `gh-pages` en el README, borrar este fichero, fusionar el PR y hacer `git fetch origin` en el clon habitual antes del siguiente `mike deploy`.

**Marcha atrás:** `git revert <sha>` en el clon de `gh-pages` y push. En la web tarda lo que un despliegue; en Google, lo que tarde en volver a rastrear.

### Riesgos

| Riesgo | Mitigación |
| --- | --- |
| Altibajos temporales en Google mientras consolida | Exportación previa de Search Console; comparar a las 4 y 8 semanas. |
| Google ignora el canónico donde el contenido difiere mucho (`probabilistic-forecasting`, clases renombradas) | El resultado sería quedar como hoy, no peor. |
| Un `mike deploy` durante el cambio | Sin pérdida posible: se rechaza el push de quien llegue segundo y se rehace sobre el `origin/gh-pages` nuevo. |
| `latest` cambia con cada versión | Condición "con fuente en `docs/`" y dry run tras cada versión nueva. |
| Finales de línea en Windows | Clonar con `-c core.autocrlf=false`; `--verify-diff` lo detectaría. |

### Notas para trabajos fuera de alcance (`_redirects` de Netlify y `/llms.txt` en la raíz)

- Las 6 rutas sin equivalente, y `faq/profiling-skforecast` en `/latest/` desde la 0.28.0, son candidatas a reglas de `_redirects`.
- `user_guides/rolling_skewness.html` de 0.21.0 a 0.25.0 declara un canónico que da 404.
- Las versiones 0.12.0 a 0.13.0 tienen enlaces de contenido a `joaquinamatrodrigo.github.io` (69 menciones solo en la 0.12.0); `_redirects` no los arregla, son de otro dominio.
- Los `sitemap.xml` de 0.21.0 a 0.25.0 listan URL de `/latest/` con mayúsculas.
- Netlify tiene activas las Pretty URLs: las reglas de `_redirects` deben ir en minúsculas y cubrir las tres formas (`.html`, sin extensión y con `/` final).

## 5. Verificación

- No hay cambios de código, de tests ni de documentación que verificar: la rama solo añade este fichero en `dev/`, que queda fuera del alcance de `verify`.
- Comprobaciones de solo lectura hechas el 2026-12-05: inventario de los 1.060 HTML, coincidencia byte a byte de los 1.023 canónicos con la URL propia, `HEAD` de las 100 URL canónicas de `latest` (200 sin redirección), `HEAD` de 4 URL propias en minúsculas (200), simulación de `mike` 2.2.0 y existencia de fuente en `docs/` para los destinos (solo falta `faq/profiling-skforecast`).
- No se ha podido comprobar `joaquinamatrodrigo.github.io` desde la nube (host bloqueado por el proxy de la sesión); el autor confirma que ya no existe.
