# Revisión de la vista HTML de los forecasters (FE-html-repr)

Scripts de la revisión del 2026-12-10 que compara `_repr_html_` de skforecast con la vista
HTML de scikit-learn. Los resultados y las propuestas están en
[`dev/roadmap_detalle/FE-html-repr.md`](../roadmap_detalle/FE-html-repr.md). Esta carpeta se
borra con la PR que cierre la fila.

- `repr_review.py`: escribe en `OUT_DIR` los HTML comparados (vista actual de skforecast,
  scikit-learn y el prototipo) e imprime las medidas del detalle. LightGBM, XGBoost y
  CatBoost son opcionales.
- `screenshots.js`: hace las capturas (`cmp_light.png`, `cmp_dark.png`, `proto.png`) a
  partir de esos HTML, con Playwright y Chromium.

Desde la raíz del repositorio, con una carpeta de salida fuera de él:

```bash
python dev/html_repr_review/repr_review.py /tmp/html_repr_out
```

```bash
node dev/html_repr_review/screenshots.js /tmp/html_repr_out
```
