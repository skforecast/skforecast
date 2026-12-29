# Experimento del estudio de reconciliación jerárquica

Copia de los scripts ejecutados para [../ESTUDIO.md](../ESTUDIO.md) (sección 5) y de sus
registros de salida (`logs/`). Es código de usar y tirar: no sigue las convenciones del
paquete ni tiene tests.

## Entorno

- Python 3.13.18, skforecast 0.29.0 (commit `4079deedb`), numpy 2.5.5, pandas 3.1.1,
  scikit-learn 1.9.1, scipy 1.18.1, lightgbm 4.7.0.
- hierarchicalforecast 1.5.3 con utilsforecast 0.2.17, qpsolvers 4.14.0 y clarabel 0.11.1,
  instalados en una carpeta aparte para no tocar el entorno de desarrollo:

  ```bash
  python -m pip install --no-deps --target <overlay> "hierarchicalforecast==1.5.3" utilsforecast qpsolvers clarabel
  ```

- `PYTHONPATH=<overlay>;<raíz del repositorio>`.

## Ejecución

Todos reciben la carpeta de los scripts y una carpeta de salida (`<out>`), donde guardan
resultados intermedios que usan los siguientes.

```bash
# Turismo (australia_tourism): error por nivel y coincidencia con hierarchicalforecast
python exp_tourism.py <scripts> <out> lgbm
python exp_tourism.py <scripts> <out> lgbm_diff
python exp_tourism.py <scripts> <out> ets
python exp_integration.py <scripts> <out>      # necesita la salida de lgbm_diff
python exp_joint_boot.py <scripts> <out>       # necesita lgbm_diff y ets
python exp_oos_resid.py <scripts> <out>        # necesita lgbm_diff
python exp_same_folds.py <scripts> <out>       # necesita lgbm, lgbm_diff y ets
python exp_conformal.py <scripts> <out>        # necesita lgbm_diff

# M5: guardar antes el dataset en parquet (fetch_dataset("m5").to_parquet(<m5.parquet>))
python m5_base.py <scripts> <out> <m5.parquet>
python m5_reconcile.py <scripts> <out> <impl> <subset> <method>   # un método por proceso
python m5_accuracy.py <out>

# No negatividad sencilla: necesita las salidas de turismo y de M5
python exp_non_negative.py <out>

# Comprobaciones tras la revisión: weights, insample, intervals, m5 o small
# (necesita las salidas de turismo; m5, también las de M5)
python exp_review.py <scripts> <out> <parte>

# Uso de cada método (con `gh` autenticado; el límite de la búsqueda de código obliga a espaciarlas)
python uso_publico.py hf        # y después fable y hts
python preguntas_stackexchange.py
```

`m5_reconcile.py`: `impl` es `proto`, `proto_dense`, `hf_dense` o `hf_sparse`; `subset` es
`full` (42 840 nodos) o `ca` (California, 15 300 nodos); `method` es `bottom_up`,
`top_down`, `ols`, `wls_struct`, `wls_var` o `mint_shrink`. Hay que ejecutar primero
`proto`, que guarda el resultado de referencia con el que se comparan los demás. Cada
llamada añade una línea a `<out>/m5_timings.jsonl`.

## Registros

- `logs/m5_base_encoding_none.txt`: primer ajuste de M5, con `encoding=None`. Falló al
  leer los residuos por serie, que con esa opción no se guardan.
- `logs/m5_timings.jsonl`: no incluye las medidas de MinT shrink anteriores a la
  corrección del suelo de varianzas en `hrec.py` (sección 5.5 del estudio).
