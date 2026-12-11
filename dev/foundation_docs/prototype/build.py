"""
Prototipo del catálogo de modelos foundation (dev/foundation_docs/PLAN.md).

Genera `models.html`, una página suelta para abrir en el navegador, con lo que
el plan propone para sustituir a la tabla escrita a mano y a las 13 secciones
repetidas de la guía:

- La tabla sale de `list_adapters()`: no se escribe ningún dato que ya esté en
  el código. Lo que el código no tiene (nombre comercial y proveedor) es el
  diccionario `EXTRA` de este fichero.
- El bloque de cada modelo (instalación, script, notas y resultado guardado)
  está entero en el HTML: se lee sin JavaScript, lo indexa un buscador y tiene
  enlace propio (`models.html#tirex2`). El JavaScript solo filtra la tabla y
  muestra un bloque cada vez.
- Las notas y el resultado guardado se leen de la guía actual
  (docs/user_guides/foundation-forecasting-models.ipynb), para que el prototipo
  no invente contenido. En la versión real saldrían de las fuentes que propone
  el plan.

Uso (desde la raíz del repositorio):
    python dev/foundation_docs/prototype/build.py
"""

import html
import json
import re
import warnings
from pathlib import Path

import markdown

warnings.filterwarnings("ignore")
from skforecast.foundation import list_adapters  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
GUIDE = ROOT / "docs" / "user_guides" / "foundation-forecasting-models.ipynb"

# Lo único que no está en el código: nombre, proveedor, encabezado de su
# sección en la guía actual y nombre en la tabla comparativa de la guía.
EXTRA = {
    "ChronosAdapter": ("Chronos-2", "Amazon", "## Chronos", "Chronos-2 (small)"),
    "TimesFM25Adapter": ("TimesFM 2.5", "Google", "### TimesFM 2.5", "TimesFM-2.5 (200m)*"),
    "TimesFM3Adapter": ("TimesFM 3.0", "Google", "### TimesFM 3.0", "TimesFM-3.0"),
    "TiRex2Adapter": ("TiRex-2", "NX-AI", "### NX-AI TiRex-2", "TiRex-2"),
    "MoiraiAdapter": ("Moirai 2.0", "Salesforce", "### Moirai", "Moirai-2.0-R (small)*"),
    "TabICLAdapter": ("TabICL", "Soda-Inria", "### TabICL", "TabICL"),
    "TabPFNAdapter": ("TabPFN-TS", "Prior Labs", "### TabPFN-TS", "TabPFN-TS"),
    "T0Adapter": ("T0", "The Forecasting Company", "### The Forecasting Company T0", "TFC T0"),
    "NoriAdapter": ("Nori", "Synthefy", "### Synthefy Nori", "Nori"),
    "TSICLAdapter": ("TS-ICL", "EDF-Lab", "### EDF-Lab TS-ICL", "TS-ICL"),
    "TimestralAdapter": ("Timestral", "Mistral AI", "### Mistral AI Timestral", "Timestral (209M)"),
    "TimeH2OAdapter": ("TimeH2O", "H2O.ai", "### H2O.ai TimeH2O", "TimeH2O (v1)"),
    "ChakraTSAdapter": ("ChakraTS", "YHat Labs", "### YHat Labs ChakraTS", "ChakraTS-OS (10M)"),
    "CIprotoAdapter": ("ci-proto", "Continuous Intelligence", "### Continuous Intelligence ci-proto", "ci-proto"),
}

SCRIPT = '''from skforecast.datasets import fetch_dataset
from skforecast.foundation import FoundationModel, ForecasterFoundation

data = fetch_dataset(name="vic_electricity").drop(columns="Date")
data = data.resample("h", closed="left", label="right").mean()
data_train = data.loc[:"2014-11-30 23:59"]
data_test = data.loc["2014-12-01":]

forecaster = ForecasterFoundation(
    estimator=FoundationModel(model_id="{model_id}", context_length=500)
)
forecaster.fit({fit_args})
predictions = forecaster.predict_interval({predict_args})'''


def guide_content() -> tuple[dict, dict]:
    """Notas de cada sección y error guardado en la tabla comparativa de la guía."""
    cells = json.loads(GUIDE.read_text())["cells"]
    notes = {}
    for i, cell in enumerate(cells):
        source = "".join(cell["source"])
        heading = source.split("\n", 1)[0]
        if cell["cell_type"] == "markdown" and heading.startswith("##"):
            body = source.split("\n", 1)[1] if "\n" in source else ""
            if not body.strip() and cells[i + 1]["cell_type"] == "markdown":
                body = "".join(cells[i + 1]["source"])
            notes[heading] = body.split("<div")[0].strip()
    table = next(
        "".join(c["outputs"][0]["data"]["text/html"]) for c in cells
        if c["cell_type"] == "code" and "comparison.style" in "".join(c["source"])
    )
    found = re.findall(r'<td[^>]*>([^<]+)</td>\s*<td[^>]*>([\d.]+)</td>', table)
    return notes, {name.strip(): float(value) for name, value in found}


def model_block(key: str, info, notes: dict, errors: dict) -> str:
    name, provider, heading, row = EXTRA[info.Index]
    exog = '[["Temperature", "Holiday"]]'
    if info.allow_exog:
        fit = f'\n    series=data_train["Demand"], exog=data_train{exog}\n'
        predict = f'\n    steps=24, exog=data_test{exog}, interval=[0.1, 0.9]\n'
    else:
        fit, predict = 'series=data_train["Demand"]', "steps=24, interval=[0.1, 0.9]"
    script = SCRIPT.format(
        model_id=info.default_model_id, fit_args=fit, predict_args=predict
    )
    result = ""
    if row in errors:
        result = (
            f"<p class='result'>Saved result of the current guide for "
            f"{html.escape(row.rstrip('*'))} (backtesting of December 2014, 30 folds "
            f"of 24 hours, context of 500 observations): mean absolute error "
            f"<b>{errors[row]:.1f}</b>.</p>"
        )
    return f"""
<section class="model" id="{key}">
  <h2>{name} <small>{provider}</small></h2>
  <pre><code>pip install skforecast "{html.escape(info.backend_package)}"</code></pre>
  <pre><code>{html.escape(script)}</code></pre>
  {result}
  <div class="notes">{markdown.markdown(notes.get(heading, ""))}</div>
</section>"""


def main() -> None:
    notes, errors = guide_content()
    adapters = list_adapters(as_frame=True)
    rows, blocks = [], []
    for info in adapters.itertuples():
        key = info.Index.removesuffix("Adapter").lower()
        name, provider, _, _ = EXTRA[info.Index]
        account = info.requires_hf_auth or info.requires_provider_auth
        flags = {
            "commercial": not info.commercial_use_restricted,
            "exog": info.allow_exog,
            "past": info.supports_past_only_covariates,
            "open": not account,
        }
        data = " ".join(f'data-{k}="{int(v)}"' for k, v in flags.items())
        yes = lambda v: "<span class='yes'>Yes</span>" if v else "<span class='no'>No</span>"  # noqa: E731
        rows.append(
            f'<tr {data} data-key="{key}"><th><a href="#{key}">{name}</a></th>'
            f"<td>{provider}</td><td><code>{info.default_model_id}</code></td>"
            f"<td>{yes(flags['commercial'])}</td><td>{yes(flags['exog'])}</td>"
            f"<td>{yes(flags['past'])}</td><td>{yes(not account)}</td>"
            f"<td>{info.default_context_length}</td>"
            f'<td><a href="{info.license_url}">{info.license}</a></td></tr>'
        )
        blocks.append(model_block(key, info, notes, errors))

    page = (HERE / "template.html").read_text()
    page = page.replace("{{rows}}", "\n".join(rows)).replace("{{blocks}}", "\n".join(blocks))
    (HERE / "models.html").write_text(page)
    print(f"models.html: {len(rows)} models, {len(page) / 1024:.0f} KB")


if __name__ == "__main__":
    main()
