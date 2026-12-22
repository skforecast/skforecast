"""
MkDocs hook that renders the catalog of foundation models.

The page `docs/user_guides/foundation-models-catalog.md` contains a single
`<!-- FOUNDATION-CATALOG -->` marker. This hook replaces it with a table of the
models, which the reader can filter, and one section per model with its
installation command, a script that runs as it is and its notes. Nothing of it
is written by hand on the page, and nothing generated is committed, so the page
cannot fall behind the code:

- The capabilities, the default checkpoint, the backend package, the license
  and the access requirements come from `skforecast.foundation.list_adapters()`.
- The notes of each model are its reference of the `foundation-forecasting`
  skill, `skills/foundation-forecasting/references/adapter-<name>.md`, shown as
  it is without its title and its first paragraph (which only tells an agent to
  read `adapters-common.md`). People and AI agents read the same text.
- What neither has (name, provider, links) is in `foundation_catalog.yml`
  sitting next to this file.
- The result of each model in the benchmark is read from
  `benchmarks/foundation_models/results/summary_static.csv`, which the page
  "Benchmark of foundation models" shows in full (`foundation_benchmark.py`).
  A model without a result has no such line.

The same sources fill the table of adapters of `docs/api/FoundationModel.md`
(marker `<!-- FOUNDATION-ADAPTERS -->`). Every adapter has an API page of its
own, `docs/api/adapters/<name>.md` (the class name without `Adapter`, in
lowercase, as in its reference), so that the page of `FoundationModel` does not
grow with each adapter: a search engine only reads the first 2 MB of a page
(`page_weight.py`). Those pages are written by hand and this hook checks them.

A new adapter therefore needs one entry in the YAML, its API page and the entry
of that page in the `nav` of `mkdocs.yml`; this file fails while any of them is
missing. Its reference is already required by the AI context check
(`tools/ai/README.md`), and the title and description of the page by
`page_meta.py`.

Registered in `mkdocs.yml` as:

    hooks:
      - tools/docs/hooks/foundation_catalog.py

The docs are not built in CI. Run this file to check the sources without
building the site (CI does it on the pull requests that touch them):

    python tools/docs/hooks/foundation_catalog.py           # check
    python tools/docs/hooks/foundation_catalog.py --print   # print the Markdown

Notes for maintainers:

- skforecast is imported from the repository this file is in, not from an
  installed copy, so the page describes the code it is published with.
- The sources are read in `on_config`: editing the YAML or a reference during
  `mkdocs serve` rebuilds the page (`watch` in `mkdocs.yml`). Editing *this
  file* or the code of an adapter has no effect until the server is restarted.
- Every section is wrapped in a `<div markdown="block">`, so that
  `docs/javascripts/foundation-catalog.js` can show one model at a time, chosen
  with the links of the table or with the picker above the section. Without
  JavaScript every section is visible and the table links to them. The styles
  are in `docs/stylesheets/foundation-catalog.css`, loaded only on this page by
  its template (`docs/overrides/foundation-catalog.html`).
- A reference names `adapters-common.md` when a covariate without future values
  is ignored. That mention becomes a link to the section of the user guide on
  those covariates. A mention of one of its sections by name (`see "..." in
  `adapters-common.md``), which the user guides do not have, is left out.
"""

import html
import re
import sys
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
DATA_FILE = HERE / "foundation_catalog.yml"
REFERENCES = ROOT / "skills" / "foundation-forecasting" / "references"
PAGE = "user_guides/foundation-models-catalog.md"
MARKER = "<!-- FOUNDATION-CATALOG -->"
GUIDE = "foundation-forecasting-models.ipynb"
API_PAGE = "api/FoundationModel.md"
API_MARKER = "<!-- FOUNDATION-ADAPTERS -->"
API_PAGES = "api/adapters"
OBJECT = "skforecast.foundation._adapters."
BENCHMARK = ROOT / "benchmarks" / "foundation_models" / "results" / "summary_static.csv"
BENCHMARK_PAGE = "foundation-models-benchmark.md"
COMMON = f"[Exogenous variables not known in advance]({GUIDE}#exogenous-variables-not-known-in-advance)"

# Filters of the table: attribute of the row, label and value of each model
FILTERS = {
    "commercial": "Commercial use allowed",
    "exog": "Covariates",
    "past": "Past-only covariates",
    "categorical": "Categorical covariates",
    "open": "No account needed",
}

SCRIPT = """\
from skforecast.datasets import fetch_dataset
from skforecast.foundation import FoundationModel, ForecasterFoundation

data = fetch_dataset(name="vic_electricity").drop(columns="Date")
data = data.resample("h", closed="left", label="right").mean()
data_train = data.loc[:"2014-11-30 23:59"]
data_test = data.loc["2014-12-01":]

estimator = FoundationModel(
    model_id="{model_id}",
    context_length=500,  # default: {context_length}; a shorter one is faster
)
forecaster = ForecasterFoundation(estimator=estimator)

forecaster.fit({fit})
predictions = forecaster.predict_interval({predict})
"""
EXOG = '[["Temperature", "Holiday"]]'
# Account a model needs: text of the table and text of its section
ACCOUNT = {
    "Not needed": "not needed",
    "Hugging Face": "Hugging Face account, to accept the conditions of the model",
    "Provider": "account of the provider, to accept its license",
}

# Populated by on_config.
MARKDOWN = None
API_TABLE = None


class CatalogError(Exception):
    """A problem in the sources of the catalog."""


def _require(condition, message):
    if not condition:
        raise CatalogError(message)


def _adapters():
    """Capabilities of every registered adapter, from the code of this repository."""
    sys.path.insert(0, str(ROOT))
    try:
        from skforecast.foundation import list_adapters
    except ImportError as exc:
        raise CatalogError(
            f"skforecast cannot be imported from {ROOT} ({exc}). The catalog of "
            f"foundation models is built from `list_adapters()`."
        ) from exc
    finally:
        sys.path.remove(str(ROOT))
    return list_adapters()


def _load():
    """Read and validate the sources. Returns one dict per model, in the order of the YAML."""
    data = yaml.safe_load(DATA_FILE.read_text(encoding="utf-8"))
    _require(isinstance(data, dict), f"{DATA_FILE.name}: file is empty or not a mapping")
    infos = {info.adapter: info for info in _adapters()}
    missing, unknown = sorted(set(infos) - set(data)), sorted(set(data) - set(infos))
    _require(not missing, f"{DATA_FILE.name}: no entry for the adapter(s) {missing}")
    _require(not unknown, f"{DATA_FILE.name}: {unknown} are not registered adapters")

    models = []
    for adapter, entry in data.items():
        where = f"{DATA_FILE.name}: {adapter}"
        _require(isinstance(entry, dict), f"{where} is not a mapping")
        extra = set(entry) - {"name", "provider", "links", "model_ids", "install", "license"}
        _require(not extra, f"{where} has unknown keys {sorted(extra)}")
        for field in ("name", "provider"):
            _require(isinstance(entry.get(field), str), f"{where} needs a '{field}'")
        _require(isinstance(entry.get("links"), dict) and entry["links"],
                 f"{where} needs at least one link in 'links'")
        info = infos[adapter]
        # The Hub tags as "other" a license without a name of its own
        _require((info.license == "other") == ("license" in entry),
                 f"{where}: 'license' is needed when the license of the adapter is "
                 f"'other', and only then")
        model_ids = entry.get("model_ids") or [info.default_model_id]
        _require(model_ids[0] == info.default_model_id,
                 f"{where}: the first of 'model_ids' must be the default of the "
                 f"adapter, '{info.default_model_id}'")
        for model_id in model_ids:
            _require(model_id.startswith(info.model_id_prefixes),
                     f"{where}: '{model_id}' is not a model_id of this adapter")
        key = adapter.removesuffix("Adapter").lower()
        reference = REFERENCES / f"adapter-{key}.md"
        _require(reference.is_file(), f"{where}: {reference.relative_to(ROOT)} not found")
        models.append({"key": key, "info": info, "license": info.license,
                       "notes": _notes(reference), **entry, "model_ids": model_ids})
    _check_api_pages(models)
    return models


def _check_api_pages(models):
    """Every adapter has its API page, listed in the `nav`, and no page is left over."""
    folder = ROOT / "docs" / API_PAGES
    nav = (ROOT / "mkdocs.yml").read_text(encoding="utf-8")
    for m in models:
        adapter, uri = m["info"].adapter, f'{API_PAGES}/{m["key"]}.md'
        page = ROOT / "docs" / uri
        _require(page.is_file(),
                 f"docs/{uri} not found: {adapter} needs its API page (copy the page "
                 f"of another adapter)")
        directive = f"::: {OBJECT}{adapter}"
        _require(directive in page.read_text(encoding="utf-8").splitlines(),
                 f"docs/{uri} does not document {adapter}: the line '{directive}' "
                 f"is missing")
        _require(f": {uri}\n" in nav, f"mkdocs.yml: docs/{uri} is not in the `nav`")
    listed = re.findall(rf": {API_PAGES}/(\w+)\.md\n", nav)
    expected = [m["key"] for m in sorted(models, key=lambda m: m["name"].lower())]
    _require(sorted(listed) != sorted(expected) or listed == expected,
             f"mkdocs.yml: the adapters go sorted by the name of their model, {expected}")
    extra = sorted({p.stem for p in folder.glob("*.md")} - {m["key"] for m in models})
    _require(not extra,
             f"docs/{API_PAGES}: {extra} are not registered adapters; remove their "
             f"pages and their entries in mkdocs.yml and page_meta.yml")


def _notes(reference):
    """
    Reference of the skill as a part of the page: without its title and its
    first paragraph, and with any heading two levels down (the section of the
    model is a second level heading).
    """
    lines = reference.read_text(encoding="utf-8").strip().splitlines()
    _require(lines[0].startswith("# "), f"{reference.name}: the first line is not its title")
    blocks = "\n".join(lines[1:]).strip().split("\n\n")
    if blocks[0].startswith("Read this file with"):
        blocks = blocks[1:]
    text = "\n\n".join(blocks)
    # The parts inside a code fence (odd positions) keep their comments, which
    # also start with "#"
    parts = re.split(r"(^```.*?^```$)", text, flags=re.M | re.S)
    parts[::2] = [re.sub(r"^(#+ )", r"##\1", part, flags=re.M) for part in parts[::2]]
    text = "".join(parts)
    # A pointer to a section that only the skill has is left out of the page
    text = re.sub(r' \(see "[^"]+" in `adapters-common\.md`\)', "", text)
    text = re.sub(r"see `adapters-common\.md`", f"see {COMMON}", text)
    _require("adapters-common.md" not in text,
             f"{reference.name} names `adapters-common.md` in a way this hook does not "
             f"turn into a link (only 'see `adapters-common.md`'): reword it or extend "
             f"`_notes` in tools/docs/hooks/foundation_catalog.py")
    return text


def _flags(info):
    """Value of each filter of the table for a model."""
    return {
        "commercial": not info.commercial_use_restricted,
        "exog": info.allow_exog,
        "past": info.supports_past_only_covariates,
        "categorical": info.supports_categorical_covariates,
        "open": not (info.requires_hf_auth or info.requires_provider_auth),
    }


def _covariates(info):
    if not info.allow_exog:
        return '<span class="skf-fm-none">None</span>'
    # "Past" are the covariates without future values (past-only), "future" the
    # ones known over the forecast horizon
    kind = "Past, future" if info.supports_past_only_covariates else "Future"
    return kind + (", categorical" if info.supports_categorical_covariates else "")


def _account(info):
    if info.requires_hf_auth:
        return "Hugging Face"
    return "Provider" if info.requires_provider_auth else "Not needed"


def _tag(text, good):
    """A state of a model: a colored dot and its text, so that it is not told by color alone."""
    return f'<span class="skf-fm-tag skf-fm-{"ok" if good else "warn"}">{text}</span>'


def _table(models):
    """
    Filters, table of the models and model picker, as HTML. The rows carry the
    values of the filters. The filters and the picker need JavaScript, so they
    are hidden until docs/javascripts/foundation-catalog.js shows them.
    """
    chips = "".join(
        f'<label class="skf-fm-chip"><input type="checkbox" data-filter="{key}">'
        f"<span>{label}</span></label>"
        for key, label in FILTERS.items()
    )
    rows, options = [], []
    for m in models:
        info, name = m["info"], html.escape(m["name"])
        attrs = " ".join(f'data-{k}="{int(v)}"' for k, v in _flags(info).items())
        account = _account(info)
        rows.append(
            f'<tr data-model="{m["key"]}" {attrs}>'
            f'<th scope="row"><a href="#{m["key"]}">{name}</a></th>'
            f'<td>{html.escape(m["provider"])}</td>'
            f'<td>{_tag("Restricted", False) if info.commercial_use_restricted else _tag("Allowed", True)}</td>'
            f"<td>{_covariates(info)}</td>"
            f'<td>{account if account == "Not needed" else _tag(account, False)}</td>'
            f'<td class="skf-fm-num">{info.default_context_length}</td>'
            f'<td><a class="skf-fm-view" href="#{m["key"]}" '
            f'aria-label="View {name}">View</a></td></tr>'
        )
        options.append(
            f'<option value="{m["key"]}">{name} ({html.escape(m["provider"])})</option>'
        )
    return (
        '<div class="skf-fm-toolbar" hidden>'
        '<span class="skf-fm-label" id="skf-fm-filter">Filter</span>'
        f'<div class="skf-fm-chips" role="group" aria-labelledby="skf-fm-filter">{chips}</div>'
        '<div class="skf-fm-status"><span class="skf-fm-count" aria-live="polite"></span>'
        '<button type="button" class="skf-fm-clear" hidden>Clear filters</button></div></div>\n'
        '<div class="skf-fm-scroll">\n<table class="skf-fm-table">\n'
        "<thead><tr><th>Model</th><th>Provider</th><th>Commercial use</th>"
        '<th>Covariates</th><th>Account</th><th class="skf-fm-num">Default context</th>'
        "<th>How to use</th></tr></thead>\n"
        "<tbody>\n" + "\n".join(rows) + "\n</tbody>\n</table>\n</div>\n"
        '<div class="skf-fm-picker" hidden>'
        '<label for="skf-fm-select">Model</label>'
        f'<select id="skf-fm-select">{"".join(options)}</select>'
        '<a class="skf-fm-back" href="#">All models</a></div>'
    )


def _quote(requirement):
    """A requirement as an argument of `pip install` in a shell."""
    return requirement if re.fullmatch(r"[\w.-]+", requirement) else f'"{requirement}"'


def _script(info):
    """Script that forecasts with the default checkpoint of a model."""
    if info.allow_exog:
        fit = f'\n    series=data_train["Demand"], exog=data_train{EXOG}\n'
        predict = f"\n    steps=24, exog=data_test{EXOG}, interval=[0.1, 0.9]\n"
    else:
        fit, predict = 'series=data_train["Demand"]', "steps=24, interval=[0.1, 0.9]"
    script = SCRIPT.format(
        model_id=info.default_model_id, context_length=info.default_context_length,
        fit=fit, predict=predict
    )
    _require(max(map(len, script.splitlines())) <= 88,
             f"the script of {info.adapter} has a line longer than 88 characters")
    return script


def _benchmark():
    """Relative error, cases and cases run of each model_id measured in the benchmark."""
    if not BENCHMARK.is_file():
        return {}
    import csv

    with BENCHMARK.open(encoding="utf-8", newline="") as file:
        return {
            row["model"]: (float(row["rel_mase"]), int(row["cases"]), int(row["cases_run"]))
            for row in csv.DictReader(file)
        }


def _model_ids(model_ids):
    """
    Panel above the script with the `model_id`s of a model, each one a button
    that copies it. Material copies the text of `data-clipboard-text` and shows
    its own notice, so the buttons need no code in foundation-catalog.js.
    """
    buttons = "".join(
        f'<button type="button" class="skf-fm-id" data-clipboard-text="{model_id}" '
        f'title="Copy to clipboard"><code>{model_id}</code></button>'
        for model_id in map(html.escape, model_ids)
    )
    hint = ""
    if len(model_ids) > 1:
        hint = '<span class="skf-fm-hint">The script below uses the first one</span>'
    return (
        '<div class="skf-fm-ids"><span class="skf-fm-label">Available '
        f'<code>model_id</code></span>{hint}'
        f'<div class="skf-fm-id-list">{buttons}</div></div>'
    )


def _section(m, benchmark):
    """Section of a model: facts, installation, `model_id`s, script and notes."""
    info = m["info"]
    use = "restricts commercial use" if info.commercial_use_restricted else "allows commercial use"
    facts = [
        f'**Provider**: {m["provider"]}',
        f'**License**: [{m["license"]}]({info.license_url}) ({use})',
        f"**Account**: {ACCOUNT[_account(info)]}",
    ]
    install = m.get("install") or [f"pip install {_quote(info.backend_package)}"]
    links = {**m["links"], "Weights": f"https://huggingface.co/{info.weights_repo_id}",
             "API reference": f'../{API_PAGES}/{m["key"]}.md#{OBJECT}{info.adapter}'}
    result = []
    if info.default_model_id in benchmark:
        error, cases, run = benchmark[info.default_model_id]
        not_run = "" if run == cases else f" ({cases - run} of them could not be run)"
        result = [
            f"**Benchmark**: {(1 - error) * 100:.1f}% less error than the seasonal naive "
            f"forecast over {cases} cases{not_run}, with its default arguments. "
            f"[Compare it with the other models]({BENCHMARK_PAGE}#results)"
        ]
    return "\n\n".join([
        f'<div class="skf-fm-model" data-model="{m["key"]}" markdown="block">',
        f'## {m["name"]} {{ #{m["key"]} }}',
        " · ".join(facts),
        *result,
        "```bash\n" + "\n".join(install) + "\n```",
        _model_ids(m["model_ids"]),
        "```python\n" + _script(info) + "```",
        "**Links**: " + " · ".join(f"[{label}]({url})" for label, url in links.items()),
        m["notes"],
        "</div>",
    ])


def _api_table(models):
    """
    Table of `docs/api/FoundationModel.md` with the API page of each adapter.
    Until skforecast 0.28 the adapters were documented on that page: each row
    keeps the anchor its adapter had there, so that an old link to it lands on
    the row that leads to the new page.
    """
    rows = ["| Model | `model_id` starts with | Adapter |", "|---|---|---|"]
    for m in models:
        info = m["info"]
        prefixes = ", ".join(f"`{prefix}`" for prefix in info.model_id_prefixes)
        rows.append(
            f'| <a id="{OBJECT}{info.adapter}"></a>'
            f'[{m["name"]}](../user_guides/foundation-models-catalog.md#{m["key"]}) '
            f'| {prefixes} | [`{info.adapter}`](adapters/{m["key"]}.md) |'
        )
    return "\n".join(rows)


def render():
    """Markdown that replaces the marker of each page: the catalog and the API table."""
    models = _load()
    benchmark = _benchmark()
    catalog = "\n\n".join(
        ['<div class="skf-fm" markdown="block">', _table(models)]
        + [_section(m, benchmark) for m in models]
        + ["</div>"]
    )
    return catalog, _api_table(models)


# ---------------------------------------------------------------------------
# MkDocs events
# ---------------------------------------------------------------------------

def on_config(config):
    from mkdocs.exceptions import PluginError

    global MARKDOWN, API_TABLE
    try:
        MARKDOWN, API_TABLE = render()
    except CatalogError as exc:
        raise PluginError(f"Catalog of foundation models: {exc}") from exc
    return config


def on_page_markdown(markdown, page, config, files):
    generated = {PAGE: (MARKER, MARKDOWN), API_PAGE: (API_MARKER, API_TABLE)}
    if page.file.src_uri not in generated:
        return markdown
    marker, text = generated[page.file.src_uri]
    if marker not in markdown:
        from mkdocs.exceptions import PluginError
        raise PluginError(f"docs/{page.file.src_uri}: the marker {marker} is missing")
    return markdown.replace(marker, text)


if __name__ == "__main__":
    try:
        text, api_table = render()
        for uri, marker in ((PAGE, MARKER), (API_PAGE, API_MARKER)):
            page = (ROOT / "docs" / uri).read_text(encoding="utf-8")
            _require(marker in page, f"docs/{uri}: the marker {marker} is missing")
    except CatalogError as error:
        sys.exit(f"Catalog of foundation models: {error}")
    if "--print" in sys.argv:
        print(text)
        print(api_table)
    else:
        print(f"Catalog of foundation models: {text.count('skf-fm-model')} models, "
              f"{len(text) / 1024:.0f} KB of Markdown, and their API pages. OK")
