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

A new adapter therefore needs one entry in the YAML; its reference is already
required by the AI context check (`tools/ai/README.md`).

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
  `docs/javascripts/foundation-catalog.js` can show one model at a time.
  Without JavaScript every section is visible and the table links to them.
- A reference names `adapters-common.md` when a covariate without future values
  is ignored. That mention becomes a link to the section of the user guide on
  those covariates.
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
API = "../api/FoundationModel.md#skforecast.foundation._adapters."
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
    model_id="{model_id}", context_length=500
)
forecaster = ForecasterFoundation(estimator=estimator)
forecaster.fit({fit})
predictions = forecaster.predict_interval({predict})
"""
EXOG = '[["Temperature", "Holiday"]]'

# Populated by on_config.
MARKDOWN = None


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
        extra = set(entry) - {"name", "provider", "links", "model_ids", "install"}
        _require(not extra, f"{where} has unknown keys {sorted(extra)}")
        for field in ("name", "provider"):
            _require(isinstance(entry.get(field), str), f"{where} needs a '{field}'")
        _require(isinstance(entry.get("links"), dict) and entry["links"],
                 f"{where} needs at least one link in 'links'")
        info = infos[adapter]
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
        models.append({"key": key, "info": info, "model_ids": model_ids,
                       "notes": _notes(reference), **entry})
    return models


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
    text = re.sub(r"^(#+ )", r"##\1", text, flags=re.M)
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
        return "No"
    kind = "Past-only and known future" if info.supports_past_only_covariates else "Known future"
    return kind + (", categorical" if info.supports_categorical_covariates else "")


def _account(info):
    if info.requires_hf_auth:
        return "Hugging Face account"
    return "Account of the provider" if info.requires_provider_auth else "Not needed"


def _table(models):
    """Table of the models, as HTML: its rows carry the values of the filters."""
    boxes = "".join(
        f'<label><input type="checkbox" data-filter="{key}"> {label}</label>'
        for key, label in FILTERS.items()
    )
    rows = []
    for m in models:
        info = m["info"]
        attrs = " ".join(f'data-{k}="{int(v)}"' for k, v in _flags(info).items())
        commercial = "Restricted" if info.commercial_use_restricted else "Allowed"
        rows.append(
            f'<tr data-model="{m["key"]}" {attrs}>'
            f'<td><a href="#{m["key"]}">{html.escape(m["name"])}</a></td>'
            f'<td>{html.escape(m["provider"])}</td>'
            f'<td>{commercial}</td>'
            f'<td>{_covariates(info)}</td>'
            f'<td>{_account(info)}</td>'
            f'<td>{info.default_context_length}</td></tr>'
        )
    return (
        f'<div class="skf-fm-filters" hidden>{boxes}</div>\n'
        '<table>\n<thead><tr><th>Model</th><th>Provider</th><th>Commercial use</th>'
        '<th>Covariates</th><th>Account</th><th>Default context</th></tr></thead>\n'
        '<tbody>\n' + "\n".join(rows) + '\n</tbody>\n</table>\n'
        '<p class="skf-fm-count" hidden></p>'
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
    script = SCRIPT.format(model_id=info.default_model_id, fit=fit, predict=predict)
    _require(max(map(len, script.splitlines())) <= 88,
             f"the script of {info.adapter} has a line longer than 88 characters")
    return script


def _section(m):
    """Section of a model: facts from the code, installation, script and notes."""
    info = m["info"]
    use = "restricts commercial use" if info.commercial_use_restricted else "allows commercial use"
    facts = [
        f'**Provider**: {m["provider"]}',
        f"**License**: [{info.license}]({info.license_url}) ({use})",
        f"**Account**: {_account(info).lower()}",
    ]
    install = m.get("install") or [f"pip install {_quote(info.backend_package)}"]
    ids = ", ".join(f"`{model_id}`" for model_id in m["model_ids"])
    links = {**m["links"], "Weights": f"https://huggingface.co/{info.weights_repo_id}",
             "API reference": f"{API}{info.adapter}"}
    return "\n\n".join([
        f'<div class="skf-fm-model" data-model="{m["key"]}" markdown="block">',
        f'## {m["name"]} {{ #{m["key"]} }}',
        " · ".join(facts),
        "```bash\n" + "\n".join(install) + "\n```",
        "```python\n" + _script(info) + "```",
        f'**Checkpoints**: {ids}',
        "**Links**: " + " · ".join(f"[{label}]({url})" for label, url in links.items()),
        m["notes"],
        "</div>",
    ])


def render():
    """Markdown that replaces the marker of the page."""
    models = _load()
    return "\n\n".join(
        ['<div class="skf-fm" markdown="block">', _table(models)]
        + [_section(m) for m in models]
        + ["</div>"]
    )


# ---------------------------------------------------------------------------
# MkDocs events
# ---------------------------------------------------------------------------

def on_config(config):
    from mkdocs.exceptions import PluginError

    global MARKDOWN
    try:
        MARKDOWN = render()
    except CatalogError as exc:
        raise PluginError(f"Catalog of foundation models: {exc}") from exc
    return config


def on_page_markdown(markdown, page, config, files):
    if page.file.src_uri != PAGE:
        return markdown
    if MARKER not in markdown:
        from mkdocs.exceptions import PluginError
        raise PluginError(f"docs/{PAGE}: the marker {MARKER} is missing")
    return markdown.replace(MARKER, MARKDOWN)


if __name__ == "__main__":
    try:
        text = render()
        page = (ROOT / "docs" / PAGE).read_text(encoding="utf-8")
        _require(MARKER in page, f"docs/{PAGE}: the marker {MARKER} is missing")
    except CatalogError as error:
        sys.exit(f"Catalog of foundation models: {error}")
    if "--print" in sys.argv:
        print(text)
    else:
        print(f"Catalog of foundation models: {text.count('skf-fm-model')} models, "
              f"{len(text) / 1024:.0f} KB of Markdown. OK")
