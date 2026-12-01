"""
Trial implementation: apply the code blocks of the report to a copy of the
repository, to check that they fit the current code before implementing
(annex B of the report). It writes, in the copy:

- `skforecast/foundation/_utils.py`: the import of `FeatureOutOfRangeWarning`,
  the entry of `_MODEL_LICENSES` (block `license`) and the shared helper
  (block `shared_utils`).
- `skforecast/foundation/_adapters.py`: the import of the helper, the adapter
  (block `adapter`), its entry in `_ADAPTER_REGISTRY`, and the change of
  `TimestralAdapter` (block `timestral`: the call to the helper replaces
  `_warn_if_constant_known_covariates`, which is removed).
- `fixtures_adapters.py`: the fake backend of `fake_timeh2o.py`.
- `tools/foundation_compat/adapters.toml` and `tests/contracts.py`, the
  matrix of `.github/workflows/foundation-backends.yml` and
  `EXTRA_MODEL_IDS` of `tools/check_foundation_models_metadata.py`.

It does not write `test_TimeH2OAdapter.py`, the rows of the tests that list
the adapters, the documentation or the AI context files. Every replacement
must match exactly once: if the code has changed, the script stops and names
the text it did not find.

Usage, on a copy (for example `git archive HEAD | tar -x -C <copy>`), never on
the working tree:

    python apply_to_copy.py <root of the copy> ../../research_timeh2o_adapter.md
"""
import re
import sys
from pathlib import Path

root, doc_path = Path(sys.argv[1]), Path(sys.argv[2])
doc = doc_path.read_text(encoding="utf-8")
blocks = dict(re.findall(
    r"<!-- skeleton:(\w+) -->\n```\w+\n(.*?)\n```", doc, flags=re.DOTALL
))
missing = {"adapter", "license", "shared_utils", "timestral", "toml", "contract"} - set(blocks)
if missing:
    sys.exit(f"Blocks not found in the document: {sorted(missing)}")


def replace_once(text, old, new):
    """
    Replace the only occurrence of `old`, or stop.
    """
    if text.count(old) != 1:
        sys.exit(f"{text.count(old)} matches (1 expected) of:\n{old}")
    return text.replace(old, new)


def edit(path, fn):
    """
    Rewrite a file of the copy with `fn(text)`.
    """
    file = root / path
    file.write_text(fn(file.read_text(encoding="utf-8")), encoding="utf-8")
    print(f"edited {path}")


def utils(text):
    text = replace_once(
        text,
        "from ..exceptions import LicenseWarning, MissingValuesWarning",
        "from ..exceptions import (\n    FeatureOutOfRangeWarning,\n    LicenseWarning,\n"
        "    MissingValuesWarning,\n)",
    )
    text = replace_once(
        text,
        '        "revenue above USD 20 million)",\n    ),\n}\n',
        '        "revenue above USD 20 million)",\n    ),\n' + blocks["license"] + "\n}\n",
    )
    return replace_once(
        text,
        "def check_preprocess_series_foundation(",
        blocks["shared_utils"] + "\n\n\ndef check_preprocess_series_foundation(",
    )


def adapters(text):
    text = replace_once(
        text,
        "    _warn_if_non_commercial,\n    _match_quantile_indices,",
        "    _warn_if_non_commercial,\n    _warn_if_flat_known_covariates,\n"
        "    _match_quantile_indices,",
    )
    text = replace_once(
        text,
        "_ADAPTER_REGISTRY: dict[str, type] = {",
        blocks["adapter"] + "\n\n\n_ADAPTER_REGISTRY: dict[str, type] = {",
    )
    text = replace_once(
        text,
        '    "mistralai/Timestral": TimestralAdapter,\n}',
        '    "mistralai/Timestral": TimestralAdapter,\n'
        '    "h2oai/timeh2o":      TimeH2OAdapter,\n}',
    )
    text = replace_once(
        text,
        "        if fut_cols:\n"
        "            self._warn_if_constant_known_covariates(\n"
        "                names        = names,\n"
        "                context_exog = context_exog,\n"
        "                exog         = exog,\n"
        "                fut_cols     = fut_cols,\n"
        "            )\n",
        blocks["timestral"] + "\n",
    )
    start = text.index("    @classmethod\n    def _warn_if_constant_known_covariates(")
    end = text.index("    def _load_model(self) -> None:", start)
    text = text[:start] + text[end:]
    # Only the docstring of TimestralAdapter still names the warning.
    return replace_once(text, "from ..exceptions import FeatureOutOfRangeWarning\n", "")


fake = (Path(__file__).parent / "fake_timeh2o.py").read_text(encoding="utf-8")
fake = fake[fake.index("class _FakeTimeH2OForecast"):]

edit("skforecast/foundation/_utils.py", utils)
edit("skforecast/foundation/_adapters.py", adapters)
edit(
    "skforecast/foundation/tests/tests_foundation_models/fixtures_adapters.py",
    lambda t: replace_once(t, "import numpy as np\n", "import types\nimport numpy as np\n")
    + "\n\n" + fake,
)
edit(
    "tools/foundation_compat/adapters.toml",
    lambda t: t.rstrip("\n") + "\n\n" + blocks["toml"] + "\n",
)
edit(
    "tools/foundation_compat/tests/contracts.py",
    lambda t: t[:t.rindex("}")] + blocks["contract"] + "\n" + t[t.rindex("}"):],
)
edit(
    ".github/workflows/foundation-backends.yml",
    lambda t: replace_once(t, "timestral, tirex2]", "timestral, tirex2, timeh2o]"),
)
edit(
    "tools/check_foundation_models_metadata.py",
    lambda t: replace_once(
        t,
        '    "NX-AI/TiRex-2-fevbench",\n)',
        '    "NX-AI/TiRex-2-fevbench",\n    "h2oai/timeh2o-v1-tiny",\n)',
    ),
)
