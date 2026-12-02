"""
Trial implementation: apply the code blocks of the report to a copy of the
repository, to check that they fit the current code before implementing
(annex B of the report). It writes, in the copy:

- `skforecast/foundation/_utils.py`: the entry of `_MODEL_LICENSES` (block
  `license`).
- `skforecast/foundation/_adapters.py`: the adapter (block `adapter`) and its
  entry in `_ADAPTER_REGISTRY`. No other adapter changes: the warning for
  flat known covariates is a method of the new adapter (annex C of the
  report).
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
missing = {"adapter", "license", "toml", "contract"} - set(blocks)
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
    return replace_once(
        text,
        '        "revenue above USD 20 million)",\n    ),\n}\n',
        '        "revenue above USD 20 million)",\n    ),\n' + blocks["license"] + "\n}\n",
    )


def adapters(text):
    # `warnings` and `FeatureOutOfRangeWarning`, used by the warning for flat
    # known covariates, are already imported by `_adapters.py`.
    text = replace_once(
        text,
        "_ADAPTER_REGISTRY: dict[str, type] = {",
        blocks["adapter"] + "\n\n\n_ADAPTER_REGISTRY: dict[str, type] = {",
    )
    return replace_once(
        text,
        '    "mistralai/Timestral": TimestralAdapter,\n}',
        '    "mistralai/Timestral": TimestralAdapter,\n'
        '    "h2oai/timeh2o":      TimeH2OAdapter,\n}',
    )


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
