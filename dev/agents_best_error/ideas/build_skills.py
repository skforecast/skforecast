"""
Escribe en `local/skills_new` las skills de la 0.28.0 con los cambios de las ideas I-04 e
I-06, para probarlas con agentes sin tocar `skills/`: `python ideas/build_skills.py`.

Parte de la versión publicada, la misma de la condición `skills`: lo único distinto entre
las dos condiciones son estos cambios.
"""

import io
import re
import shutil
import subprocess
import tarfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
TARGET = HERE.parent / "local" / "skills_new"
TAG = "v0.28.0"

DESCRIPTION = """description: >
  Forecasts a single time series, from the data file to the delivered forecast
  and the error to expect. Covers data preparation, comparing models with
  backtesting, variables whose future is unknown (weather), and training with
  ForecasterRecursive or ForecasterDirect. Use when the user asks to forecast
  one series (demand, sales, traffic), with or without naming a library.
"""

WHERE_TO_START = """For one series, the script that runs this comparison and writes the
forecast is in the `forecasting-single-series` skill ("From the data file to the
forecast"). The interactive version of these rules, for people, is"""

EXOG = """ML forecasters need the future values of `exog` at predict time: pass the \
variables known in advance (holidays, prices, weather forecasts). For one known only up \
to today (observed weather, visits), see "A variable whose future you do not know" in \
`forecasting-single-series`. Chronos-3 also accepts"""

SEARCH = "[512, 1024, 2048, 4096]"
SEARCH_FULL = "[2048, 8192, 32768]"


def edit(path: str, changes: dict[str, str]) -> None:
    file = TARGET / path
    text = file.read_text(encoding="utf-8")
    for old, new in changes.items():
        if text.count(old) != 1:
            raise SystemExit(f"{path}: {text.count(old)} veces {old[:60]!r}")
        text = text.replace(old, new)
    file.write_text(text, encoding="utf-8")


def between(text: str, start: str, end: str) -> str:
    return text[text.index(start):text.index(end)]


done = subprocess.run(
    ["git", "-C", str(REPO), "archive", TAG, "skills"], capture_output=True, check=True
)
shutil.rmtree(TARGET, ignore_errors=True)
with tarfile.open(fileobj=io.BytesIO(done.stdout)) as archive:
    archive.extractall(TARGET.parent / "archive", filter="data")
shutil.move(TARGET.parent / "archive" / "skills", TARGET)
shutil.rmtree(TARGET.parent / "archive")

# I-06: el guion.
draft = (HERE / "guion_skill.md").read_text(encoding="utf-8").split("## Texto\n")[1]
script = re.sub(r"^###", "##", draft.strip(), flags=re.MULTILINE) + "\n\n"
single = "forecasting-single-series/SKILL.md"
text = (TARGET / single).read_text(encoding="utf-8")
edit(single, {
    between(text, "description:", "---\n\n# Forecasting"): DESCRIPTION,
    between(text, "## Complete Workflow", "## With Exogenous Variables"): "",
    "## Stop Conditions\n": script + "## Stop Conditions\n",
})
edit("choosing-a-forecaster/SKILL.md", {
    "The interactive version of these rules, for people, is": WHERE_TO_START,
    "ML forecasters need the future values of `exog` at predict time, so use only "
    "variables known in advance (holidays, prices, weather forecasts). Chronos-3 also "
    "accepts": EXOG,
})

# I-04: sin recortar el contexto de Chronos-3.
edit("foundation-forecasting/SKILL.md", {
    "    context_length=2048,      # Adapter-specific default: see Choosing a Model\n": "",
    SEARCH: SEARCH_FULL,
})
edit("foundation-forecasting/references/adapters-common.md", {
    "    context_length=2048,\n": "",
})
edit("hyperparameter-optimization/SKILL.md", {SEARCH: SEARCH_FULL})
edit("hyperparameter-optimization/references/search-parameters.md", {
    SEARCH: SEARCH_FULL,
})
print(f"Escritas {len(list(TARGET.glob('*/SKILL.md')))} skills en {TARGET}")
