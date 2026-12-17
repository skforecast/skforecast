"""
Create the environment of each backend with uv, in `envs/<name>` (not
committed): Python 3.12, skforecast from this checkout, the backend as a user
installs it and `psutil`. The backends and their overrides are those of
`tools/foundation_compat/adapters.toml`, which the weekly compatibility check
also uses.

Usage:
    python envs.py                 # every environment that does not exist yet
    python envs.py tirex2 moirai   # only these
"""

from __future__ import annotations

import subprocess
import sys
import tomllib
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ENVS = HERE / "envs"


def create(name: str, config: dict) -> bool:
    python = ENVS / name / "bin" / "python"
    if python.exists():
        print(f"{name}: already exists", flush=True)
        return True
    subprocess.run(["uv", "venv", str(ENVS / name), "--python", "3.12", "-q"], check=True)
    command = ["uv", "pip", "install", "-q", "--python", str(python), "-e", str(ROOT),
               config["backend_package"], "psutil"]
    if config.get("overrides"):
        overrides = ENVS / f"overrides_{name}.txt"
        overrides.write_text("\n".join(config["overrides"]) + "\n")
        command += ["--override", str(overrides)]
    result = subprocess.run(command, capture_output=True, text=True)
    print(f"{name}: {'created' if result.returncode == 0 else 'FAILED'}", flush=True)
    if result.returncode != 0:
        print(result.stderr[-2000:], flush=True)
    return result.returncode == 0


if __name__ == "__main__":
    configs = tomllib.loads((ROOT / "tools/foundation_compat/adapters.toml").read_text())
    names = sys.argv[1:] or list(configs)
    ENVS.mkdir(exist_ok=True)
    sys.exit(0 if all([create(name, configs[name]) for name in names]) else 1)
