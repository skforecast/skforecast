# Run one evidence script of dev/foundation_adapters_review with the skforecast
# of the checkout (PYTHONPATH) instead of an installed distribution.
#
# Usage:
#     python run_evidence.py <script.py> [--ckpt tsicl-v2.ckpt]
#
# What it changes, in this process only:
#   - importlib.metadata.version("skforecast") returns the version of the
#     checkout (the scripts print it; the package is not installed here).
#   - with --ckpt, the default `checkpoint_version` of TSICLAdapter.
import importlib.metadata
import runpy
import subprocess
import sys

script = sys.argv[1]
ckpt = None
if "--ckpt" in sys.argv:
    ckpt = sys.argv[sys.argv.index("--ckpt") + 1]

import skforecast

_original_version = importlib.metadata.version
try:
    sha = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"],
        capture_output=True, text=True, stdin=subprocess.DEVNULL,
    ).stdout.strip()
except Exception:
    sha = "unknown"


def _version(name):
    if name == "skforecast":
        return f"{skforecast.__version__}@{sha}"
    return _original_version(name)


importlib.metadata.version = _version

if ckpt is not None:
    from skforecast.foundation._adapters._tsicl import TSICLAdapter

    TSICLAdapter.__init__.__kwdefaults__["checkpoint_version"] = ckpt
    print(f"[run_evidence] TSICLAdapter default checkpoint_version={ckpt}")

print(f"[run_evidence] skforecast from {skforecast.__file__}")
sys.argv = [script]
runpy.run_path(script, run_name="__main__")
