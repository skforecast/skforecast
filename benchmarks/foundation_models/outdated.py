"""
Which models have changed since they were measured: those to run again. It
compares what each run wrote in `results/static/environment__<run>.json` with:

- The files of the weights on the Hugging Face Hub. The revision is not enough:
  it also changes when the model card is edited.
- The last version of the backend on PyPI. A new version does not always change
  the forecasts: read its release notes.

It runs no model. The gated ones need a Hugging Face login.

Usage (any environment of `envs/` has what it needs):
    envs/chronos3/bin/python outdated.py
"""

from __future__ import annotations

import json
import urllib.request

import pandas as pd
from benchmark import BACKENDS
from huggingface_hub import HfApi
from summarize import HERE, RESULTS

WEIGHTS = (".safetensors", ".bin", ".ckpt", ".pt", ".pth")


def weights(repo_id: str, revision: str | None = None) -> dict[str, str]:
    """Hash of each file of weights of a repository."""
    info = HfApi().model_info(repo_id, revision=revision, files_metadata=True)
    return {
        file.rfilename: file.lfs.sha256 if file.lfs else file.blob_id
        for file in info.siblings if file.rfilename.endswith(WEIGHTS)
    }


def last_version(package: str) -> str:
    with urllib.request.urlopen(f"https://pypi.org/pypi/{package}/json", timeout=30) as page:
        return json.load(page)["info"]["version"]


def main() -> None:
    rows = []
    for model_id in pd.read_csv(HERE / "models.tsv", sep="\t", names=["env", "model"])["model"]:
        path = RESULTS / "static" / f"environment__{model_id.replace('/', '__')}__ctx-default.json"
        if not path.exists():
            rows.append({"model": model_id, "weights": "not measured"})
            continue
        env = json.loads(path.read_text())
        row = {"model": model_id, "measured": env["date"]}
        try:
            repo_id = env["weights_repo_id"]
            now = weights(repo_id)
            same = now == weights(repo_id, env["weights_revision"])
            row["weights"] = "no files found" if not now else "same" if same else "CHANGED"
        except Exception as exc:
            row["weights"] = f"not read: {type(exc).__name__}"
        backend = next((package for package in BACKENDS if package in env), None)
        if backend:
            row["backend"] = f"{backend} {env[backend]}"
            try:
                last = last_version(backend)
                row["last_version"] = "same" if last == env[backend] else last
            except Exception as exc:
                row["last_version"] = f"not read: {type(exc).__name__}"
        rows.append(row)
    print(pd.DataFrame(rows).fillna("").to_string(index=False))


if __name__ == "__main__":
    main()
