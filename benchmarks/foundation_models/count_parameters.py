"""
Count the parameters of every model of `models.tsv` and write them to
`results/parameters.csv`, which the page of the benchmark shows.

They are counted in the model in memory, after a short forecast, and not taken
from the model cards: some do not say it and some repositories hold several
versions of the weights. Each model is loaded in its own environment, as in
the benchmark.

Usage:
    python count_parameters.py                        # the models not counted yet
    envs/<env>/bin/python count_parameters.py <model_id>    # prints one model
"""

from __future__ import annotations

import gc
import subprocess
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
OUTPUT = HERE / "results" / "parameters.csv"


def count(model_id: str) -> int:
    """
    Parameters of the torch models that the forecast uses: those with at least
    one module called during it. A backend can load others (TS-ICL also loads a
    model to impute values). Each parameter is counted once, also when several
    modules share it.
    """
    import numpy as np
    import torch
    from benchmark import new_estimator

    called = []
    torch.nn.modules.module.register_module_forward_pre_hook(
        lambda module, args: called.append(module)
    )
    index = pd.date_range("2024-01-01", periods=256, freq="D")
    y = pd.Series(np.sin(np.arange(256) / 7 * 2 * np.pi), index=index, name="y")
    estimator = new_estimator(model_id, "default")
    estimator.fit(y)
    estimator.predict(steps=7)
    # `type(obj)` and not `isinstance`, which fails on a dead weak reference
    alive = [obj for obj in gc.get_objects() if issubclass(type(obj), torch.nn.Module)]
    # A model is whole even if the backend calls its parts and not the model
    used = {id(m) for m in called}
    models = [*called, *(m for m in alive if any(id(c) in used for c in m.modules()))]
    parameters = {id(p): p.numel() for m in models for p in m.parameters()}
    return sum(parameters.values())


def main() -> None:
    models = pd.read_csv(HERE / "models.tsv", sep="\t", names=["env", "model"])
    counted = pd.read_csv(OUTPUT) if OUTPUT.exists() else pd.DataFrame({"model": []})
    for env, model_id in models.itertuples(index=False):
        if model_id in set(counted["model"]):
            continue
        result = subprocess.run(
            [HERE / "envs" / env / "bin" / "python", Path(__file__).name, model_id],
            cwd=HERE, capture_output=True, text=True,
        )
        lines = [x for x in result.stdout.splitlines() if x.startswith("PARAMETERS ")]
        if not lines:
            print(f"{model_id}: FAILED\n{result.stderr[-600:]}", flush=True)
            continue
        n = int(lines[0].split()[1])
        print(f"{model_id:<36}{n / 1e6:8.1f} M", flush=True)
        row = pd.DataFrame([{"model": model_id, "parameters": n}])
        counted = pd.concat([counted, row], ignore_index=True)
        counted.astype({"parameters": int}).to_csv(OUTPUT, index=False)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        print(f"PARAMETERS {count(sys.argv[1])}")
    else:
        main()
