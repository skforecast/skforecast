"""Run with the previous release (installed from PyPI): save the forecasters and their predictions."""
import pathlib
import sys
import warnings

import numpy as np
import skforecast
from skforecast.utils import save_forecaster

from common import build_and_fit, to_arrays

warnings.filterwarnings("ignore")
out = pathlib.Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
print("skforecast", skforecast.__version__)
for name, (f, predict_fn, backends) in build_and_fit().items():
    np.savez(out / f"{name}__preds.npz", **to_arrays(predict_fn(f)))
    for backend in backends:
        save_forecaster(f, str(out / f"{name}.{backend}"), backend=backend, verbose=False)
        print(f"saved {name} ({backend})")
