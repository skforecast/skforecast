"""Run with the new version: load the files saved by save_previous.py and compare."""
import pathlib
import sys
import warnings

import numpy as np
import pandas as pd
import skforecast
from skforecast.utils import load_forecaster

from common import build_and_fit, make_data, to_arrays

out = pathlib.Path(sys.argv[1])
print(f"skforecast {skforecast.__version__}, pandas {pd.__version__}")
y, series, exog, _, _ = make_data()
fresh = build_and_fit()


def compare(a, b):
    diffs = []
    for k in a.files:
        if k.endswith("__cols"):
            if list(a[k]) != list(b[k]):
                diffs.append(f"{k}: {list(a[k])} != {list(b[k])}")
            continue
        if a[k].shape != b[k].shape:
            diffs.append(f"{k}: shape {a[k].shape} != {b[k].shape}")
        elif not np.allclose(a[k], b[k], rtol=1e-7, atol=1e-9, equal_nan=True):
            diffs.append(f"{k}: max abs diff {np.nanmax(np.abs(a[k] - b[k])):.3g}")
    return diffs


for name, (f_new, predict_fn, backends) in fresh.items():
    ref = np.load(out / f"{name}__preds.npz")
    new = to_arrays(predict_fn(f_new))
    np.savez(out / f"{name}__fresh.npz", **new)
    d = compare(ref, np.load(out / f"{name}__fresh.npz"))
    print(f"\n{name}\n  fresh fit new vs previous: {'same' if not d else d}")
    for backend in backends:
        path = out / f"{name}.{backend}"
        try:
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                kwargs = {"trusted": True} if backend == "skops" else {}
                f = load_forecaster(str(path), verbose=False, **kwargs)
                loaded = to_arrays(predict_fn(f))
                np.savez(out / f"{name}__loaded_{backend}.npz", **loaded)
                d = compare(ref, np.load(out / f"{name}__loaded_{backend}.npz"))
                # refit the loaded forecaster with the same data
                if "multiseries" in name:
                    f.fit(series, exog=exog)
                elif "stats" in name or "equivalent" in name:
                    f.fit(y)
                elif "direct" in name:
                    f.fit(y, exog=exog[["temp", "promo"]])
                else:
                    f.fit(y, exog=exog)
            ws = sorted({f"{x.category.__name__}: {str(x.message)[:90]}" for x in w})
            print(f"  load {backend}: predict {'same' if not d else d}; refit ok")
            for msg in ws:
                print(f"    warning {msg}")
        except Exception as e:
            print(f"  load {backend}: FAILED {type(e).__name__}: {str(e)[:300]}")
