"""
Where do the warnings of the shared foundation code point today? Prints the
file and line that Python reports for the warnings raised by one predict call,
through FoundationModel and through ForecasterFoundation.

Run from the repository root:

    python dev/foundation_adapters_review/evidence/cross_cutting/warning_locations.py <model_id> [--all-nan] [--dynamic]

With --dynamic, the warnings raised in `skforecast/foundation/_utils.py` (the
license warning among them) use the stacklevel that `_find_stack_level()` would
give, without editing the package: it shows where they would point after the
change proposed in plan 02, section 3.5.
"""

import os
import sys
import types
import warnings

import numpy as np
import pandas as pd

import skforecast
from skforecast.foundation import FoundationModel, ForecasterFoundation

model_id = sys.argv[1]
all_nan = "--all-nan" in sys.argv
package_dir = os.path.dirname(os.path.abspath(skforecast.__file__))
idx = pd.date_range("2024-01-01", periods=300, freq="h")
y = pd.Series(50 + 5 * np.sin(np.arange(300) * 2 * np.pi / 24), index=idx, name="y")
if all_nan:
    y.iloc[-80:] = np.nan


def show(label, caught):
    for w in caught:
        filename = os.path.abspath(w.filename)
        if filename.startswith(package_dir):
            where = "skforecast/" + os.path.relpath(filename, package_dir).replace(os.sep, "/")
        elif filename == os.path.abspath(__file__):
            where = "this script (user code)"
        else:
            where = "other: " + os.path.basename(filename)
        print(f"  {label}: {w.category.__name__} -> {where}:{w.lineno} | {str(w.message)[:110]}")


dynamic = "--dynamic" in sys.argv
if dynamic:
    import skforecast.foundation._utils as foundation_utils
    from skforecast.utils import _first_frame_outside_skforecast

    def warn(message, category=None, stacklevel=1, **kwargs):
        # `_find_stack_level()` returns 1 + n_frames when it is called in the
        # function that warns; this shim adds one frame.
        _, n_frames = _first_frame_outside_skforecast(sys._getframe(1))
        warnings.warn(message, category, stacklevel=n_frames + 2, **kwargs)

    shim = types.SimpleNamespace(
        **{name: getattr(warnings, name) for name in dir(warnings) if not name.startswith("__")}
    )
    shim.warn = warn
    foundation_utils.warnings = shim

print(
    f"model_id={model_id} all_nan_window={all_nan} dynamic_stacklevel={dynamic} "
    f"skforecast {skforecast.__version__}"
)
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    FoundationModel(model_id, context_length=64).predict(steps=3, context=y)  # user line A
show("FoundationModel.predict", caught)

with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    forecaster = ForecasterFoundation(estimator=FoundationModel(model_id, context_length=64))
    forecaster.fit(series=y)
    forecaster.predict(steps=3)  # user line B
show("ForecasterFoundation.predict", caught)
