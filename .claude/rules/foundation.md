---
paths:
  - "skforecast/foundation/**"
---

# Foundation models

Keep the adapters thin. Generic handling of heterogeneous multi-series input (grouping series by covariate signature, aligning `context` with `context_exog`, reindexing future `exog` to the horizon, per-series quirks) belongs once in `FoundationModel` (`skforecast/foundation/_foundation_model.py`), driven by small adapter class attributes that declare backend constraints (for example whether the backend needs homogeneous covariate keys in a batch).

The adapter contract lives in `skforecast/foundation/_adapter_base.py` (`_AdapterBase`): required capability class attributes, checked when the class is defined, and the `fit`/`predict`/`get_params`/`set_params` methods. Each adapter lives in a module of its own inside `skforecast/foundation/_adapters/` (`_chronos.py`, `_timesfm.py`, ...). New adapters subclass the base in a new module there, declare every attribute in `_required_class_attributes`, and are imported and registered in `_ADAPTER_REGISTRY` in `_adapters/__init__.py`; change the base only when the contract itself changes. Every adapter accepts an already loaded backend object in the keyword argument `model`, stores it in `_model` (also where it loads its own backend lazily) and leaves it out of `get_params`, so that `FoundationModel` can share it with its clones. The state derived from `_model` (wrappers, compiled models, resolved devices) is left out in a `__getstate__` of the adapter (see Moirai-2, TimesFM 2.5 and TS-ICL); `_model` itself is left out by `FoundationModel.__getstate__` when the adapter loaded it. Helpers shared by several adapter modules go in `skforecast/foundation/_utils.py`. In the tests, the fake backend of each adapter goes in its own `tests/tests_foundation_models/fixtures_<adapter>.py`; `fixtures_adapters.py` holds only what several adapters share (the series, the `prepare_*` helpers and the fake torch).

Each registered adapter is documented for users in its own file, `skills/foundation-forecasting/references/adapter-<name>.md` (the class name without the `Adapter` suffix, in lowercase), and what applies to every adapter in `adapters-common.md`; the AI context `--check` fails when the file of a registered adapter is missing (contract in `tools/ai/README.md`, "Foundation adapter references").

Adapters only translate already-normalized per-series inputs into the backend call. Do not add per-adapter loops, padding or grouping code; when proposing designs for this module, present the centralized option as the recommendation and treat per-adapter handling as something to remove.
