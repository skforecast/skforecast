# Fixtures for the tests of ChakraTSAdapter
# ==============================================================================
import numpy as np


# Fake ChakraTS model (yhatmodels)
# ==============================================================================
class FakeChakraTS:
    """
    Fake `yhatmodels.ChakraTS` for testing without yhatmodels/torch.

    `forecast()` takes the array input of the real one (a list of 1-D series
    and, per series, `past` and `known` dicts) and checks the lengths it
    checks: `T` values for past covariates, `T + h` for known ones. As the
    real one, it returns the requested levels sorted and without duplicates,
    one `(h, n_levels)` array per series. Column `j` holds the `j`-th level
    plus the last observed value of the series, so both the column order and
    the series order are checkable. It has no `**kwargs`: an argument the
    real `forecast` does not take raises a `TypeError`. Every call is recorded
    in `calls`, and the arguments of the last `from_pretrained` call in
    `loaded_with`.
    """

    loaded_with = None

    def __init__(self):
        self.calls = []

    @classmethod
    def from_pretrained(
        cls,
        model="ChakraTS-OS-10M",
        device=None,
        revision=None,
        token=None,
        *,
        accept_license=False,
        license_token=None,
        local_files_only=False,
    ):
        cls.loaded_with = {
            "model": model, "device": device, "accept_license": accept_license
        }
        return cls()

    def forecast(
        self,
        data,
        h,
        *,
        quantiles=None,
        level=None,
        preset=None,
        cross_series=False,
        max_context=None,
        past=None,
        known=None,
        future=None,
        id_col=None,
        time_col=None,
        target_col=None,
        freq=None,
    ):
        levels = np.array(sorted({float(q) for q in quantiles}))
        for covariates, extra in ((past, 0), (known, h)):
            if covariates is None:
                continue
            assert len(covariates) == len(data)
            for series, series_covariates in zip(data, covariates):
                for values in (series_covariates or {}).values():
                    assert len(values) == len(series) + extra
        self.calls.append({
            "data": data,
            "h": h,
            "quantiles": quantiles,
            "past": past,
            "known": known,
            "kwargs": {
                "preset": preset,
                "cross_series": cross_series,
                "max_context": max_context,
            },
        })

        forecasts = []
        for series in data:
            series = np.asarray(series, dtype=float)
            observed = series[np.isfinite(series)]
            last = observed[-1] if observed.size else 0.0
            forecasts.append(np.tile(levels + last, (h, 1)))

        return forecasts


def fake_yhatmodels_module(monkeypatch, version="0.1.3"):
    """
    Patch `sys.modules` and `importlib.metadata.version` so that
    `ChakraTSAdapter._load_model` imports `FakeChakraTS` as
    `yhatmodels.ChakraTS` and reads `version` as the installed version of
    yhatmodels. `version=None` means that the package has no metadata.
    """
    import importlib.metadata
    import sys
    from types import SimpleNamespace

    def fake_version(name):
        if version is None:
            raise importlib.metadata.PackageNotFoundError(name)
        return version

    FakeChakraTS.loaded_with = None
    monkeypatch.setitem(
        sys.modules, "yhatmodels", SimpleNamespace(ChakraTS=FakeChakraTS)
    )
    monkeypatch.setattr(importlib.metadata, "version", fake_version)
