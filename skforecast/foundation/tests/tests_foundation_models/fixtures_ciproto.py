# Fixtures for the tests of CIprotoAdapter
# ==============================================================================
import numpy as np
from .fixtures_adapters import FakeTensor, FakeTorch


# Fake ci-proto model (continuousintelligence)
# ==============================================================================
class FakeCIprotoForecaster:
    """
    Fake `continuousintelligence.Forecaster` for testing without
    continuousintelligence/torch.

    `forecast()` has the signature of the real one, without `**kwargs`, so an
    argument the real `forecast` does not take raises a `TypeError`. It checks
    that the adapter passes tensors (not plain arrays) with the shapes the
    backend needs: a `float32` history of shape `(n_series, T)`, past
    covariates of shape `(n, T)`, known covariates of shape `(n, T + horizon)`
    and `int64` dates of length `T + horizon`. It returns the native layout
    `(n_series, n_quantiles, horizon)`: the value of each quantile row is the
    last observed value of the series plus the quantile level plus the step
    (0, 1, ...), so the series, the quantile order and the horizon are all
    checkable. `quantiles` holds the levels of the loaded checkpoint, as the
    real `Forecaster` exposes them. Every call is recorded in `calls`, and the
    arguments of the last `load_model` call in `loaded_with`.
    """

    loaded_with = None

    def __init__(self, quantiles=None):
        self.calls = []
        self.quantiles = np.asarray(
            np.arange(1, 10) / 10 if quantiles is None else quantiles,
            dtype=np.float32,
        )

    def forecast(
        self,
        history,
        horizon=320,
        *,
        past_covariates=None,
        future_covariates=None,
        categorical_past=(),
        categorical_future=(),
        timestamps=None,
        freq=None,
        series_ids=None,
        static_features=None,
    ):
        assert isinstance(history, FakeTensor)
        assert history.ndim == 2 and history.dtype == np.float32
        # As the real `forecast`, which rejects NumPy integers.
        assert type(horizon) is int
        length = history.shape[1]
        if past_covariates is not None:
            assert isinstance(past_covariates, FakeTensor)
            assert past_covariates.shape[1] == length
        if future_covariates is not None:
            assert isinstance(future_covariates, FakeTensor)
            assert future_covariates.shape[1] == length + horizon
        if timestamps is not None:
            assert isinstance(timestamps, FakeTensor)
            assert timestamps.dtype == np.int64
            assert timestamps.shape == (length + horizon,)
        self.calls.append({
            "history": history,
            "horizon": horizon,
            "past_covariates": past_covariates,
            "future_covariates": future_covariates,
            "categorical_past": categorical_past,
            "categorical_future": categorical_future,
            "timestamps": timestamps,
            "freq": freq,
            "series_ids": series_ids,
            "static_features": static_features,
        })

        last = np.array([
            row[np.isfinite(row)][-1] if np.isfinite(row).any() else 0.0
            for row in np.asarray(history)
        ])

        return (
            last[:, None, None]
            + self.quantiles[None, :, None]
            + np.arange(horizon, dtype=np.float32)[None, None, :]
        ).view(FakeTensor)


def fake_continuousintelligence_module(monkeypatch, version="0.3.0"):
    """
    Patch `sys.modules` and `importlib.metadata.version` so that
    `CIprotoAdapter` can run without continuousintelligence or torch
    installed: `load_model` returns a `FakeCIprotoForecaster` and records its
    arguments in `FakeCIprotoForecaster.loaded_with`, `torch` is `FakeTorch`,
    and `version` is read as the installed version of continuousintelligence.
    `version=None` means that the package has no metadata.
    """
    import importlib.metadata
    import sys
    from types import SimpleNamespace

    def fake_version(name):
        if version is None:
            raise importlib.metadata.PackageNotFoundError(name)
        return version

    FakeCIprotoForecaster.loaded_with = None

    def load_model(
        checkpoint, tta_config=None, device="auto", *, revision=None,
        tta_overrides=None,
    ):
        FakeCIprotoForecaster.loaded_with = {
            "checkpoint": checkpoint, "device": device, "revision": revision,
            "tta_overrides": tta_overrides,
        }
        return FakeCIprotoForecaster()

    monkeypatch.setitem(
        sys.modules, "continuousintelligence", SimpleNamespace(load_model=load_model)
    )
    monkeypatch.setitem(sys.modules, "torch", FakeTorch)
    monkeypatch.setattr(importlib.metadata, "version", fake_version)
