# Fixtures for the tests of TiRex2Adapter
# ==============================================================================
import numpy as np
from .fixtures_adapters import FakeTorch


# Fake TiRex-2 backend
# ==============================================================================
class FakeTimeseriesType:
    """
    Minimal `tirex2.TimeseriesType` stand-in. Asserts that the adapter passes
    tensor-like objects (not lists or plain arrays) for the target and for each
    covariate block, then stores them for inspection.
    """

    def __init__(self, target, past_covariates, future_covariates):
        assert hasattr(target, "to")
        if past_covariates is not None:
            assert hasattr(past_covariates, "to")
        if future_covariates is not None:
            assert hasattr(future_covariates, "to")
        self.target = target
        self.past_covariates = past_covariates
        self.future_covariates = future_covariates


class FakeTirex2Model:
    """
    Fake TiRex-2 `ForecastModel` for testing without tirex-2/torch.

    `forecast()` returns the native layout `(n_targets, n_quantiles, horizon)`
    with one entry per input `TimeseriesType`; every quantile row is filled with
    the quantile level itself (1, 2, ..., 9), so selecting a row and selecting a
    quantile level are both checkable. `quantiles` and `future_len` hold the
    quantile levels and the maximum horizon of the checkpoint, as the real
    `ForecastModel` exposes them. Records every call in `calls` as
    `(timeseries, prediction_length, output_type, kwargs)`.
    """

    def __init__(self, future_len=320):
        self.calls = []
        self.quantiles = np.arange(1, 10) / 10
        self.future_len = future_len

    def forecast(self, timeseries, prediction_length, output_type, **kwargs):
        self.calls.append((timeseries, prediction_length, output_type, kwargs))
        return [
            np.broadcast_to(
                np.arange(1, 10, dtype=float)[None, :, None],
                (1, 9, prediction_length),
            ).copy()
            for _ in timeseries
        ]


def fake_tirex2_modules(monkeypatch, model=None):
    """
    Patch `sys.modules` so `TiRex2Adapter` can run without tirex-2 installed.

    Registers the `tirex2` and `torch` modules used by the adapter and returns
    a `FakeTirex2Model`, or `model` when one is provided, so a test can inspect
    the calls the adapter made.
    """
    import sys
    from types import SimpleNamespace

    if model is None:
        model = FakeTirex2Model()
    monkeypatch.setitem(
        sys.modules,
        "tirex2",
        SimpleNamespace(
            TimeseriesType=FakeTimeseriesType,
            load_model=lambda *args, **kwargs: model,
        ),
    )
    monkeypatch.setitem(sys.modules, "torch", FakeTorch)
    return model
