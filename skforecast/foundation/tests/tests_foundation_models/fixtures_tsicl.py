# Fixtures for the tests of TSICLAdapter
# ==============================================================================
import numpy as np


# Fake TS-ICL model
# ==============================================================================
class FakeTSICL:
    """
    Fake TSICL model for testing without torch/tsicl.

    `forecast()` returns quantile values equal to the quantile level itself
    for all steps (the `mean` output is ignored by `TSICLAdapter`, so its
    content is irrelevant). As tsicl does with `squeeze_output=False`, each
    output is one stacked array of shape `(n_series, 1, steps, n_quantiles)`
    when every series has the same length, and a list of arrays of shape
    `(1, steps, n_quantiles)` otherwise. Records the constructor keyword
    arguments (`init_kwargs`) and the last call arguments for inspection.
    """

    def __init__(self, *args, **kwargs):
        self.init_kwargs = kwargs
        self.last_inputs = None
        self.last_prediction_length = None
        self.last_quantile_levels = None
        self.last_context_length = None
        self.last_device = None
        self.last_kwargs = None

    def forecast(
        self,
        inputs,
        covars=None,
        prediction_length=0,
        batch_size=64,
        quantile_levels=None,
        context_length=None,
        device=None,
        denormalize=True,
        point_estimator="mean",
        allow_auto_complete=False,
        allow_covar_forecast=False,
        squeeze_output=True,
        **kwargs,
    ):
        self.last_inputs = inputs
        self.last_prediction_length = prediction_length
        self.last_quantile_levels = quantile_levels
        self.last_context_length = context_length
        self.last_device = device
        self.last_kwargs = kwargs

        n_q = len(quantile_levels)
        q_values = np.array(quantile_levels, dtype=float)
        quantile_arr = np.broadcast_to(q_values, (1, prediction_length, n_q)).copy()
        mean_arr = np.zeros((1, prediction_length, 1))

        mean = [mean_arr.copy() for _ in inputs]
        quantiles = [quantile_arr.copy() for _ in inputs]

        if len({len(series_input["target"]) for series_input in inputs}) == 1:
            mean = np.stack(mean)
            quantiles = np.stack(quantiles)

        return mean, quantiles


def fake_tsicl_module(monkeypatch, version="0.3.0"):
    """
    Patch `sys.modules` and `importlib.metadata.version` so that
    `TSICLAdapter._load_model` can run without tsicl installed: `TSICL` is
    `FakeTSICL` and `version` is read as the installed version of tsicl.
    `version=None` means that the package has no metadata.
    """
    import importlib.metadata
    import sys
    from types import SimpleNamespace

    def fake_version(name):
        if version is None:
            raise importlib.metadata.PackageNotFoundError(name)
        return version

    monkeypatch.setitem(sys.modules, "tsicl", SimpleNamespace(TSICL=FakeTSICL))
    monkeypatch.setattr(importlib.metadata, "version", fake_version)
