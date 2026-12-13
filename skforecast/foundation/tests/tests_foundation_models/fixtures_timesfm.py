# Fixtures for the tests of TimesFM25Adapter and TimesFM3Adapter
# ==============================================================================
import numpy as np


# Fake TimesFM 2.5 model
# ==============================================================================
class FakeTimesFM25Model:
    """
    Fake TimesFM 2.5 model for testing without torch/timesfm.

    `forecast()` returns zeros as point forecast and `i/10` at index `i`
    for quantile forecast. Pre-sets `forecast_config` with
    `max_horizon=16384` to prevent `_ensure_compiled` from importing
    timesfm.
    """

    class _FakeForecastConfig:
        max_horizon: int = 16384

    def __init__(self):
        self.last_horizon = None
        self.last_inputs = None
        self.forecast_config = self._FakeForecastConfig()

    @classmethod
    def from_pretrained(cls, model_id):
        return cls()

    def compile(self, forecast_config):
        self.forecast_config = forecast_config

    def forecast(self, horizon, inputs):
        self.last_horizon = horizon
        self.last_inputs = inputs
        n = len(inputs)
        point_forecast = np.zeros((n, horizon))
        quantile_vals = np.array([i / 10.0 for i in range(10)])
        quantile_forecast = np.broadcast_to(
            quantile_vals[np.newaxis, np.newaxis, :],
            (n, horizon, 10),
        ).copy()
        return point_forecast, quantile_forecast


class FakeTimesFM25ForecastConfig:
    """
    Fake `timesfm.ForecastConfig` that stores its arguments as attributes.
    """

    def __init__(self, max_context, max_horizon, **kwargs):
        self.max_context = max_context
        self.max_horizon = max_horizon
        self.kwargs = kwargs


class FakeTimesFM25UncompiledModel(FakeTimesFM25Model):
    """
    Fake TimesFM 2.5 model that starts uncompiled (`forecast_config = None`)
    and records every compilation in `compile_calls`.
    """

    def __init__(self):
        super().__init__()
        self.forecast_config = None
        self.compile_calls = []

    @classmethod
    def from_pretrained(cls, model_id):
        return cls._from_pretrained(model_id=model_id)

    @classmethod
    def _from_pretrained(cls, **kwargs):
        return cls()

    def compile(self, forecast_config):
        self.compile_calls.append(forecast_config)
        self.forecast_config = forecast_config


# Fake TimesFM 3.0 forecaster
# ==============================================================================
class _FakeTimesFM3ForecastOutput:
    """
    Fake `timesfm3.ForecastOutput` returned by
    `FakeTimesFM3Forecaster.predict_batch`.
    """

    def __init__(self, forecast, quantiles):
        self.forecast = forecast
        self.quantiles = quantiles


class FakeTimesFM3Forecaster:
    """
    Fake TimesFM3Forecaster for testing without torch/timesfm.

    `predict_batch()` returns, per series:

    - `forecast`: zeros, shape `(horizon,)`.
    - `quantiles` (only when `return_quantiles=True`): shape
      `(horizon, len(config.quantiles))` where column `i` equals
      `config.quantiles[i]` for every step, making quantile column-order
      assertions trivial.

    `config.quantiles` defaults to the standard 9-level TimesFM grid, but
    can be overridden at construction time to test quantile-index mapping
    against a non-default grid. Records the last call arguments for
    inspection.
    """

    class _FakeModelConfig:
        def __init__(self, quantiles=None):
            self.quantiles = (
                list(quantiles)
                if quantiles is not None
                else [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
            )

    def __init__(self, quantiles=None):
        self.config = self._FakeModelConfig(quantiles)
        self.last_contexts = None
        self.last_horizon = None
        self.last_past_only_covariates = None
        self.last_past_future_covariates = None
        self.last_padding_mode = None
        self.last_kwargs = None
        self.calls = []

    @classmethod
    def from_pretrained(cls, model_id, device=None, **kwargs):
        return cls()

    def predict_batch(
        self,
        contexts,
        horizon,
        past_only_covariates=None,
        past_future_covariates=None,
        return_quantiles=False,
        padding_mode="none",
        **kwargs,
    ):
        self.last_contexts = contexts
        self.last_horizon = horizon
        self.last_past_only_covariates = past_only_covariates
        self.last_past_future_covariates = past_future_covariates
        self.last_padding_mode = padding_mode
        self.last_kwargs = kwargs
        self.calls.append({
            "contexts": contexts,
            "horizon": horizon,
            "past_only_covariates": past_only_covariates,
            "past_future_covariates": past_future_covariates,
            "padding_mode": padding_mode,
            "kwargs": kwargs,
        })

        # Replicate the real backend's covariate handling: every series is
        # left-padded to the batch context length before stacking, so the
        # per-series arrays only need the same number of covariate rows
        # (`None` entries are filled with a single zero row). A batch with a
        # different number of covariate columns per series fails.
        for cov in (past_only_covariates, past_future_covariates):
            if cov is not None:
                n_rows = {(c.shape[0] if c is not None else 1) for c in cov}
                if len(n_rows) > 1:
                    raise ValueError("all input arrays must have the same shape")

        q_values = np.array(self.config.quantiles, dtype=float)
        outs = []
        for _ in contexts:
            forecast = np.zeros(horizon, dtype=float)
            quantiles = (
                np.broadcast_to(q_values, (horizon, len(q_values))).copy()
                if return_quantiles
                else None
            )
            outs.append(
                _FakeTimesFM3ForecastOutput(forecast=forecast, quantiles=quantiles)
            )
        return iter(outs)
