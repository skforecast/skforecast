# Fixtures for adapter tests (Chronos2, TimesFM 2.5, TimesFM 3.0, Moirai)
# ==============================================================================
import types
import numpy as np
import pandas as pd
from skforecast.foundation._utils import (
    check_preprocess_series_foundation,
)


def normalize_exog_to_dict(exog, series_names):
    """
    Simple exog normalizer for test fixtures.
    """
    if exog is None:
        return {name: None for name in series_names}
    if isinstance(exog, dict):
        return {name: exog.get(name, None) for name in series_names}
    return {name: exog for name in series_names}


# Shared time-series fixtures
# ==============================================================================
_idx_single = pd.date_range("2020-01-01", periods=50, freq="ME")
y = pd.Series(
    data=np.arange(50, dtype=float),
    index=_idx_single,
    name="sales",
)

exog = pd.DataFrame(
    {"feat_a": np.arange(50, dtype=float), "feat_b": np.arange(50, dtype=float) * 2},
    index=_idx_single,
)

_idx_ms = pd.date_range("2020-01-01", periods=30, freq="ME")
_y_s1 = pd.Series(np.arange(30, dtype=float), index=_idx_ms, name="s1")
_y_s2 = pd.Series(np.arange(30, 60, dtype=float), index=_idx_ms, name="s2")
y_wide = pd.DataFrame({"s1": _y_s1, "s2": _y_s2})
y_dict = {"s1": _y_s1.copy(), "s2": _y_s2.copy()}
exog_shared = pd.DataFrame({"feat": np.arange(30, dtype=float)}, index=_idx_ms)

# Single-column exog for predict tests (aligned to y index)
exog_single = pd.DataFrame(
    {"feat_a": np.arange(50, dtype=float)},
    index=_idx_single,
)

# Air-passengers series (longer series for value-based tests)
data = pd.Series(
    np.array([
        112, 118, 132, 129, 121, 135, 148, 148, 136, 119, 104, 118,
        115, 126, 141, 135, 125, 149, 170, 170, 158, 133, 114, 140,
        145, 150, 178, 163, 172, 178, 199, 199, 184, 162, 146, 166,
        171, 180, 193, 181, 183, 218, 230, 242, 209, 191, 172, 194,
        196, 196, 236, 235, 229, 243, 264, 272, 237, 211, 180, 201,
        204, 188, 235, 227, 234, 264, 302, 293, 259, 229, 203, 229,
        242, 233, 267, 269, 270, 315, 364, 347, 312, 274, 237, 278,
        284, 277, 317, 313, 318, 374, 413, 405, 355, 306, 271, 306,
        315, 301, 356, 348, 355, 422, 465, 467, 404, 347, 305, 336,
        340, 318, 362, 348, 363, 435, 491, 505, 404, 359, 310, 337,
        360, 342, 406, 396, 420, 472, 548, 559, 463, 407, 362, 405,
        417, 391, 419, 461, 472, 535, 622, 606, 508, 461, 390, 432,
    ], dtype=np.float64),
    index=pd.date_range(start="1949-01", periods=144, freq="MS"),
    name="y",
)


# Fake Chronos-2 pipeline
# ==============================================================================
class FakePipeline:
    """
    Fake Chronos-2 pipeline for testing without torch/chronos.

    Returns quantile values equal to the quantile level itself for all steps.
    Records the last call arguments for inspection and every call in `calls`.
    """

    def __init__(self):
        self.last_inputs = None
        self.last_prediction_length = None
        self.last_quantile_levels = None
        self.last_kwargs = None
        self.calls = []

    def predict_quantiles(self, inputs, prediction_length, quantile_levels, **kwargs):
        self.last_inputs = inputs
        self.last_prediction_length = prediction_length
        self.last_quantile_levels = quantile_levels
        self.last_kwargs = kwargs
        self.calls.append({
            "inputs": inputs,
            "prediction_length": prediction_length,
            "quantile_levels": quantile_levels,
            "kwargs": kwargs,
        })

        n_q = len(quantile_levels)
        q_values = np.array(quantile_levels, dtype=float)
        arr = np.broadcast_to(q_values, (1, prediction_length, n_q)).copy()
        mean = np.zeros((1, prediction_length))
        return [arr] * len(inputs), [mean] * len(inputs)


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


# Fake Moirai-2 forecast
# ==============================================================================
class FakeMoirai2Forecast:
    """
    Fake Moirai2Forecast for testing without uni2ts/torch.

    `predict()` returns shape `(n, 9, steps)` where
    `raw[i, q_idx, :]` equals `(q_idx + 1) / 10`.
    """

    def __init__(self):
        self.last_inputs = None
        self._last_steps = None

    class _HparamsCtx:
        def __init__(self, forecast_obj, prediction_length):
            self._obj = forecast_obj
            self._pl = prediction_length

        def __enter__(self):
            self._obj._last_steps = self._pl
            return self._obj

        def __exit__(self, *args):
            pass

    def hparams_context(self, prediction_length):
        return self._HparamsCtx(self, prediction_length)

    def predict(self, past_target):
        self.last_inputs = past_target
        n = len(past_target)
        steps = self._last_steps
        raw = np.zeros((n, 9, steps), dtype=float)
        for q_idx in range(9):
            raw[:, q_idx, :] = (q_idx + 1) / 10.0
        return raw


# Fake TS-ICL model
# ==============================================================================
class FakeTSICL:
    """
    Fake TSICL model for testing without torch/tsicl.

    `forecast()` returns quantile values equal to the quantile level itself
    for all steps (the `mean` output is ignored by `TSICLAdapter`, so its
    content is irrelevant). Records last call arguments for inspection.
    """

    def __init__(self, *args, **kwargs):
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

        return mean, quantiles


# Helper: prepare dicts for adapter.fit()
# ==============================================================================
def prepare_fit_args(series, exog=None, context_length=None):
    """
    Convert user-facing series/exog into the dict-based API that adapters
    expect. Returns (context, context_exog).

    When `context_length` is provided the series and exog are trimmed to
    that many trailing observations, mimicking the trimming that
    `FoundationModel._check_preprocess_context` performs upstream.
    """
    context, _ = check_preprocess_series_foundation(series)
    series_names = list(context.keys())
    if exog is not None:
        context_exog = normalize_exog_to_dict(exog, series_names)
    else:
        context_exog = None

    if context_length is not None:
        context = {
            name: s.iloc[-context_length:]
            for name, s in context.items()
        }
        if context_exog is not None:
            context_exog = {
                name: (
                    e.iloc[-context_length:] if e is not None else None
                )
                for name, e in context_exog.items()
            }

    return context, context_exog


def prepare_predict_args(adapter, steps, context=None, context_exog=None,
                         exog=None):
    """
    Convert user-facing predict args into the dict-based API that adapters
    expect. Returns (context, context_exog, exog).
    """
    if context is not None:
        lw_dict, _ = check_preprocess_series_foundation(context)
        series_names = list(lw_dict.keys())
    else:
        lw_dict = None
        series_names = list(adapter.context_.keys())

    if lw_dict is not None:
        ctx = {
            name: s.iloc[-adapter.context_length :]
            for name, s in lw_dict.items()
        }
    else:
        ctx = adapter.context_

    if lw_dict is not None and context_exog is not None:
        ctx_exog = normalize_exog_to_dict(context_exog, series_names)
        ctx_exog = {
            name: (
                e.iloc[-adapter.context_length :] if e is not None else None
            )
            for name, e in ctx_exog.items()
        }
    else:
        ctx_exog = adapter.context_exog_

    if exog is not None:
        future_exog = normalize_exog_to_dict(exog, series_names)
    else:
        future_exog = None

    return ctx, ctx_exog, future_exog


# Fake T0 forecast / model
# ==============================================================================
class FakeT0Forecast:
    """
    Fake ``t0.Forecast`` returned by ``FakeT0Forecaster.predict``.

    ``quantiles`` has shape ``(B, horizon, Q)`` and every entry on the last
    axis equals its quantile level, making column-order assertions trivial.
    """

    def __init__(self, batch_size, horizon, quantile_levels):
        q_values = np.array(quantile_levels, dtype=float)
        self.quantiles = np.broadcast_to(
            q_values, (batch_size, horizon, len(quantile_levels))
        ).copy()
        self.quantile_levels = tuple(quantile_levels)


class FakeT0Forecaster:
    """
    Fake ``t0.T0Forecaster`` for testing without torch/tfc-t0.

    ``predict`` has the signature of ``tfc-t0`` 0.6.0, the oldest version the
    adapter supports, without ``**kwargs``: an argument that version does not
    accept raises a ``TypeError``, as the real backend does. The arguments of
    every call are stored in ``calls``, and those of the last one also in the
    ``last_*`` attributes.
    """

    def __init__(self):
        self.calls = []
        self.last_context = None
        self.last_horizon = None
        self.last_quantiles = None
        self.last_future_covariates = None
        self.last_trim_leading_missing = None

    def predict(
        self,
        model_input,
        horizon,
        quantile_levels=(0.1, 0.5, 0.9),
        *,
        context_length=None,
        future_covariates=None,
        mask=None,
        group_ids=None,
        trim_leading_missing=False,
        symmetric_averaging=False,
        clip_nonnegative=False,
        snap_integers=False,
    ):
        context = np.asarray(model_input)
        self.last_context = context
        self.last_horizon = horizon
        self.last_quantiles = list(quantile_levels)
        self.last_future_covariates = (
            None if future_covariates is None else np.asarray(future_covariates)
        )
        self.last_trim_leading_missing = trim_leading_missing
        self.calls.append(
            {
                "context": self.last_context,
                "future_covariates": self.last_future_covariates,
            }
        )
        return FakeT0Forecast(context.shape[0], horizon, quantile_levels)


# Fake TabICL forecaster
# ==============================================================================
class FakeTabICLForecaster:
    """
    Fake TabICLForecaster for testing without tabicl.

    `predict_df()` returns a DataFrame with a (item_id, timestamp)
    MultiIndex where:

    - ``"target"`` column = 0.0 for every step.
    - Each quantile column ``q`` = ``q`` (quantile value itself) for every
      step, making assertions straightforward.

    Records the last call arguments for inspection.
    """

    def __init__(
        self,
        max_context_length=4096,
        temporal_features=None,
        point_estimate="mean",
        tabicl_config=None,
    ):
        self.max_context_length = max_context_length
        self.temporal_features = temporal_features
        self.point_estimate = point_estimate
        self.tabicl_config = tabicl_config or {}
        self.last_context_df = None
        self.last_future_df = None
        self.last_quantiles = None

    def predict_df(self, context_df, future_df, quantiles=None):
        self.last_context_df = context_df.copy()
        self.last_future_df = future_df.copy()
        self.last_quantiles = list(quantiles) if quantiles is not None else None

        if quantiles is None:
            quantiles = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]

        # Build a MultiIndex (item_id, timestamp) result DataFrame.
        idx_tuples = []
        rows = []
        for item_id in future_df["item_id"].unique():
            item_rows = future_df[future_df["item_id"] == item_id]
            for _, row in item_rows.iterrows():
                idx_tuples.append((item_id, row["timestamp"]))
                r = {"target": 0.0}
                for q in quantiles:
                    r[q] = float(q)
                rows.append(r)

        index = pd.MultiIndex.from_tuples(idx_tuples, names=["item_id", "timestamp"])
        data = {"target": [r["target"] for r in rows]}
        for q in quantiles:
            data[q] = [r[q] for r in rows]

        return pd.DataFrame(data, index=index)


# Fake TabPFN-TS pipeline
# ==============================================================================
class FakeTabPFNTSPipeline:
    """
    Fake TabPFNTSPipeline for testing without tabpfn-time-series.

    `predict_df()` mirrors the real signature (`future_df` and
    `prediction_length` are mutually exclusive) and returns a DataFrame
    with a (item_id, timestamp) MultiIndex where:

    - ``"target"`` column = 0.0 for every step.
    - Each quantile column ``q`` = ``q`` (quantile value itself) for every
      step, making assertions straightforward.

    Records the last call arguments for inspection.
    """

    def __init__(
        self,
        max_context_length=32768,
        temporal_features=None,
        tabpfn_mode=None,
        tabpfn_output_selection="median",
        tabpfn_model_config=None,
    ):
        self.max_context_length = max_context_length
        self.temporal_features = temporal_features
        self.tabpfn_mode = tabpfn_mode
        self.tabpfn_output_selection = tabpfn_output_selection
        self.tabpfn_model_config = tabpfn_model_config or {}
        self.last_context_df = None
        self.last_future_df = None
        self.last_quantiles = None

    def predict_df(
        self, context_df, future_df=None, prediction_length=None, quantiles=None
    ):
        if (future_df is None) == (prediction_length is None):
            raise ValueError(
                "Provide exactly one of future_df or prediction_length"
            )

        self.last_context_df = context_df.copy()
        self.last_future_df = future_df.copy() if future_df is not None else None
        self.last_quantiles = list(quantiles) if quantiles is not None else None

        if quantiles is None:
            quantiles = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]

        # Build a MultiIndex (item_id, timestamp) result DataFrame.
        idx_tuples = []
        rows = []
        for item_id in future_df["item_id"].unique():
            item_rows = future_df[future_df["item_id"] == item_id]
            for _, row in item_rows.iterrows():
                idx_tuples.append((item_id, row["timestamp"]))
                r = {"target": 0.0}
                for q in quantiles:
                    r[q] = float(q)
                rows.append(r)

        index = pd.MultiIndex.from_tuples(idx_tuples, names=["item_id", "timestamp"])
        data = {"target": [r["target"] for r in rows]}
        for q in quantiles:
            data[q] = [r[q] for r in rows]

        return pd.DataFrame(data, index=index)


# RangeIndex fixture (for adapters that accept integer-indexed series)
# ==============================================================================
y_range = pd.Series(np.arange(50, dtype=float), name="sales")


# Fake Nori regressor
# ==============================================================================
class FakeNoriRegressor:
    """
    Fake `NoriRegressor` for testing without synthefy-nori.

    `fit()` records the feature-matrix width (`n_features_in_`) and the target
    (`y_`). `predict()` returns deterministic output:

    - point (`output_type` in {'mean', 'median', 'mode'}): a length-`n` array
      filled with the corresponding statistic of the fitted target.
    - quantiles: shape `(n_quantiles, n)` where row `i` equals `quantiles[i]`,
      making quantile column-order assertions trivial.

    Records the last call arguments for inspection.
    """

    def __init__(self, **kwargs):
        self.init_kwargs = kwargs
        self.n_features_in_ = None
        self.y_ = None
        self.last_output_type = None
        self.last_quantiles = None

    def fit(self, X, y):
        self.n_features_in_ = X.shape[1]
        self.y_ = np.asarray(y, dtype=float)
        return self

    def predict(self, X, *, output_type="mean", quantiles=None):
        n = len(X)
        self.last_output_type = output_type
        self.last_quantiles = list(quantiles) if quantiles is not None else None

        if quantiles is None:
            fill = {
                "mean":   self.y_.mean(),
                "median": np.median(self.y_),
                "mode":   self.y_.mean(),
            }[output_type]
            return np.full(n, fill)

        return np.tile(
            np.asarray(quantiles, dtype=float).reshape(-1, 1), (1, n)
        )


# Fake Timestral forecaster
# ==============================================================================
TIMESTRAL_QUANTILES = (
    0.01, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5,
    0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 0.99,
)


class _FakeTimestralForecast:
    """
    Fake `timestral.Forecast` returned by `FakeTimestralForecaster.forecast`.

    `quantiles` has shape `(B, V, prediction_length, Q)` and every entry on
    the last axis equals its quantile level, making column-order assertions
    trivial. `quantile_levels` is a tuple, as in the real dataclass.
    """

    def __init__(self, quantiles, quantile_levels):
        self.quantiles = quantiles
        self.quantile_levels = tuple(quantile_levels)


class _FakeTensor:
    """
    Minimal stand-in for a torch tensor (`detach().cpu().numpy()`), used when
    `as_tensor=True` to cover `_tensor_to_numpy`.
    """

    def __init__(self, arr):
        self._arr = arr

    def detach(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return self._arr


class FakeTimestralForecaster:
    """
    Fake `timestral.TimestralForecaster` for testing without torch/timestral.

    `forecast()` checks the shapes the real backend asserts (`context`
    3-D `(B, V, T)`, past covariates `(B, C, T)` and known covariates
    `(B, C, T + prediction_length)`), records every call in `calls` (and the
    last one in the `last_*` attributes), and returns a
    `_FakeTimestralForecast`. `quantile_levels` defaults to the 21 Timestral
    levels but can be overridden to test the quantile-index mapping.
    """

    def __init__(self, quantile_levels=None, as_tensor=False):
        self.quantile_levels = tuple(
            quantile_levels if quantile_levels is not None else TIMESTRAL_QUANTILES
        )
        self.as_tensor = as_tensor
        self.last_context = None
        self.last_prediction_length = None
        self.last_past_covariates = None
        self.last_known_covariates = None
        self.last_categorical_past_covariates = None
        self.last_categorical_known_covariates = None
        self.last_kwargs = None
        self.calls = []

    @classmethod
    def from_pretrained(cls, path_or_repo_id, device="cpu", **kwargs):
        return cls()

    def forecast(
        self,
        context,
        prediction_length,
        observation_mask=None,
        past_covariates=None,
        known_covariates=None,
        categorical_past_covariates=None,
        categorical_known_covariates=None,
        symmetric_averaging=True,
        clip_nonnegative=True,
    ):
        # Same signature as the real `forecast` (no **kwargs), so an unknown
        # `predict_kwargs` key raises TypeError as with the backend.
        kwargs = {
            "symmetric_averaging": symmetric_averaging,
            "clip_nonnegative": clip_nonnegative,
        }
        context = np.asarray(context, dtype=float)
        if context.ndim != 3:
            raise AssertionError(f"context must be (B, V, T), got {context.shape}")
        b, v, t = context.shape
        covariates = {
            "past_covariates": (past_covariates, t),
            "known_covariates": (known_covariates, t + prediction_length),
            "categorical_past_covariates": (categorical_past_covariates, t),
            "categorical_known_covariates": (
                categorical_known_covariates, t + prediction_length
            ),
        }
        recorded = {}
        for name, (values, length) in covariates.items():
            if values is not None:
                values = np.asarray(values, dtype=float)
                if (
                    values.ndim != 3
                    or values.shape[0] != b
                    or values.shape[-1] != length
                ):
                    raise AssertionError(
                        f"{name} must be (B={b}, C, {length}), got {values.shape}"
                    )
            recorded[name] = values

        self.last_context = context
        self.last_prediction_length = prediction_length
        self.last_past_covariates = recorded["past_covariates"]
        self.last_known_covariates = recorded["known_covariates"]
        self.last_categorical_past_covariates = recorded["categorical_past_covariates"]
        self.last_categorical_known_covariates = recorded[
            "categorical_known_covariates"
        ]
        self.last_kwargs = kwargs
        self.calls.append({
            "context": context,
            "prediction_length": prediction_length,
            "observation_mask": observation_mask,
            **recorded,
            "kwargs": kwargs,
        })

        q_values = np.array(self.quantile_levels, dtype=float)
        quantiles = np.broadcast_to(
            q_values, (b, v, prediction_length, len(q_values))
        ).copy()
        if self.as_tensor:
            quantiles = _FakeTensor(quantiles)

        return _FakeTimestralForecast(quantiles, self.quantile_levels)


# Fake TiRex-2 backend
# ==============================================================================
class FakeTensor(np.ndarray):
    """
    Minimal `torch.Tensor` stand-in, so the real torch is not needed. `to` is
    what the backend calls on the tensors the adapter builds; here it marks the
    object as a tensor, so `FakeTimeseriesType` can check that the adapter
    converted its inputs with `torch.as_tensor`.
    """

    def to(self, device):
        return self


class FakeTorch:
    """
    Minimal `torch` stand-in with the two attributes the adapter uses:
    `float32` and `as_tensor`. The tensors it builds are numpy arrays viewed as
    `FakeTensor`, so their values and shapes can be asserted directly.
    """

    float32 = np.float32

    @staticmethod
    def as_tensor(value, dtype=None):
        return np.asarray(value, dtype=dtype).view(FakeTensor)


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


# Fake TimeH2O backend
# ==============================================================================
class _FakeTimeH2OForecast:
    """
    Fake `h2ofm.timeh2o.Forecast` of one 1-D series: `quantiles` has shape
    `(horizon, len(quantile_levels))` and column `i` equals
    `quantile_levels[i]` at every step.
    """

    def __init__(self, horizon, quantile_levels):
        levels = np.asarray(quantile_levels, dtype=np.float32)
        self.quantiles = np.broadcast_to(levels, (horizon, len(levels))).copy()
        self.quantile_levels = tuple(quantile_levels)
        self.point = np.full(horizon, 0.5, dtype=np.float32)
        self.mean = self.point.copy()


class FakeTimeH2O:
    """
    Fake `h2ofm.TimeH2O` for testing without torch or h2ofm.

    `forecast_many()` returns one `_FakeTimeH2OForecast` per series and
    records the arguments of every call in `calls` (and the last ones in the
    `last_*` attributes). `quantile_levels` must be distinct and strictly
    between 0 and 1, and each `future_covariates` entry must be `None` or a
    sequence of rows of length `history + horizon`, as in the real backend.
    """

    def __init__(self, batch_size=256, device="cpu", variate_attention=True):
        self.batch_size = batch_size
        self.device = device
        # `config.variate_attention` is False for the tiny checkpoint, which
        # ignores covariates.
        self.config = types.SimpleNamespace(variate_attention=variate_attention)
        self.calls = []
        self.last_contexts = None
        self.last_horizon = None
        self.last_future_covariates = None
        self.last_past_covariates = None
        self.last_quantile_levels = None
        self.last_kwargs = None

    @classmethod
    def from_pretrained(
        cls,
        pretrained_model_name_or_path,
        *,
        device="auto",
        revision=None,
        token=None,
        cache_dir=None,
        local_files_only=False,
        batch_size=256,
    ):
        return cls(batch_size=batch_size, device=device)

    def forecast_many(
        self,
        contexts,
        horizon,
        *,
        past_covariates=None,
        future_covariates=None,
        quantile_levels=(0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9),
        flip_equivariant=True,
        clip_nonnegative=False,
        snap_integer=False,
        context_length=None,
        autoregressive=None,
        patch_ensemble=True,
    ):
        levels = [float(q) for q in quantile_levels]
        if not levels or not all(0 < q < 1 for q in levels):
            raise ValueError(
                "quantile_levels must be non-empty and strictly between 0 and 1, "
                f"got {list(quantile_levels)}"
            )
        if len(set(levels)) != len(levels):
            raise ValueError("quantile_levels must not contain duplicates")
        contexts = [np.asarray(c) for c in contexts]
        for c in contexts:
            if c.ndim != 1 or c.dtype.kind not in "biuf":
                raise ValueError("A series must be a 1-D numeric array")
            if np.isinf(c).any():
                raise ValueError(
                    "Series may contain NaN for missing observations, but not infinity"
                )
        if future_covariates is not None:
            if len(future_covariates) != len(contexts):
                raise ValueError(
                    f"future_covariates has {len(future_covariates)} entries "
                    f"for {len(contexts)} items"
                )
            for i, (rows, c) in enumerate(zip(future_covariates, contexts)):
                if rows is None:
                    continue
                if any(len(row) != len(c) + horizon for row in rows):
                    raise ValueError(
                        f"future_covariates[{i}] must have shape "
                        f"(covariates, history + horizon) with history + horizon "
                        f"= {len(c) + horizon}"
                    )
        kwargs = {
            "flip_equivariant": flip_equivariant,
            "clip_nonnegative": clip_nonnegative,
            "snap_integer": snap_integer,
            "context_length": context_length,
            "autoregressive": autoregressive,
            "patch_ensemble": patch_ensemble,
        }
        self.last_contexts = contexts
        self.last_horizon = horizon
        self.last_future_covariates = future_covariates
        self.last_past_covariates = past_covariates
        self.last_quantile_levels = levels
        self.last_kwargs = kwargs
        self.calls.append({
            "contexts": contexts,
            "horizon": horizon,
            "future_covariates": future_covariates,
            "past_covariates": past_covariates,
            "quantile_levels": levels,
            "kwargs": kwargs,
        })

        return [_FakeTimeH2OForecast(horizon, levels) for _ in contexts]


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
    yhatmodels.
    """
    import importlib.metadata
    import sys
    from types import SimpleNamespace

    FakeChakraTS.loaded_with = None
    monkeypatch.setitem(
        sys.modules, "yhatmodels", SimpleNamespace(ChakraTS=FakeChakraTS)
    )
    monkeypatch.setattr(importlib.metadata, "version", lambda name: version)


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
    """
    import importlib.metadata
    import sys
    from types import SimpleNamespace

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
    monkeypatch.setattr(importlib.metadata, "version", lambda name: version)
