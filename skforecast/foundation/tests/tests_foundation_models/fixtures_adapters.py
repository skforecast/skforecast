# Fixtures shared by the adapter tests
# ==============================================================================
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


# One model ID of every registered adapter
MODEL_IDS = {
    "chronos":   "autogluon/chronos-2-small",
    "chronos3":  "amazon/chronos-3-tiny",
    "timesfm":   "google/timesfm-2.5-200m-pytorch",
    "timesfm3":  "google/timesfm-3.0-pytorch",
    "moirai":    "Salesforce/moirai-2.0-R-small",
    "tabicl":    "soda-inria/tabicl",
    "tabpfn":    "priorlabs/tabpfn-ts",
    "t0":        "theforecastingcompany/t0-alpha",
    "tsicl":     "taharnbl/TS-ICL",
    "nori":      "Synthefy/Nori",
    "timestral": "mistralai/Timestral-28M",
    "tirex2":    "NX-AI/TiRex-2",
    "timeh2o":   "h2oai/timeh2o-v1",
    "chakrats":  "yhatlabs/ChakraTS-OS-10M",
    "ciproto":   "ContinuousIntelligence/ci-proto",
}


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


# RangeIndex fixture (for adapters that accept integer-indexed series)
# ==============================================================================
y_range = pd.Series(np.arange(50, dtype=float), name="sales")


# Fake torch (shared by the fakes of TiRex-2 and ci-proto)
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


class FakeTrainableModule:
    """
    Minimal `torch.nn.Module` stand-in with a training mode: `training` and
    `eval`, which switches it off and counts its calls in `eval_calls`.
    """

    def __init__(self, training=True):
        self.training = training
        self.eval_calls = 0

    def eval(self):
        self.training = False
        self.eval_calls += 1
        return self


# Backend that cannot be pickled (as the model of T0)
# ==============================================================================
class UnpicklableBackend:
    """
    Backend object that cannot be pickled or deep-copied.
    """

    def __reduce_ex__(self, protocol):
        raise TypeError("cannot pickle 'UnpicklableBackend' object")
