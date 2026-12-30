# Unit test predict_interval ForecasterFoundation
# ==============================================================================
import re
import sys
import pytest
import numpy as np
import pandas as pd
from sklearn.exceptions import NotFittedError
from skforecast.foundation import ForecasterFoundation, FoundationModel

# Fixtures
from .fixtures_forecaster_foundation import (
    make_forecaster,
    y,
    y_lw,
    exog,
    exog_lw,
    exog_predict,
    exog_predict_lw,
    series_df,
    lw_df,
)
from ..tests_foundation_models.fixtures_adapters import FakeTorch
from ..tests_foundation_models.fixtures_chakrats import FakeChakraTS
from ..tests_foundation_models.fixtures_chronos import FakePipeline
from ..tests_foundation_models.fixtures_chronos3 import FakeChronos3Pipeline
from ..tests_foundation_models.fixtures_ciproto import FakeCIprotoForecaster
from ..tests_foundation_models.fixtures_moirai import FakeMoirai2Forecast
from ..tests_foundation_models.fixtures_nori import FakeNoriRegressor
from ..tests_foundation_models.fixtures_t0 import FakeT0Forecaster
from ..tests_foundation_models.fixtures_tabicl import FakeTabICLForecaster
from ..tests_foundation_models.fixtures_tabpfn import FakeTabPFNTSPipeline
from ..tests_foundation_models.fixtures_timeh2o import FakeTimeH2O
from ..tests_foundation_models.fixtures_timesfm import (
    FakeTimesFM25Model,
    FakeTimesFM3Forecaster,
)
from ..tests_foundation_models.fixtures_timestral import FakeTimestralForecaster
from ..tests_foundation_models.fixtures_tirex2 import fake_tirex2_modules
from ..tests_foundation_models.fixtures_tsicl import FakeTSICL


# Tests predict_interval — errors
# ==============================================================================

def test_predict_interval_NotFittedError_when_not_fitted_and_no_context():
    """
    Raise NotFittedError when forecaster is not fitted and no context is
    provided.
    """
    forecaster = make_forecaster()

    err_msg = re.escape(
        "This forecaster is not fitted yet. Call `fit` with appropriate "
        "arguments before using `predict_interval()`, or pass `context`."
    )
    with pytest.raises(NotFittedError, match=err_msg):
        forecaster.predict_interval(steps=5)


@pytest.mark.parametrize(
    "interval",
    [[0.1], [0.1, 0.5, 0.9], [0.9, 0.1], [0.5, 0.5], [-0.05, 0.9], [0.1, 1.05]],
    ids=[
        "one_element",
        "three_elements",
        "lower_greater_than_upper",
        "lower_equals_upper",
        "lower_negative",
        "upper_exceeds_100",
    ],
)
def test_predict_interval_ValueError_when_invalid_interval(interval):
    """
    predict_interval() raises ValueError for invalid interval specifications.
    """
    forecaster = make_forecaster()
    forecaster.fit(series=y)
    with pytest.raises(ValueError):
        forecaster.predict_interval(steps=5, interval=interval)


# Tests predict_interval — single series basic output
# ==============================================================================

def test_predict_interval_output_when_single_series():
    """
    predict_interval() returns a DataFrame with correct columns, length,
    values, and index continuation from the training series.
    """
    forecaster = make_forecaster()
    forecaster.fit(series=y)
    result = forecaster.predict_interval(steps=5, interval=[0.1, 0.9])

    assert isinstance(result, pd.DataFrame)
    assert list(result.columns) == ["level", "pred", "lower_bound", "upper_bound"]
    assert len(result) == 5
    np.testing.assert_array_almost_equal(result["pred"].values, [0.5] * 5)
    np.testing.assert_array_almost_equal(result["lower_bound"].values, [0.1] * 5)
    np.testing.assert_array_almost_equal(result["upper_bound"].values, [0.9] * 5)

    expected_index = pd.date_range(
        start=y.index[-1] + y.index.freq,
        periods=5,
        freq=y.index.freq,
    )
    pd.testing.assert_index_equal(result.index, expected_index)


def test_predict_interval_custom_percentiles():
    """
    Custom interval percentiles are forwarded to the pipeline correctly.
    """
    forecaster = make_forecaster()
    forecaster.fit(series=y)
    result = forecaster.predict_interval(steps=3, interval=[0.05, 0.95])

    np.testing.assert_array_almost_equal(
        result["lower_bound"].values, [0.05] * 3
    )
    np.testing.assert_array_almost_equal(
        result["upper_bound"].values, [0.95] * 3
    )


def test_predict_interval_with_float_interval():
    """
    When interval is a single float (coverage level), it is converted to
    the symmetric [lower, upper] percentile pair.
    """
    forecaster = make_forecaster()
    forecaster.fit(series=y)
    # interval=0.8 → [(0.5-0.4), (0.5+0.4)] = [0.1, 0.9]
    result = forecaster.predict_interval(steps=3, interval=0.8)

    assert list(result.columns) == ["level", "pred", "lower_bound", "upper_bound"]
    assert len(result) == 3
    np.testing.assert_array_almost_equal(
        result["lower_bound"].values, [0.1] * 3
    )
    np.testing.assert_array_almost_equal(
        result["upper_bound"].values, [0.9] * 3
    )


@pytest.mark.parametrize(
    "interval",
    [[0.1, 0.9], [0.05, 0.95], [0.25, 0.75]],
    ids=lambda v: f"interval={v}",
)
def test_predict_interval_lower_le_pred_le_upper(interval):
    """
    For FakePipeline outputs: lower_bound <= pred <= upper_bound for all rows.
    """
    forecaster = make_forecaster()
    forecaster.fit(series=y)
    result = forecaster.predict_interval(steps=5, interval=interval)

    assert (result["lower_bound"] <= result["pred"]).all()
    assert (result["pred"] <= result["upper_bound"]).all()


# Tests predict_interval — multi-series basic output
# ==============================================================================

def test_predict_interval_output_when_multiseries():
    """
    predict_interval() with a multi-series fit returns correct columns,
    row count, and level values.
    """
    forecaster = make_forecaster()
    forecaster.fit(series=series_df)
    result = forecaster.predict_interval(steps=5)

    assert isinstance(result, pd.DataFrame)
    assert list(result.columns) == ["level", "pred", "lower_bound", "upper_bound"]
    assert len(result) == 5 * 2
    expected_levels = np.tile(["s1", "s2"], 5)
    np.testing.assert_array_equal(result["level"].values, expected_levels)
    assert (result["lower_bound"] <= result["pred"]).all()
    assert (result["pred"] <= result["upper_bound"]).all()


def test_predict_interval_with_levels_filter():
    """
    predict_interval() with `levels` filters the output to the specified series.
    """
    forecaster = make_forecaster()
    forecaster.fit(series=series_df)

    result_list = forecaster.predict_interval(steps=5, levels=["s2"])
    assert set(result_list["level"].unique()) == {"s2"}
    assert len(result_list) == 5

    result_str = forecaster.predict_interval(steps=5, levels="s1")
    assert set(result_str["level"].unique()) == {"s1"}


# Tests predict_interval — context and exog
# ==============================================================================

def test_predict_interval_with_context_and_exog():
    """
    predict_interval() with context, context_exog, and exog returns
    the correct output. Exog longer than steps is trimmed automatically.
    """
    forecaster = make_forecaster()
    forecaster.fit(series=y, exog=exog)

    # With exog
    result = forecaster.predict_interval(steps=5, exog=exog_predict)
    assert len(result) == 5
    assert list(result.columns) == ["level", "pred", "lower_bound", "upper_bound"]

    # With context + context_exog
    result_lw = forecaster.predict_interval(
        steps=3,
        exog=exog_predict_lw.iloc[:3],
        context=y_lw,
        context_exog=exog_lw,
    )
    assert len(result_lw) == 3

    # Exog trimmed to steps
    long_exog = pd.DataFrame(
        {"feat_a": np.arange(70, 80, dtype=float)},
        index=pd.date_range("2024-03-31", periods=10, freq="ME"),
    )
    result_trimmed = forecaster.predict_interval(steps=5, exog=long_exog)
    assert len(result_trimmed) == 5

    # context index and values (no exog)
    forecaster_no_exog = make_forecaster()
    forecaster_no_exog.fit(series=y)
    result_idx = forecaster_no_exog.predict_interval(
        steps=4, interval=[0.1, 0.9], context=y_lw
    )
    expected_index = pd.date_range(
        start=y_lw.index[-1] + y_lw.index.freq,
        periods=4,
        freq=y_lw.index.freq,
    )
    pd.testing.assert_index_equal(result_idx.index, expected_index)
    np.testing.assert_array_almost_equal(result_idx["pred"].values, [0.5] * 4)


def test_predict_interval_with_context_multiseries():
    """
    predict_interval() with multi-series context returns correct output.
    """
    forecaster = make_forecaster()
    forecaster.fit(series=series_df)
    result = forecaster.predict_interval(steps=5, context=lw_df)
    assert list(result.columns) == ["level", "pred", "lower_bound", "upper_bound"]


# Tests predict_interval: pred is the point forecast of predict
# ==============================================================================

def _set_torch(monkeypatch, fake):
    """
    Replace `torch` with the stand-in that the adapter's tests use and return
    the fake backend.
    """
    monkeypatch.setitem(sys.modules, "torch", FakeTorch)
    return fake


# (model_id, adapter kwargs, attribute that holds the backend, fake factory)
ADAPTER_CASES = [
    ("autogluon/chronos-2-small", {}, "_model", lambda mp: FakePipeline()),
    ("amazon/chronos-3-tiny", {}, "_model", lambda mp: FakeChronos3Pipeline()),
    ("google/timesfm-2.5-200m-pytorch", {}, "_model", lambda mp: FakeTimesFM25Model()),
    ("google/timesfm-3.0-pytorch", {}, "_model", lambda mp: FakeTimesFM3Forecaster()),
    ("NX-AI/TiRex-2", {}, "_model", lambda mp: fake_tirex2_modules(mp)),
    (
        "Salesforce/moirai-2.0-R-small",
        {},
        "_forecast_obj",
        lambda mp: FakeMoirai2Forecast(),
    ),
    ("soda-inria/tabicl", {}, "_model", lambda mp: FakeTabICLForecaster()),
    (
        "soda-inria/tabicl",
        {"point_estimate": "median"},
        "_model",
        lambda mp: FakeTabICLForecaster(point_estimate="median"),
    ),
    ("priorlabs/tabpfn-ts", {}, "_model", lambda mp: FakeTabPFNTSPipeline()),
    (
        "priorlabs/tabpfn-ts",
        {"point_estimate": "mean"},
        "_model",
        lambda mp: FakeTabPFNTSPipeline(tabpfn_output_selection="mean"),
    ),
    ("theforecastingcompany/t0-alpha", {}, "_model", lambda mp: FakeT0Forecaster()),
    ("Synthefy/Nori", {}, "_model", lambda mp: FakeNoriRegressor()),
    (
        "Synthefy/Nori",
        {"point_estimate": "median"},
        "_model",
        lambda mp: FakeNoriRegressor(),
    ),
    ("taharnbl/TS-ICL", {}, "_model", lambda mp: FakeTSICL()),
    ("mistralai/Timestral-28M", {}, "_model", lambda mp: FakeTimestralForecaster()),
    ("h2oai/timeh2o-v1", {}, "_model", lambda mp: FakeTimeH2O()),
    ("yhatlabs/ChakraTS-OS-10M", {}, "_model", lambda mp: FakeChakraTS()),
    (
        "ContinuousIntelligence/ci-proto",
        {},
        "_model",
        lambda mp: _set_torch(mp, FakeCIprotoForecaster()),
    ),
]


@pytest.mark.parametrize(
    "model_id, adapter_kwargs, backend_attr, make_fake",
    ADAPTER_CASES,
    ids=[f"{case[0]} {case[1]}" for case in ADAPTER_CASES],
)
def test_predict_interval_pred_is_predict_output_for_every_adapter(
    model_id, adapter_kwargs, backend_attr, make_fake, monkeypatch
):
    """
    For every registered adapter, with its fake backend, the `pred` column of
    `predict_interval` and of `FoundationModel.predict` with
    `include_point=True` is the output of `predict`, also when the point
    forecast is not the 0.5 quantile (mean of TabICL and Nori, mean of
    TabPFN-TS, median of Nori). The quantile columns are those of
    `predict_quantiles`, in the requested order, without the 0.5 quantile.
    """
    forecaster = ForecasterFoundation(
        estimator=FoundationModel(model_id, **adapter_kwargs)
    )
    setattr(forecaster.estimator.adapter, backend_attr, make_fake(monkeypatch))
    forecaster.fit(series=series_df)

    predictions = forecaster.predict(steps=4)
    intervals = forecaster.predict_interval(steps=4, interval=[0.1, 0.9])
    quantiles = forecaster.predict_quantiles(steps=4, quantiles=[0.9, 0.1])
    point_and_quantiles = forecaster.estimator.predict(
                              steps         = 4,
                              quantiles     = [0.9, 0.1],
                              include_point = True,
                          )

    assert list(point_and_quantiles.columns) == ["level", "pred", "q_0.9", "q_0.1"]
    pd.testing.assert_frame_equal(
        intervals[["level", "pred"]], predictions[["level", "pred"]]
    )
    pd.testing.assert_frame_equal(
        point_and_quantiles[["level", "pred"]], predictions[["level", "pred"]]
    )
    pd.testing.assert_frame_equal(
        point_and_quantiles[["level", "q_0.9", "q_0.1"]], quantiles
    )
    np.testing.assert_array_equal(
        intervals["lower_bound"].to_numpy(), quantiles["q_0.1"].to_numpy()
    )
    np.testing.assert_array_equal(
        intervals["upper_bound"].to_numpy(), quantiles["q_0.9"].to_numpy()
    )


@pytest.mark.parametrize(
    "point_estimate, expected_pred",
    [("mean", 0.0), ("median", 0.5), ("mode", 0.0)],
    ids=lambda v: f"{v}",
)
def test_predict_interval_pred_follows_point_estimate(point_estimate, expected_pred):
    """
    With TabPFN-TS, whose fake backend returns a point forecast equal to the
    0.5 quantile only with `'median'`, `pred` of `predict_interval` is the
    point forecast of `predict` for every `point_estimate`, and the bounds
    are the requested quantiles. The backend is called once, with the
    requested levels only.
    """
    forecaster = ForecasterFoundation(
        estimator=FoundationModel("priorlabs/tabpfn-ts", point_estimate=point_estimate)
    )
    fake = FakeTabPFNTSPipeline(tabpfn_output_selection=point_estimate)
    forecaster.estimator.adapter._model = fake
    forecaster.fit(series=y)

    predictions = forecaster.predict(steps=3)
    result = forecaster.predict_interval(steps=3, interval=[0.1, 0.9])

    assert fake.last_quantiles == [0.1, 0.9]
    np.testing.assert_array_equal(result["pred"].to_numpy(), [expected_pred] * 3)
    pd.testing.assert_series_equal(result["pred"], predictions["pred"])
    np.testing.assert_array_equal(result["lower_bound"].to_numpy(), [0.1] * 3)
    np.testing.assert_array_equal(result["upper_bound"].to_numpy(), [0.9] * 3)


@pytest.mark.parametrize(
    "interval, expected_bounds",
    [
        (0.8, (0.5 - 0.8 / 2, 0.5 + 0.8 / 2)),
        ([0.5, 0.9], (0.5, 0.9)),
        ([0.1, 0.5], (0.1, 0.5)),
        (1e-17, (0.5, 0.5)),
    ],
    ids=["float", "lower_is_median", "upper_is_median", "both_bounds_are_median"],
)
def test_predict_interval_output_when_a_bound_is_the_median(interval, expected_bounds):
    """
    `pred` is the point forecast of `predict` (the mean with the default
    `point_estimate` of TabICL) and the bounds are the requested levels, also
    when a bound is the 0.5 quantile and when a float so small that both
    bounds are 0.5 is passed.
    """
    forecaster = ForecasterFoundation(
        estimator=FoundationModel("soda-inria/tabicl")
    )
    forecaster.estimator.adapter._model = FakeTabICLForecaster()
    forecaster.fit(series=y)

    result = forecaster.predict_interval(steps=3, interval=interval)

    assert list(result.columns) == ["level", "pred", "lower_bound", "upper_bound"]
    np.testing.assert_array_equal(result["pred"].to_numpy(), [0.0] * 3)
    np.testing.assert_array_almost_equal(
        result["lower_bound"].to_numpy(), [expected_bounds[0]] * 3
    )
    np.testing.assert_array_almost_equal(
        result["upper_bound"].to_numpy(), [expected_bounds[1]] * 3
    )


@pytest.mark.parametrize(
    "interval, expected_levels",
    [
        (0.8, [0.1, 0.5, 0.9]),
        (np.float32(0.8), [0.1, 0.5, 0.9]),
        (0.95, [0.025, 0.5, 0.975]),
        ([0.12345678, 0.9], [0.12345678, 0.5, 0.9]),
    ],
    ids=["float", "float32", "float_0.95", "list"],
)
def test_predict_interval_levels_sent_to_the_backend(interval, expected_levels):
    """
    Test that the levels of a float `interval` reach the backend rounded
    (0.5 - 0.8 / 2 is 0.09999999999999998, and T0 raises an error with that
    level), and those of a list as they are.
    """
    forecaster = ForecasterFoundation(
        estimator=FoundationModel("theforecastingcompany/t0-alpha")
    )
    fake = FakeT0Forecaster()
    forecaster.estimator.adapter._model = fake
    forecaster.fit(series=y)

    forecaster.predict_interval(steps=3, interval=interval)

    assert fake.last_quantiles == expected_levels
