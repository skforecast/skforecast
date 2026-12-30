# Unit test CIprotoAdapter
# ==============================================================================
import re
import sys
import warnings
from unittest.mock import MagicMock, patch
import pytest
import numpy as np
import pandas as pd
from skforecast.foundation import ForecasterFoundation, FoundationModel
from skforecast.foundation._adapters import CIprotoAdapter
from .fixtures_adapters import FakeTorch
from .fixtures_ciproto import FakeCIprotoForecaster, fake_continuousintelligence_module


# Fixtures
# ==============================================================================
MODEL_ID = "ContinuousIntelligence/ci-proto"
index = pd.date_range("2024-01-01", periods=4, freq="D")
context = {"series": pd.Series([1, 2, 3, 4], index=index, dtype=float)}
context_exog = {
    "series": pd.DataFrame(
        {"past": [10, 11, 12, 13], "future": [0, 1, 2, 3]}, index=index
    )
}
exog = {
    "series": pd.DataFrame(
        {"future": [4, 5]},
        index=pd.date_range("2024-01-05", periods=2, freq="D"),
    )
}


@pytest.fixture(autouse=True)
def fake_torch(monkeypatch):
    """
    Replace `torch`, which the adapter imports in `predict`, with the stand-in
    shared by the adapter tests, so that no test needs the real one.
    """
    monkeypatch.setitem(sys.modules, "torch", FakeTorch)


# Tests CIprotoAdapter.__init__
# ==============================================================================
def test_CIprotoAdapter_init_default_params():
    """
    Test that the constructor stores the default parameters and starts
    unfitted, and that the capability class attributes have the values the
    continuousintelligence backend supports.
    """
    adapter = CIprotoAdapter(model_id=MODEL_ID)

    assert adapter.model_id == MODEL_ID
    assert adapter.context_length == 16384
    assert adapter.device == "auto"
    assert adapter.revision is None
    assert adapter._model is None
    assert adapter.context_ is None
    assert adapter.context_exog_ is None
    assert adapter.is_fitted is False
    assert CIprotoAdapter.supported_quantiles == [
        0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9
    ]
    assert CIprotoAdapter.allow_exog is True
    assert CIprotoAdapter.supports_past_only_covariates is True
    assert CIprotoAdapter.supports_categorical_covariates is True
    assert CIprotoAdapter.supports_heterogeneous_covariates is True
    assert CIprotoAdapter.requires_equal_length_context is False
    assert CIprotoAdapter.max_series_per_call == 1
    assert CIprotoAdapter.supports_nan_in_series is True
    assert CIprotoAdapter.requires_hf_auth is False
    assert CIprotoAdapter.requires_provider_auth is False
    assert CIprotoAdapter.weights_repo_id is None
    assert CIprotoAdapter.weights_in_hf_cache is True
    assert CIprotoAdapter.backend_package == "continuousintelligence>=0.3.0"
    assert CIprotoAdapter.representative_model_id == MODEL_ID


@pytest.mark.parametrize(
    "model_id",
    ["ci-proto", "ContinuousIntelligence/ci", "continuousintelligence/ci-proto",
     "NX-AI/TiRex-2"],
    ids=lambda m: f"model_id={m}",
)
def test_CIprotoAdapter_init_ValueError_when_model_id_prefix_not_supported(model_id):
    """
    Test that __init__ raises ValueError when `model_id` is not served by this
    adapter: the short name of the model, another repository of the provider,
    the repository in lowercase and other providers.
    """
    err_msg = re.escape(
        "`model_id` must start with 'ContinuousIntelligence/ci-proto' for "
        "CIprotoAdapter."
    )
    with pytest.raises(ValueError, match=err_msg):
        CIprotoAdapter(model_id=model_id)


@pytest.mark.parametrize(
    "context_length",
    [0, -1, None, 1.5, "not_int"],
    ids=lambda cl: f"context_length={cl}",
)
def test_CIprotoAdapter_init_ValueError_when_context_length_invalid(context_length):
    """
    Test that __init__ raises ValueError for non-positive-integer
    context_length values, `None` included: the context length is always a
    number of observations.
    """
    err_msg = re.escape("`context_length` must be a positive integer")
    with pytest.raises(ValueError, match=err_msg):
        CIprotoAdapter(model_id=MODEL_ID, context_length=context_length)


# Tests CIprotoAdapter.get_params / set_params
# ==============================================================================
def test_CIprotoAdapter_get_params_returns_expected_keys_and_values():
    """
    Test that get_params returns all expected keys with the values set at
    construction, without the injected model.
    """
    adapter = CIprotoAdapter(
        model_id=MODEL_ID,
        model=FakeCIprotoForecaster(),
        context_length=512,
        device="cpu",
        revision="abc123",
    )
    params = adapter.get_params()

    assert params == {
        "model_id": MODEL_ID,
        "context_length": 512,
        "device": "cpu",
        "revision": "abc123",
    }


@pytest.mark.parametrize(
    "params, match",
    [
        ({"context_length": 0}, "`context_length` must be a positive integer"),
        ({"context_length": None}, "`context_length` must be a positive integer"),
        ({"model_id": "unknown/model"},
         "`model_id` must start with 'ContinuousIntelligence/ci-proto'"),
        ({"unknown_param": 42}, "Invalid parameter"),
    ],
    ids=["context_length", "context_length_None", "model_id", "unknown_param"],
)
def test_CIprotoAdapter_set_params_ValueError_when_invalid(params, match):
    """
    Test that set_params raises ValueError for invalid values, for a model_id
    served by another adapter and for unknown parameter names.
    """
    adapter = CIprotoAdapter(model_id=MODEL_ID)
    with pytest.raises(ValueError, match=re.escape(match)):
        adapter.set_params(**params)


@pytest.mark.parametrize(
    "param, value, resets_model",
    [
        ("model_id", "ContinuousIntelligence/ci-proto-other", True),
        ("device", "cpu", True),
        ("revision", "abc123", True),
        ("context_length", 1024, False),
    ],
    ids=["model_id", "device", "revision", "context_length"],
)
def test_CIprotoAdapter_set_params_updates_and_resets_model(
    param, value, resets_model
):
    """
    Test that set_params updates the given parameter and resets `_model` only
    when `model_id`, `device` or `revision` changes, since those control which
    weights are loaded and where they run. Returns self.
    """
    adapter = CIprotoAdapter(MODEL_ID, model=FakeCIprotoForecaster())

    result = adapter.set_params(**{param: value})

    assert result is adapter
    assert getattr(adapter, param) == value
    assert (adapter._model is None) is resets_model


def test_CIprotoAdapter_set_params_changes_nothing_when_a_value_is_invalid():
    """
    Test that set_params is atomic: when one of the values is invalid, the
    valid ones are not applied and the loaded model is kept.
    """
    model = FakeCIprotoForecaster()
    adapter = CIprotoAdapter(MODEL_ID, model=model, context_length=512)

    err_msg = re.escape("`context_length` must be a positive integer")
    with pytest.raises(ValueError, match=err_msg):
        adapter.set_params(device="cpu", context_length=0)

    assert adapter.context_length == 512
    assert adapter.device == "auto"
    assert adapter._model is model


# Tests CIprotoAdapter.fit
# ==============================================================================
def test_CIprotoAdapter_fit_stores_context_and_exog():
    """
    Test that fit stores the series and the historical exog, marks the adapter
    as fitted, and returns self. No training occurs and the backend is not
    loaded.
    """
    adapter = CIprotoAdapter(model_id=MODEL_ID)

    result = adapter.fit(context=context, context_exog=context_exog)

    assert result is adapter
    assert adapter.is_fitted is True
    assert adapter.context_ is context
    assert adapter.context_exog_ is context_exog
    assert adapter._model is None


# Tests CIprotoAdapter.predict
# ==============================================================================
def test_CIprotoAdapter_predict_maps_target_covariates_and_dates():
    """
    Test that predict passes the series as a `float32` tensor of shape
    `(1, T)`, the past-only column as a past covariate, the column with future
    values as a known covariate spanning context and horizon, and the dates of
    context and horizon as epoch nanoseconds with the frequency of the index.
    The point forecast is the median: the fake returns the last value of the
    series plus the level plus the step.
    """
    model = FakeCIprotoForecaster()
    adapter = CIprotoAdapter(MODEL_ID, model=model)

    predictions = adapter.predict(
        steps=2, context=context, context_exog=context_exog, exog=exog,
        quantiles=None,
    )

    assert len(model.calls) == 1
    call = model.calls[0]
    assert call["history"].dtype == np.float32
    np.testing.assert_array_equal(call["history"], [[1, 2, 3, 4]])
    assert call["horizon"] == 2
    assert call["past_covariates"].dtype == np.float32
    np.testing.assert_array_equal(call["past_covariates"], [[10, 11, 12, 13]])
    assert call["future_covariates"].dtype == np.float32
    np.testing.assert_array_equal(call["future_covariates"], [[0, 1, 2, 3, 4, 5]])
    assert call["categorical_past"] == ()
    assert call["categorical_future"] == ()
    expected_dates = pd.date_range("2024-01-01", periods=6, freq="D")
    np.testing.assert_array_equal(
        call["timestamps"], expected_dates.as_unit("ns").asi8
    )
    assert call["freq"] == "D"
    assert call["series_ids"] is None
    assert call["static_features"] is None
    assert list(predictions) == ["series"]
    np.testing.assert_array_almost_equal(predictions["series"], [[4.5], [5.5]])


@pytest.mark.parametrize(
    "quantiles, expected",
    [
        (None, [[4.5], [5.5]]),
        ([0.9, 0.1, 0.5], [[4.9, 4.1, 4.5], [5.9, 5.1, 5.5]]),
        ((0.1, 0.9), [[4.1, 4.9], [5.1, 5.9]]),
    ],
    ids=["None", "unsorted", "tuple"],
)
def test_CIprotoAdapter_predict_returns_quantiles_in_requested_order(
    quantiles, expected
):
    """
    Test that predict returns one column per requested quantile, in the
    requested order, selected by level in the quantile grid of the loaded
    model, whatever the order of that grid (here it is reversed).
    """
    model = FakeCIprotoForecaster(quantiles=np.arange(9, 0, -1) / 10)
    adapter = CIprotoAdapter(MODEL_ID, model=model)

    predictions = adapter.predict(
        steps=2, context=context, context_exog=None, exog=None,
        quantiles=quantiles,
    )

    np.testing.assert_array_almost_equal(predictions["series"], expected)


@pytest.mark.parametrize(
    "quantiles",
    [[0.05], [0.1, 0.25, 0.9], [0.95]],
    ids=lambda q: f"quantiles={q}",
)
def test_CIprotoAdapter_predict_ValueError_when_quantile_not_supported(quantiles):
    """
    Test that predict raises ValueError for a quantile level outside the nine
    deciles, before loading the model or calling the backend.
    """
    adapter = CIprotoAdapter(MODEL_ID)

    err_msg = re.escape("ci-proto only supports quantile")
    with pytest.raises(ValueError, match=err_msg):
        adapter.predict(
            steps=2, context=context, context_exog=None, exog=None,
            quantiles=quantiles,
        )
    assert adapter._model is None


def test_CIprotoAdapter_predict_ValueError_when_quantile_not_in_loaded_grid():
    """
    Test that predict raises ValueError when the loaded checkpoint does not
    forecast a requested level (here the median of a point forecast), instead
    of returning the nearest one.
    """
    model = FakeCIprotoForecaster(quantiles=[0.1, 0.9])
    adapter = CIprotoAdapter(MODEL_ID, model=model)

    err_msg = re.escape("Quantile 0.5 not found in the model's quantile grid")
    with pytest.raises(ValueError, match=err_msg):
        adapter.predict(
            steps=2, context=context, context_exog=None, exog=None,
            quantiles=None,
        )


def test_CIprotoAdapter_predict_ValueError_when_more_than_one_series():
    """
    Test that predict raises ValueError when it receives more than one series:
    a backend call with several series makes ci-proto forecast them jointly,
    so FoundationModel sends them one by one (`max_series_per_call = 1`). The
    backend is not called.
    """
    model = FakeCIprotoForecaster()
    adapter = CIprotoAdapter(MODEL_ID, model=model)
    two_series = {"s1": context["series"], "s2": context["series"]}

    err_msg = re.escape(
        "CIprotoAdapter forecasts one series per call (`max_series_per_call = "
        "1`). Got 2 series. Use `FoundationModel` or `ForecasterFoundation`, "
        "which call the adapter once per series."
    )
    with pytest.raises(ValueError, match=err_msg):
        adapter.predict(
            steps=2, context=two_series, context_exog=None, exog=None,
            quantiles=None,
        )
    assert model.calls == []


@pytest.mark.parametrize(
    "shape",
    [(1, 9, 1), (2, 9, 2), (1, 2, 9), (9, 2)],
    ids=lambda s: f"shape={s}",
)
def test_CIprotoAdapter_predict_ValueError_when_backend_returns_wrong_shape(shape):
    """
    Test that predict raises ValueError when the backend returns an array
    whose shape is not `(1, n_quantiles, steps)`, instead of returning a
    forecast with the wrong layout.
    """
    model = FakeCIprotoForecaster()
    model.forecast = lambda **kwargs: np.zeros(shape)
    adapter = CIprotoAdapter(MODEL_ID, model=model)

    err_msg = re.escape(
        f"ci-proto returned an unexpected forecast shape for series 'series': "
        f"{shape}. Expected (1, 9, 2)."
    )
    with pytest.raises(ValueError, match=err_msg):
        adapter.predict(
            steps=2, context=context, context_exog=None, exog=None,
            quantiles=None,
        )


def test_CIprotoAdapter_predict_no_dates_when_RangeIndex():
    """
    Test that a series with a RangeIndex is passed without dates and without
    frequency, so the backend adds no calendar features.
    """
    model = FakeCIprotoForecaster()
    adapter = CIprotoAdapter(MODEL_ID, model=model)

    adapter.predict(
        steps=2, context={"series": pd.Series([1.0, 2.0, 3.0])},
        context_exog=None, exog=None, quantiles=None,
    )

    assert model.calls[0]["timestamps"] is None
    assert model.calls[0]["freq"] is None


def test_CIprotoAdapter_predict_dates_of_the_horizon_follow_the_frequency():
    """
    Test that the dates of the horizon are built with the frequency of the
    index (month ends here, which are not equally spaced) and passed as epoch
    nanoseconds whatever the resolution of the index.
    """
    model = FakeCIprotoForecaster()
    adapter = CIprotoAdapter(MODEL_ID, model=model)
    idx = pd.date_range(end="2026-03-31", periods=3, freq="ME").as_unit("s")

    adapter.predict(
        steps=2, context={"series": pd.Series([1.0, 2.0, 3.0], index=idx)},
        context_exog=None, exog=None, quantiles=None,
    )

    expected = pd.DatetimeIndex(
        ["2026-01-31", "2026-02-28", "2026-03-31", "2026-04-30", "2026-05-31"]
    ).as_unit("ns").asi8
    np.testing.assert_array_equal(model.calls[0]["timestamps"], expected)
    assert model.calls[0]["freq"] == "ME"


def test_CIprotoAdapter_predict_dates_in_UTC_when_index_has_time_zone():
    """
    Test that the dates of an index with a time zone are passed as absolute
    instants (epoch nanoseconds, UTC), so the calendar features of the backend
    are those of UTC.
    """
    model = FakeCIprotoForecaster()
    adapter = CIprotoAdapter(MODEL_ID, model=model)
    idx = pd.date_range("2024-01-01", periods=3, freq="h", tz="Europe/Madrid")

    adapter.predict(
        steps=1, context={"series": pd.Series([1.0, 2.0, 3.0], index=idx)},
        context_exog=None, exog=None, quantiles=None,
    )

    expected = pd.date_range("2023-12-31 23:00", periods=4, freq="h")
    np.testing.assert_array_equal(
        model.calls[0]["timestamps"], expected.as_unit("ns").asi8
    )


def test_CIprotoAdapter_predict_accepts_nan_and_does_not_modify_the_series():
    """
    Test that NaN values in the series are passed to the backend as they are
    (missing observations), and that the series is not modified.
    """
    model = FakeCIprotoForecaster()
    adapter = CIprotoAdapter(MODEL_ID, model=model)
    series = pd.Series([1.0, np.nan, 3.0, 4.0], index=index)
    series_before = series.copy()

    predictions = adapter.predict(
        steps=2, context={"series": series}, context_exog=None, exog=None,
        quantiles=None,
    )

    np.testing.assert_array_equal(model.calls[0]["history"], [[1, np.nan, 3, 4]])
    np.testing.assert_array_almost_equal(predictions["series"], [[4.5], [5.5]])
    pd.testing.assert_series_equal(series, series_before)


def test_CIprotoAdapter_predict_history_is_a_writable_copy_when_float32_series():
    """
    Test that the history passed to the backend is a writable copy of the
    series, also when the series is already `float32` and no conversion is
    needed: with pandas 3 a view of the series is read-only, and torch warns
    when it wraps a read-only array.
    """
    model = FakeCIprotoForecaster()
    adapter = CIprotoAdapter(MODEL_ID, model=model)
    series = pd.Series([1, 2, 3, 4], index=index, dtype="float32")

    adapter.predict(
        steps=2, context={"series": series}, context_exog=None, exog=None,
        quantiles=None,
    )

    history = model.calls[0]["history"]
    assert history.flags.writeable
    assert not np.shares_memory(history, series.to_numpy())


def test_CIprotoAdapter_predict_numeric_covariates_with_nullable_dtypes():
    """
    Test that numeric and boolean covariates with nullable dtypes are passed as
    `float32` numbers with NaN for the missing values, and are not flagged as
    categorical.
    """
    model = FakeCIprotoForecaster()
    adapter = CIprotoAdapter(MODEL_ID, model=model)
    series_context_exog = pd.DataFrame(
        {
            "past": pd.array([1, None, 3, 4], dtype="Int64"),
            "known": pd.array([True, False, None, True], dtype="boolean"),
        },
        index=index,
    )
    series_exog = pd.DataFrame(
        {"known": pd.array([False, True], dtype="boolean")}, index=exog["series"].index
    )

    adapter.predict(
        steps=2, context=context, context_exog={"series": series_context_exog},
        exog={"series": series_exog}, quantiles=None,
    )

    call = model.calls[0]
    np.testing.assert_array_equal(call["past_covariates"], [[1, np.nan, 3, 4]])
    np.testing.assert_array_equal(
        call["future_covariates"], [[1, 0, np.nan, 1, 0, 1]]
    )
    assert call["categorical_past"] == ()
    assert call["categorical_future"] == ()


def test_CIprotoAdapter_predict_categorical_covariates_passed_as_codes():
    """
    Test that non-numeric covariates are passed as category codes and flagged
    by their row: a label has the same code over the history and the horizon,
    a label seen only in the future gets a new code, and a missing label is
    NaN. The numeric columns are not flagged.
    """
    model = FakeCIprotoForecaster()
    adapter = CIprotoAdapter(MODEL_ID, model=model)
    series_context_exog = pd.DataFrame(
        {
            "a_num": [1.0, 2.0, 3.0, 4.0],
            "b_cat": ["a", None, "a", "b"],
            "c_num": [5.0, 6.0, 7.0, 8.0],
            "d_cat": ["red", "blue", "red", None],
        },
        index=index,
    )
    series_exog = pd.DataFrame(
        {"c_num": [9.0, 10.0], "d_cat": ["blue", "new"]},
        index=exog["series"].index,
    )

    adapter.predict(
        steps=2, context=context, context_exog={"series": series_context_exog},
        exog={"series": series_exog}, quantiles=None,
    )

    call = model.calls[0]
    np.testing.assert_array_equal(
        call["past_covariates"], [[1, 2, 3, 4], [0, np.nan, 0, 1]]
    )
    np.testing.assert_array_equal(
        call["future_covariates"],
        [[5, 6, 7, 8, 9, 10], [0, 1, 0, np.nan, 1, 2]],
    )
    assert call["categorical_past"] == (1,)
    assert call["categorical_future"] == (1,)


@pytest.mark.parametrize(
    "history_values, future_values, expected",
    [
        ([1, 2, 1, 2], [2, 3], [0, 1, 0, 1, 1, 2]),
        (["b", "a", "b", "a"], ["a", "c"], [0, 1, 0, 1, 1, 2]),
    ],
    ids=["integer categories", "text categories"],
)
def test_CIprotoAdapter_predict_categorical_dtype_kept_when_categories_differ(
    history_values, future_values, expected
):
    """
    Test that a column of categorical dtype is passed as a categorical
    covariate also when its categories are numbers, and when they differ
    between the history and the future, in which case the concatenation of
    both loses the categorical dtype: whether the column is categorical is
    decided before, from the dtype of its future values.
    """
    model = FakeCIprotoForecaster()
    adapter = CIprotoAdapter(MODEL_ID, model=model)
    series_context_exog = pd.DataFrame(
        {"known": pd.Categorical(history_values)}, index=index
    )
    series_exog = pd.DataFrame(
        {"known": pd.Categorical(future_values)}, index=exog["series"].index
    )

    adapter.predict(
        steps=2, context=context, context_exog={"series": series_context_exog},
        exog={"series": series_exog}, quantiles=None,
    )

    call = model.calls[0]
    assert call["categorical_future"] == (0,)
    np.testing.assert_array_equal(call["future_covariates"], [expected])


def test_CIprotoAdapter_predict_horizon_longer_than_the_forecast_window():
    """
    Test that the requested horizon is forwarded as it is, also when it is
    longer than the forecast window of the model (320 steps): the backend has
    no horizon ceiling.
    """
    model = FakeCIprotoForecaster()
    adapter = CIprotoAdapter(MODEL_ID, model=model)

    predictions = adapter.predict(
        steps=1000, context=context, context_exog=None, exog=None,
        quantiles=None,
    )

    assert model.calls[0]["horizon"] == 1000
    assert predictions["series"].shape == (1000, 1)


def test_CIprotoAdapter_predict_horizon_is_python_int_when_steps_is_numpy_integer():
    """
    Test that a NumPy integer `steps`, which FoundationModel accepts, reaches
    the backend as a Python int: the real `forecast` rejects any other type
    (the fake asserts it).
    """
    model = FakeCIprotoForecaster()
    adapter = CIprotoAdapter(MODEL_ID, model=model)

    predictions = adapter.predict(
        steps=np.int64(2), context=context, context_exog=None, exog=None,
        quantiles=None,
    )

    assert type(model.calls[0]["horizon"]) is int
    assert model.calls[0]["horizon"] == 2
    assert predictions["series"].shape == (2, 1)


# Tests CIprotoAdapter._is_categorical / _to_float_array / _to_codes
# ==============================================================================
@pytest.mark.parametrize(
    "values, expected",
    [
        (pd.Series([1, 2, 3], dtype="int64"), [1.0, 2.0, 3.0]),
        (pd.Series([1.5, np.nan, 3.5]), [1.5, np.nan, 3.5]),
        (pd.Series([True, False, True]), [1.0, 0.0, 1.0]),
    ],
    ids=["int64", "float64 with NaN", "bool"],
)
def test_CIprotoAdapter_to_float_array_numeric_columns(values, expected):
    """
    Test that numeric and boolean columns are not categorical and are
    converted to `float32` values.
    """
    result = CIprotoAdapter._to_float_array(values)

    assert CIprotoAdapter._is_categorical(values) is False
    assert result.dtype == np.float32
    np.testing.assert_array_equal(result, np.array(expected, dtype=np.float32))


@pytest.mark.parametrize(
    "values, expected",
    [
        (pd.Series(["b", "a", "b", None], dtype=object), [0, 1, 0, np.nan]),
        (pd.Series(["b", "a", "b", None], dtype="str"), [0, 1, 0, np.nan]),
        (pd.Series(pd.Categorical(["b", "a", "b", None])), [0, 1, 0, np.nan]),
        (pd.Series(pd.Categorical([20, 10, 20])), [0, 1, 0]),
    ],
    ids=["object", "str", "category", "category of integers"],
)
def test_CIprotoAdapter_to_codes_categorical_columns(values, expected):
    """
    Test that text and categorical columns, also a categorical one whose
    categories are numbers, are categorical and are converted to `float32`
    codes numbered by first appearance, with NaN for a missing label.
    """
    result = CIprotoAdapter._to_codes(values)

    assert CIprotoAdapter._is_categorical(values) is True
    assert result.dtype == np.float32
    np.testing.assert_array_equal(result, np.array(expected, dtype=np.float32))


# Tests CIprotoAdapter._load_model
# ==============================================================================
def test_CIprotoAdapter_load_model_ImportError_when_backend_missing(monkeypatch):
    """
    Test that _load_model raises an ImportError with the install instruction
    when continuousintelligence is not installed.
    """
    monkeypatch.setitem(sys.modules, "continuousintelligence", None)
    adapter = CIprotoAdapter(model_id=MODEL_ID)

    err_msg = re.escape(
        'continuousintelligence is required for CIprotoAdapter. Install it '
        'with `pip install "continuousintelligence>=0.3.0"`.'
    )
    with pytest.raises(ImportError, match=err_msg):
        adapter._load_model()


@pytest.mark.parametrize(
    "installed", ["0.2.0", "0.1.1"], ids=lambda v: f"continuousintelligence={v}"
)
def test_CIprotoAdapter_load_model_ImportError_when_backend_older_than_0_3_0(
    monkeypatch, installed
):
    """
    Test that _load_model raises an ImportError with the upgrade instruction
    when the installed continuousintelligence is older than 0.3.0 (the first
    version whose `load_model` takes `tta_overrides`), before loading the
    weights.
    """
    fake_continuousintelligence_module(monkeypatch, version=installed)
    adapter = CIprotoAdapter(model_id=MODEL_ID)

    err_msg = re.escape(
        f"CIprotoAdapter requires `continuousintelligence>=0.3.0`, but "
        f"continuousintelligence {installed} is installed. Upgrade with "
        f'`pip install -U "continuousintelligence>=0.3.0"`.'
    )
    with pytest.raises(ImportError, match=err_msg):
        adapter._load_model()
    assert FakeCIprotoForecaster.loaded_with is None


@pytest.mark.parametrize(
    "installed",
    ["0.3", "0.3.0rc1", "0.3.0.dev1", "0.4.0", None],
    ids=lambda v: f"continuousintelligence={v}",
)
def test_CIprotoAdapter_load_model_accepts_0_3_its_pre_releases_and_missing_metadata(
    monkeypatch, installed
):
    """
    Test that _load_model loads the model with `0.3` (the same release as
    0.3.0), with a pre-release or a development release of 0.3.0, with a later
    version, and without package metadata (`None`), where the check is
    skipped.
    """
    fake_continuousintelligence_module(monkeypatch, version=installed)
    adapter = CIprotoAdapter(model_id=MODEL_ID, device="cpu")

    adapter._load_model()

    assert isinstance(adapter._model, FakeCIprotoForecaster)
    assert FakeCIprotoForecaster.loaded_with["checkpoint"] == MODEL_ID


@pytest.mark.parametrize(
    "device, cuda_available, expected_device, revision, expected_overrides",
    [
        ("auto", True, "cuda", None, None),
        ("auto", False, "cpu", None, {"bfloat16": False}),
        ("cpu", True, "cpu", "abc123", {"bfloat16": False}),
        ("cuda", True, "cuda", None, None),
        ("cuda:1", True, "cuda:1", None, None),
    ],
    ids=["auto with CUDA", "auto without CUDA", "cpu", "cuda", "cuda:1"],
)
def test_CIprotoAdapter_load_model_forwards_arguments_without_LicenseWarning(
    monkeypatch, device, cuda_available, expected_device, revision,
    expected_overrides
):
    """
    Test that _load_model forwards the model_id as the checkpoint, and the
    resolved device ("auto" is CUDA when it is available, otherwise CPU; an
    explicit device is passed as it is and left to the backend to accept) and
    the revision by keyword, to `load_model`; that the `bfloat16` setting
    published with the weights is turned off with `tta_overrides` only when
    the resolved device is CPU; that it issues no warning (the license of
    ci-proto allows commercial use, so no LicenseWarning); and that it is a
    no-op once the model is loaded.
    """
    fake_continuousintelligence_module(monkeypatch)
    mock_torch = MagicMock()
    mock_torch.cuda.is_available.return_value = cuda_available
    mock_torch.backends.mps.is_available.return_value = False
    adapter = CIprotoAdapter(model_id=MODEL_ID, device=device, revision=revision)

    with patch.dict("sys.modules", {"torch": mock_torch}):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            adapter._load_model()

    assert isinstance(adapter._model, FakeCIprotoForecaster)
    assert FakeCIprotoForecaster.loaded_with == {
        "checkpoint": MODEL_ID, "device": expected_device, "revision": revision,
        "tta_overrides": expected_overrides,
    }
    assert caught == []

    loaded = adapter._model
    FakeCIprotoForecaster.loaded_with = None
    adapter._load_model()
    assert adapter._model is loaded
    assert FakeCIprotoForecaster.loaded_with is None


@pytest.mark.parametrize("device", ["auto", "mps", "mps:0"])
def test_CIprotoAdapter_load_model_mps_falls_back_to_cpu_with_warning(
    monkeypatch, device
):
    """
    Test that MPS, selected by "auto" or requested explicitly, falls back to
    CPU with a UserWarning, since continuousintelligence only runs on CPU and
    CUDA.
    """
    fake_continuousintelligence_module(monkeypatch)
    mock_torch = MagicMock()
    mock_torch.cuda.is_available.return_value = False
    mock_torch.backends.mps.is_available.return_value = True
    adapter = CIprotoAdapter(model_id=MODEL_ID, device=device)

    warn_msg = re.escape(
        "MPS device is not supported by ci-proto because the "
        "continuousintelligence library only runs on CPU and CUDA. Falling "
        "back to CPU."
    )
    with patch.dict("sys.modules", {"torch": mock_torch}):
        with pytest.warns(UserWarning, match=warn_msg):
            adapter._load_model()

    assert FakeCIprotoForecaster.loaded_with["device"] == "cpu"
    assert FakeCIprotoForecaster.loaded_with["tta_overrides"] == {"bfloat16": False}


def test_CIprotoAdapter_load_model_is_noop_when_model_injected():
    """
    Test that an injected model is used as-is and the backend is never
    imported, which is what makes the adapter testable without
    continuousintelligence.
    """
    model = FakeCIprotoForecaster()
    adapter = CIprotoAdapter(MODEL_ID, model=model)

    adapter._load_model()

    assert adapter._model is model


# Tests FoundationModel and ForecasterFoundation with CIprotoAdapter
# ==============================================================================
def test_FoundationModel_CIproto_predict_one_backend_call_per_series():
    """
    Test that FoundationModel calls ci-proto once per series, each with its
    own length, dates and covariates (different columns, or none), without
    padding them, and that each forecast is assigned to its series. The fake
    adds the last value of each series to each level.
    """
    model = FakeCIprotoForecaster()
    idx = pd.date_range("2024-01-01", periods=5, freq="D")
    idx_future = pd.date_range("2024-01-06", periods=2, freq="D")
    series = {
        "s1": pd.Series([1.0, 2.0, 3.0, 4.0, 5.0], index=idx),
        "s2": pd.Series([8.0, 9.0, 10.0], index=idx[2:]),
        "s3": pd.Series([11.0, 12.0, 13.0, 14.0, 15.0], index=idx),
    }
    exog_all = pd.DataFrame(
        {"a": np.arange(7.0), "b": np.arange(10.0, 17.0)},
        index=idx.append(idx_future),
    )
    columns = {"s1": ["a"], "s2": ["a", "b"]}

    forecaster = FoundationModel(MODEL_ID, model=model)
    forecaster.fit(
        series = series,
        exog   = {**{k: exog_all.loc[idx, v] for k, v in columns.items()}, "s3": None},
    )
    predictions = forecaster.predict(
        steps     = 2,
        exog      = {
            **{k: exog_all.loc[idx_future, v] for k, v in columns.items()},
            "s3": None,
        },
        quantiles = [0.9, 0.1],
    )

    assert len(model.calls) == 3
    assert [call["history"].shape for call in model.calls] == [(1, 5), (1, 3), (1, 5)]
    np.testing.assert_array_equal(
        model.calls[0]["future_covariates"], [[0, 1, 2, 3, 4, 5, 6]]
    )
    np.testing.assert_array_equal(
        model.calls[1]["future_covariates"],
        [[2, 3, 4, 5, 6], [12, 13, 14, 15, 16]],
    )
    assert model.calls[2]["future_covariates"] is None
    assert all(call["past_covariates"] is None for call in model.calls)
    np.testing.assert_array_equal(
        model.calls[1]["timestamps"],
        pd.date_range("2024-01-03", periods=5, freq="D").as_unit("ns").asi8,
    )
    expected = pd.DataFrame(
        {
            "level": ["s1", "s2", "s3", "s1", "s2", "s3"],
            "q_0.9": [5.9, 10.9, 15.9, 6.9, 11.9, 16.9],
            "q_0.1": [5.1, 10.1, 15.1, 6.1, 11.1, 16.1],
        },
        index=pd.DatetimeIndex(
            ["2024-01-06", "2024-01-06", "2024-01-06",
             "2024-01-07", "2024-01-07", "2024-01-07"]
        ),
    )
    pd.testing.assert_frame_equal(
        predictions, expected, check_exact=False, check_dtype=False,
        check_freq=False,
    )


@pytest.mark.parametrize(
    "context_length, expected_length",
    [(None, 16384), (128, 128), (32768, 20000), (2_000_000, 20000)],
    ids=lambda v: f"{v}",
)
def test_FoundationModel_CIproto_context_length_trims_series_and_exog(
    context_length, expected_length
):
    """
    Test that the series and its exog are trimmed to the last `context_length`
    observations, 16384 by default (`None` here means the argument is not
    passed), at fit and at predict time, and that a larger `context_length`
    passes a history longer than 16384 observations to the backend, which
    then uses its long-context checkpoint.
    """
    model = FakeCIprotoForecaster()
    kwargs = {} if context_length is None else {"context_length": context_length}
    forecaster = FoundationModel(
        MODEL_ID, model=model, past_only_exog="past", **kwargs
    )
    n = 20000
    series = pd.Series(np.arange(n, dtype=float), name="y")
    series_exog = pd.DataFrame({"past": series + 1, "known": series + 2})
    future_exog = pd.DataFrame(
        {"known": [n + 2.0, n + 3.0]}, index=pd.RangeIndex(n, n + 2)
    )

    forecaster.fit(series=series, exog=series_exog)
    forecaster.predict(steps=2, exog=future_exog)
    forecaster.predict(
        steps=2, context=series, context_exog=series_exog, exog=future_exog
    )

    assert forecaster.context_length == (context_length or 16384)
    assert len(forecaster.context_["y"]) == expected_length
    assert len(forecaster.context_exog_["y"]) == expected_length
    first = n - expected_length
    assert len(model.calls) == 2
    for call in model.calls:
        assert call["history"].shape == (1, expected_length)
        assert call["history"][0, 0] == first
        assert call["past_covariates"].shape == (1, expected_length)
        assert call["past_covariates"][0, 0] == first + 1
        assert call["future_covariates"].shape == (1, expected_length + 2)
        assert call["future_covariates"][0, 0] == first + 2


def test_FoundationModel_CIproto_set_params_context_length_keeps_the_model():
    """
    Test that changing `context_length` through FoundationModel changes the
    history passed to the backend without reloading the model.
    """
    model = FakeCIprotoForecaster()
    forecaster = FoundationModel(MODEL_ID, model=model, context_length=128)
    series = pd.Series(np.arange(20000, dtype=float), name="y")

    forecaster.fit(series=series)
    forecaster.predict(steps=2)
    forecaster.set_params(context_length=32768)
    forecaster.fit(series=series)
    forecaster.predict(steps=2)

    assert forecaster.adapter._model is model
    assert [call["history"].shape for call in model.calls] == [(1, 128), (1, 20000)]


@pytest.mark.parametrize(
    "interval",
    [[0.1, 0.9], 0.8],
    ids=lambda x: f"interval={x}",
)
def test_ForecasterFoundation_CIproto_predict_interval_and_quantiles_output(
    monkeypatch, interval
):
    """
    Test that ForecasterFoundation maps the median and the bounds of an
    interval (also from a float coverage) to the right deciles of ci-proto,
    and keeps the requested order in predict_quantiles. The model is loaded
    lazily from the fake backend (with an explicit device, since "auto" asks
    torch for the available one).
    """
    fake_continuousintelligence_module(monkeypatch)
    y = pd.Series(
        [1.0, 2.0, 3.0, 4.0],
        index=pd.date_range("2024-01-01", periods=4, freq="D"),
        name="y",
    )
    forecaster = ForecasterFoundation(
        estimator=FoundationModel(MODEL_ID, device="cpu")
    )
    forecaster.fit(series=y)

    intervals = forecaster.predict_interval(steps=2, interval=interval)
    quantiles = forecaster.predict_quantiles(steps=2, quantiles=[0.9, 0.5, 0.1])

    assert forecaster.context_length == 16384
    assert forecaster.window_size == 16384
    np.testing.assert_array_almost_equal(
        intervals[["pred", "lower_bound", "upper_bound"]].to_numpy(),
        [[4.5, 4.1, 4.9], [5.5, 5.1, 5.9]],
    )
    assert list(quantiles.columns) == ["level", "q_0.9", "q_0.5", "q_0.1"]
    np.testing.assert_array_almost_equal(
        quantiles[["q_0.9", "q_0.5", "q_0.1"]].to_numpy(),
        [[4.9, 4.5, 4.1], [5.9, 5.5, 5.1]],
    )


def test_ForecasterFoundation_CIproto_predict_with_past_and_known_exog(monkeypatch):
    """
    Test the whole path with exogenous variables: the forecaster aligns the
    exog, the column without future values becomes a past covariate, the text
    column with future values a categorical known covariate, and the forecast
    is indexed by the dates of the future exog.
    """
    fake_continuousintelligence_module(monkeypatch)
    y = pd.Series(
        [1.0, 2.0, 3.0, 4.0],
        index=pd.date_range("2024-01-01", periods=4, freq="D"),
        name="y",
    )
    y_exog = pd.DataFrame(
        {"past": [2.0, 3.0, 4.0, 5.0], "known": ["a", "b", "a", "b"]}, index=y.index
    )
    future_exog = pd.DataFrame(
        {"known": ["b", "c"]},
        index=pd.date_range("2024-01-05", periods=2, freq="D"),
    )
    forecaster = ForecasterFoundation(
        estimator=FoundationModel(MODEL_ID, device="cpu", past_only_exog="past")
    )
    forecaster.fit(series=y, exog=y_exog)

    predictions = forecaster.predict(steps=2, exog=future_exog)

    call = forecaster.estimator.adapter._model.calls[-1]
    np.testing.assert_array_equal(call["past_covariates"], [[2, 3, 4, 5]])
    np.testing.assert_array_equal(call["future_covariates"], [[0, 1, 0, 1, 1, 2]])
    assert call["categorical_past"] == ()
    assert call["categorical_future"] == (0,)
    pd.testing.assert_index_equal(
        predictions.index, future_exog.index, check_names=False
    )
    np.testing.assert_array_almost_equal(predictions["pred"], [4.5, 5.5])


# Tests CIprotoAdapter._load_model with the location of the weights in `model`
# ==============================================================================
@pytest.mark.parametrize("location", ["folder", "repository"], ids=lambda x: x)
def test_CIprotoAdapter_load_model_loads_the_weights_from_the_location_passed_in_model(
    monkeypatch, tmp_path, location
):
    """
    Test that _load_model loads the weights from the local folder or the
    Hugging Face repository passed in `model` instead of `model_id`.
    """
    if location == "folder":
        weights = tmp_path / "weights"
        weights.mkdir()
        model = str(weights)
    else:
        model = "my-user/my-finetuned-model"

    fake_continuousintelligence_module(monkeypatch)

    adapter = CIprotoAdapter(MODEL_ID, model=model, device="cpu")
    adapter._load_model()

    assert FakeCIprotoForecaster.loaded_with["checkpoint"] == model
    assert isinstance(adapter._model, FakeCIprotoForecaster)
