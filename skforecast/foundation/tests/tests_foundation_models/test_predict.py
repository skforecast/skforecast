# Unit test predict FoundationModel
# ==============================================================================
import re
import pickle
import warnings
import pytest
import numpy as np
import pandas as pd
from sklearn.base import clone
from skforecast.exceptions import (
    IgnoredArgumentWarning,
    MissingExogWarning,
    MissingValuesWarning,
    SaveLoadSkforecastWarning,
)
from skforecast.foundation._adapters import ChronosAdapter
from skforecast.foundation._foundation_model import FoundationModel
from .fixtures_adapters import y, data, y_dict, FakeTrainableModule
from .fixtures_chronos import FakePipeline
from .fixtures_timesfm import FakeTimesFM25Model, FakeTimesFM3Forecaster
from .fixtures_nori import FakeNoriRegressor
from .fixtures_t0 import FakeT0Forecaster
from .fixtures_tabicl import FakeTabICLForecaster
from .fixtures_timestral import FakeTimestralForecaster


# Tests predict — errors
# ==============================================================================
def test_predict_ValueError_when_not_fitted_and_no_context():
    """
    Test predict raises ValueError when model is not fitted and no
    context is provided.
    """
    m = FoundationModel("autogluon/chronos-2-small")
    err_msg = re.escape("Call `fit` before `predict`, or pass `context`.")
    with pytest.raises(ValueError, match=err_msg):
        m.predict(steps=5)


def test_predict_ValueError_when_the_model_passed_by_the_user_was_not_saved(
    monkeypatch
):
    """
    Test that predict raises ValueError in a model loaded without the
    backend object passed by the user in `model`, and in its clones, instead
    of loading the weights of `model_id`.
    """
    load_calls = []
    monkeypatch.setattr(
        ChronosAdapter, "_load_pipeline", lambda self: load_calls.append(self)
    )
    m = FoundationModel("autogluon/chronos-2-small", model=FakePipeline())
    m.fit(series=y)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=SaveLoadSkforecastWarning)
        loaded = pickle.loads(pickle.dumps(m))

    backend_type = f"{FakePipeline.__module__}.FakePipeline"
    err_msg = re.escape(
        f"The model passed in `model` ({backend_type}) was not saved, so this "
        f"FoundationModel cannot predict. Pass it again with `set_model(model)` "
        f"(`forecaster.set_model(model)` in a ForecasterFoundation), or call "
        f"`set_model(None)` to use the weights of `model_id`."
    )
    for model in (loaded, clone(loaded)):
        with pytest.raises(ValueError, match=err_msg):
            model.predict(steps=5, context=y)

    assert load_calls == []


@pytest.mark.parametrize(
    "steps",
    [0, -1, -10, "abc", 1.5],
    ids=lambda x: f"steps: {x}",
)
def test_predict_ValueError_when_steps_not_positive(steps):
    """
    Test predict raises ValueError when steps is 0, negative, or not an
    integer type.
    """
    m = FoundationModel("autogluon/chronos-2-small", model=FakePipeline())
    m.fit(series=y)
    err_msg = re.escape("`steps` must be a positive integer.")
    with pytest.raises(ValueError, match=err_msg):
        m.predict(steps=steps)


@pytest.mark.parametrize("steps", [True, False], ids=["True", "False"])
def test_predict_ValueError_when_steps_is_bool(steps):
    """
    Test predict rejects boolean `steps` rather than silently treating
    True as steps=1 (bool is an int subclass).
    """
    m = FoundationModel("autogluon/chronos-2-small", model=FakePipeline())
    m.fit(series=y)
    err_msg = re.escape("`steps` must be a positive integer.")
    with pytest.raises(ValueError, match=err_msg):
        m.predict(steps=steps)


@pytest.mark.parametrize(
    "bad_quantile",
    [-0.1, 1.1, 2.0],
    ids=lambda x: f"quantile: {x}",
)
def test_predict_ValueError_when_quantile_out_of_range(bad_quantile):
    """
    Test predict raises ValueError when a quantile level is outside [0, 1].
    """
    m = FoundationModel("autogluon/chronos-2-small", model=FakePipeline())
    m.fit(series=y)
    err_msg = re.escape(
        f"All quantiles must be between 0 and 1. Got {bad_quantile}."
    )
    with pytest.raises(ValueError, match=err_msg):
        m.predict(steps=3, quantiles=[0.5, bad_quantile])


@pytest.mark.parametrize(
    "bad_quantiles",
    [0.5, np.float64(0.5), {0.1, 0.5, 0.9}],
    ids=["float", "np.float64", "set"],
)
def test_predict_TypeError_when_quantiles_not_list_or_tuple(bad_quantiles):
    """
    Test predict raises TypeError when `quantiles` is not a list or tuple
    (e.g. a bare float, a numpy scalar, or a set).
    """
    m = FoundationModel("autogluon/chronos-2-small", model=FakePipeline())
    m.fit(series=y)
    err_msg = re.escape(
        "`quantiles` must be a `list` or `tuple`. For example, quantiles "
        "0.1, 0.5, and 0.9 should be as `quantiles = [0.1, 0.5, 0.9]`."
    )
    with pytest.raises(TypeError, match=err_msg):
        m.predict(steps=3, quantiles=bad_quantiles)


def test_predict_ValueError_when_steps_is_bool_false():
    """
    Test predict raises ValueError when steps is False. bool is a subclass
    of int in Python, so False (== 0) fails the `steps < 1` check.
    """
    m = FoundationModel("autogluon/chronos-2-small", model=FakePipeline())
    m.fit(series=y)
    err_msg = re.escape("`steps` must be a positive integer.")
    with pytest.raises(ValueError, match=err_msg):
        m.predict(steps=False)


def test_predict_IgnoredArgumentWarning_when_context_exog_without_context():
    """
    Test predict issues IgnoredArgumentWarning when context_exog is
    provided but context is not, because context_exog is silently
    replaced by the stored context_exog_.
    """
    m = FoundationModel("autogluon/chronos-2-small", model=FakePipeline())
    m.fit(series=y)
    dummy_exog = pd.DataFrame(
        {"feat": np.arange(50, dtype=float)},
        index=y.index,
    )
    warn_msg = re.escape(
        "`context_exog` is ignored when `context` is not provided."
    )
    with pytest.warns(IgnoredArgumentWarning, match=warn_msg):
        m.predict(steps=5, context_exog=dummy_exog)


# Tests predict — single-series output
# ==============================================================================
def test_predict_output_point_forecast():
    """
    Test that predict returns a long-format DataFrame with columns
    ["level", "pred"], correct length, correct index, and expected values
    (FakePipeline returns median = 0.5).
    """
    m = FoundationModel("autogluon/chronos-2-small", model=FakePipeline())
    m.fit(series=data)
    result = m.predict(steps=12)

    assert isinstance(result, pd.DataFrame)
    assert list(result.columns) == ["level", "pred"]
    assert len(result) == 12

    expected_index = pd.date_range("1961-01-01", periods=12, freq="MS")
    pd.testing.assert_index_equal(result.index, expected_index)
    np.testing.assert_array_almost_equal(
        result["pred"].to_numpy(), np.full(12, 0.5)
    )


def test_predict_output_quantile_forecast():
    """
    Test that predict returns a DataFrame with quantile columns, correct
    index, and each quantile column equals its level (FakePipeline property).
    """
    quantiles = [0.1, 0.5, 0.9]
    m = FoundationModel("autogluon/chronos-2-small", model=FakePipeline())
    m.fit(series=data)
    result = m.predict(steps=12, quantiles=quantiles)

    assert isinstance(result, pd.DataFrame)
    assert list(result.columns) == ["level", "q_0.1", "q_0.5", "q_0.9"]
    assert len(result) == 12

    expected_index = pd.date_range("1961-01-01", periods=12, freq="MS")
    pd.testing.assert_index_equal(result.index, expected_index)
    for q in quantiles:
        np.testing.assert_array_almost_equal(
            result[f"q_{q}"].to_numpy(), np.full(12, q)
        )


# Tests predict — multi-series output
# ==============================================================================
def test_predict_output_multiseries_point_forecast():
    """
    Test multi-series point forecast: returns a long DataFrame with columns
    ["level", "pred"], correct length (steps * n_series), correct level
    values, and all predictions equal 0.5.
    """
    m = FoundationModel("autogluon/chronos-2-small", model=FakePipeline())
    m.fit(series=y_dict)
    result = m.predict(steps=5)

    assert isinstance(result, pd.DataFrame)
    assert list(result.columns) == ["level", "pred"]
    assert len(result) == 5 * 2  # steps * n_series

    for name in ["s1", "s2"]:
        subset = result[result["level"] == name]
        np.testing.assert_array_almost_equal(
            subset["pred"].to_numpy(), np.full(5, 0.5)
        )


def test_predict_output_multiseries_quantile_forecast():
    """
    Test multi-series quantile forecast: returns a long DataFrame with
    columns ["level", "q_0.1", "q_0.5", "q_0.9"] and correct length.
    """
    m = FoundationModel("autogluon/chronos-2-small", model=FakePipeline())
    m.fit(series=y_dict)
    result = m.predict(steps=5, quantiles=[0.1, 0.5, 0.9])

    assert isinstance(result, pd.DataFrame)
    assert list(result.columns) == ["level", "q_0.1", "q_0.5", "q_0.9"]
    assert len(result) == 5 * 2  # steps * n_series


# Tests predict — context
# ==============================================================================
def test_predict_output_when_context_single_series():
    """
    Test that predict with context produces a forecast index that
    immediately follows the context index.
    """
    m = FoundationModel("autogluon/chronos-2-small", model=FakePipeline())
    m.fit(series=y)

    context = pd.Series(
        np.arange(10, dtype=float),
        index=pd.date_range("2025-01-01", periods=10, freq="ME"),
        name="sales",
    )
    result = m.predict(steps=3, context=context)

    expected_start = context.index[-1] + context.index.freq
    expected_index = pd.date_range(
        start=expected_start, periods=3, freq=context.index.freq
    )
    pd.testing.assert_index_equal(result.index, expected_index)


@pytest.mark.parametrize(
    "context_input",
    [
        pd.DataFrame(
            {
                "s1": np.arange(10, dtype=float),
                "s2": np.arange(10, 20, dtype=float),
            },
            index=pd.date_range("2025-01-01", periods=10, freq="ME"),
        ),
        {
            "s1": pd.Series(
                np.arange(10, dtype=float),
                index=pd.date_range("2025-01-01", periods=10, freq="ME"),
                name="s1",
            ),
            "s2": pd.Series(
                np.arange(10, 20, dtype=float),
                index=pd.date_range("2025-01-01", periods=10, freq="ME"),
                name="s2",
            ),
        },
    ],
    ids=["wide_dataframe", "dict"],
)
def test_predict_output_when_context_multiseries(context_input):
    """
    Test that a wide DataFrame or dict[str, pd.Series] passed as
    context produces a long DataFrame with the correct forecast index.
    """
    m = FoundationModel("autogluon/chronos-2-small", model=FakePipeline())
    m.fit(series=y_dict)
    result = m.predict(steps=4, context=context_input)

    assert isinstance(result, pd.DataFrame)
    assert list(result.columns) == ["level", "pred"]

    new_idx = pd.date_range("2025-01-01", periods=10, freq="ME")
    expected_start = new_idx[-1] + new_idx.freq
    expected_index = pd.date_range(
        start=expected_start, periods=4, freq=new_idx.freq
    )
    # `unique` of the long index has no `freq`, compare only the timestamps
    pd.testing.assert_index_equal(
        result.index.unique(), pd.DatetimeIndex(expected_index, freq=None)
    )


def test_predict_output_when_context_without_fit():
    """
    Test that predict works on an unfitted model when context is
    provided.
    """
    m = FoundationModel("autogluon/chronos-2-small", model=FakePipeline())
    assert m.is_fitted is False

    context = pd.Series(
        np.arange(20, dtype=float),
        index=pd.date_range("2025-01-01", periods=20, freq="ME"),
        name="sales",
    )
    result = m.predict(steps=5, context=context)

    assert isinstance(result, pd.DataFrame)
    assert list(result.columns) == ["level", "pred"]
    assert len(result) == 5


def test_predict_ValueError_when_context_is_empty_dict():
    """
    Test predict raises ValueError when `context` is an empty dict,
    both when `check_inputs=True` and `check_inputs=False`.
    """
    m = FoundationModel("autogluon/chronos-2-small", model=FakePipeline())
    m.fit(series=y)

    err_msg1 = re.escape("`series` cannot be an empty dictionary or an empty DataFrame.")
    with pytest.raises(ValueError, match=err_msg1):
        m.predict(steps=3, context={}, check_inputs=True)

    err_msg2 = re.escape("`context` cannot be an empty dictionary.")
    with pytest.raises(ValueError, match=err_msg2):
        m.predict(steps=3, context={}, check_inputs=False)


@pytest.mark.parametrize(
    "index",
    [
        pd.DatetimeIndex(["2020-01-01", "2020-01-03"]),
        pd.DatetimeIndex(["2020-01-01", "2020-01-03", "2020-01-10"]),
    ],
    ids=["fewer_than_3_observations", "irregularly_spaced"],
)
def test_predict_ValueError_when_check_inputs_False_and_context_freq_not_inferable(index):
    """
    Test predict raises a clear ValueError, instead of an unhandled
    TypeError, when `check_inputs=False` skips the usual freq validation
    and the context's DatetimeIndex has no freq that pandas can infer.
    This is the path `backtesting_foundation` uses internally, and it
    applies to every adapter (not just the ones with their own
    timestamp-building logic) because it goes through the shared
    `expand_index` call that builds the output prediction index.
    """
    m = FoundationModel("autogluon/chronos-2-small", model=FakePipeline())
    context = {"sales": pd.Series(np.arange(len(index), dtype=float), index=index, name="sales")}

    err_msg = re.escape("Could not infer a frequency from `index`.")
    with pytest.raises(ValueError, match=err_msg):
        m.predict(steps=3, context=context, check_inputs=False)


# Tests predict — exog forwarding
# ==============================================================================
def test_predict_passes_future_exog_to_pipeline():
    """
    Test that future exog passed to predict is forwarded as
    future_covariates to the pipeline.
    """
    pipeline = FakePipeline()
    m = FoundationModel("autogluon/chronos-2-small", model=pipeline)
    exog_fit = pd.DataFrame(
        {"feat_a": np.arange(len(y), dtype=float)}, index=y.index
    )
    m.fit(series=y, exog=exog_fit)

    future = pd.DataFrame(
        {"feat_a": np.arange(6, dtype=float)},
        index=pd.date_range("2024-03-01", periods=6, freq="ME"),
    )
    m.predict(steps=6, exog=future)
    assert "future_covariates" in pipeline.last_inputs[0]


def test_predict_ValueError_when_future_exog_column_has_no_history():
    """
    Test predict raises ValueError through the user-facing path
    (check_inputs=True) when a future exog column has no historical values
    in the context_exog of the same series.
    """
    pipeline = FakePipeline()
    m = FoundationModel("autogluon/chronos-2-small", model=pipeline)
    exog_fit = pd.DataFrame(
        {"feat_a": np.arange(len(y), dtype=float)}, index=y.index
    )
    m.fit(series=y, exog=exog_fit)

    future = pd.DataFrame(
        {"feat_b": np.arange(6, dtype=float)},
        index=pd.date_range("2024-03-01", periods=6, freq="ME"),
    )
    err_msg = re.escape(
        "`exog` contains columns with no historical values in the context "
        "for series {'sales': ['feat_b']}."
    )
    with pytest.raises(ValueError, match=err_msg):
        m.predict(steps=6, exog=future)


def test_predict_cross_learning_forwarded_to_pipeline():
    """
    Test that cross_learning=True is forwarded all the way to
    predict_quantiles in multi-series mode.
    """
    pipeline = FakePipeline()
    m = FoundationModel(
        "autogluon/chronos-2-small", model=pipeline, cross_learning=True
    )
    m.fit(series=y_dict)
    m.predict(steps=3)
    assert pipeline.last_kwargs.get("cross_learning") is True


def test_predict_IgnoredArgumentWarning_when_adapter_no_exog():
    """
    Test that predict issues IgnoredArgumentWarning when exog is passed
    to an adapter that does not support exogenous variables.
    """
    m = FoundationModel("google/timesfm-2.5-200m-pytorch")
    m.adapter._model = FakeTimesFM25Model()
    m.fit(series=y)

    future = pd.DataFrame(
        {"feat_a": np.arange(6, dtype=float)},
        index=pd.date_range("2024-03-01", periods=6, freq="ME"),
    )
    warn_msg = re.escape("does not currently support covariates")
    with pytest.warns(IgnoredArgumentWarning, match=warn_msg):
        m.predict(steps=6, exog=future)


# Tests predict — does not modify input
# ==============================================================================
def test_predict_does_not_modify_context():
    """
    Test that predict does not modify context.
    """
    m = FoundationModel("autogluon/chronos-2-small", model=FakePipeline())
    m.fit(series=y)

    context = pd.Series(
        np.arange(10, dtype=float),
        index=pd.date_range("2025-01-01", periods=10, freq="ME"),
        name="sales",
    )
    lw_copy = context.copy()
    m.predict(steps=3, context=context)

    pd.testing.assert_series_equal(context, lw_copy)


# Tests predict: levels filtering
# ==============================================================================
def test_predict_ValueError_when_levels_is_empty():
    """
    Test predict raises ValueError when `levels` is an empty list.
    """
    m = FoundationModel("autogluon/chronos-2-small", model=FakePipeline())
    m.fit(series=y_dict)

    err_msg = re.escape("`levels` must be a single string or a list-like of strings, but cannot be empty.")
    with pytest.raises(ValueError, match=err_msg):
        m.predict(steps=3, levels=[])


def test_predict_levels_filters_before_adapter_inference():        
    """
    Test that passing `levels` filters the input sent to the adapter, so the
    underlying pipeline receives only the requested series (avoiding
    unnecessary inference work).
    """
    pipe = FakePipeline()
    m = FoundationModel("autogluon/chronos-2-small", model=pipe)
    m.fit(series=y_dict)  # 2 series: s1, s2

    result = m.predict(steps=5, levels=["s1"])

    # Pipeline must have received exactly 1 input, not 2
    assert len(pipe.last_inputs) == 1
    assert list(result["level"].unique()) == ["s1"]
    assert len(result) == 5


def test_predict_levels_preserves_requested_order():
    """
    Test that when `levels` is provided, the output preserves the order of
    the levels as requested by the user, regardless of the order in which
    series were fitted.
    """
    pipe = FakePipeline()
    m = FoundationModel("autogluon/chronos-2-small", model=pipe)
    m.fit(series=y_dict)  # fitted order: s1, s2

    result = m.predict(steps=3, levels=["s2", "s1"])

    # Each timestamp appears twice (once per level); the first occurrence of
    # each timestamp must correspond to the first level in `levels`.
    level_order = result.groupby(result.index, sort=False)["level"].first().tolist()
    assert all(lv == "s2" for lv in level_order)


def test_predict_levels_accepts_string():
    """
    Test that `levels` accepts a single string, not only a list.
    """
    pipe = FakePipeline()
    m = FoundationModel("autogluon/chronos-2-small", model=pipe)
    m.fit(series=y_dict)

    result = m.predict(steps=3, levels="s2")

    assert len(pipe.last_inputs) == 1
    assert list(result["level"].unique()) == ["s2"]


def test_predict_levels_ValueError_when_unknown_level():
    """
    Test predict raises ValueError with a clear message when `levels`
    contains a name not present in the fitted series.
    """
    m = FoundationModel("autogluon/chronos-2-small", model=FakePipeline())
    m.fit(series=y_dict)  # series: s1, s2

    err_msg = re.escape("`levels` ['foo'] not found in available series")
    with pytest.raises(ValueError, match=err_msg):
        m.predict(steps=3, levels=["s1", "foo"])


# Tests predict: heterogeneous exog across series
# ==============================================================================
_HETERO_INDEX = pd.date_range("2020-01-31", periods=12, freq="ME")
_HETERO_FUTURE_INDEX = pd.date_range("2021-01-31", periods=3, freq="ME")
_p = np.arange(12, dtype=float)


def _make_heterogeneous_inputs():
    """
    Four series with different exog columns: 'full' and 'full2' share the
    same (past-only, future) columns, 'past' has only a past-only column and
    'none' has no exog.
    """
    context = {
        name: pd.Series(_p * k, index=_HETERO_INDEX, name=name)
        for k, name in enumerate(["full", "none", "past", "full2"], start=1)
    }
    context_exog = {
        "full":  pd.DataFrame({"p": _p, "k": _p * 2}, index=_HETERO_INDEX),
        "none":  None,
        "past":  pd.DataFrame({"p": _p * 3}, index=_HETERO_INDEX),
        "full2": pd.DataFrame({"k": _p * 4, "p": _p * 5}, index=_HETERO_INDEX),
    }
    exog = {
        "full":  pd.DataFrame({"k": np.arange(3, dtype=float)}, index=_HETERO_FUTURE_INDEX),
        "full2": pd.DataFrame({"k": np.arange(3, dtype=float)}, index=_HETERO_FUTURE_INDEX),
    }
    return context, context_exog, exog


def test_predict_groups_series_by_exog_signature_when_adapter_requires_it():
    """
    Test that, for an adapter with supports_heterogeneous_covariates=False
    (Chronos), predict calls the backend once per distinct set of exog
    columns, every call receives homogeneous covariate keys, and the output
    contains every series in the input order.
    """
    context, context_exog, exog = _make_heterogeneous_inputs()
    pipeline = FakePipeline()
    m = FoundationModel(
        "autogluon/chronos-2-small", model=pipeline, past_only_exog="p"
    )
    m.fit(series=context, exog=context_exog)

    predictions = m.predict(steps=3, exog=exog)

    assert len(pipeline.calls) == 3
    calls_keys = [
        [
            (sorted(d.get("past_covariates", {})), sorted(d.get("future_covariates", {})))
            for d in call["inputs"]
        ]
        for call in pipeline.calls
    ]
    assert calls_keys == [
        [(["k", "p"], ["k"]), (["k", "p"], ["k"])],
        [([], [])],
        [(["p"], [])],
    ]
    assert list(predictions["level"].unique()) == ["full", "none", "past", "full2"]
    assert predictions.shape == (12, 2)
    np.testing.assert_array_almost_equal(predictions["pred"].to_numpy(), np.full(12, 0.5))


def test_predict_single_call_when_adapter_supports_heterogeneous_covariates(monkeypatch):
    """
    Test that an adapter with supports_heterogeneous_covariates=True receives
    every series in a single backend call regardless of their exog columns.
    """
    context, context_exog, exog = _make_heterogeneous_inputs()
    pipeline = FakePipeline()
    m = FoundationModel(
        "autogluon/chronos-2-small", model=pipeline, past_only_exog="p"
    )
    monkeypatch.setattr(m.adapter, "supports_heterogeneous_covariates", True)
    m.fit(series=context, exog=context_exog)

    predictions = m.predict(steps=3, exog=exog)

    assert len(pipeline.calls) == 1
    assert len(pipeline.calls[0]["inputs"]) == 4
    assert list(predictions["level"].unique()) == ["full", "none", "past", "full2"]


@pytest.mark.parametrize(
    "passed_by_user", [True, False], ids=lambda value: f"passed_by_user: {value}"
)
def test_predict_sets_the_model_of_the_user_to_evaluation_mode_once(passed_by_user):
    """
    Test that predict sets the model passed by the user in `model` to
    evaluation mode once per call, also when the backend is called once per
    group of series, and that a backend loaded by the adapter is not
    changed.
    """
    context, context_exog, exog = _make_heterogeneous_inputs()
    pipeline = FakePipeline()
    pipeline.model = FakeTrainableModule()
    if passed_by_user:
        m = FoundationModel(
            "autogluon/chronos-2-small", model=pipeline, past_only_exog="p"
        )
    else:
        m = FoundationModel("autogluon/chronos-2-small", past_only_exog="p")
        m.adapter._model = pipeline  # As the lazy load does
    m.fit(series=context, exog=context_exog)

    m.predict(steps=3, exog=exog)

    assert len(pipeline.calls) == 3
    assert pipeline.model.eval_calls == (1 if passed_by_user else 0)
    assert pipeline.model.training is not passed_by_user


def test_predict_timesfm_v3_one_predict_batch_call_per_exog_signature():
    """
    Test that TimesFM 3.0, whose predict_batch stacks the covariate arrays
    of the batch, receives one predict_batch call per distinct set of exog
    columns and that the output keeps the input series order.
    """
    context, context_exog, exog = _make_heterogeneous_inputs()
    fake_model = FakeTimesFM3Forecaster()
    m = FoundationModel(
        "google/timesfm-3.0-pytorch", model=fake_model, past_only_exog="p"
    )
    m.fit(series=context, exog=context_exog)

    predictions = m.predict(steps=3, exog=exog)

    assert len(fake_model.calls) == 3
    assert [len(call["contexts"]) for call in fake_model.calls] == [2, 1, 1]
    assert [call["padding_mode"] for call in fake_model.calls] == ["edge", "none", "edge"]
    assert list(predictions["level"].unique()) == ["full", "none", "past", "full2"]
    assert predictions.shape == (12, 2)


def test_predict_aligns_context_exog_and_exog_when_check_inputs_False():
    """
    Test that, with check_inputs=False (internal backtesting path), the
    historical exog is aligned to the context index, the future exog is
    reindexed to the forecast horizon with NaN for missing timestamps (with
    a MissingValuesWarning), and a series without a key in exog is
    forwarded without future covariates.
    """
    long_index = pd.date_range("2019-07-31", periods=18, freq="ME")
    context = {
        "s1": pd.Series(_p, index=_HETERO_INDEX, name="s1"),
        "s2": pd.Series(_p, index=_HETERO_INDEX, name="s2"),
    }
    context_exog = {
        "s1": pd.DataFrame({"a": np.arange(18, dtype=float)}, index=long_index),
        "s2": pd.DataFrame({"a": np.arange(18, dtype=float)}, index=long_index),
    }
    exog = {
        "s1": pd.DataFrame({"a": [1.0]}, index=_HETERO_FUTURE_INDEX[:1]),
    }
    pipeline = FakePipeline()
    m = FoundationModel("autogluon/chronos-2-small", model=pipeline)

    warn_msg = re.escape(
        "`exog` for series ['s1'] has been reindexed to match the expected "
        "forecast horizon. Missing timestamps were filled with NaN."
    )
    with pytest.warns(MissingValuesWarning, match=warn_msg):
        predictions = m.predict(
            steps        = 3,
            context      = context,
            context_exog = context_exog,
            exog         = exog,
            check_inputs = False,
        )

    assert len(pipeline.calls) == 2
    input_s1 = pipeline.calls[0]["inputs"][0]
    input_s2 = pipeline.calls[1]["inputs"][0]
    np.testing.assert_array_almost_equal(
        input_s1["past_covariates"]["a"], np.arange(6, 18, dtype=float)
    )
    np.testing.assert_array_almost_equal(
        input_s1["future_covariates"]["a"], np.array([1.0, np.nan, np.nan])
    )
    np.testing.assert_array_almost_equal(
        input_s2["past_covariates"]["a"], np.arange(6, 18, dtype=float)
    )
    assert "future_covariates" not in input_s2
    assert predictions.shape == (6, 2)


def test_predict_ValueError_when_context_has_nan_and_adapter_does_not_support_it(
    monkeypatch
):
    """
    Test that predict raises ValueError naming the series with NaN when the
    adapter declares supports_nan_in_series=False.
    """
    context = {
        "s1": pd.Series(_p, index=_HETERO_INDEX, name="s1"),
        "s2": pd.Series(np.where(_p > 5, np.nan, _p), index=_HETERO_INDEX, name="s2"),
    }
    m = FoundationModel("autogluon/chronos-2-small", model=FakePipeline())
    monkeypatch.setattr(m.adapter, "supports_nan_in_series", False)
    m.fit(series=context)

    err_msg = re.escape(
        "ChronosAdapter does not accept NaN values in the series used as "
        "context. Series with NaN: ['s2']. Impute or drop them before "
        "predicting."
    )
    with pytest.raises(ValueError, match=err_msg):
        m.predict(steps=3)


# Tests predict: left-padding of the context
# ==============================================================================
def _record_adapter_predict(monkeypatch, model):
    """
    Wrap `model.adapter.predict` so that every call stores the keyword
    arguments it receives, and return the list of calls.
    """
    calls = []
    original_predict = model.adapter.predict

    def recording_predict(**kwargs):
        calls.append(kwargs)
        return original_predict(**kwargs)

    monkeypatch.setattr(model.adapter, "predict", recording_predict)

    return calls


def _make_different_length_inputs():
    """
    Two daily series in America/Santiago of different length and end date,
    on both sides of the daylight saving change at midnight of 2024-09-08,
    with one historical exog column and its future values.
    """
    idx_long = pd.date_range("2024-08-30", periods=6, freq="D", tz="America/Santiago")
    idx_short = pd.date_range("2024-09-09", periods=3, freq="D", tz="America/Santiago")
    future_long = pd.date_range("2024-09-05", periods=2, freq="D", tz="America/Santiago")
    future_short = pd.date_range("2024-09-12", periods=2, freq="D", tz="America/Santiago")
    context = {
        "long": pd.Series(np.arange(1.0, 7.0), index=idx_long, name="long"),
        "short": pd.Series([10.0, 11.0, 12.0], index=idx_short, name="short"),
    }
    context_exog = {
        "long": pd.DataFrame({"a": np.arange(6.0)}, index=idx_long),
        "short": pd.DataFrame({"a": [20.0, 21.0, 22.0]}, index=idx_short),
    }
    exog = {
        "long": pd.DataFrame({"a": [6.0, 7.0]}, index=future_long),
        "short": pd.DataFrame({"a": [23.0, 24.0]}, index=future_short),
    }

    return context, context_exog, exog, future_long, future_short


@pytest.mark.parametrize(
    "check_inputs",
    [True, False],
    ids=lambda check_inputs: f"check_inputs: {check_inputs}",
)
def test_predict_left_pads_groups_when_adapter_requires_equal_length_context(
    monkeypatch, check_inputs
):
    """
    Test that, for an adapter with requires_equal_length_context=True (T0),
    predict left-pads the context and the historical exog of every series
    with NaN to the length of the longest one, on a common positional
    RangeIndex (also across a daylight saving change and on the
    check_inputs=False path), forwards the future exog with the index of the
    forecast horizon, and builds the index of the predictions from the
    unpadded context of each series.
    """
    context, context_exog, exog, future_long, future_short = (
        _make_different_length_inputs()
    )
    m = FoundationModel("theforecastingcompany/t0-alpha", model=FakeT0Forecaster())
    calls = _record_adapter_predict(monkeypatch, m)

    if check_inputs:
        m.fit(series=context, exog=context_exog)
        predictions = m.predict(steps=2, exog=exog)
    else:
        predictions = m.predict(
            steps        = 2,
            context      = context,
            context_exog = context_exog,
            exog         = exog,
            check_inputs = False,
        )

    assert len(calls) == 1
    index = pd.RangeIndex(6)
    padded_context = calls[0]["context"]
    padded_context_exog = calls[0]["context_exog"]
    pd.testing.assert_series_equal(
        padded_context["long"], pd.Series(np.arange(1.0, 7.0), index=index, name="long")
    )
    pd.testing.assert_series_equal(
        padded_context["short"],
        pd.Series([np.nan, np.nan, np.nan, 10.0, 11.0, 12.0], index=index, name="short"),
    )
    pd.testing.assert_frame_equal(
        padded_context_exog["long"], pd.DataFrame({"a": np.arange(6.0)}, index=index)
    )
    pd.testing.assert_frame_equal(
        padded_context_exog["short"],
        pd.DataFrame({"a": [np.nan, np.nan, np.nan, 20.0, 21.0, 22.0]}, index=index),
    )
    pd.testing.assert_index_equal(calls[0]["exog"]["long"].index, future_long)
    pd.testing.assert_index_equal(calls[0]["exog"]["short"].index, future_short)
    np.testing.assert_array_almost_equal(
        m.adapter._model.last_context,
        np.array([
            [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            [np.nan, np.nan, np.nan, 10.0, 11.0, 12.0],
        ]),
    )
    # The long-format index of several series has no `freq`.
    pd.testing.assert_index_equal(
        predictions.loc[predictions["level"] == "long"].index,
        pd.DatetimeIndex(future_long, freq=None),
    )
    pd.testing.assert_index_equal(
        predictions.loc[predictions["level"] == "short"].index,
        pd.DatetimeIndex(future_short, freq=None),
    )


def test_predict_does_not_pad_when_adapter_does_not_require_equal_length_context(
    monkeypatch
):
    """
    Test that, for an adapter with requires_equal_length_context=False
    (Chronos), predict forwards every series and its historical exog with its
    own length and index.
    """
    context, context_exog, exog, _, _ = _make_different_length_inputs()
    m = FoundationModel("autogluon/chronos-2-small", model=FakePipeline())
    calls = _record_adapter_predict(monkeypatch, m)
    m.fit(series=context, exog=context_exog)

    m.predict(steps=2, exog=exog)

    assert len(calls) == 1
    for series_name in context:
        pd.testing.assert_series_equal(
            calls[0]["context"][series_name], context[series_name]
        )
        pd.testing.assert_frame_equal(
            calls[0]["context_exog"][series_name], context_exog[series_name]
        )


# Tests predict: chunks of max_series_per_call series
# ==============================================================================
def _make_chunk_inputs():
    """
    Five daily series of different length ending on the same date. Series
    s0, s1 and s2 have the exog column `a` and s3 and s4 the column `b`, so
    an adapter without heterogeneous covariates groups them in two.
    """
    lengths = {"s0": 6, "s1": 3, "s2": 5, "s3": 4, "s4": 2}
    columns = {"s0": "a", "s1": "a", "s2": "a", "s3": "b", "s4": "b"}
    future_index = pd.date_range("2024-01-11", periods=2, freq="D")
    context = {}
    context_exog = {}
    exog = {}
    for i, (series_name, length) in enumerate(lengths.items()):
        index = pd.date_range(end="2024-01-10", periods=length, freq="D")
        context[series_name] = pd.Series(
            np.arange(length, dtype=float) + 10 * i, index=index, name=series_name
        )
        context_exog[series_name] = pd.DataFrame(
            {columns[series_name]: np.arange(length, dtype=float)}, index=index
        )
        exog[series_name] = pd.DataFrame(
            {columns[series_name]: [100.0, 101.0]}, index=future_index
        )

    return context, context_exog, exog


@pytest.mark.parametrize(
    "check_inputs",
    [True, False],
    ids=lambda check_inputs: f"check_inputs: {check_inputs}",
)
def test_predict_splits_groups_into_chunks_of_max_series_per_call(
    monkeypatch, check_inputs
):
    """
    Test that predict splits each group of series (Timestral groups the
    series by exog columns) into consecutive chunks of at most
    max_series_per_call series, calls the adapter once per chunk, left-pads
    each chunk to the length of its own longest series, and returns the same
    predictions as one call per group.
    """
    context, context_exog, exog = _make_chunk_inputs()

    def predict(max_series_per_call):
        m = FoundationModel(
            "mistralai/Timestral-28M", model=FakeTimestralForecaster()
        )
        monkeypatch.setattr(m.adapter, "max_series_per_call", max_series_per_call)
        calls = _record_adapter_predict(monkeypatch, m)
        if check_inputs:
            m.fit(series=context, exog=context_exog)
            predictions = m.predict(steps=2, exog=exog, quantiles=[0.1, 0.5, 0.9])
        else:
            predictions = m.predict(
                steps        = 2,
                context      = context,
                context_exog = context_exog,
                exog         = exog,
                quantiles    = [0.1, 0.5, 0.9],
                check_inputs = False,
            )

        return predictions, calls

    predictions, calls = predict(max_series_per_call=2)
    expected, calls_one_per_group = predict(max_series_per_call=None)

    assert [list(call["context"]) for call in calls] == [
        ["s0", "s1"], ["s2"], ["s3", "s4"]
    ]
    assert [list(call["context"]) for call in calls_one_per_group] == [
        ["s0", "s1", "s2"], ["s3", "s4"]
    ]
    for call, width in zip(calls, [6, 5, 4]):
        for series_name, series in call["context"].items():
            pd.testing.assert_index_equal(series.index, pd.RangeIndex(width))
            np.testing.assert_array_equal(
                series.to_numpy()[-len(context[series_name]):],
                context[series_name].to_numpy(),
            )
            assert list(call["context_exog"][series_name].columns) == list(
                context_exog[series_name].columns
            )
            assert list(call["exog"][series_name].columns) == list(
                exog[series_name].columns
            )
    pd.testing.assert_frame_equal(predictions, expected)


def test_predict_TimestralAdapter_calls_backend_in_chunks_of_50_series():
    """
    Test that, with the default max_series_per_call of TimestralAdapter (50),
    predict sends 230 series to the backend in calls of 50, 50, 50, 50 and
    30 series, and returns one prediction per series.
    """
    index = pd.date_range("2024-01-01", periods=10, freq="D")
    series = {
        f"s{i}": pd.Series(np.arange(10, dtype=float) + i, index=index)
        for i in range(230)
    }
    fake_model = FakeTimestralForecaster()
    m = FoundationModel("mistralai/Timestral-28M", model=fake_model)
    m.fit(series=series)

    predictions = m.predict(steps=3)

    assert m.adapter.max_series_per_call == 50
    assert [call["context"].shape[0] for call in fake_model.calls] == [
        50, 50, 50, 50, 30
    ]
    assert predictions.shape == (230 * 3, 2)
    assert predictions["level"].tolist() == list(series) * 3


# Tests predict: past-only covariates
# ==============================================================================
def _stub_adapter_predict(monkeypatch, model):
    """
    Replace `model.adapter.predict` with a stub that stores the keyword
    arguments of every call and returns zeros, so that no backend is needed,
    and return the list of calls.
    """
    calls = []

    def stub_predict(**kwargs):
        calls.append(kwargs)
        n_quantiles = 1 if kwargs["quantiles"] is None else len(kwargs["quantiles"])
        return {
            series_name: np.zeros((kwargs["steps"], n_quantiles))
            for series_name in kwargs["context"]
        }

    monkeypatch.setattr(model.adapter, "predict", stub_predict)

    return calls


def _count_past_only_warnings(record):
    """
    Number of MissingExogWarning about historical exog columns without
    future values in a list of recorded warnings.
    """
    return sum(
        issubclass(w.category, MissingExogWarning)
        and "`exog` has no future values for historical exog columns"
        in str(w.message)
        for w in record
    )


@pytest.mark.parametrize(
    "check_inputs",
    [True, False],
    ids=lambda check_inputs: f"check_inputs: {check_inputs}",
)
@pytest.mark.parametrize(
    "model_id, expected_columns",
    [
        ("autogluon/chronos-2-small", ["p", "k"]),
        ("amazon/chronos-3-tiny", ["p", "k"]),
        ("google/timesfm-3.0-pytorch", ["p", "k"]),
        ("taharnbl/TS-ICL", ["p", "k"]),
        ("mistralai/Timestral-28M", ["p", "k"]),
        ("NX-AI/TiRex-2", ["p", "k"]),
        ("yhatlabs/ChakraTS-OS-10M", ["p", "k"]),
        ("ContinuousIntelligence/ci-proto", ["p", "k"]),
        ("soda-inria/tabicl", ["k"]),
        ("priorlabs/tabpfn-ts", ["k"]),
        ("theforecastingcompany/t0-alpha", ["k"]),
        ("Synthefy/Nori", ["k"]),
        ("h2oai/timeh2o-v1", ["k"]),
        ("google/timesfm-2.5-200m-pytorch", None),
        ("Salesforce/moirai-2.0-R-small", None),
    ],
    ids=lambda value: f"{value}",
)
def test_predict_adapter_receives_past_only_exog_only_when_it_supports_it(
    monkeypatch, model_id, expected_columns, check_inputs
):
    """
    Test the historical exog that every adapter receives when a column has
    no future values ('p'): adapters with supports_past_only_covariates=True
    receive it, adapters with supports_past_only_covariates=False only
    receive the columns with future values ('k'), and adapters with
    allow_exog=False receive no exog. The column is removed also with
    check_inputs=False, while the MissingExogWarning that names it is
    issued once, for every adapter that supports exog, and only with
    check_inputs=True.
    """
    context = {"s1": pd.Series(_p, index=_HETERO_INDEX, name="s1")}
    context_exog = {
        "s1": pd.DataFrame({"p": _p * 2, "k": _p * 3}, index=_HETERO_INDEX)
    }
    exog = {
        "s1": pd.DataFrame({"k": np.arange(3, dtype=float)}, index=_HETERO_FUTURE_INDEX)
    }
    m = FoundationModel(model_id)
    calls = _stub_adapter_predict(monkeypatch, m)

    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        predictions = m.predict(
            steps        = 3,
            context      = context,
            context_exog = context_exog,
            exog         = exog,
            check_inputs = check_inputs,
        )

    assert len(calls) == 1
    if expected_columns is None:
        assert m.allow_exog is False
        assert calls[0]["context_exog"] is None
        assert calls[0]["exog"] is None
    else:
        assert m.supports_past_only_covariates is (expected_columns == ["p", "k"])
        assert list(calls[0]["context_exog"]["s1"].columns) == expected_columns
        np.testing.assert_array_almost_equal(
            calls[0]["context_exog"]["s1"]["k"].to_numpy(), _p * 3
        )
        assert list(calls[0]["exog"]["s1"].columns) == ["k"]
    expected_warnings = 1 if expected_columns is not None and check_inputs else 0
    assert _count_past_only_warnings(record) == expected_warnings
    if expected_warnings:
        messages = [str(w.message) for w in record]
        effect = (
            "They are treated as past-only covariates."
            if m.supports_past_only_covariates else "They are ignored:"
        )
        assert any(
            f"of series {{'s1': ['p']}}. {effect}" in msg for msg in messages
        )
    assert list(context_exog["s1"].columns) == ["p", "k"]
    assert predictions.shape == (3, 2)


@pytest.mark.parametrize(
    "check_inputs",
    [True, False],
    ids=lambda check_inputs: f"check_inputs: {check_inputs}",
)
@pytest.mark.parametrize(
    "context_from",
    ["fit", "predict"],
    ids=lambda context_from: f"context_from: {context_from}",
)
def test_predict_adapter_receives_no_exog_when_exog_None_and_no_past_only_support(
    monkeypatch, context_from, check_inputs
):
    """
    Test that, for an adapter with supports_past_only_covariates=False
    (TabICL), predicting without future exog removes every historical exog
    column, both with the context stored in fit and with the one passed to
    predict, also with check_inputs=False. The exog stored in fit is not
    modified, and the MissingExogWarning is issued once and only with
    check_inputs=True.
    """
    context = {
        "s1": pd.Series(_p, index=_HETERO_INDEX, name="s1"),
        "s2": pd.Series(_p * 2, index=_HETERO_INDEX, name="s2"),
    }
    context_exog = {
        "s1": pd.DataFrame({"a": _p, "b": _p * 2}, index=_HETERO_INDEX),
        "s2": pd.DataFrame({"a": _p * 3}, index=_HETERO_INDEX),
    }
    m = FoundationModel("soda-inria/tabicl")
    calls = _stub_adapter_predict(monkeypatch, m)
    if context_from == "fit":
        m.fit(series=context, exog=context_exog)
        predict_kwargs = {}
    else:
        predict_kwargs = {"context": context, "context_exog": context_exog}

    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        predictions = m.predict(steps=3, check_inputs=check_inputs, **predict_kwargs)

    assert len(calls) == 1
    assert calls[0]["context_exog"] == {"s1": None, "s2": None}
    assert calls[0]["exog"] == {"s1": None, "s2": None}
    assert _count_past_only_warnings(record) == (1 if check_inputs else 0)
    if check_inputs:
        messages = [str(w.message) for w in record]
        assert any(
            "of series {'s1': ['a', 'b'], 's2': ['a']}. They are ignored:" in msg
            for msg in messages
        )
    if context_from == "fit":
        assert list(m.context_exog_["s1"].columns) == ["a", "b"]
        assert list(m.context_exog_["s2"].columns) == ["a"]
    assert predictions.shape == (6, 2)


def test_predict_groups_series_after_dropping_past_only_exog(monkeypatch):
    """
    Test that, for an adapter with supports_past_only_covariates=False and
    supports_heterogeneous_covariates=False (TabICL), the historical columns
    without future values are removed before grouping the series by exog
    columns: the series whose only exog column is past-only is forecast in
    the same call as the series without exog, and no call receives a
    past-only column.
    """
    context, context_exog, exog = _make_heterogeneous_inputs()
    m = FoundationModel("soda-inria/tabicl")
    calls = _stub_adapter_predict(monkeypatch, m)
    m.fit(series=context, exog=context_exog)

    warn_msg = re.escape(
        "of series {'full': ['p'], 'past': ['p'], 'full2': ['p']}. "
        "They are ignored:"
    )
    with pytest.warns(MissingExogWarning, match=warn_msg):
        predictions = m.predict(steps=3, exog=exog)

    assert [list(call["context"]) for call in calls] == [
        ["full", "full2"], ["none", "past"]
    ]
    assert [list(df.columns) for df in calls[0]["context_exog"].values()] == [
        ["k"], ["k"]
    ]
    assert calls[1]["context_exog"] == {"none": None, "past": None}
    assert [list(df.columns) for df in calls[0]["exog"].values()] == [["k"], ["k"]]
    assert calls[1]["exog"] == {"none": None, "past": None}
    assert list(predictions["level"].unique()) == ["full", "none", "past", "full2"]
    assert predictions.shape == (12, 2)


# Tests predict with columns declared in past_only_exog
# ==============================================================================
@pytest.mark.parametrize(
    "check_inputs",
    [True, False],
    ids=lambda check_inputs: f"check_inputs: {check_inputs}",
)
@pytest.mark.parametrize(
    "model_id, expected_columns",
    [
        ("autogluon/chronos-2-small", ["p", "k"]),
        ("amazon/chronos-3-tiny", ["p", "k"]),
        ("google/timesfm-3.0-pytorch", ["p", "k"]),
        ("taharnbl/TS-ICL", ["p", "k"]),
        ("mistralai/Timestral-28M", ["p", "k"]),
        ("NX-AI/TiRex-2", ["p", "k"]),
        ("yhatlabs/ChakraTS-OS-10M", ["p", "k"]),
        ("ContinuousIntelligence/ci-proto", ["p", "k"]),
        ("soda-inria/tabicl", ["k"]),
        ("priorlabs/tabpfn-ts", ["k"]),
        ("theforecastingcompany/t0-alpha", ["k"]),
        ("Synthefy/Nori", ["k"]),
        ("h2oai/timeh2o-v1", ["k"]),
        ("google/timesfm-2.5-200m-pytorch", None),
        ("Salesforce/moirai-2.0-R-small", None),
    ],
    ids=lambda value: f"{value}",
)
def test_predict_drops_future_values_of_columns_declared_in_past_only_exog(
    monkeypatch, model_id, expected_columns, check_inputs
):
    """
    Test that the future values of a column declared in `past_only_exog`
    ('p') never reach the adapter, with any `check_inputs` and without a
    warning, so that a single exog with every column can be passed: adapters
    with supports_past_only_covariates=True receive 'p' only in the
    historical exog, adapters with supports_past_only_covariates=False do
    not receive it at all, and adapters with allow_exog=False receive no
    exog. The exog of the user is not modified.
    """
    context = {"s1": pd.Series(_p, index=_HETERO_INDEX, name="s1")}
    context_exog = {
        "s1": pd.DataFrame({"p": _p * 2, "k": _p * 3}, index=_HETERO_INDEX)
    }
    exog = {
        "s1": pd.DataFrame(
            {"p": [np.nan, np.nan, np.nan], "k": np.arange(3, dtype=float)},
            index=_HETERO_FUTURE_INDEX,
        )
    }
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=IgnoredArgumentWarning)
        m = FoundationModel(model_id, past_only_exog="p")
    calls = _stub_adapter_predict(monkeypatch, m)

    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        predictions = m.predict(
            steps        = 3,
            context      = context,
            context_exog = context_exog,
            exog         = exog,
            check_inputs = check_inputs,
        )

    assert len(calls) == 1
    if expected_columns is None:
        assert calls[0]["context_exog"] is None
        assert calls[0]["exog"] is None
    else:
        assert list(calls[0]["context_exog"]["s1"].columns) == expected_columns
        assert list(calls[0]["exog"]["s1"].columns) == ["k"]
        np.testing.assert_array_almost_equal(
            calls[0]["exog"]["s1"]["k"].to_numpy(), np.arange(3, dtype=float)
        )
        assert len(record) == 0
    assert _count_past_only_warnings(record) == 0
    assert list(exog["s1"].columns) == ["p", "k"]
    assert predictions.shape == (3, 2)


def test_predict_no_future_exog_for_series_with_every_column_in_past_only_exog(
    monkeypatch
):
    """
    Test that a series whose future exog only has columns declared in
    `past_only_exog` is forecast without future exog, while the other series
    keep their undeclared columns, and that the historical exog of every
    series keeps the declared columns as past-only covariates.
    """
    context = {
        "s1": pd.Series(_p, index=_HETERO_INDEX, name="s1"),
        "s2": pd.Series(_p * 2, index=_HETERO_INDEX, name="s2"),
    }
    context_exog = {
        "s1": pd.DataFrame({"p": _p, "q": _p * 2}, index=_HETERO_INDEX),
        "s2": pd.DataFrame({"p": _p * 3, "k": _p * 4}, index=_HETERO_INDEX),
    }
    future = np.arange(3, dtype=float)
    exog = {
        "s1": pd.DataFrame({"p": future, "q": future}, index=_HETERO_FUTURE_INDEX),
        "s2": pd.DataFrame({"p": future, "k": future}, index=_HETERO_FUTURE_INDEX),
    }
    m = FoundationModel("NX-AI/TiRex-2", past_only_exog=["p", "q"])
    calls = _stub_adapter_predict(monkeypatch, m)
    m.fit(series=context, exog=context_exog)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        predictions = m.predict(steps=3, exog=exog)

    assert len(calls) == 1
    assert calls[0]["exog"]["s1"] is None
    assert list(calls[0]["exog"]["s2"].columns) == ["k"]
    assert list(calls[0]["context_exog"]["s1"].columns) == ["p", "q"]
    assert list(calls[0]["context_exog"]["s2"].columns) == ["p", "k"]
    assert predictions.shape == (6, 2)


@pytest.mark.parametrize(
    "use_context_exog, unknown_names, available_names",
    [(True, ["typo"], ["k", "p"]), (False, ["p", "typo"], [])],
    ids=["context_exog_without_the_name", "no_context_exog"],
)
def test_predict_ValueError_when_past_only_exog_not_in_context_exog(
    monkeypatch, use_context_exog, unknown_names, available_names
):
    """
    Test that predict with `context` raises ValueError when a name declared
    in `past_only_exog` is not a column of `context_exog`, also when no
    `context_exog` is passed, before calling the adapter.
    """
    context = {"s1": pd.Series(_p, index=_HETERO_INDEX, name="s1")}
    context_exog = (
        {"s1": pd.DataFrame({"p": _p * 2, "k": _p * 3}, index=_HETERO_INDEX)}
        if use_context_exog else None
    )
    m = FoundationModel("autogluon/chronos-2-small", past_only_exog=["p", "typo"])
    calls = _stub_adapter_predict(monkeypatch, m)

    err_msg = re.escape(
        f"`past_only_exog` contains names that are not in the historical "
        f"exog of any series: {unknown_names}. Available exog columns: "
        f"{available_names}."
    )
    with pytest.raises(ValueError, match=err_msg):
        m.predict(steps=3, context=context, context_exog=context_exog)

    assert len(calls) == 0


def test_predict_past_only_exog_names_searched_in_every_series_of_context(
    monkeypatch
):
    """
    Test that a name declared in `past_only_exog` is searched in the
    historical exog of every series of `context`, not only of the requested
    `levels` (predicting a level without that column does not raise), and
    that the names are not checked with check_inputs=False.
    """
    context = {
        "s1": pd.Series(_p, index=_HETERO_INDEX, name="s1"),
        "s2": pd.Series(_p * 2, index=_HETERO_INDEX, name="s2"),
    }
    context_exog = {
        "s1": pd.DataFrame({"k": _p}, index=_HETERO_INDEX),
        "s2": pd.DataFrame({"p": _p * 2, "k": _p * 3}, index=_HETERO_INDEX),
    }
    exog = {
        "s1": pd.DataFrame({"k": np.arange(3, dtype=float)}, index=_HETERO_FUTURE_INDEX)
    }
    m = FoundationModel("autogluon/chronos-2-small", past_only_exog="p")
    calls = _stub_adapter_predict(monkeypatch, m)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        predictions = m.predict(
            steps=3, levels=["s1"], context=context, context_exog=context_exog,
            exog=exog,
        )

    assert list(predictions["level"].unique()) == ["s1"]
    assert list(calls[0]["context_exog"]["s1"].columns) == ["k"]

    m.set_params(past_only_exog="typo")
    predictions = m.predict(
        steps=3, levels=["s1"], context=context, context_exog=context_exog,
        exog=exog, check_inputs=False,
    )
    assert predictions.shape == (3, 2)


def test_predict_output_when_model_has_no_past_only_exog_attribute():
    """
    Test that a model without the instance attribute `past_only_exog`, as a
    model saved with a version that did not have it, predicts as a model
    with nothing declared.
    """
    m = FoundationModel("autogluon/chronos-2-small", model=FakePipeline())
    del m.__dict__["past_only_exog"]
    m.fit(series=y)
    expected = (
        FoundationModel("autogluon/chronos-2-small", model=FakePipeline())
        .fit(series=y)
        .predict(steps=3)
    )

    assert m.past_only_exog is None
    assert m.get_params()["past_only_exog"] is None
    pd.testing.assert_frame_equal(m.predict(steps=3), expected)


# Tests predict: series without observed values in their context
# ==============================================================================
_NO_OBS_INDEX = pd.date_range("2024-01-01", periods=8, freq="D")
_NO_OBS_FUTURE_INDEX = pd.date_range("2024-01-09", periods=2, freq="D")
_NO_OBS_PATHS = ["fit", "context", "check_inputs_False"]


def _make_inputs_without_observations(series_names, names_without_obs):
    """
    Daily series of 8 observations with one exog column and its future
    values. The last 4 observations of the series in `names_without_obs`
    are NaN, so with `context_length=4` their context has no observed value.
    """
    values = np.arange(8, dtype=float)
    values_without_obs = values.copy()
    values_without_obs[4:] = np.nan
    series = {
        series_name: pd.Series(
            values_without_obs if series_name in names_without_obs else values,
            index=_NO_OBS_INDEX,
            name=series_name,
        )
        for series_name in series_names
    }
    series_exog = {
        series_name: pd.DataFrame({"a": values}, index=_NO_OBS_INDEX)
        for series_name in series_names
    }
    exog = {
        series_name: pd.DataFrame({"a": [8.0, 9.0]}, index=_NO_OBS_FUTURE_INDEX)
        for series_name in series_names
    }

    return series, series_exog, exog


def _predict_by_path(model, path, series, series_exog, exog, **kwargs):
    """
    Predict through one of the three entry paths: the context stored in
    `fit` ('fit'), the `context` argument ('context'), and the `context`
    argument without input checks ('check_inputs_False'), where the caller
    trims the context to `context_length` as backtesting does.
    """
    if path == "fit":
        model.fit(series=series, exog=series_exog)
        return model.predict(exog=exog, **kwargs)
    if path == "context":
        return model.predict(
            context=series, context_exog=series_exog, exog=exog, **kwargs
        )
    n = model.context_length

    return model.predict(
        context      = {name: values.iloc[-n:] for name, values in series.items()},
        context_exog = {name: df.iloc[-n:] for name, df in series_exog.items()},
        exog         = exog,
        check_inputs = False,
        **kwargs,
    )


def _no_observations_warnings(record):
    """
    Warnings about series without observed values in their context in a list
    of recorded warnings.
    """
    return [
        w for w in record
        if "have no observed values in their context" in str(w.message)
    ]


@pytest.mark.parametrize(
    "quantiles",
    [None, [0.1, 0.5, 0.9]],
    ids=lambda quantiles: f"quantiles: {quantiles}",
)
@pytest.mark.parametrize("path", _NO_OBS_PATHS, ids=lambda path: f"path: {path}")
def test_predict_output_NaN_and_MissingValuesWarning_when_context_has_no_observations(
    monkeypatch, path, quantiles
):
    """
    Test that, on the three entry paths, a series whose context has no
    observed value is not sent to the adapter (nor its exog), its rows are
    returned in their position with NaN in every prediction column, and one
    MissingValuesWarning that points to the caller names it.
    """
    series, series_exog, exog = _make_inputs_without_observations(
        series_names=["s1", "s2", "s3"], names_without_obs=["s2"]
    )
    m = FoundationModel("autogluon/chronos-2-small", context_length=4)
    calls = _stub_adapter_predict(monkeypatch, m)

    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        predictions = _predict_by_path(
            m, path, series, series_exog, exog, steps=2, quantiles=quantiles
        )

    record = _no_observations_warnings(record)
    assert len(record) == 1
    assert issubclass(record[0].category, MissingValuesWarning)
    assert str(record[0].message).startswith(
        "Series ['s2'] have no observed values in their context: the "
        "observations used as context (the last `context_length`=4 at most) "
        "are all NaN. They are not sent to the model and their predictions "
        "are NaN. Use a larger `context_length`, impute them or exclude them "
        "with `levels`."
    )
    assert record[0].filename == __file__
    assert len(calls) == 1
    for argument in ["context", "context_exog", "exog"]:
        assert list(calls[0][argument]) == ["s1", "s3"]
    columns = ["pred"] if quantiles is None else ["q_0.1", "q_0.5", "q_0.9"]
    expected = pd.DataFrame(
        {
            "level": ["s1", "s2", "s3"] * 2,
            **{col: [0.0, np.nan, 0.0] * 2 for col in columns},
        },
        index=_NO_OBS_FUTURE_INDEX.repeat(3),
    )
    pd.testing.assert_frame_equal(predictions, expected)


@pytest.mark.parametrize(
    "series_names",
    [["s1"], ["s1", "s2"]],
    ids=lambda series_names: f"series: {series_names}",
)
@pytest.mark.parametrize("path", _NO_OBS_PATHS, ids=lambda path: f"path: {path}")
def test_predict_ValueError_when_no_series_has_observations_in_context(
    monkeypatch, path, series_names
):
    """
    Test that predict raises a ValueError, without calling the adapter, when
    the context of every series to predict (one or several) has no observed
    value.
    """
    series, series_exog, exog = _make_inputs_without_observations(
        series_names=series_names, names_without_obs=series_names
    )
    m = FoundationModel("autogluon/chronos-2-small", context_length=4)
    calls = _stub_adapter_predict(monkeypatch, m)

    err_msg = re.escape(
        "None of the series to predict has observed values in its context: "
        "the observations used as context (the last `context_length`=4 at "
        "most) are all NaN. Use a larger `context_length` or impute the series."
    )
    with pytest.raises(ValueError, match=err_msg):
        _predict_by_path(m, path, series, series_exog, exog, steps=2)

    assert calls == []


def test_predict_levels_when_context_has_no_observations(monkeypatch):
    """
    Test that a series without observed values in its context does not warn
    when `levels` excludes it, keeps its position among the requested levels
    when it is included, and raises a ValueError when it is the only
    requested level.
    """
    series, series_exog, exog = _make_inputs_without_observations(
        series_names=["s1", "s2", "s3"], names_without_obs=["s2"]
    )
    m = FoundationModel("autogluon/chronos-2-small", context_length=4)
    calls = _stub_adapter_predict(monkeypatch, m)
    m.fit(series=series, exog=series_exog)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        predictions = m.predict(steps=2, levels=["s3", "s1"], exog=exog)

    assert predictions["level"].tolist() == ["s3", "s1"] * 2
    assert predictions["pred"].notna().all()

    warn_msg = re.escape("Series ['s2'] have no observed values in their context")
    with pytest.warns(MissingValuesWarning, match=warn_msg):
        predictions = m.predict(steps=2, levels=["s3", "s2"], exog=exog)

    assert list(calls[-1]["context"]) == ["s3"]
    assert predictions["level"].tolist() == ["s3", "s2"] * 2
    assert predictions["pred"].isna().tolist() == [False, True] * 2

    n_calls = len(calls)
    err_msg = re.escape("None of the series to predict has observed values")
    with pytest.raises(ValueError, match=err_msg):
        m.predict(steps=2, levels="s2", exog=exog)

    assert len(calls) == n_calls


def test_predict_does_not_check_exog_of_series_without_observations(monkeypatch):
    """
    Test that the future exog of a series without observed values in its
    context is neither aligned nor validated: a column with no history and
    missing timestamps, which raise an error and a warning in a series that
    is predicted, are not reported.
    """
    series, series_exog, exog = _make_inputs_without_observations(
        series_names=["s1", "s2"], names_without_obs=["s2"]
    )
    exog["s2"] = pd.DataFrame(
        {"no_history": [1.0]}, index=_NO_OBS_FUTURE_INDEX[:1]
    )
    m = FoundationModel("autogluon/chronos-2-small", context_length=4)
    calls = _stub_adapter_predict(monkeypatch, m)
    m.fit(series=series, exog=series_exog)

    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        predictions = m.predict(steps=2, exog=exog)

    assert len(record) == 1
    assert len(_no_observations_warnings(record)) == 1
    assert list(calls[0]["exog"]) == ["s1"]
    assert predictions["pred"].isna().tolist() == [False, True] * 2


def test_predict_series_without_observations_are_left_out_before_NaN_check(
    monkeypatch
):
    """
    Test that, when the adapter declares supports_nan_in_series=False, a
    series without observed values in its context is left out with its
    warning instead of raising the ValueError of the NaN check, which still
    applies to the series that are sent to the adapter.
    """
    series, _, _ = _make_inputs_without_observations(
        series_names=["s1", "s2"], names_without_obs=["s2"]
    )
    m = FoundationModel("autogluon/chronos-2-small", context_length=4)
    monkeypatch.setattr(m.adapter, "supports_nan_in_series", False)
    calls = _stub_adapter_predict(monkeypatch, m)

    warn_msg = re.escape("Series ['s2'] have no observed values in their context")
    with pytest.warns(MissingValuesWarning, match=warn_msg):
        predictions = m.predict(steps=2, context=series)

    assert list(calls[0]["context"]) == ["s1"]
    assert predictions["pred"].isna().tolist() == [False, True] * 2

    series["s1"] = series["s1"].copy()
    series["s1"].iloc[-1] = np.nan
    err_msg = re.escape("Series with NaN: ['s1'].")
    with pytest.warns(MissingValuesWarning, match=warn_msg):
        with pytest.raises(ValueError, match=err_msg):
            m.predict(steps=2, context=series)

    assert len(calls) == 1


def test_predict_MissingValuesWarning_lists_first_series_without_observations(
    monkeypatch
):
    """
    Test that the warning lists the first 5 series without observed values
    in their context and the number of the remaining ones.
    """
    series_names = [f"s{i}" for i in range(8)]
    series, series_exog, exog = _make_inputs_without_observations(
        series_names=series_names, names_without_obs=series_names[1:]
    )
    m = FoundationModel("autogluon/chronos-2-small", context_length=4)
    _stub_adapter_predict(monkeypatch, m)

    warn_msg = re.escape(
        "Series ['s1', 's2', 's3', 's4', 's5'] and 2 more have no observed "
        "values in their context"
    )
    with pytest.warns(MissingValuesWarning, match=warn_msg):
        predictions = m.predict(steps=2, context=series)

    assert predictions["pred"].isna().tolist() == ([False] + [True] * 7) * 2


@pytest.mark.parametrize(
    "model_id, fake_model, max_series_per_call, expected_calls",
    [
        ("theforecastingcompany/t0-alpha", FakeT0Forecaster, None, [["s1", "s3"]]),
        ("mistralai/Timestral-28M", FakeTimestralForecaster, 1, [["s1"], ["s3"]]),
    ],
    ids=lambda value: f"{value}",
)
def test_predict_pads_and_chunks_only_series_with_observations(
    monkeypatch, model_id, fake_model, max_series_per_call, expected_calls
):
    """
    Test that a series without observed values in its context does not take
    part in the left-padding of the context (T0) nor in the chunks of
    max_series_per_call series (Timestral): the backend only receives the
    other series, and their predictions are not NaN.
    """
    series, series_exog, exog = _make_inputs_without_observations(
        series_names=["s1", "s2", "s3"], names_without_obs=["s2"]
    )
    m = FoundationModel(model_id, model=fake_model(), context_length=4)
    if max_series_per_call is not None:
        monkeypatch.setattr(m.adapter, "max_series_per_call", max_series_per_call)
    calls = _record_adapter_predict(monkeypatch, m)
    m.fit(series=series, exog=series_exog)

    warn_msg = re.escape("Series ['s2'] have no observed values in their context")
    with pytest.warns(MissingValuesWarning, match=warn_msg):
        predictions = m.predict(steps=2, exog=exog)

    assert [list(call["context"]) for call in calls] == expected_calls
    assert predictions["level"].tolist() == ["s1", "s2", "s3"] * 2
    assert predictions["pred"].isna().tolist() == [False, True, False] * 2


# Tests predict: boolean exog columns with missing values
# ==============================================================================
def _make_inputs_with_bool_exog():
    """
    Two daily series of 8 observations with a float and a bool exog column,
    and their future values for 2 steps.
    """
    values = np.arange(8, dtype=float)
    promo = np.array([True, False, True, True, False, True, False, True])
    series = {
        series_name: pd.Series(values, index=_NO_OBS_INDEX, name=series_name)
        for series_name in ["s1", "s2"]
    }
    series_exog = {
        series_name: pd.DataFrame({"a": values, "promo": promo}, index=_NO_OBS_INDEX)
        for series_name in ["s1", "s2"]
    }
    exog = {
        series_name: pd.DataFrame(
            {"a": [8.0, 9.0], "promo": [True, False]}, index=_NO_OBS_FUTURE_INDEX
        )
        for series_name in ["s1", "s2"]
    }

    return series, series_exog, exog


@pytest.mark.parametrize("path", _NO_OBS_PATHS, ids=lambda path: f"path: {path}")
def test_predict_bool_exog_with_missing_timestamps_reaches_adapter_as_float(
    monkeypatch, path
):
    """
    Test that a bool exog column with a timestamp missing from the context
    window and another missing from the forecast horizon, which the reindex
    turns into object columns, reaches the adapter as float64 with NaN in
    the missing rows, on the three entry paths. The bool column of a series
    without missing timestamps keeps its dtype, and the exog passed by the
    user and the exog stored in `fit` are not modified.
    """
    series, series_exog, exog = _make_inputs_with_bool_exog()
    series_exog["s1"] = series_exog["s1"].drop(_NO_OBS_INDEX[5])
    exog["s1"] = exog["s1"].iloc[:1]
    m = FoundationModel("autogluon/chronos-2-small", context_length=4)
    calls = _stub_adapter_predict(monkeypatch, m)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", MissingValuesWarning)
        _predict_by_path(m, path, series, series_exog, exog, steps=2)

    assert len(calls) == 1
    pd.testing.assert_frame_equal(
        calls[0]["context_exog"]["s1"],
        pd.DataFrame(
            {"a": [4.0, np.nan, 6.0, 7.0], "promo": [0.0, np.nan, 0.0, 1.0]},
            index=_NO_OBS_INDEX[4:],
        ),
    )
    pd.testing.assert_frame_equal(
        calls[0]["exog"]["s1"],
        pd.DataFrame(
            {"a": [8.0, np.nan], "promo": [1.0, np.nan]}, index=_NO_OBS_FUTURE_INDEX
        ),
    )
    pd.testing.assert_frame_equal(
        calls[0]["context_exog"]["s2"], series_exog["s2"].iloc[4:]
    )
    pd.testing.assert_frame_equal(calls[0]["exog"]["s2"], exog["s2"])
    assert series_exog["s1"]["promo"].dtype == bool
    assert exog["s1"]["promo"].dtype == bool
    if path == "fit":
        assert m.context_exog_["s1"]["promo"].dtype == object


@pytest.mark.parametrize("path", ["fit", "context"], ids=lambda path: f"path: {path}")
def test_predict_bool_exog_with_missing_timestamp_before_context_window(
    monkeypatch, path
):
    """
    Test that a bool exog column with a timestamp missing before the context
    window, which is an object column in the whole history although the
    window has no missing value, reaches the adapter as float64, in the
    history and in the future of the series.
    """
    series, series_exog, exog = _make_inputs_with_bool_exog()
    series_exog["s1"] = series_exog["s1"].drop(_NO_OBS_INDEX[1])
    m = FoundationModel("autogluon/chronos-2-small", context_length=4)
    calls = _stub_adapter_predict(monkeypatch, m)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", MissingValuesWarning)
        _predict_by_path(m, path, series, series_exog, exog, steps=2)

    pd.testing.assert_frame_equal(
        calls[0]["context_exog"]["s1"],
        pd.DataFrame(
            {"a": [4.0, 5.0, 6.0, 7.0], "promo": [0.0, 1.0, 0.0, 1.0]},
            index=_NO_OBS_INDEX[4:],
        ),
    )
    pd.testing.assert_frame_equal(
        calls[0]["exog"]["s1"], exog["s1"].astype({"promo": float})
    )
    assert exog["s1"]["promo"].dtype == bool


def test_predict_object_exog_cast_to_float_only_when_it_holds_booleans(monkeypatch):
    """
    Test that an object exog column passed by the user reaches the adapter
    as float64 when it holds booleans and missing values, and unchanged when
    it holds text.
    """
    series, series_exog, exog = _make_inputs_with_bool_exog()
    for name in ["s1", "s2"]:
        series_exog[name] = series_exog[name].assign(
            promo=pd.Series(
                [True, None, True, True, False, None, False, True],
                index=_NO_OBS_INDEX, dtype=object,
            ),
            text=pd.Series(list("abababab"), index=_NO_OBS_INDEX, dtype=object),
        )
        exog[name] = exog[name].assign(
            promo=pd.Series([None, False], index=_NO_OBS_FUTURE_INDEX, dtype=object),
            text=pd.Series(["a", "b"], index=_NO_OBS_FUTURE_INDEX, dtype=object),
        )
    m = FoundationModel("autogluon/chronos-2-small", context_length=4)
    calls = _stub_adapter_predict(monkeypatch, m)

    m.predict(steps=2, context=series, context_exog=series_exog, exog=exog)

    for name in ["s1", "s2"]:
        pd.testing.assert_frame_equal(
            calls[0]["context_exog"][name],
            pd.DataFrame(
                {
                    "a": [4.0, 5.0, 6.0, 7.0],
                    "promo": [0.0, np.nan, 0.0, 1.0],
                    "text": pd.Series(list("abab"), dtype=object),
                }
            ).set_axis(_NO_OBS_INDEX[4:]),
        )
        pd.testing.assert_frame_equal(
            calls[0]["exog"][name],
            pd.DataFrame(
                {
                    "a": [8.0, 9.0],
                    "promo": [np.nan, 0.0],
                    "text": pd.Series(["a", "b"], dtype=object),
                }
            ).set_axis(_NO_OBS_FUTURE_INDEX),
        )
        assert series_exog[name]["promo"].dtype == object
        assert exog[name]["promo"].dtype == object


# Tests predict: exog columns numeric in the history or in the future only
# ==============================================================================
@pytest.mark.parametrize(
    "text_part, dtypes",
    [("history", "('object', 'float64')"), ("future", "('float64', 'object')")],
    ids=lambda value: f"{value}",
)
@pytest.mark.parametrize("path", _NO_OBS_PATHS, ids=lambda path: f"path: {path}")
def test_predict_ValueError_when_exog_column_is_numeric_in_only_one_part(
    monkeypatch, path, text_part, dtypes
):
    """
    Test that predict raises a ValueError, before the adapter is called,
    when an exog column is text in the historical exog and numeric in the
    future `exog` of a series, or the other way round, on the paths that
    check the inputs. With `check_inputs=False` nothing is checked and the
    adapter is called.
    """
    series, series_exog, exog = _make_inputs_without_observations(
        series_names=["s1", "s2"], names_without_obs=[]
    )
    text_exog = series_exog if text_part == "history" else exog
    for name in ["s1", "s2"]:
        text_exog[name] = text_exog[name].astype({"a": str}).astype({"a": object})
    m = FoundationModel("autogluon/chronos-2-small", context_length=4)
    calls = _stub_adapter_predict(monkeypatch, m)

    if path == "check_inputs_False":
        predictions = _predict_by_path(m, path, series, series_exog, exog, steps=2)
        assert len(calls) == 1
        assert predictions.shape == (4, 2)
    else:
        err_msg = re.escape(
            f"`exog` columns must be numeric (or boolean) both in the "
            f"historical exog and in the future `exog` of a series, or in "
            f"neither. Columns with (historical dtype, future dtype) per "
            f"series: {{'s1': {{'a': {dtypes}}}, 's2': {{'a': {dtypes}}}}}."
        )
        with pytest.raises(ValueError, match=err_msg):
            _predict_by_path(m, path, series, series_exog, exog, steps=2)
        assert calls == []


# Tests predict: point forecast with quantiles (include_point)
# ==============================================================================
@pytest.mark.parametrize(
    "quantiles",
    [[], ()],
    ids=["list", "tuple"],
)
def test_predict_ValueError_when_quantiles_is_empty(quantiles):
    """
    Test predict raises ValueError when `quantiles` holds no level.
    """
    m = FoundationModel("autogluon/chronos-2-small", model=FakePipeline())
    m.fit(series=y)
    err_msg = re.escape("`quantiles` must contain at least one quantile level.")
    with pytest.raises(ValueError, match=err_msg):
        m.predict(steps=3, quantiles=quantiles)


@pytest.mark.parametrize(
    "quantiles, expected_levels, expected_columns",
    [
        ([0.9, 0.1], [0.9, 0.5, 0.1], ["level", "pred", "q_0.9", "q_0.1"]),
        ((0.1, 0.9), [0.1, 0.5, 0.9], ["level", "pred", "q_0.1", "q_0.9"]),
        (
            [0.1, 0.5, 0.9],
            [0.1, 0.5, 0.9],
            ["level", "pred", "q_0.1", "q_0.5", "q_0.9"],
        ),
        ([0.5], [0.5], ["level", "pred", "q_0.5"]),
    ],
    ids=["unsorted_without_median", "tuple", "with_median", "only_median"],
)
def test_predict_include_point_output_when_point_forecast_source_is_median_quantile(
    quantiles, expected_levels, expected_columns
):
    """
    Test that, for an adapter whose point forecast is its 0.5 quantile
    (Chronos), `include_point=True` adds 0.5 to the levels sent to the backend
    when it is missing, returns it as `pred` and not as a quantile column, and
    returns the requested quantiles in the requested order.
    """
    pipeline = FakePipeline()
    m = FoundationModel("autogluon/chronos-2-small", model=pipeline)
    m.fit(series=y)
    result = m.predict(steps=3, quantiles=quantiles, include_point=True)

    assert list(pipeline.last_quantile_levels) == expected_levels
    assert list(result.columns) == expected_columns
    pd.testing.assert_series_equal(result["pred"], m.predict(steps=3)["pred"])
    for q in quantiles:
        np.testing.assert_array_equal(result[f"q_{q}"].to_numpy(), [q] * 3)


@pytest.mark.parametrize(
    "quantiles, expected_levels, expected_columns",
    [
        ([0, 0.5, 1], [0.0, 0.5, 1.0], ["level", "q_0", "q_0.5", "q_1"]),
        (
            [np.float32(0.1), np.float32(0.5), np.float32(0.9)],
            [0.1, 0.5, 0.9],
            ["level", "q_0.10000000149011612", "q_0.5", "q_0.8999999761581421"],
        ),
    ],
    ids=["int", "numpy_float32"],
)
def test_predict_forwards_quantiles_as_float_to_adapter(
    quantiles, expected_levels, expected_columns
):
    """
    Test that predict sends the quantile levels to the backend as Python
    `float` (a numpy scalar through its decimal value) and names the output
    columns after the levels as given.
    """
    pipeline = FakePipeline()
    m = FoundationModel("autogluon/chronos-2-small", model=pipeline)
    m.fit(series=y)
    result = m.predict(steps=3, quantiles=quantiles)

    assert list(pipeline.last_quantile_levels) == expected_levels
    assert all(type(q) is float for q in pipeline.last_quantile_levels)
    assert list(result.columns) == expected_columns


def test_predict_output_when_quantiles_are_numpy_float32_and_adapter_has_fixed_levels():
    """
    Test that levels given as `numpy.float32` are accepted by an adapter with
    a fixed set of levels (TimesFM 2.5), whose check has a tolerance of 1e-9
    that `float(numpy.float32(0.1))` would exceed, and that the predictions
    are those of the same levels given as Python `float`.
    """
    m = FoundationModel(
        "google/timesfm-2.5-200m-pytorch", model=FakeTimesFM25Model()
    )
    m.fit(series=y)
    result = m.predict(
        steps=3, quantiles=[np.float32(0.1), np.float32(0.5), np.float32(0.9)]
    )
    expected = m.predict(steps=3, quantiles=[0.1, 0.5, 0.9])

    np.testing.assert_array_equal(
        result.drop(columns="level").to_numpy(),
        expected.drop(columns="level").to_numpy(),
    )
    assert list(result.columns) == [
        "level", "q_0.10000000149011612", "q_0.5", "q_0.8999999761581421"
    ]


def test_predict_include_point_ignored_when_quantiles_is_None():
    """
    Test that `include_point=True` without quantiles returns the same output
    as the point forecast.
    """
    m = FoundationModel("soda-inria/tabicl", model=FakeTabICLForecaster())
    m.fit(series=y)
    result = m.predict(steps=3, include_point=True)

    pd.testing.assert_frame_equal(result, m.predict(steps=3))


@pytest.mark.parametrize(
    "include_point, expected_columns",
    [(False, ["level", "q_0.1", "q_0.9"]), (True, ["level", "pred", "q_0.1", "q_0.9"])],
    ids=lambda v: f"{v}",
)
def test_predict_include_point_output_when_point_forecast_source_is_same_call(
    include_point, expected_columns
):
    """
    Test that, for an adapter whose backend returns the point forecast with
    the quantiles (TabICL, point forecast 0.0 with `point_estimate='mean'`),
    the point forecast is returned as `pred` only with `include_point=True`,
    and the backend receives only the requested levels.
    """
    fake = FakeTabICLForecaster()
    m = FoundationModel("soda-inria/tabicl", model=fake)
    m.fit(series=y)
    result = m.predict(steps=3, quantiles=[0.1, 0.9], include_point=include_point)

    assert fake.last_quantiles == [0.1, 0.9]
    assert list(result.columns) == expected_columns
    if include_point:
        np.testing.assert_array_equal(result["pred"].to_numpy(), [0.0] * 3)
    np.testing.assert_array_equal(result["q_0.1"].to_numpy(), [0.1] * 3)
    np.testing.assert_array_equal(result["q_0.9"].to_numpy(), [0.9] * 3)


def test_predict_include_point_output_when_point_forecast_source_is_extra_call():
    """
    Test that, for an adapter whose backend returns either the point forecast
    or the quantiles in one call (Nori), `include_point=True` calls the
    backend a second time for the point forecast, whose value is that of
    `predict` (the mean, not the 0.5 quantile). The warning that the adapter
    issues in both calls (non-DatetimeIndex series) is shown once.
    """
    fake = FakeNoriRegressor()
    m = FoundationModel("Synthefy/Nori", model=fake)
    y_range = y.reset_index(drop=True)
    m.fit(series=y_range)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = m.predict(steps=3, quantiles=[0.1, 0.9], include_point=True)

    assert fake.calls == [("quantiles", [0.1, 0.9]), ("mean", None)]
    n_index_warnings = sum(
        "non-DatetimeIndex" in str(warning.message) for warning in caught
    )
    assert n_index_warnings == 1
    assert list(result.columns) == ["level", "pred", "q_0.1", "q_0.9"]
    np.testing.assert_array_almost_equal(
        result["pred"].to_numpy(), [y_range.mean()] * 3
    )
    np.testing.assert_array_equal(result["q_0.1"].to_numpy(), [0.1] * 3)
    np.testing.assert_array_equal(result["q_0.9"].to_numpy(), [0.9] * 3)


@pytest.mark.parametrize(
    "model_id, backend_kwargs, max_series_per_call",
    [
        ("autogluon/chronos-2-small", {"model": FakePipeline()}, None),
        ("soda-inria/tabicl", {"model": FakeTabICLForecaster()}, None),
        ("Synthefy/Nori", {"model": FakeNoriRegressor()}, None),
        ("mistralai/Timestral-28M", {"model": FakeTimestralForecaster()}, 1),
    ],
    ids=[
        "median_quantile", "same_call", "extra_call",
        "median_quantile_equal_length_chunks",
    ],
)
def test_predict_include_point_output_when_multiseries_with_levels_and_series_without_observations(
    model_id, backend_kwargs, max_series_per_call
):
    """
    Test that, with several series of different lengths, a `levels` filter
    in another order, a series without observed values in its context and,
    for Timestral (which left-pads the context), one series per call, `pred` with
    `include_point=True` is the output of `predict` (NaN for the series
    without observations) and the quantile columns are those of `predict`
    with the same `quantiles`.
    """
    idx = pd.date_range("2020-01-01", periods=30, freq="D")
    series = {
        "s1": pd.Series(np.arange(30, dtype=float), index=idx),
        "s2": pd.Series(np.r_[np.arange(25.0), np.full(5, np.nan)], index=idx),
        "s3": pd.Series([2.0, 4.0, 6.0], index=idx[27:]),
    }
    m = FoundationModel(model_id, context_length=5, **backend_kwargs)
    if max_series_per_call is not None:
        m.adapter.max_series_per_call = max_series_per_call
    m.fit(series=series)

    levels = ["s3", "s2", "s1"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", MissingValuesWarning)
        predictions = m.predict(steps=3, levels=levels)
        quantiles = m.predict(steps=3, levels=levels, quantiles=[0.9, 0.1])
        result = m.predict(
            steps=3, levels=levels, quantiles=[0.9, 0.1], include_point=True
        )

    assert list(result.columns) == ["level", "pred", "q_0.9", "q_0.1"]
    pd.testing.assert_frame_equal(result[["level", "pred"]], predictions)
    pd.testing.assert_frame_equal(result[["level", "q_0.9", "q_0.1"]], quantiles)
    assert result.loc[result["level"] == "s2", ["pred", "q_0.9", "q_0.1"]].isna().all().all()


@pytest.mark.parametrize(
    "wrong_output, shape",
    [("missing_point_column", (3, 2)), ("extra_column", (3, 4)), ("one_dimension", (3,))],
    ids=lambda v: f"{v}",
)
def test_predict_ValueError_when_adapter_output_has_wrong_shape(
    wrong_output, shape, monkeypatch
):
    """
    Test predict raises ValueError when the adapter returns an array whose
    shape is not `(steps, n_columns)`: an adapter whose backend returns the
    point forecast with the quantiles (TabICL) that omits it, one that
    returns an extra column (its columns would be read by position, with
    wrong values and no error), or a 1-D array.
    """
    m = FoundationModel("soda-inria/tabicl", model=FakeTabICLForecaster())
    m.fit(series=y)
    adapter_predict = m.adapter.predict

    def wrong_predict(**kwargs):
        predictions = adapter_predict(**kwargs)
        if wrong_output == "missing_point_column":
            return {name: array[:, 1:] for name, array in predictions.items()}
        if wrong_output == "extra_column":
            return {
                name: np.column_stack([array[:, :1], array])
                for name, array in predictions.items()
            }
        return {name: array[:, 0] for name, array in predictions.items()}

    monkeypatch.setattr(m.adapter, "predict", wrong_predict)
    err_msg = re.escape(
        f"TabICLAdapter.predict must return a 2-D array of shape (3, 3) for "
        f"series 'sales'. Got shape {shape}."
    )
    with pytest.raises(ValueError, match=err_msg):
        m.predict(steps=3, quantiles=[0.1, 0.9])
