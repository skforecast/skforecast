# Unit test TabPFNAdapter
# ==============================================================================
import re
import sys
import types
import builtins
import warnings
import pytest
import numpy as np
import pandas as pd
from skforecast.exceptions import MissingExogWarning
from skforecast.foundation._adapters import TabPFNAdapter
from skforecast.foundation._foundation_model import FoundationModel
from skforecast.exceptions import LicenseWarning
from .fixtures_adapters import (
    y, exog, y_wide, y_dict, exog_shared,
    prepare_fit_args, prepare_predict_args,
)
from .fixtures_tabpfn import FakeTabPFNTSPipeline


# ==============================================================================
# Tests TabPFNAdapter.__init__
# ==============================================================================
def test_TabPFNAdapter_init_default_params():
    """
    Test that default parameter values are set correctly and class-level
    attributes are properly initialised.
    """
    adapter = TabPFNAdapter(model_id="priorlabs/tabpfn-ts")
    assert adapter.model_id == "priorlabs/tabpfn-ts"
    assert adapter.context_length == 32768
    assert adapter.mode == "local"
    assert adapter.point_estimate == "median"
    assert adapter.tabpfn_model_config == {}
    assert adapter.temporal_features is None
    assert adapter.show_progress is False
    assert adapter._model is None
    assert adapter.context_ is None
    assert adapter.context_exog_ is None
    assert adapter.is_fitted is False
    assert TabPFNAdapter.allow_exog is True


def test_TabPFNAdapter_init_custom_params_stored():
    """
    Test that custom constructor parameters are stored correctly.
    """
    adapter = TabPFNAdapter(
        model_id="priorlabs/tabpfn-ts",
        context_length=512,
        mode="client",
        point_estimate="mean",
        tabpfn_model_config={"model_path": "my.ckpt"},
        temporal_features=[],
        show_progress=True,
    )
    assert adapter.context_length == 512
    assert adapter.mode == "client"
    assert adapter.point_estimate == "mean"
    assert adapter.tabpfn_model_config == {"model_path": "my.ckpt"}
    assert adapter.temporal_features == []
    assert adapter.show_progress is True


@pytest.mark.parametrize(
    "context_length",
    [0, -1, None, 1.5, "not_int"],
    ids=lambda cl: f"context_length={cl}"
)
def test_TabPFNAdapter_init_ValueError_when_context_length_invalid(context_length):
    """
    Test that __init__ raises ValueError for non-positive-integer
    context_length values.
    """
    with pytest.raises(ValueError, match=re.escape("`context_length` must be a positive integer")):
        TabPFNAdapter(model_id="priorlabs/tabpfn-ts", context_length=context_length)


@pytest.mark.parametrize(
    "mode",
    ["cloud", "LOCAL", None, 123],
    ids=lambda m: f"mode={m}"
)
def test_TabPFNAdapter_init_ValueError_when_mode_invalid(mode):
    """
    Test that __init__ raises ValueError for unsupported mode values.
    """
    with pytest.raises(ValueError, match=re.escape("`mode` must be 'local' or 'client'")):
        TabPFNAdapter(model_id="priorlabs/tabpfn-ts", mode=mode)


@pytest.mark.parametrize(
    "point_estimate",
    ["sum", "average", None, 123],
    ids=lambda pe: f"point_estimate={pe}"
)
def test_TabPFNAdapter_init_ValueError_when_point_estimate_invalid(point_estimate):
    """
    Test that __init__ raises ValueError for unsupported point_estimate values.
    """
    with pytest.raises(ValueError, match=re.escape("`point_estimate` must be 'mean', 'median' or 'mode'")):
        TabPFNAdapter(model_id="priorlabs/tabpfn-ts", point_estimate=point_estimate)


# ==============================================================================
# Tests TabPFNAdapter.get_params / set_params
# ==============================================================================
def test_TabPFNAdapter_get_params_returns_expected_keys_and_values():
    """
    Test that get_params returns all expected keys with the values set at
    construction, and that tabpfn_model_config returns None when empty.
    """
    adapter = TabPFNAdapter(
        model_id="priorlabs/tabpfn-ts",
        context_length=512,
        point_estimate="mean",
    )
    params = adapter.get_params()
    assert set(params.keys()) == {
        "model_id", "context_length", "mode", "point_estimate",
        "tabpfn_model_config", "temporal_features", "show_progress",
    }
    assert params["model_id"] == "priorlabs/tabpfn-ts"
    assert params["context_length"] == 512
    assert params["mode"] == "local"
    assert params["point_estimate"] == "mean"
    assert params["tabpfn_model_config"] is None   # empty dict → None
    assert params["temporal_features"] is None
    assert params["show_progress"] is False


def test_TabPFNAdapter_get_params_tabpfn_model_config_non_empty():
    """
    Test that tabpfn_model_config is returned as-is when non-empty.
    """
    adapter = TabPFNAdapter(
        model_id="priorlabs/tabpfn-ts",
        tabpfn_model_config={"device": "cpu"},
    )
    params = adapter.get_params()
    assert params["tabpfn_model_config"] == {"device": "cpu"}


@pytest.mark.parametrize(
    "params, match",
    [
        ({"context_length": 0}, "`context_length` must be a positive integer"),
        ({"context_length": -5}, "`context_length` must be a positive integer"),
        ({"mode": "cloud"}, "`mode` must be 'local' or 'client'"),
        ({"point_estimate": "sum"}, "`point_estimate` must be 'mean', 'median' or 'mode'"),
        ({"show_progress": "yes"}, "`show_progress` must be a bool"),
        ({"unknown_param": 42}, "Invalid parameter"),
    ],
    ids=[
        "context_length=0", "context_length=-5", "mode=cloud",
        "point_estimate=sum", "show_progress=yes", "unknown_param",
    ]
)
def test_TabPFNAdapter_set_params_ValueError_when_invalid(params, match):
    """
    Test that set_params raises ValueError for invalid values or unknown keys.
    """
    adapter = TabPFNAdapter(model_id="priorlabs/tabpfn-ts")
    with pytest.raises(ValueError, match=re.escape(match)):
        adapter.set_params(**params)


@pytest.mark.parametrize(
    "param, value",
    [
        ("model_id", "priorlabs/tabpfn-ts-v2"),
        ("context_length", 128),
        ("mode", "client"),
        ("point_estimate", "mean"),
        ("tabpfn_model_config", {"device": "cpu"}),
        ("temporal_features", []),
    ],
    ids=lambda x: str(x)
)
def test_TabPFNAdapter_set_params_resets_model_when_param_changes(
    param, value
):
    """
    Test that set_params resets the internal _model when any parameter
    actually changes value, and returns self.
    """
    fake = FakeTabPFNTSPipeline()
    adapter = TabPFNAdapter(model_id="priorlabs/tabpfn-ts", model=fake)
    assert adapter._model is not None

    result = adapter.set_params(**{param: value})

    assert result is adapter
    assert adapter._model is None


def test_TabPFNAdapter_set_params_no_reset_when_value_unchanged():
    """
    Test that set_params does not reset _model when the same value is
    passed (no actual change).
    """
    fake = FakeTabPFNTSPipeline()
    adapter = TabPFNAdapter(
        model_id="priorlabs/tabpfn-ts",
        model=fake,
        context_length=32768,
        point_estimate="median",
    )
    assert adapter._model is not None

    adapter.set_params(context_length=32768, point_estimate="median")

    assert adapter._model is not None  # not reset because values unchanged


def test_TabPFNAdapter_set_params_show_progress_does_not_reset_model():
    """
    Test that set_params does not reset _model when only show_progress
    changes, since it does not affect the underlying TabPFNTSPipeline.
    """
    fake = FakeTabPFNTSPipeline()
    adapter = TabPFNAdapter(
        model_id="priorlabs/tabpfn-ts", model=fake, show_progress=False
    )
    assert adapter._model is not None

    result = adapter.set_params(show_progress=True)

    assert result is adapter
    assert adapter.show_progress is True
    assert adapter._model is not None  # not reset, show_progress is not a model param


def test_TabPFNAdapter_set_params_tabpfn_model_config_none_normalises_to_empty_dict():
    """
    Test that passing tabpfn_model_config=None via set_params normalises
    the internal value to an empty dict.
    """
    adapter = TabPFNAdapter(
        model_id="priorlabs/tabpfn-ts",
        tabpfn_model_config={"device": "cpu"},
    )
    adapter.set_params(tabpfn_model_config=None)
    assert adapter.tabpfn_model_config == {}


# ==============================================================================
# Tests TabPFNAdapter.fit
# ==============================================================================
@pytest.mark.parametrize(
    "context_length, expected_len",
    [(10, 10), (25, 25), (50, 50), (100, 50)],
    ids=lambda x: f"{x}"
)
def test_TabPFNAdapter_fit_single_series_stores_context(
    context_length, expected_len
):
    """
    Test fit on a single series: returns self, sets is_fitted=True,
    stores history trimmed to context_length, and does not modify the
    input series.
    """
    adapter = TabPFNAdapter(
        model_id="priorlabs/tabpfn-ts", context_length=context_length
    )
    y_copy = y.copy()
    context, context_exog = prepare_fit_args(y, context_length=context_length)

    result = adapter.fit(context=context, context_exog=context_exog)

    assert result is adapter
    assert adapter.is_fitted is True
    assert set(adapter.context_.keys()) == {"sales"}
    hist = adapter.context_["sales"]
    assert len(hist) == expected_len
    pd.testing.assert_series_equal(hist, y.iloc[-expected_len:])
    pd.testing.assert_series_equal(y, y_copy)


@pytest.mark.parametrize(
    "series_input",
    [y_wide, y_dict],
    ids=["wide_dataframe", "dict"]
)
def test_TabPFNAdapter_fit_multi_series_stores_context(series_input):
    """
    Test fit on multi-series (wide DataFrame or dict): stores all series
    in context_ keyed by name.
    """
    adapter = TabPFNAdapter(model_id="priorlabs/tabpfn-ts", context_length=15)
    context, context_exog = prepare_fit_args(series_input, context_length=15)

    adapter.fit(context=context, context_exog=context_exog)

    assert adapter.is_fitted is True
    assert set(adapter.context_.keys()) == {"s1", "s2"}
    for name, s in adapter.context_.items():
        assert isinstance(s, pd.Series)
        assert len(s) == 15


def test_TabPFNAdapter_fit_stores_exog_and_handles_none_exog():
    """
    Test that exog is stored in context_exog_ and that None exog
    results in context_exog_ = None.
    """
    adapter = TabPFNAdapter(model_id="priorlabs/tabpfn-ts", context_length=15)

    # Fit with exog
    context, context_exog = prepare_fit_args(y, exog=exog, context_length=15)
    adapter.fit(context=context, context_exog=context_exog)
    hist_exog = adapter.context_exog_["sales"]
    assert len(hist_exog) == 15

    # Fit without exog → context_exog_ is None
    ctx2, ctx_exog2 = prepare_fit_args(y)
    adapter.fit(context=ctx2, context_exog=ctx_exog2)
    assert adapter.context_exog_ is None


def test_TabPFNAdapter_fit_multiseries_exog_broadcast_and_per_series():
    """
    Test that a shared exog DataFrame is broadcast to all series, and that
    a per-series exog dict stores correctly (present key → stored, absent
    key → None). Context_length trims exog per series.
    """
    context_length = 8
    adapter = TabPFNAdapter(
        model_id="priorlabs/tabpfn-ts", context_length=context_length
    )

    # Shared exog broadcast
    context, context_exog = prepare_fit_args(
        y_dict, exog=exog_shared, context_length=context_length
    )
    adapter.fit(context=context, context_exog=context_exog)
    for name in y_dict:
        assert adapter.context_exog_[name] is not None
        assert len(adapter.context_exog_[name]) == context_length

    # Per-series exog dict: s1 has exog, s2 does not
    ctx2, ctx_exog2 = prepare_fit_args(
        y_dict, exog={"s1": exog_shared.copy()}
    )
    adapter.fit(context=ctx2, context_exog=ctx_exog2)
    assert adapter.context_exog_["s1"] is not None
    assert adapter.context_exog_["s2"] is None


# ==============================================================================
# Tests TabPFNAdapter.predict — single series
# ==============================================================================
def test_TabPFNAdapter_predict_point_forecast_single_series():
    """
    Test point forecast (quantiles=None) on a single series: returns a dict
    with one entry, shape (steps, 1), and numeric values.
    """
    steps = 5
    adapter = TabPFNAdapter(
        model_id="priorlabs/tabpfn-ts",
        model=FakeTabPFNTSPipeline(),
    )
    context, context_exog = prepare_fit_args(y)
    adapter.fit(context=context, context_exog=context_exog)
    ctx, ctx_exog, future_exog = prepare_predict_args(adapter, steps)

    predictions = adapter.predict(
        steps=steps,
        context=ctx,
        context_exog=ctx_exog,
        exog=future_exog,
        quantiles=None,
    )

    assert set(predictions.keys()) == {"sales"}
    arr = predictions["sales"]
    assert arr.shape == (steps, 1)
    assert np.issubdtype(arr.dtype, np.floating)


def test_TabPFNAdapter_predict_quantile_forecast_single_series():
    """
    Test quantile forecast on a single series: returns (steps, 1 + n_quantiles)
    shape, with the point forecast first, and quantile values match those
    defined in FakeTabPFNTSPipeline
    (each column value equals the quantile level).
    """
    steps = 6
    quantiles = [0.1, 0.5, 0.9]
    adapter = TabPFNAdapter(
        model_id="priorlabs/tabpfn-ts",
        model=FakeTabPFNTSPipeline(),
    )
    context, context_exog = prepare_fit_args(y)
    adapter.fit(context=context, context_exog=context_exog)
    ctx, ctx_exog, future_exog = prepare_predict_args(adapter, steps)

    predictions = adapter.predict(
        steps=steps,
        context=ctx,
        context_exog=ctx_exog,
        exog=future_exog,
        quantiles=quantiles,
    )

    assert set(predictions.keys()) == {"sales"}
    arr = predictions["sales"]
    assert arr.shape == (steps, 1 + len(quantiles))
    # The point forecast comes first; FakeTabPFNTSPipeline returns q value itself
    # for every step in each quantile column
    np.testing.assert_allclose(arr[:, 0], 0.5)
    for col_idx, q in enumerate(quantiles, start=1):
        np.testing.assert_allclose(arr[:, col_idx], q)


# ==============================================================================
# Tests TabPFNAdapter.predict — multi-series
# ==============================================================================
@pytest.mark.parametrize(
    "series_input",
    [y_wide, y_dict],
    ids=["wide_dataframe", "dict"]
)
def test_TabPFNAdapter_predict_point_forecast_multi_series(series_input):
    """
    Test point forecast on multi-series: returns a dict with one array per
    series, each of shape (steps, 1) with value 0.5 (FakeTabPFNTSPipeline
    target with the default `point_estimate='median'`).
    """
    steps = 4
    adapter = TabPFNAdapter(
        model_id="priorlabs/tabpfn-ts",
        model=FakeTabPFNTSPipeline(),
    )
    context, context_exog = prepare_fit_args(series_input)
    adapter.fit(context=context, context_exog=context_exog)
    ctx, ctx_exog, future_exog = prepare_predict_args(adapter, steps)

    predictions = adapter.predict(
        steps=steps,
        context=ctx,
        context_exog=ctx_exog,
        exog=future_exog,
        quantiles=None,
    )

    assert set(predictions.keys()) == {"s1", "s2"}
    for name in ["s1", "s2"]:
        assert predictions[name].shape == (steps, 1)
        np.testing.assert_array_almost_equal(
            predictions[name][:, 0], np.full(steps, 0.5)
        )


def test_TabPFNAdapter_predict_quantile_forecast_multi_series():
    """
    Test quantile forecast on multi-series: returns a dict with one array
    per series, each of shape (steps, 1 + n_quantiles), with the point
    forecast first, and correct values.
    """
    steps = 4
    quantiles = [0.1, 0.5, 0.9]
    adapter = TabPFNAdapter(
        model_id="priorlabs/tabpfn-ts",
        model=FakeTabPFNTSPipeline(),
    )
    context, context_exog = prepare_fit_args(y_dict)
    adapter.fit(context=context, context_exog=context_exog)
    ctx, ctx_exog, future_exog = prepare_predict_args(adapter, steps)

    predictions = adapter.predict(
        steps=steps,
        context=ctx,
        context_exog=ctx_exog,
        exog=future_exog,
        quantiles=quantiles,
    )

    assert set(predictions.keys()) == {"s1", "s2"}
    for name in ["s1", "s2"]:
        assert predictions[name].shape == (steps, 1 + len(quantiles))
        np.testing.assert_allclose(predictions[name][:, 0], 0.5)
        for col_idx, q in enumerate(quantiles, start=1):
            np.testing.assert_allclose(predictions[name][:, col_idx], q)


# ==============================================================================
# Tests TabPFNAdapter.predict — exog forwarding
# ==============================================================================
def test_TabPFNAdapter_predict_exog_forwarded_to_context_df_and_future_df():
    """
    Test that context exog columns appear in context_df and future exog
    columns appear in future_df passed to the underlying pipeline.
    """
    steps = 3
    fake = FakeTabPFNTSPipeline()
    adapter = TabPFNAdapter(
        model_id="priorlabs/tabpfn-ts", model=fake
    )
    context, context_exog = prepare_fit_args(y, exog=exog, context_length=20)
    adapter.fit(context=context, context_exog=context_exog)

    # Prepare future exog (same columns, next `steps` rows)
    future_exog_df = exog.iloc[-steps:].copy()
    ctx, ctx_exog, future_exog = prepare_predict_args(
        adapter, steps, exog=future_exog_df
    )

    adapter.predict(
        steps=steps,
        context=ctx,
        context_exog=ctx_exog,
        exog=future_exog,
        quantiles=[0.5],
    )

    assert fake.last_context_df is not None
    assert fake.last_future_df is not None
    # context_df must contain the exog columns
    for col in exog.columns:
        assert col in fake.last_context_df.columns
    # future_df must contain the exog columns
    for col in exog.columns:
        assert col in fake.last_future_df.columns


@pytest.mark.parametrize(
    "exog_columns",
    [["feat_a"], None],
    ids=lambda exog_columns: f"exog_columns: {exog_columns}",
)
def test_TabPFNAdapter_predict_past_only_exog_removed_by_FoundationModel(exog_columns):
    """
    Test that, through FoundationModel, the historical exog columns without
    future values do not reach the context_df passed to the backend, which
    does not discard them: only the columns of the future exog are
    forwarded, and none when predicting without future exog.
    """
    steps = 3
    fake = FakeTabPFNTSPipeline()
    model = FoundationModel("priorlabs/tabpfn-ts", model=fake)
    model.fit(series=y, exog=exog)
    future_index = pd.date_range(
        y.index[-1] + y.index.freq, periods=steps, freq=y.index.freq
    )
    future_exog = (
        pd.DataFrame({"feat_a": np.arange(steps, dtype=float)}, index=future_index)
        if exog_columns is not None else None
    )

    with pytest.warns(MissingExogWarning, match="They are ignored"):
        model.predict(steps=steps, exog=future_exog)

    expected_exog_columns = exog_columns if exog_columns is not None else []
    assert list(fake.last_context_df.columns) == (
        ["item_id", "timestamp", "target"] + expected_exog_columns
    )
    assert list(fake.last_future_df.columns) == (
        ["item_id", "timestamp"] + expected_exog_columns
    )
    assert list(model.context_exog_["sales"].columns) == ["feat_a", "feat_b"]


# ==============================================================================
# Tests TabPFNAdapter.predict — model receives correct args
# ==============================================================================
def test_TabPFNAdapter_predict_model_receives_correct_quantiles_and_structure():
    """
    Test that the underlying FakeTabPFNTSPipeline receives the correct
    quantiles, and that context_df and future_df have the expected
    structure (item_id, timestamp, target columns).
    """
    steps = 5
    quantiles = [0.2, 0.8]
    fake = FakeTabPFNTSPipeline()
    adapter = TabPFNAdapter(model_id="priorlabs/tabpfn-ts", model=fake)
    context, context_exog = prepare_fit_args(y)
    adapter.fit(context=context, context_exog=context_exog)
    ctx, ctx_exog, future_exog = prepare_predict_args(adapter, steps)

    adapter.predict(
        steps=steps,
        context=ctx,
        context_exog=ctx_exog,
        exog=future_exog,
        quantiles=quantiles,
    )

    assert fake.last_quantiles == quantiles
    # context_df structure
    assert "item_id" in fake.last_context_df.columns
    assert "timestamp" in fake.last_context_df.columns
    assert "target" in fake.last_context_df.columns
    # future_df structure
    assert "item_id" in fake.last_future_df.columns
    assert "timestamp" in fake.last_future_df.columns
    # future_df has exactly `steps` rows per series
    future_counts = fake.last_future_df.groupby("item_id").size()
    assert (future_counts == steps).all()


def test_TabPFNAdapter_predict_point_forecast_passes_default_quantiles():
    """
    Test that when quantiles=None (point forecast), the default quantile
    set [0.1, ..., 0.9] is passed to predict_df.
    """
    steps = 3
    fake = FakeTabPFNTSPipeline()
    adapter = TabPFNAdapter(model_id="priorlabs/tabpfn-ts", model=fake)
    context, context_exog = prepare_fit_args(y)
    adapter.fit(context=context, context_exog=context_exog)
    ctx, ctx_exog, future_exog = prepare_predict_args(adapter, steps)

    adapter.predict(
        steps=steps,
        context=ctx,
        context_exog=ctx_exog,
        exog=future_exog,
        quantiles=None,
    )

    expected_default = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    assert fake.last_quantiles == expected_default


# ==============================================================================
# Tests TabPFNAdapter.predict — context_length trims history
# ==============================================================================
def test_TabPFNAdapter_predict_context_length_trims_history():
    """
    Test that the context_df passed to the underlying model contains at
    most context_length observations per series.
    """
    context_length = 10
    steps = 3
    fake = FakeTabPFNTSPipeline()
    adapter = TabPFNAdapter(
        model_id="priorlabs/tabpfn-ts",
        model=fake,
        context_length=context_length,
    )
    context, context_exog = prepare_fit_args(y, context_length=context_length)
    adapter.fit(context=context, context_exog=context_exog)
    ctx, ctx_exog, future_exog = prepare_predict_args(adapter, steps)

    adapter.predict(
        steps=steps,
        context=ctx,
        context_exog=ctx_exog,
        exog=future_exog,
        quantiles=None,
    )

    context_counts = fake.last_context_df.groupby("item_id").size()
    assert (context_counts == context_length).all()


# ==============================================================================
# Tests TabPFNAdapter.predict — RangeIndex series
# ==============================================================================
def test_TabPFNAdapter_predict_range_index_issues_warning_and_returns_arrays():
    """
    Test that predicting on a RangeIndex series issues a UserWarning about
    the synthetic DatetimeIndex and still returns arrays with correct shape.
    """
    steps = 4
    y_range = pd.Series(
        data=np.arange(30, dtype=float),
        index=pd.RangeIndex(30),
        name="ts",
    )
    fake = FakeTabPFNTSPipeline()
    adapter = TabPFNAdapter(model_id="priorlabs/tabpfn-ts", model=fake)
    context, context_exog = prepare_fit_args(y_range)
    adapter.fit(context=context, context_exog=context_exog)
    ctx, ctx_exog, future_exog = prepare_predict_args(adapter, steps)

    with pytest.warns(UserWarning, match="non-DatetimeIndex"):
        predictions = adapter.predict(
            steps=steps,
            context=ctx,
            context_exog=ctx_exog,
            exog=future_exog,
            quantiles=[0.5],
        )

    assert "ts" in predictions
    assert predictions["ts"].shape == (steps, 2)


def test_TabPFNAdapter_predict_range_index_timestamps_are_datetime():
    """
    Test that the context_df and future_df built from a RangeIndex series
    contain valid datetime timestamps.
    """
    steps = 3
    y_range = pd.Series(
        data=np.arange(20, dtype=float),
        index=pd.RangeIndex(20),
        name="ts",
    )
    fake = FakeTabPFNTSPipeline()
    adapter = TabPFNAdapter(model_id="priorlabs/tabpfn-ts", model=fake)
    context, context_exog = prepare_fit_args(y_range)
    adapter.fit(context=context, context_exog=context_exog)
    ctx, ctx_exog, future_exog = prepare_predict_args(adapter, steps)

    with pytest.warns(UserWarning):
        adapter.predict(
            steps=steps,
            context=ctx,
            context_exog=ctx_exog,
            exog=future_exog,
            quantiles=None,
        )

    assert pd.api.types.is_datetime64_any_dtype(fake.last_context_df["timestamp"])
    assert pd.api.types.is_datetime64_any_dtype(fake.last_future_df["timestamp"])
    # future timestamps must be strictly after context timestamps for same series
    ctx_max = fake.last_context_df["timestamp"].max()
    fut_min = fake.last_future_df["timestamp"].min()
    assert fut_min > ctx_max


# ==============================================================================
# Tests TabPFNAdapter._get_future_timestamps
# ==============================================================================
def test_TabPFNAdapter_get_future_timestamps_ValueError_when_index_has_fewer_than_3_observations():
    """
    Test that _get_future_timestamps raises ValueError, instead of an
    unhandled TypeError, when the context has a DatetimeIndex with no
    freq and fewer than 3 observations (pandas cannot infer a frequency).
    """
    adapter = TabPFNAdapter(model_id="priorlabs/tabpfn-ts")
    series = pd.Series(
        data=[1.0, 2.0],
        index=pd.DatetimeIndex(["2020-01-01", "2020-01-03"]),
        name="ts",
    )

    err_msg = re.escape("Could not infer a frequency from `index`.")
    with pytest.raises(ValueError, match=err_msg):
        adapter._get_future_timestamps(series, steps=3, is_datetime=True)


def test_TabPFNAdapter_get_future_timestamps_ValueError_when_index_is_irregularly_spaced():
    """
    Test that _get_future_timestamps raises ValueError, instead of an
    unhandled TypeError, when the context has an irregularly spaced
    DatetimeIndex with no freq (pandas cannot infer a frequency).
    """
    adapter = TabPFNAdapter(model_id="priorlabs/tabpfn-ts")
    series = pd.Series(
        data=[1.0, 2.0, 3.0],
        index=pd.DatetimeIndex(["2020-01-01", "2020-01-03", "2020-01-10"]),
        name="ts",
    )

    err_msg = re.escape("Could not infer a frequency from `index`.")
    with pytest.raises(ValueError, match=err_msg):
        adapter._get_future_timestamps(series, steps=3, is_datetime=True)


# ==============================================================================
# Tests TabPFNAdapter.predict — ImportError
# ==============================================================================
def test_TabPFNAdapter_predict_ImportError_when_tabpfn_time_series_not_installed(monkeypatch):
    """
    Test that predict raises ImportError with a clear install message when
    the tabpfn_time_series package is not available and no _model is
    injected.
    """
    import builtins
    real_import = builtins.__import__

    def mock_import(name, *args, **kwargs):
        if name.startswith("tabpfn_time_series"):
            raise ImportError("No module named 'tabpfn_time_series'")
        return real_import(name, *args, **kwargs)

    adapter = TabPFNAdapter(model_id="priorlabs/tabpfn-ts")
    context, context_exog = prepare_fit_args(y)
    adapter.fit(context=context, context_exog=context_exog)
    ctx, ctx_exog, future_exog = prepare_predict_args(adapter, steps=3)

    monkeypatch.setattr(builtins, "__import__", mock_import)
    with pytest.raises(ImportError, match="tabpfn-time-series"):
        adapter.predict(
            steps=3,
            context=ctx,
            context_exog=ctx_exog,
            exog=future_exog,
            quantiles=None,
        )


def test_TabPFNAdapter_load_model_ImportError_no_LicenseWarning(monkeypatch):
    """
    Test that _load_model raises ImportError when tabpfn_time_series is not
    installed, and that no LicenseWarning is issued in that case, since the
    warning is only relevant once the pipeline is actually about to be
    instantiated.
    """
    real_import = builtins.__import__

    def mock_import(name, *args, **kwargs):
        if name.startswith("tabpfn_time_series"):
            raise ImportError("No module named 'tabpfn_time_series'")
        return real_import(name, *args, **kwargs)

    adapter = TabPFNAdapter(model_id="priorlabs/tabpfn-ts")

    monkeypatch.setattr(builtins, "__import__", mock_import)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pytest.raises(ImportError, match="tabpfn-time-series"):
            adapter._load_model()
    assert not any(issubclass(w.category, LicenseWarning) for w in caught)


def test_TabPFNAdapter_load_model_LicenseWarning_on_successful_load():
    """
    Test that _load_model issues a LicenseWarning (TabPFN weights are
    non-commercial without an enterprise license) once tabpfn_time_series is
    available and the pipeline is about to be instantiated, and that the
    warning is suppressible via warnings.simplefilter, the mechanism used by
    the `suppress_warnings` argument across skforecast. The real
    `tabpfn_time_series` package is mocked so no network call happens.
    """

    class _FakeTabPFNMode:
        LOCAL = "local"
        CLIENT = "client"

    class _FakeTabPFNTSPipeline:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    mock_module = types.ModuleType("tabpfn_time_series")
    mock_module.TabPFNMode = _FakeTabPFNMode
    mock_module.TabPFNTSPipeline = _FakeTabPFNTSPipeline

    original = sys.modules.get("tabpfn_time_series")
    sys.modules["tabpfn_time_series"] = mock_module
    try:
        adapter = TabPFNAdapter(model_id="priorlabs/tabpfn-ts")
        with pytest.warns(LicenseWarning, match="non-commercial"):
            adapter._load_model()
        assert isinstance(adapter._model, _FakeTabPFNTSPipeline)

        adapter2 = TabPFNAdapter(model_id="priorlabs/tabpfn-ts")
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("ignore", category=LicenseWarning)
            adapter2._load_model()
        assert not any(issubclass(w.category, LicenseWarning) for w in caught)
    finally:
        if original is None:
            del sys.modules["tabpfn_time_series"]
        else:
            sys.modules["tabpfn_time_series"] = original


# ==============================================================================
# Tests _ADAPTER_REGISTRY and _resolve_adapter
# ==============================================================================
def test_TabPFNAdapter_registered_in_registry():
    """
    Test that 'priorlabs/tabpfn-ts' resolves to TabPFNAdapter via
    _resolve_adapter.
    """
    from skforecast.foundation._adapters import _resolve_adapter
    cls = _resolve_adapter("priorlabs/tabpfn-ts")
    assert cls is TabPFNAdapter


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
def test_TabPFNAdapter_predict_quantiles_int_or_numpy_through_FoundationModel(
    quantiles, expected_levels, expected_columns
):
    """
    Test that levels given as `int` or numpy scalars reach the backend, which
    rejects any type other than `float` ("Quantiles must be a list of
    floats"), as Python `float` when predicting through FoundationModel, and
    that the output columns are named after the levels as given.
    """
    fake = FakeTabPFNTSPipeline()
    model = FoundationModel("priorlabs/tabpfn-ts", model=fake)
    model.fit(series=y)
    result = model.predict(steps=3, quantiles=quantiles)

    assert fake.last_quantiles == expected_levels
    assert all(type(q) is float for q in fake.last_quantiles)
    assert list(result.columns) == expected_columns
    for q, level in zip(quantiles, expected_levels):
        np.testing.assert_array_equal(result[f"q_{q}"].to_numpy(), [level] * 3)


def test_TabPFNAdapter_used_by_FoundationModel():
    """
    Test that FoundationModel instantiates a TabPFNAdapter when given
    the priorlabs/tabpfn-ts model_id.
    """
    from skforecast.foundation import FoundationModel
    fm = FoundationModel("priorlabs/tabpfn-ts")
    assert isinstance(fm.adapter, TabPFNAdapter)


# Tests TabPFNAdapter with the checkpoint file in `model`
# ==============================================================================
def test_TabPFNAdapter_ValueError_when_model_location_cannot_be_used(tmp_path):
    """
    Test that TabPFNAdapter raises a ValueError when the checkpoint file
    passed in `model` is used with `mode='client'` or `tabpfn_model_config`
    also sets `model_path`, at construction and in set_params.
    """
    checkpoint = tmp_path / "tabpfn.ckpt"
    checkpoint.write_bytes(b"")

    err_msg = re.escape(
        f"The checkpoint file passed in `model` ('{checkpoint}') can only be "
        f"used with `mode='local'`: in `mode='client'` the model runs on the "
        f"Prior Labs servers."
    )
    with pytest.raises(ValueError, match=err_msg):
        TabPFNAdapter("priorlabs/tabpfn-ts", model=str(checkpoint), mode="client")
    adapter = TabPFNAdapter("priorlabs/tabpfn-ts", model=str(checkpoint))
    with pytest.raises(ValueError, match=err_msg):
        adapter.set_params(mode="client")
    assert adapter.mode == "local"

    err_msg = re.escape(
        f"The weights are loaded from the location passed in `model` "
        f"('{checkpoint}'), so `tabpfn_model_config` cannot also set "
        f"['model_path']. Remove them from `tabpfn_model_config`."
    )
    with pytest.raises(ValueError, match=err_msg):
        TabPFNAdapter(
            "priorlabs/tabpfn-ts",
            model=str(checkpoint),
            tabpfn_model_config={"model_path": "other.ckpt"},
        )
    with pytest.raises(ValueError, match=err_msg):
        adapter.set_params(tabpfn_model_config={"model_path": "other.ckpt"})
    assert adapter.tabpfn_model_config == {}


def test_TabPFNAdapter_load_model_forwards_the_checkpoint_file_passed_in_model(
    monkeypatch, tmp_path
):
    """
    Test that _load_model forwards the checkpoint file passed in `model` to
    the TabPFN regressor as `model_path`, keeping the rest of
    `tabpfn_model_config` and without modifying it.
    """
    checkpoint = tmp_path / "tabpfn.ckpt"
    checkpoint.write_bytes(b"")

    class FakeTabPFNMode:
        LOCAL = "local"
        CLIENT = "client"

    fake_module = types.ModuleType("tabpfn_time_series")
    fake_module.TabPFNMode = FakeTabPFNMode
    fake_module.TabPFNTSPipeline = FakeTabPFNTSPipeline
    monkeypatch.setitem(sys.modules, "tabpfn_time_series", fake_module)

    adapter = TabPFNAdapter(
        "priorlabs/tabpfn-ts",
        model=str(checkpoint),
        tabpfn_model_config={"device": "cpu"},
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=LicenseWarning)
        adapter._load_model()

    assert adapter._model.tabpfn_model_config == {
        "device": "cpu", "model_path": str(checkpoint)
    }
    assert adapter.tabpfn_model_config == {"device": "cpu"}


def test_TabPFNAdapter_predict_FileNotFoundError_when_the_checkpoint_file_is_deleted(
    tmp_path
):
    """
    Test that predict checks that the checkpoint file passed in `model` still
    exists before every call, also once the pipeline is loaded, since TabPFN
    reads the file again in every call and would download the default
    checkpoint to that path.
    """
    checkpoint = tmp_path / "tabpfn.ckpt"
    checkpoint.write_bytes(b"")
    adapter = TabPFNAdapter("priorlabs/tabpfn-ts", model=str(checkpoint))
    adapter._model = FakeTabPFNTSPipeline()
    adapter.fit(*prepare_fit_args(y))
    checkpoint.unlink()

    err_msg = re.escape(
        f"The weights of TabPFNAdapter cannot be loaded: the path passed in "
        f"`model`, '{checkpoint}', does not exist."
    )
    ctx, ctx_exog, future_exog = prepare_predict_args(adapter, steps=3)
    with pytest.raises(FileNotFoundError, match=err_msg):
        adapter.predict(3, ctx, ctx_exog, future_exog, None)
