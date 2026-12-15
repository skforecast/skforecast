# Unit test TimeH2OAdapter
# ==============================================================================
import re
import sys
import types
import warnings
import importlib.metadata
from unittest.mock import MagicMock, patch
import pytest
import numpy as np
import pandas as pd
from skforecast.foundation import FoundationModel, ForecasterFoundation
from skforecast.foundation._adapters import TimeH2OAdapter
from skforecast.exceptions import (
    FeatureOutOfRangeWarning,
    InputTypeWarning,
    LicenseWarning,
    MissingExogWarning,
    MissingValuesWarning,
)
from .fixtures_adapters import (
    y, y_wide, y_dict,
    prepare_fit_args, prepare_predict_args
)
from .fixtures_timeh2o import FakeTimeH2O


# Helpers
# ==============================================================================
def make_adapter(**kwargs) -> TimeH2OAdapter:
    """
    Return a TimeH2OAdapter pre-loaded with FakeTimeH2O.
    """
    defaults = dict(
        model_id="h2oai/timeh2o-v1",
        model=FakeTimeH2O()
    )
    defaults.update(kwargs)
    return TimeH2OAdapter(**defaults)


def fit_and_predict(adapter, steps, quantiles=None, series=y):
    """
    Fit the adapter on `series` and predict `steps` ahead through the
    dict-based adapter API.
    """
    ctx, ctx_exog = prepare_fit_args(series)
    adapter.fit(context=ctx, context_exog=ctx_exog)
    ctx_p, ctx_exog_p, exog_p = prepare_predict_args(adapter, steps=steps)

    return adapter.predict(
        steps=steps, context=ctx_p, context_exog=ctx_exog_p,
        exog=exog_p, quantiles=quantiles
    )


def flat_covariate_warnings(context_exog, exog):
    """
    Call `_warn_if_constant_known_covariates` directly and return every
    warning issued.
    """
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        TimeH2OAdapter._warn_if_constant_known_covariates(
            context_exog=context_exog, exog=exog
        )

    return caught


# ==============================================================================
# Tests TimeH2OAdapter.__init__
# ==============================================================================
def test_TimeH2OAdapter_init_default_params():
    """
    Test that default parameter values are set correctly and that the
    capability flags are class-level attributes, never shadowed on the
    instance.
    """
    adapter = TimeH2OAdapter(model_id="h2oai/timeh2o-v1")
    assert adapter.model_id == "h2oai/timeh2o-v1"
    assert adapter.context_length == 16384
    assert adapter.device == "auto"
    assert adapter.batch_size == 64
    assert adapter.predict_kwargs == {}
    assert adapter._model is None
    assert adapter.context_ is None
    assert adapter.context_exog_ is None
    assert adapter.is_fitted is False
    assert TimeH2OAdapter.allow_exog is True
    assert TimeH2OAdapter.supports_past_only_covariates is False
    assert TimeH2OAdapter.supports_categorical_covariates is True
    assert TimeH2OAdapter.supports_heterogeneous_covariates is True
    assert TimeH2OAdapter.requires_equal_length_context is False
    assert TimeH2OAdapter.max_series_per_call is None
    assert TimeH2OAdapter.supports_nan_in_series is True
    assert TimeH2OAdapter.requires_hf_auth is True
    assert TimeH2OAdapter.supported_quantiles is None
    assert TimeH2OAdapter.backend_package == "h2ofm>=0.43"
    assert "allow_exog" not in vars(adapter)


@pytest.mark.parametrize(
    "value",
    [0, -1, None, "a"],
    ids=lambda x: str(x)
)
def test_TimeH2OAdapter_init_ValueError_when_invalid_context_length(value):
    """
    Test that __init__ raises ValueError for a non-positive-integer
    context_length.
    """
    err_msg = re.escape("`context_length` must be a positive integer")
    with pytest.raises(ValueError, match=err_msg):
        TimeH2OAdapter(model_id="h2oai/timeh2o-v1", context_length=value)


@pytest.mark.parametrize(
    "value",
    [0, -1, None, 2.5],
    ids=lambda x: str(x)
)
def test_TimeH2OAdapter_init_ValueError_when_invalid_batch_size(value):
    """
    Test that __init__ raises ValueError for a non-positive-integer
    batch_size.
    """
    err_msg = re.escape("`batch_size` must be a positive integer")
    with pytest.raises(ValueError, match=err_msg):
        TimeH2OAdapter(model_id="h2oai/timeh2o-v1", batch_size=value)


@pytest.mark.parametrize(
    "model_id",
    [
        "h2oai/h2ogpt-4096-llama2-7b",
        "autogluon/chronos-2-small",
        "mistralai/Timestral-28M",
    ],
    ids=lambda x: str(x)
)
def test_TimeH2OAdapter_init_ValueError_when_model_id_not_timeh2o(model_id):
    """
    Test that __init__ raises ValueError when model_id does not start with
    the TimeH2O prefix served by this adapter, also for other H2O.ai models.
    """
    err_msg = re.escape(
        f"`model_id` must start with 'h2oai/timeh2o' for TimeH2OAdapter. "
        f"Got {model_id!r}."
    )
    with pytest.raises(ValueError, match=err_msg):
        TimeH2OAdapter(model_id=model_id)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"revision": "main"},
        {"token": "hf_xxx"},
        {"cache_dir": "/tmp"},
        {"torch_dtype": "float32"},
    ],
    ids=lambda x: str(x)
)
def test_TimeH2OAdapter_init_TypeError_when_loader_only_kwargs(kwargs):
    """
    Test that the download options of TimeH2O.from_pretrained, and a
    `torch_dtype` (h2ofm always runs in float32), are not exposed as
    constructor parameters.
    """
    with pytest.raises(TypeError, match="unexpected keyword argument"):
        TimeH2OAdapter(model_id="h2oai/timeh2o-v1", **kwargs)


@pytest.mark.parametrize(
    "reserved_key",
    [
        "contexts", "horizon", "past_covariates", "future_covariates",
        "quantile_levels", "context_length",
    ],
)
def test_TimeH2OAdapter_init_ValueError_when_predict_kwargs_has_reserved_key(reserved_key):
    """
    Test that __init__ raises ValueError when predict_kwargs includes a key
    that the adapter manages internally.
    """
    err_msg = re.escape(
        f"`predict_kwargs` cannot include {[reserved_key]}. These arguments are "
        f"managed internally by TimeH2OAdapter."
    )
    with pytest.raises(ValueError, match=err_msg):
        TimeH2OAdapter(
            model_id="h2oai/timeh2o-v1",
            predict_kwargs={reserved_key: "value"},
        )


def test_TimeH2OAdapter_init_predict_kwargs_stored_by_reference():
    """
    Test that predict_kwargs is stored by reference (not copied), so the
    same object is returned by get_params and the adapter stays compatible
    with sklearn.base.clone.
    """
    original = {"patch_ensemble": False}
    adapter = TimeH2OAdapter(model_id="h2oai/timeh2o-v1", predict_kwargs=original)
    assert adapter.predict_kwargs is original


# ==============================================================================
# Tests TimeH2OAdapter.get_params / set_params
# ==============================================================================
def test_TimeH2OAdapter_get_params_returns_expected_keys_and_values():
    """
    Test that get_params returns exactly the TimeH2O parameters with the
    correct values, and that predict_kwargs is None when empty.
    """
    adapter = TimeH2OAdapter(
        model_id="h2oai/timeh2o-v1-tiny",
        context_length=512,
        device="cpu",
        batch_size=8,
        predict_kwargs={"patch_ensemble": False},
    )
    params = adapter.get_params()
    assert params == {
        "model_id":       "h2oai/timeh2o-v1-tiny",
        "context_length": 512,
        "device":         "cpu",
        "batch_size":     8,
        "predict_kwargs": {"patch_ensemble": False},
    }

    adapter2 = TimeH2OAdapter(model_id="h2oai/timeh2o-v1")
    assert adapter2.get_params()["predict_kwargs"] is None


@pytest.mark.parametrize(
    "params, match",
    [
        ({"context_length": -1}, "`context_length` must be a positive integer"),
        ({"batch_size": 0}, "`batch_size` must be a positive integer"),
        ({"unknown_param": 42}, "Invalid parameter(s) for TimeH2OAdapter"),
        ({"revision": "main"}, "Invalid parameter(s) for TimeH2OAdapter"),
    ],
    ids=["context_length=-1", "batch_size=0", "unknown_param", "revision"]
)
def test_TimeH2OAdapter_set_params_ValueError_when_invalid(params, match):
    """
    Test that set_params raises ValueError for invalid values, unknown
    parameter names, and the loading options that are not exposed.
    """
    adapter = make_adapter()
    with pytest.raises(ValueError, match=re.escape(match)):
        adapter.set_params(**params)


def test_TimeH2OAdapter_set_params_ValueError_when_model_id_not_timeh2o():
    """
    Test that set_params rejects a model_id of another model and leaves the
    adapter untouched (validation runs before anything is applied).
    """
    adapter = make_adapter()
    err_msg = re.escape(
        "`model_id` must start with 'h2oai/timeh2o' for TimeH2OAdapter. "
        "Got 'h2oai/h2ogpt-4096-llama2-7b'."
    )
    with pytest.raises(ValueError, match=err_msg):
        adapter.set_params(model_id="h2oai/h2ogpt-4096-llama2-7b")

    assert adapter.model_id == "h2oai/timeh2o-v1"
    assert adapter._model is not None


def test_TimeH2OAdapter_set_params_ValueError_when_predict_kwargs_has_reserved_key():
    """
    Test that set_params raises ValueError when predict_kwargs includes a
    key that the adapter manages internally.
    """
    adapter = make_adapter()
    with pytest.raises(ValueError, match=re.escape("`predict_kwargs` cannot include")):
        adapter.set_params(predict_kwargs={"future_covariates": None})


@pytest.mark.parametrize(
    "param, value",
    [
        ("model_id", "h2oai/timeh2o-v1-tiny"),
        ("device", "cuda"),
        ("batch_size", 128),
    ],
    ids=lambda x: str(x)
)
def test_TimeH2OAdapter_set_params_updates_and_resets_model(param, value):
    """
    Test that set_params updates model_id, device or batch_size, resets
    _model (the three are forwarded to TimeH2O.from_pretrained), returns
    self, and does not reset _model when the value is unchanged.
    """
    adapter = make_adapter(device="cpu")
    assert adapter._model is not None

    adapter.set_params(**{param: getattr(adapter, param)})
    assert adapter._model is not None

    result = adapter.set_params(**{param: value})
    assert result is adapter
    assert getattr(adapter, param) == value
    assert adapter._model is None


@pytest.mark.parametrize(
    "param, value",
    [
        ("context_length", 2048),
        ("predict_kwargs", {"patch_ensemble": False}),
    ],
    ids=lambda x: str(x)
)
def test_TimeH2OAdapter_set_params_no_reset_for_non_reload_keys(param, value):
    """
    Test that changing context_length or predict_kwargs via set_params
    updates the attribute but does not reset the cached model, since neither
    is passed to TimeH2O.from_pretrained.
    """
    adapter = make_adapter()
    adapter.set_params(**{param: value})

    assert adapter._model is not None
    assert getattr(adapter, param) == value


# ==============================================================================
# Tests TimeH2OAdapter.fit
# ==============================================================================
@pytest.mark.parametrize(
    "context_length, expected_len",
    [(10, 10), (50, 50), (100, 50)],
    ids=lambda x: f"{x}"
)
def test_TimeH2OAdapter_fit_output_single_series(context_length, expected_len):
    """
    Test fit on a single series with exog: returns self, sets
    is_fitted=True, stores history trimmed to context_length and stores
    context_exog_, and does not modify the input series.
    """
    exog_df = pd.DataFrame({"feat": np.arange(50, dtype=float)}, index=y.index)
    adapter = make_adapter(context_length=context_length)
    y_copy = y.copy()
    ctx, ctx_exog = prepare_fit_args(y, exog=exog_df, context_length=context_length)
    result = adapter.fit(context=ctx, context_exog=ctx_exog)

    assert result is adapter
    assert adapter.is_fitted is True
    hist = next(iter(adapter.context_.values()))
    assert len(hist) == expected_len
    pd.testing.assert_series_equal(hist, y.iloc[-expected_len:])
    pd.testing.assert_series_equal(y, y_copy)
    pd.testing.assert_frame_equal(adapter.context_exog_["sales"], ctx_exog["sales"])


@pytest.mark.parametrize(
    "series_input",
    [y_wide, y_dict],
    ids=["wide_dataframe", "dict"]
)
def test_TimeH2OAdapter_fit_output_multi_series(series_input):
    """
    Test fit on multi-series input: sets is_fitted=True, stores a dict of
    Series keyed by series names, each trimmed to context_length.
    """
    context_length = 10
    adapter = make_adapter(context_length=context_length)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", InputTypeWarning)
        ctx, ctx_exog = prepare_fit_args(
            series_input, context_length=context_length
        )
    adapter.fit(context=ctx, context_exog=ctx_exog)

    assert adapter.is_fitted is True
    assert set(adapter.context_.keys()) == {"s1", "s2"}
    for s in adapter.context_.values():
        assert isinstance(s, pd.Series)
        assert len(s) == context_length


# ==============================================================================
# Tests TimeH2OAdapter.predict
# ==============================================================================
y_object = y.astype(object)
y_object.iloc[10] = pd.NA


@pytest.mark.parametrize(
    "series",
    [y, y_object],
    ids=["float64", "object_with_NA"]
)
def test_TimeH2OAdapter_predict_point_forecast_single_series(series):
    """
    Test point forecast (quantiles=None) on a single series: shape (steps, 1)
    with the median column, only the 0.5 level requested from the backend,
    the context passed as a 1-D float64 array (also from an `object` series
    with `pd.NA`, which becomes NaN) and no covariates.
    """
    fake_model = FakeTimeH2O()
    adapter = make_adapter(model=fake_model)
    raw = fit_and_predict(adapter, steps=12, series=series)

    assert list(raw.keys()) == ["sales"]
    np.testing.assert_array_equal(raw["sales"], np.full((12, 1), 0.5))
    assert fake_model.last_quantile_levels == [0.5]
    assert fake_model.last_horizon == 12
    assert len(fake_model.last_contexts) == 1
    context = fake_model.last_contexts[0]
    assert context.dtype == np.float64
    assert context.ndim == 1
    np.testing.assert_array_equal(
        context, series.to_numpy(dtype=float, na_value=np.nan)
    )
    assert fake_model.last_future_covariates is None
    assert fake_model.last_past_covariates is None


def test_TimeH2OAdapter_predict_quantile_forecast_single_series():
    """
    Test that the distinct levels are requested in ascending order and that
    the quantile columns are returned in the requested order.
    """
    fake_model = FakeTimeH2O()
    raw = fit_and_predict(
        make_adapter(model=fake_model), steps=5, quantiles=[0.9, 0.01, 0.5]
    )

    assert fake_model.last_quantile_levels == [0.01, 0.5, 0.9]
    expected = np.tile(np.array([0.9, 0.01, 0.5]), (5, 1))
    np.testing.assert_array_almost_equal(raw["sales"], expected)


def test_TimeH2OAdapter_predict_duplicated_quantiles():
    """
    Test that duplicated levels, which h2ofm rejects, are requested once and
    the column is repeated in the output.
    """
    fake_model = FakeTimeH2O()
    raw = fit_and_predict(
        make_adapter(model=fake_model), steps=4, quantiles=[0.5, 0.1, 0.5]
    )

    assert fake_model.last_quantile_levels == [0.1, 0.5]
    expected = np.tile(np.array([0.5, 0.1, 0.5]), (4, 1))
    np.testing.assert_array_almost_equal(raw["sales"], expected)


def test_TimeH2OAdapter_predict_point_and_quantile_multi_series():
    """
    Test point and quantile forecasts on multi-series input: one array per
    series, in the order of `context`, from a single backend call.
    """
    fake_model = FakeTimeH2O()
    adapter = make_adapter(model=fake_model)
    ctx, ctx_exog = prepare_fit_args(y_dict)
    adapter.fit(context=ctx, context_exog=ctx_exog)

    ctx_p, ctx_exog_p, exog_p = prepare_predict_args(adapter, steps=4)
    raw_point = adapter.predict(
        steps=4, context=ctx_p, context_exog=ctx_exog_p,
        exog=exog_p, quantiles=None
    )
    assert len(fake_model.calls) == 1
    raw_quantile = adapter.predict(
        steps=4, context=ctx_p, context_exog=ctx_exog_p,
        exog=exog_p, quantiles=[0.1, 0.5, 0.9]
    )

    assert list(raw_point.keys()) == ["s1", "s2"]
    assert list(raw_quantile.keys()) == ["s1", "s2"]
    assert len(fake_model.calls) == 2
    np.testing.assert_array_equal(
        fake_model.last_contexts[0], y_dict["s1"].to_numpy()
    )
    np.testing.assert_array_equal(
        fake_model.last_contexts[1], y_dict["s2"].to_numpy()
    )
    for name in ["s1", "s2"]:
        np.testing.assert_array_equal(raw_point[name], np.full((4, 1), 0.5))
        np.testing.assert_array_almost_equal(
            raw_quantile[name], np.tile([0.1, 0.5, 0.9], (4, 1))
        )


def test_TimeH2OAdapter_predict_no_horizon_ceiling():
    """
    Test that there is no horizon ceiling: predict succeeds for a horizon far
    larger than the context.
    """
    raw = fit_and_predict(make_adapter(), steps=2000)
    assert raw["sales"].shape == (2000, 1)


def test_TimeH2OAdapter_predict_forwards_predict_kwargs():
    """
    Test that predict_kwargs are forwarded verbatim to forecast_many.
    """
    fake_model = FakeTimeH2O()
    adapter = make_adapter(
        model=fake_model,
        predict_kwargs={"patch_ensemble": False, "clip_nonnegative": True},
    )
    fit_and_predict(adapter, steps=3)

    assert fake_model.last_kwargs["patch_ensemble"] is False
    assert fake_model.last_kwargs["clip_nonnegative"] is True


# ==============================================================================
# Tests TimeH2OAdapter.predict: covariates
# ==============================================================================
def test_TimeH2OAdapter_predict_future_covariates_history_then_future():
    """
    Test that each column of the future exog becomes one covariate row, in
    the sorted column order of the signature, with the historical values
    followed by the future ones (`context + steps` values).
    """
    idx = pd.date_range("2024-01-01", periods=4, freq="D")
    future_idx = pd.date_range("2024-01-05", periods=2, freq="D")
    context = {"s": pd.Series([1.0, 2.0, 3.0, 4.0], index=idx, name="s")}
    context_exog = {
        "s": pd.DataFrame(
            {"k2": [10.0, 20.0, 30.0, 40.0], "k1": [1.0, 2.0, 3.0, 4.0]}, index=idx
        )
    }
    exog = {
        "s": pd.DataFrame({"k2": [50.0, 60.0], "k1": [5.0, 6.0]}, index=future_idx)
    }

    fake_model = FakeTimeH2O()
    adapter = make_adapter(model=fake_model)
    adapter.fit(context=context, context_exog=context_exog)
    adapter.predict(
        steps=2, context=context, context_exog=context_exog,
        exog=exog, quantiles=None
    )

    rows = fake_model.last_future_covariates
    assert len(rows) == 1
    assert len(rows[0]) == 2
    pd.testing.assert_series_equal(
        rows[0][0], pd.Series([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], name="k1")
    )
    pd.testing.assert_series_equal(
        rows[0][1], pd.Series([10.0, 20.0, 30.0, 40.0, 50.0, 60.0], name="k2")
    )
    assert fake_model.last_past_covariates is None


def test_TimeH2OAdapter_predict_past_only_columns_not_forwarded():
    """
    Test that a column present only in `context_exog`, passed to the adapter
    directly (FoundationModel removes it before), is not forwarded: TimeH2O
    does not use past covariates.
    """
    idx = pd.date_range("2024-01-01", periods=3, freq="D")
    future_idx = pd.date_range("2024-01-04", periods=2, freq="D")
    context = {"s": pd.Series([1.0, 2.0, 3.0], index=idx, name="s")}
    context_exog = {
        "s": pd.DataFrame(
            {"known": [1.0, 2.0, 3.0], "past": [10.0, 20.0, 30.0]}, index=idx
        )
    }
    exog = {"s": pd.DataFrame({"known": [4.0, 5.0]}, index=future_idx)}

    fake_model = FakeTimeH2O()
    adapter = make_adapter(model=fake_model)
    adapter.fit(context=context, context_exog=context_exog)
    adapter.predict(
        steps=2, context=context, context_exog=context_exog,
        exog=exog, quantiles=None
    )

    rows = fake_model.last_future_covariates
    assert len(rows) == 1
    assert len(rows[0]) == 1
    pd.testing.assert_series_equal(
        rows[0][0], pd.Series([1.0, 2.0, 3.0, 4.0, 5.0], name="known")
    )
    assert fake_model.last_past_covariates is None


def test_TimeH2OAdapter_predict_covariate_dtypes():
    """
    Test that boolean columns (also the nullable `boolean` dtype and `object`
    columns of booleans with `pd.NA`, with NaN for the missing values) reach
    the backend as 0/1 floats, and that the
    other columns keep their dtype (float, int, `Int64`, category and text),
    which h2ofm uses to decide whether a row holds numbers or labels.
    """
    idx = pd.date_range("2024-01-01", periods=3, freq="D")
    future_idx = pd.date_range("2024-01-04", periods=2, freq="D")
    categories = ["x", "y", "z"]
    context = {"s": pd.Series([1.0, 2.0, 3.0], index=idx, name="s")}
    context_exog = {
        "s": pd.DataFrame(
            {
                "a_float": [0.5, 1.5, 2.5],
                "b_int":   [1, 2, 3],
                "c_Int64": pd.array([1, None, 3], dtype="Int64"),
                "d_bool":  [True, False, True],
                "e_boolean": pd.array([True, None, False], dtype="boolean"),
                "f_cat":   pd.Categorical(["x", "y", "x"], categories=categories),
                "g_text":  ["a", "b", "a"],
                "h_object_bool": np.array([True, pd.NA, False], dtype=object),
            },
            index=idx,
        )
    }
    exog = {
        "s": pd.DataFrame(
            {
                "a_float": [3.5, 4.5],
                "b_int":   [4, 5],
                "c_Int64": pd.array([None, 5], dtype="Int64"),
                "d_bool":  [False, True],
                "e_boolean": pd.array([None, True], dtype="boolean"),
                "f_cat":   pd.Categorical(["z", "y"], categories=categories),
                "g_text":  ["c", "b"],
                "h_object_bool": np.array([pd.NA, True], dtype=object),
            },
            index=future_idx,
        )
    }

    fake_model = FakeTimeH2O()
    adapter = make_adapter(model=fake_model)
    adapter.fit(context=context, context_exog=context_exog)
    adapter.predict(
        steps=2, context=context, context_exog=context_exog,
        exog=exog, quantiles=None
    )

    rows = dict(
        zip(
            [
                "a_float", "b_int", "c_Int64", "d_bool", "e_boolean", "f_cat",
                "g_text", "h_object_bool"
            ],
            fake_model.last_future_covariates[0]
        )
    )
    assert [row.name for row in fake_model.last_future_covariates[0]] == list(rows)
    pd.testing.assert_series_equal(
        rows["a_float"], pd.Series([0.5, 1.5, 2.5, 3.5, 4.5], name="a_float")
    )
    pd.testing.assert_series_equal(
        rows["b_int"], pd.Series([1, 2, 3, 4, 5], dtype="int64", name="b_int")
    )
    pd.testing.assert_series_equal(
        rows["c_Int64"],
        pd.Series(pd.array([1, None, 3, None, 5], dtype="Int64"), name="c_Int64")
    )
    pd.testing.assert_series_equal(
        rows["d_bool"], pd.Series([1.0, 0.0, 1.0, 0.0, 1.0], name="d_bool")
    )
    pd.testing.assert_series_equal(
        rows["e_boolean"],
        pd.Series([1.0, np.nan, 0.0, np.nan, 1.0], name="e_boolean")
    )
    pd.testing.assert_series_equal(
        rows["f_cat"],
        pd.Series(
            pd.Categorical(["x", "y", "x", "z", "y"], categories=categories),
            name="f_cat"
        )
    )
    assert rows["g_text"].dtype == context_exog["s"]["g_text"].dtype
    assert rows["g_text"].tolist() == ["a", "b", "a", "c", "b"]
    pd.testing.assert_series_equal(
        rows["h_object_bool"],
        pd.Series([1.0, np.nan, 0.0, np.nan, 1.0], name="h_object_bool")
    )


@pytest.mark.parametrize(
    "missing",
    ["one_timestamp", "every_timestamp"],
    ids=lambda x: f"missing: {x}"
)
def test_FoundationModel_TimeH2O_predict_bool_column_with_missing_context_timestamp(
    missing
):
    """
    Test that a bool column with context timestamps missing from
    `context_exog`, which FoundationModel fills with NaN (the column reaches
    the adapter as `object`, with booleans and NaN, or only NaN when none of
    its values is in the context), is sent to the backend as a float 0/1 row
    with NaN for the missing values, not as labels.
    """
    idx = pd.date_range("2024-01-01", periods=8, freq="D")
    context = pd.Series(np.arange(6, dtype=float), index=idx[:6], name="y")
    flag = pd.DataFrame(
        {"flag": [True, False, True, False, True, False, True, True]}, index=idx
    )
    if missing == "one_timestamp":
        context_exog = flag.iloc[:6].drop(idx[2])
        exog = flag.iloc[6:]
        expected_history = [1.0, 0.0, np.nan, 0.0, 1.0, 0.0]
    else:
        # The only value of `flag` is before the context; `k` keeps the
        # context timestamps in `context_exog`.
        context_exog = pd.concat([
            pd.DataFrame({"flag": [True]}, index=[pd.Timestamp("2023-12-01")]),
            pd.DataFrame({"k": np.arange(6, dtype=float)}, index=idx[:6]),
        ])
        exog = flag.iloc[6:].assign(k=[6.0, 7.0])
        expected_history = [np.nan] * 6

    fake_model = FakeTimeH2O()
    model = FoundationModel(model_id="h2oai/timeh2o-v1", model=fake_model)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", MissingValuesWarning)
        model.predict(steps=2, context=context, context_exog=context_exog, exog=exog)

    row = fake_model.last_future_covariates[0][0]
    pd.testing.assert_series_equal(
        row, pd.Series(expected_history + [1.0, 1.0], name="flag")
    )


def test_TimeH2OAdapter_predict_series_without_exog_get_None():
    """
    Test that, in a call with several series, a series without exog gets a
    `None` entry in `future_covariates`, and that `future_covariates` is
    `None` when no series has exog.
    """
    idx = pd.date_range("2024-01-01", periods=3, freq="D")
    future_idx = pd.date_range("2024-01-04", periods=2, freq="D")
    context = {
        "a": pd.Series([1.0, 2.0, 3.0], index=idx, name="a"),
        "b": pd.Series([4.0, 5.0, 6.0], index=idx, name="b"),
    }
    context_exog = {
        "a": pd.DataFrame({"k": [1.0, 2.0, 3.0]}, index=idx),
        "b": None,
    }
    exog = {
        "a": pd.DataFrame({"k": [4.0, 5.0]}, index=future_idx),
        "b": None,
    }

    fake_model = FakeTimeH2O()
    adapter = make_adapter(model=fake_model)
    adapter.fit(context=context, context_exog=context_exog)
    adapter.predict(
        steps=2, context=context, context_exog=context_exog,
        exog=exog, quantiles=None
    )

    rows = fake_model.last_future_covariates
    assert len(rows) == 2
    assert len(rows[0]) == 1
    assert rows[1] is None

    adapter.predict(
        steps=2, context=context, context_exog={"a": None, "b": None},
        exog={"a": None, "b": None}, quantiles=None
    )
    assert fake_model.last_future_covariates is None


def test_TimeH2OAdapter_predict_series_without_exog_key():
    """
    Test that a series with no entry in `context_exog` and `exog` (empty
    dicts, as in backtesting) is forecast with no covariates, without a
    KeyError.
    """
    fake_model = FakeTimeH2O()
    adapter = make_adapter(model=fake_model)
    context = {"sales": y}
    adapter.fit(context=context, context_exog=None)

    raw = adapter.predict(
        steps=3, context=context, context_exog={}, exog={}, quantiles=None
    )

    assert raw["sales"].shape == (3, 1)
    assert fake_model.last_future_covariates is None
    assert fake_model.last_past_covariates is None


def test_FoundationModel_TimeH2O_predict_heterogeneous_series_in_one_call():
    """
    Test through FoundationModel that series with different lengths and
    exog columns are forecast in a single backend call, without padding
    (each context keeps its own length), with their own covariate rows.
    """
    idx = pd.date_range("2024-01-01", periods=6, freq="D")
    future_idx = pd.date_range("2024-01-07", periods=2, freq="D")
    series = {
        "two":  pd.Series([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], index=idx, name="two"),
        "one":  pd.Series([7.0, 8.0, 9.0], index=idx[3:], name="one"),
        "none": pd.Series([1.0, 2.0, 3.0, 4.0], index=idx[2:], name="none"),
    }
    exog_fit = {
        "two": pd.DataFrame(
            {"k": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0], "j": [0.0, 1.0, 0.0, 1.0, 0.0, 1.0]},
            index=idx,
        ),
        "one": pd.DataFrame({"k": [7.0, 8.0, 9.0]}, index=idx[3:]),
    }
    exog_future = {
        "two": pd.DataFrame({"k": [10.0, 11.0], "j": [0.0, 1.0]}, index=future_idx),
        "one": pd.DataFrame({"k": [12.0, 13.0]}, index=future_idx),
    }

    fake_model = FakeTimeH2O()
    model = FoundationModel(model_id="h2oai/timeh2o-v1", model=fake_model)
    warn_msg = re.escape("No `exog` for series {'none'}.")
    with pytest.warns(MissingExogWarning, match=warn_msg):
        model.fit(series=series, exog=exog_fit)
    predictions = model.predict(steps=2, exog=exog_future)

    assert list(predictions["level"].unique()) == ["two", "one", "none"]
    assert len(fake_model.calls) == 1
    contexts = fake_model.last_contexts
    np.testing.assert_array_equal(contexts[0], [1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    np.testing.assert_array_equal(contexts[1], [7.0, 8.0, 9.0])
    np.testing.assert_array_equal(contexts[2], [1.0, 2.0, 3.0, 4.0])
    rows = fake_model.last_future_covariates
    assert [None if r is None else len(r) for r in rows] == [2, 1, None]
    np.testing.assert_array_equal(
        rows[0][0].to_numpy(), [0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0]
    )
    np.testing.assert_array_equal(
        rows[0][1].to_numpy(), [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 10.0, 11.0]
    )
    np.testing.assert_array_equal(
        rows[1][0].to_numpy(), [7.0, 8.0, 9.0, 12.0, 13.0]
    )


def test_FoundationModel_TimeH2O_past_only_columns_MissingExogWarning():
    """
    Test through FoundationModel that historical exog columns without future
    values raise its MissingExogWarning and are not sent to the backend,
    neither as future nor as past covariates.
    """
    steps = 3
    exog_fit = pd.DataFrame(
        {"known": np.arange(50, dtype=float), "past": np.arange(50, dtype=float) * 2},
        index=y.index,
    )
    future_index = pd.date_range(
        y.index[-1] + y.index.freq, periods=steps, freq=y.index.freq
    )
    future_exog = pd.DataFrame(
        {"known": np.arange(50, 50 + steps, dtype=float)}, index=future_index
    )

    fake_model = FakeTimeH2O()
    model = FoundationModel(model_id="h2oai/timeh2o-v1", model=fake_model)
    model.fit(series=y, exog=exog_fit)
    warn_msg = re.escape(
        "`exog` has no future values for historical exog columns of series "
        "{'sales': ['past']}. They are ignored: TimeH2OAdapter only uses "
        "covariates that also have future values."
    )
    with pytest.warns(MissingExogWarning, match=warn_msg):
        model.predict(steps=steps, exog=future_exog)

    rows = fake_model.last_future_covariates
    assert len(rows) == 1
    assert [row.name for row in rows[0]] == ["known"]
    np.testing.assert_array_equal(
        rows[0][0].to_numpy(), np.arange(50 + steps, dtype=float)
    )
    assert fake_model.last_past_covariates is None


@pytest.mark.parametrize(
    "quantiles",
    [[0.0], [1.0]],
    ids=lambda x: f"quantiles={x}"
)
def test_TimeH2OAdapter_predict_ValueError_when_quantile_out_of_range(quantiles):
    """
    Test that levels equal to 0 or 1 are not validated by the adapter: the
    ValueError of the backend is propagated.
    """
    err_msg = re.escape(
        "quantile_levels must be non-empty and strictly between 0 and 1"
    )
    with pytest.raises(ValueError, match=err_msg):
        fit_and_predict(make_adapter(), steps=3, quantiles=quantiles)


# ==============================================================================
# Tests TimeH2OAdapter._load_model
# ==============================================================================
class _RecordingTimeH2O(FakeTimeH2O):
    """
    FakeTimeH2O that records the arguments of from_pretrained.
    """
    last_args = None

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, **kwargs):
        cls.last_args = (pretrained_model_name_or_path, kwargs)
        return super().from_pretrained(pretrained_model_name_or_path, **kwargs)


def _mock_h2ofm_module(monkeypatch, version="0.43.1"):
    """
    Replace `h2ofm` with a module whose `TimeH2O` is `_RecordingTimeH2O`, and
    make `importlib.metadata.version` return `version` as the installed
    version, so that the tests do not depend on the h2ofm of the machine.
    `version=None` means that the package has no metadata.
    """
    module = types.ModuleType("h2ofm")
    module.TimeH2O = _RecordingTimeH2O
    _RecordingTimeH2O.last_args = None
    monkeypatch.setitem(sys.modules, "h2ofm", module)

    def fake_version(name):
        if version is None:
            raise importlib.metadata.PackageNotFoundError(name)
        return version

    monkeypatch.setattr(importlib.metadata, "version", fake_version)


@pytest.mark.parametrize(
    "kwargs, expected_batch_size",
    [({"batch_size": 8}, 8), ({}, 64)],
    ids=["batch_size=8", "default"]
)
def test_TimeH2OAdapter_load_model_LicenseWarning_and_forwards_device_and_batch_size(
    monkeypatch, kwargs, expected_batch_size
):
    """
    Test that _load_model issues a LicenseWarning, forwards the model_id, the
    resolved device and batch_size to TimeH2O.from_pretrained, and is a no-op
    once the model is loaded. The `h2ofm` module is mocked so no network
    call happens.
    """
    _mock_h2ofm_module(monkeypatch)
    adapter = TimeH2OAdapter(model_id="h2oai/timeh2o-v1", device="cpu", **kwargs)

    warn_msg = re.escape(
        "The weights for 'h2oai/timeh2o-v1' are released under H2O Model "
        "Non-Commercial Licence v1.0 (non-commercial and non-production use "
        "only). Review the license terms before commercial or production use. "
        "See https://huggingface.co/h2oai/timeh2o-v1/blob/main/LICENSE."
    )
    with pytest.warns(LicenseWarning, match=warn_msg):
        adapter._load_model()
    assert isinstance(adapter._model, _RecordingTimeH2O)
    assert _RecordingTimeH2O.last_args == (
        "h2oai/timeh2o-v1", {"device": "cpu", "batch_size": expected_batch_size}
    )
    assert adapter._model.batch_size == expected_batch_size

    loaded = adapter._model
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        adapter._load_model()
    assert adapter._model is loaded
    assert caught == []


def test_TimeH2OAdapter_load_model_ImportError_when_h2ofm_not_installed_no_LicenseWarning(
    monkeypatch
):
    """
    Test that _load_model raises an ImportError with the install command
    (`backend_package`) and the Python requirement of h2ofm when it is not
    installed, and that no LicenseWarning is issued since the weights are
    never loaded.
    """
    monkeypatch.setitem(sys.modules, "h2ofm", None)
    adapter = TimeH2OAdapter(model_id="h2oai/timeh2o-v1")
    err_msg = re.escape(
        "h2ofm is required for TimeH2OAdapter. Install it with "
        "`pip install \"h2ofm>=0.43\"` (h2ofm requires Python >= 3.12)."
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pytest.raises(ImportError, match=err_msg):
            adapter._load_model()
    assert not any(issubclass(w.category, LicenseWarning) for w in caught)


@pytest.mark.parametrize(
    "installed", ["0.42.0", "0.42.9.post1"], ids=lambda v: f"h2ofm={v}"
)
def test_TimeH2OAdapter_load_model_ImportError_when_h2ofm_older_than_0_43_no_LicenseWarning(
    monkeypatch, installed
):
    """
    Test that _load_model raises an ImportError with the upgrade command when
    the installed h2ofm is older than 0.43, before the LicenseWarning and
    without loading the weights.
    """
    _mock_h2ofm_module(monkeypatch, version=installed)
    adapter = TimeH2OAdapter(model_id="h2oai/timeh2o-v1", device="cpu")

    err_msg = re.escape(
        f"TimeH2OAdapter requires `h2ofm>=0.43`, but h2ofm {installed} is "
        f'installed. Upgrade with `pip install -U "h2ofm>=0.43"`.'
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pytest.raises(ImportError, match=err_msg):
            adapter._load_model()
    assert not any(issubclass(w.category, LicenseWarning) for w in caught)
    assert adapter._model is None
    assert _RecordingTimeH2O.last_args is None


@pytest.mark.parametrize(
    "installed", ["0.43.0", "0.43.0rc1", "0.43", None], ids=lambda v: f"h2ofm={v}"
)
def test_TimeH2OAdapter_load_model_accepts_0_43_its_pre_releases_and_missing_metadata(
    monkeypatch, installed
):
    """
    Test that _load_model loads the model with h2ofm 0.43, a pre-release of
    it, and without package metadata (`None`), where the check is skipped.
    """
    _mock_h2ofm_module(monkeypatch, version=installed)
    adapter = TimeH2OAdapter(model_id="h2oai/timeh2o-v1", device="cpu")

    with pytest.warns(LicenseWarning):
        adapter._load_model()

    assert isinstance(adapter._model, _RecordingTimeH2O)
    assert _RecordingTimeH2O.last_args[0] == "h2oai/timeh2o-v1"


@pytest.mark.parametrize("device", ["auto", "mps", "mps:0"])
def test_TimeH2OAdapter_load_model_mps_falls_back_to_cpu_with_warning(
    monkeypatch, device
):
    """
    Test that MPS, selected by "auto" or requested explicitly, falls back to
    CPU with a UserWarning, since h2ofm only runs on CPU and CUDA.
    """
    _mock_h2ofm_module(monkeypatch)
    mock_torch = MagicMock()
    mock_torch.cuda.is_available.return_value = False
    mock_torch.backends.mps.is_available.return_value = True
    adapter = TimeH2OAdapter(model_id="h2oai/timeh2o-v1", device=device)

    warn_msg = re.escape(
        "MPS device is not supported by TimeH2O because the h2ofm library only "
        "runs on CPU and CUDA. Falling back to CPU."
    )
    with patch.dict("sys.modules", {"torch": mock_torch}):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", LicenseWarning)
            with pytest.warns(UserWarning, match=warn_msg):
                adapter._load_model()

    assert adapter._model.device == "cpu"


def test_TimeH2OAdapter_load_model_noop_when_already_set():
    """
    Test that _load_model keeps a model passed to the constructor.
    """
    fake_model = FakeTimeH2O()
    adapter = make_adapter(model=fake_model)
    adapter._load_model()
    assert adapter._model is fake_model


# ==============================================================================
# Tests ForecasterFoundation with TimeH2O
# ==============================================================================
@pytest.mark.parametrize(
    "interval, expected",
    [
        ([0.1, 0.9], (0.1, 0.9)),
        ([0.05, 0.95], (0.05, 0.95)),
        ([0.01, 0.99], (0.01, 0.99)),
        (0.9, (0.05, 0.95)),
        (0.98, (0.01, 0.99)),
    ],
    ids=lambda x: str(x),
)
def test_ForecasterFoundation_TimeH2O_predict_interval_any_level(interval, expected):
    """
    Test predict_interval with any level, also when it comes from a float
    coverage (0.9 gives 0.04999999999999999 and 0.98 gives
    0.010000000000000009), since TimeH2O has no fixed quantile grid.
    """
    forecaster = ForecasterFoundation(
        estimator=FoundationModel(model_id="h2oai/timeh2o-v1")
    )
    forecaster.estimator.adapter._model = FakeTimeH2O()
    forecaster.fit(series=y)
    result = forecaster.predict_interval(steps=3, interval=interval)

    assert list(result.columns) == ["level", "pred", "lower_bound", "upper_bound"]
    np.testing.assert_array_almost_equal(result["pred"].to_numpy(), [0.5] * 3)
    np.testing.assert_array_almost_equal(
        result["lower_bound"].to_numpy(), [expected[0]] * 3
    )
    np.testing.assert_array_almost_equal(
        result["upper_bound"].to_numpy(), [expected[1]] * 3
    )


# ==============================================================================
# Tests TimeH2OAdapter: known covariates constant over the context
# ==============================================================================
@pytest.mark.parametrize(
    "history, future, warns",
    [
        ([2.5] * 50, [2.56] * 3, True),
        ([2.5] * 50, [2.5] * 3, False),
        (list(np.sin(np.arange(50.0))), [2.56] * 3, False),
        (["a"] * 50, ["b"] * 3, False),
    ],
    ids=["constant_then_change", "constant_future", "varying_history", "text"],
)
def test_ForecasterFoundation_TimeH2O_predict_FeatureOutOfRangeWarning_when_known_covariate_constant_in_context(
    history, future, warns
):
    """
    Test that, through ForecasterFoundation.predict, a known covariate that is
    constant over the context and changes over the horizon raises one
    FeatureOutOfRangeWarning naming the (series, column) pair and pointing to
    the line of the user's call, and that there is no warning when the future
    keeps the same value, when the history varies or when the column is text.
    """
    exog = pd.DataFrame(
        {"price": history + future},
        index=pd.date_range("2020-01-01", periods=53, freq="ME"),
    )
    forecaster = ForecasterFoundation(
        estimator=FoundationModel(model_id="h2oai/timeh2o-v1")
    )
    forecaster.estimator.adapter._model = FakeTimeH2O()
    forecaster.fit(series=y, exog=exog.iloc[:50])

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        forecaster.predict(steps=3, exog=exog.iloc[50:])
    caught = [w for w in caught if issubclass(w.category, FeatureOutOfRangeWarning)]

    if warns:
        assert len(caught) == 1
        assert "[('sales', 'price')]" in str(caught[0].message)
        assert caught[0].filename == __file__
    else:
        assert caught == []


def test_TimeH2OAdapter_predict_no_FeatureOutOfRangeWarning_when_checkpoint_ignores_covariates():
    """
    Test that a known covariate constant over the context that changes over
    the horizon raises no FeatureOutOfRangeWarning when the checkpoint does
    not use covariates (`config.variate_attention` is False, as in the tiny
    checkpoint).
    """
    idx = pd.date_range("2024-01-01", periods=6, freq="D")
    future_idx = pd.date_range("2024-01-07", periods=2, freq="D")
    context = {"s": pd.Series(np.arange(6, dtype=float), index=idx, name="s")}
    context_exog = {"s": pd.DataFrame({"price": [2.5] * 6}, index=idx)}
    exog = {"s": pd.DataFrame({"price": [2.56] * 2}, index=future_idx)}

    fake_model = FakeTimeH2O(variate_attention=False)
    adapter = make_adapter(model=fake_model)
    adapter.fit(context=context, context_exog=context_exog)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        adapter.predict(
            steps=2, context=context, context_exog=context_exog,
            exog=exog, quantiles=None
        )

    assert not any(issubclass(w.category, FeatureOutOfRangeWarning) for w in caught)
    assert fake_model.last_future_covariates is not None


def test_TimeH2OAdapter_warn_if_constant_known_covariates_message():
    """
    Test the message of the warning, called directly with two series and,
    in the first one, two columns constant over the context that change
    over the horizon, a column that varies, a past-only column and a
    future-only column: every constant (series, column) pair is named, in
    order.
    """
    context_exog = {
        "y": pd.DataFrame({
            "p": np.full(100, 2.5),
            "q": np.sin(np.arange(100.0)),
            "r": np.zeros(100),
            "only_past": 1.0,
        }),
        "z": pd.DataFrame({"p": np.full(100, 2.5)}),
    }
    exog = {
        "y": pd.DataFrame({
            "p": np.full(10, 2.56),
            "q": np.zeros(10),
            "r": np.ones(10),
            "only_future": 9.0,
        }),
        "z": pd.DataFrame({"p": np.full(10, 2.56)}),
    }

    caught = flat_covariate_warnings(context_exog, exog)

    assert len(caught) == 1
    assert caught[0].category is FeatureOutOfRangeWarning
    assert str(caught[0].message).startswith(
        "Known covariates that are constant over the context and change over the "
        "forecast horizon, as (series, column): [('y', 'p'), ('y', 'r'), ('z', 'p')]. "
        "TimeH2O can return "
        "very wide prediction intervals in this case. A `context_length` that "
        "includes earlier changes of these columns avoids it; otherwise, "
        "consider removing them."
    )


@pytest.mark.parametrize(
    "history, future",
    [
        (np.zeros(100, dtype=bool), [False] * 5 + [True, True] + [False] * 3),
        (pd.Series([False] * 99 + [None], dtype=object), [True] * 10),
        (np.r_[2.5, np.nan, 2.5, 2.5, np.nan, np.full(95, 2.5)], np.full(10, 2.56)),
        (np.r_[np.full(99, 2.5), np.inf], np.full(10, 2.56)),
    ],
    ids=["bool_indicator", "object_bool_with_missing", "constant_with_nan",
         "constant_with_inf"],
)
def test_TimeH2OAdapter_warn_if_constant_known_covariates_warns(history, future):
    """
    Test that the method warns, and issues no other warning (an infinite value
    raises no RuntimeWarning from numpy), for a bool indicator False over the
    whole context and True over two steps of the horizon, an `object` column
    with False and a missing value (checked as 0/1), a constant context with
    missing values in between, and a constant context with an infinite value.
    """
    context_exog = {"y": pd.DataFrame({"p": history})}
    exog = {"y": pd.DataFrame({"p": future})}

    caught = flat_covariate_warnings(context_exog, exog)

    assert [w.category for w in caught] == [FeatureOutOfRangeWarning]
    assert "[('y', 'p')]" in str(caught[0].message)


_noisy = 2.5 + 0.01 * np.sin(np.arange(1000.0))
_rare = np.zeros(900)
_rare[[100, 465]] = 1.0
_idx_calendar = pd.date_range("2023-08-27", periods=134, freq="D")
_constant = {"y": pd.DataFrame({"p": np.full(100, 2.5)})}
_change = {"y": pd.DataFrame({"p": np.full(10, 2.56)})}


@pytest.mark.parametrize(
    "context_exog, exog",
    [
        ({"y": pd.DataFrame({"p": np.sin(np.arange(100.0))})}, _change),
        ({"y": pd.DataFrame({"p": 2.5 + 1e-4 * np.sin(np.arange(500.0))})},
         {"y": pd.DataFrame({"p": np.full(10, 2.56)})}),
        ({"y": pd.DataFrame({"p": _noisy})},
         {"y": pd.DataFrame({"p": np.full(10, 2.5 + 6 * _noisy.std())})}),
        ({"y": pd.DataFrame({"month": _idx_calendar[:120].month})},
         {"y": pd.DataFrame({"month": _idx_calendar[120:].month})}),
        ({"y": pd.DataFrame({"h": np.r_[np.ones(50), np.zeros(450)]})},
         {"y": pd.DataFrame({"h": np.ones(10)})}),
        ({"y": pd.DataFrame({"h": _rare})},
         {"y": pd.DataFrame({"h": np.r_[np.zeros(5), 1.0, np.zeros(4)]})}),
        (_constant, {"y": pd.DataFrame({"p": np.full(10, 2.5)})}),
        (_constant, {"y": pd.DataFrame({"p": [2.5, np.nan, 2.5, np.inf, 2.5]})}),
        (_constant, {"y": pd.DataFrame({"p": ["a"] * 10})}),
        ({"y": pd.DataFrame({"p": np.full(100, 0.1, dtype=np.float32)})},
         {"y": pd.DataFrame({"p": np.full(10, 0.1)})}),
        ({"y": pd.DataFrame({"p": np.full(100, np.nan)})}, _change),
        ({"y": pd.DataFrame({"c": ["a"] * 100})},
         {"y": pd.DataFrame({"c": ["b"] * 10})}),
        ({"y": pd.DataFrame({"c": pd.Categorical(["a"] * 100, categories=["a", "b"])})},
         {"y": pd.DataFrame({"c": pd.Categorical(["b"] * 10, categories=["a", "b"])})}),
        ({"y": pd.DataFrame({"c": ["a"] * 100})},
         {"y": pd.DataFrame({"c": np.ones(10)})}),
        (_constant, {"y": pd.DataFrame({"other": np.full(10, 2.56)})}),
        ({"y": pd.DataFrame({"p": np.full(100, 2.5), "past": 1.0})},
         {"y": pd.DataFrame({"p": np.full(10, 2.5)})}),
        (None, _change),
        (_constant, None),
        ({"y": None}, _change),
        (_constant, {"y": None}),
    ],
    ids=["varying", "nearly_constant", "jump_6_std", "month_new_year",
         "indicator_50_ones", "indicator_seen_twice", "future_equal",
         "future_equal_with_nan_inf", "numeric_history_text_future",
         "float32_context_float64_future", "history_all_nan", "text", "category",
         "text_history_numeric_future", "only_future", "only_past",
         "context_exog_None", "exog_None", "series_context_exog_None",
         "series_exog_None"],
)
def test_TimeH2OAdapter_warn_if_constant_known_covariates_no_warning(context_exog, exog):
    """
    Test that the method does not warn when the context of the column is not
    exactly constant (varying, nearly constant, a jump of 6 standard
    deviations after a noisy context, the month with 120 days of context and
    a horizon that crosses the new year, indicators seen in the context),
    when the future keeps the value of the context (also with missing and
    infinite future values, and with a float32 context and a float64
    future, compared as float32), when the history is all NaN, for text and
    category columns (also text in the context and numbers in the future,
    and the reverse), for columns only in the future or only in the
    context, and when `context_exog` or `exog` is None, for every series or
    for one of them.
    """
    caught = flat_covariate_warnings(context_exog, exog)

    assert caught == []


# Tests TimeH2OAdapter._load_model with the location of the weights in `model`
# ==============================================================================
@pytest.mark.parametrize("location", ["folder", "repository"], ids=lambda x: x)
def test_TimeH2OAdapter_load_model_loads_the_weights_from_the_location_passed_in_model(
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

    _mock_h2ofm_module(monkeypatch)

    adapter = TimeH2OAdapter("h2oai/timeh2o-v1", model=model, device="cpu")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=LicenseWarning)
        adapter._load_model()

    assert _RecordingTimeH2O.last_args[0] == model
    assert isinstance(adapter._model, _RecordingTimeH2O)
