# Unit test TSICLAdapter
# ==============================================================================
import re
import pickle
import builtins
import warnings
from unittest.mock import MagicMock, patch
import pytest
import numpy as np
import pandas as pd
from skforecast.foundation._adapters import TSICLAdapter
from skforecast.exceptions import LicenseWarning
from .fixtures_adapters import (
    y, exog, y_wide, y_dict, exog_shared,
    prepare_fit_args, prepare_predict_args
)
from .fixtures_tsicl import FakeTSICL, fake_tsicl_module


# ==============================================================================
# Tests TSICLAdapter.__init__
# ==============================================================================
def test_TSICLAdapter_init_default_params():
    """
    Test that default parameter values are set correctly and class-level
    attributes are properly initialised.
    """
    adapter = TSICLAdapter(model_id="taharnbl/TS-ICL")
    assert adapter.model_id == "taharnbl/TS-ICL"
    assert adapter.checkpoint_version == "tsicl-v2.ckpt"
    assert adapter.context_length == 4096
    assert adapter.device == "auto"
    assert adapter.allow_auto_download is True
    assert adapter._model is None
    assert adapter._resolved_device is None
    assert adapter.context_ is None
    assert adapter.context_exog_ is None
    assert adapter.is_fitted is False
    assert TSICLAdapter.allow_exog is True


@pytest.mark.parametrize(
    "context_length",
    [0, -1, None, 1.5, "not_int"],
    ids=lambda cl: f"context_length={cl}"
)
def test_TSICLAdapter_init_ValueError_when_context_length_invalid(context_length):
    """
    Test that __init__ raises ValueError for non-positive-integer
    context_length values.
    """
    with pytest.raises(ValueError, match=re.escape("`context_length` must be a positive integer")):
        TSICLAdapter(
            model_id="taharnbl/TS-ICL", context_length=context_length
        )


def test_TSICLAdapter_init_custom_params_stored():
    """
    Test that custom constructor parameters are stored correctly.
    """
    adapter = TSICLAdapter(
        model_id="taharnbl/TS-ICL",
        checkpoint_version="tsicl-v2.ckpt",
        context_length=512,
        device="cpu",
        allow_auto_download=False,
    )
    assert adapter.checkpoint_version == "tsicl-v2.ckpt"
    assert adapter.context_length == 512
    assert adapter.device == "cpu"
    assert adapter.allow_auto_download is False


def test_TSICLAdapter_pickle_drops_resolved_device():
    """
    Test that the resolved device is not pickled, so that `device` is
    resolved again on the machine where the adapter is loaded, and that the
    adapter keeps it.
    """
    adapter = TSICLAdapter(model_id="taharnbl/TS-ICL", device="auto")
    adapter._resolved_device = "cuda"

    loaded = pickle.loads(pickle.dumps(adapter))

    assert loaded._resolved_device is None
    assert adapter._resolved_device == "cuda"


# ==============================================================================
# Tests TSICLAdapter.get_params / set_params
# ==============================================================================
def test_TSICLAdapter_get_params_returns_expected_keys_and_values():
    """
    Test that get_params returns all expected keys with the values set at
    construction.
    """
    adapter = TSICLAdapter(
        model_id="taharnbl/TS-ICL",
        context_length=512,
        device="cpu",
    )
    params = adapter.get_params()
    assert set(params.keys()) == {
        "model_id", "checkpoint_version", "context_length",
        "device", "allow_auto_download",
    }
    assert params["model_id"] == "taharnbl/TS-ICL"
    assert params["context_length"] == 512
    assert params["device"] == "cpu"
    assert params["allow_auto_download"] is True


@pytest.mark.parametrize(
    "params, match",
    [
        ({"context_length": 0}, "`context_length` must be a positive integer"),
        ({"context_length": -1}, "`context_length` must be a positive integer"),
        ({"unknown_param": 42}, "Invalid parameter"),
    ],
    ids=["context_length=0", "context_length=-1", "unknown_param"]
)
def test_TSICLAdapter_set_params_ValueError_when_invalid(params, match):
    """
    Test that set_params raises ValueError for invalid parameter values or
    unknown parameter names.
    """
    adapter = TSICLAdapter(model_id="taharnbl/TS-ICL")
    with pytest.raises(ValueError, match=re.escape(match)):
        adapter.set_params(**params)


@pytest.mark.parametrize(
    "param, value, resets_model",
    [
        ("checkpoint_version", "tsicl-v1.ckpt", True),
        ("allow_auto_download", False, True),
        ("device", "cpu", True),
        ("model_id", "taharnbl/TS-ICL-large", False),
        ("context_length", 128, False),
    ],
    ids=lambda x: str(x)
)
def test_TSICLAdapter_set_params_updates_and_resets_model(
    param, value, resets_model
):
    """
    Test that set_params updates the given parameter and resets _model
    only when checkpoint_version, allow_auto_download or device changes
    (the device decides the precision the model is loaded with). Returns
    self.
    """
    adapter = TSICLAdapter(
        model_id="taharnbl/TS-ICL", model=FakeTSICL()
    )
    assert adapter._model is not None
    result = adapter.set_params(**{param: value})
    assert result is adapter
    assert getattr(adapter, param) == value
    if resets_model:
        assert adapter._model is None
    else:
        assert adapter._model is not None


def test_TSICLAdapter_set_params_no_reset_when_value_unchanged():
    """
    Test that set_params does not reset _model or _resolved_device when reset
    keys are set to their current values (no actual change).
    """
    adapter = TSICLAdapter(model_id="taharnbl/TS-ICL", model=FakeTSICL())
    adapter._resolved_device = "cpu"
    assert adapter._model is not None

    adapter.set_params(
        checkpoint_version="tsicl-v2.ckpt",
        allow_auto_download=True,
        device="auto",
    )

    assert adapter._model is not None  # not reset because values unchanged
    assert adapter._resolved_device == "cpu"  # device unchanged, not reset


# ==============================================================================
# Tests TSICLAdapter.fit
# ==============================================================================
@pytest.mark.parametrize(
    "context_length, expected_len",
    [(10, 10), (25, 25), (50, 50), (100, 50)],
    ids=lambda x: f"{x}"
)
def test_TSICLAdapter_fit_output_single_series(context_length, expected_len):
    """
    Test fit on a single series: returns self, sets is_fitted=True,
    stores history trimmed to context_length,
    and does not modify the input series.
    """
    adapter = TSICLAdapter(
        model_id="taharnbl/TS-ICL", context_length=context_length
    )
    y_copy = y.copy()
    context, context_exog = prepare_fit_args(y, context_length=context_length)
    result = adapter.fit(
        context=context, context_exog=context_exog
    )

    assert result is adapter
    assert adapter.is_fitted is True
    hist = next(iter(adapter.context_.values()))
    assert len(hist) == expected_len
    pd.testing.assert_series_equal(hist, y.iloc[-expected_len:])
    pd.testing.assert_series_equal(y, y_copy)


@pytest.mark.parametrize(
    "series_input",
    [y_wide, y_dict],
    ids=["wide_dataframe", "dict"]
)
def test_TSICLAdapter_fit_output_multi_series(series_input):
    """
    Test fit on multi-series input (wide DataFrame or dict): sets is_fitted
    and stores a dict of Series keyed by series
    names, each trimmed to context_length.
    """
    context_length = 10
    adapter = TSICLAdapter(
        model_id="taharnbl/TS-ICL", context_length=context_length
    )
    context, context_exog = prepare_fit_args(series_input, context_length=context_length)
    adapter.fit(
        context=context, context_exog=context_exog
    )

    assert adapter.is_fitted is True
    assert set(adapter.context_.keys()) == {"s1", "s2"}
    for name, s in adapter.context_.items():
        assert isinstance(s, pd.Series)
        assert len(s) == context_length


def test_TSICLAdapter_fit_exog_stored_and_trimmed():
    """
    Test that exog is stored in context_exog_, trimmed to context_length,
    and that None exog maps all series to None.
    """
    context_length = 15
    adapter = TSICLAdapter(
        model_id="taharnbl/TS-ICL", context_length=context_length
    )

    # Fit with exog
    context, context_exog = prepare_fit_args(y, exog=exog, context_length=context_length)
    adapter.fit(
        context=context, context_exog=context_exog
    )
    hist_exog = next(iter(adapter.context_exog_.values()))
    assert len(hist_exog) == context_length
    pd.testing.assert_frame_equal(hist_exog, exog.iloc[-context_length:])

    # Fit without exog → context_exog_ is None
    ctx2, ctx_exog2 = prepare_fit_args(y)
    adapter.fit(
        context=ctx2, context_exog=ctx_exog2
    )
    assert adapter.context_exog_ is None


def test_TSICLAdapter_fit_multiseries_exog_broadcast_and_per_series():
    """
    Test that a shared exog DataFrame is broadcast to all series, and that
    a per-series exog dict stores correctly (present key → stored, absent
    key → None). Context_length trims exog per series.
    """
    context_length = 8
    adapter = TSICLAdapter(
        model_id="taharnbl/TS-ICL", context_length=context_length
    )

    # Shared exog broadcast
    context, context_exog = prepare_fit_args(y_dict, exog=exog_shared, context_length=context_length)
    adapter.fit(
        context=context, context_exog=context_exog
    )
    for name in y_dict:
        assert adapter.context_exog_[name] is not None
        assert len(adapter.context_exog_[name]) == context_length

    # Per-series exog dict: s1 has exog, s2 does not
    ctx2, ctx_exog2 = prepare_fit_args(
        y_dict, exog={"s1": exog_shared.copy()}
    )
    adapter.fit(
        context=ctx2, context_exog=ctx_exog2
    )
    assert adapter.context_exog_["s1"] is not None
    assert adapter.context_exog_["s2"] is None


# ==============================================================================
# Tests TSICLAdapter.predict — single series
# ==============================================================================
def test_TSICLAdapter_predict_point_forecast_single_series():
    """
    Test point forecast (quantiles=None) on a single series: returns a
    dict with a single array of shape (steps, 1), correct index, and
    values = 0.5 (FakeTSICL's quantile-equals-level convention with
    query_levels=[0.5]).
    """
    adapter = TSICLAdapter(
        model_id="taharnbl/TS-ICL", model=FakeTSICL()
    )
    ctx, ctx_exog = prepare_fit_args(y)
    adapter.fit(context=ctx, context_exog=ctx_exog)

    ctx_p, ctx_exog_p, exog_p = prepare_predict_args(adapter, steps=12)
    raw = adapter.predict(
        steps=12, context=ctx_p, context_exog=ctx_exog_p,
        exog=exog_p, quantiles=None
    )

    assert isinstance(raw, dict)
    assert list(raw.keys()) == ["sales"]
    arr = raw["sales"]
    assert arr.shape == (12, 1)
    np.testing.assert_array_almost_equal(arr[:, 0], np.full(12, 0.5))


def test_TSICLAdapter_predict_quantile_forecast_single_series():
    """
    Test quantile forecast on a single series: returns dict with correct
    shape, and each quantile column equals its level (FakeTSICL property).
    """
    quantiles = [0.1, 0.5, 0.9]
    adapter = TSICLAdapter(
        model_id="taharnbl/TS-ICL", model=FakeTSICL()
    )
    ctx, ctx_exog = prepare_fit_args(y)
    adapter.fit(context=ctx, context_exog=ctx_exog)

    ctx_p, ctx_exog_p, exog_p = prepare_predict_args(adapter, steps=5)
    raw = adapter.predict(
        steps=5, context=ctx_p, context_exog=ctx_exog_p,
        exog=exog_p, quantiles=quantiles
    )

    arr = raw["sales"]
    assert arr.shape == (5, 3)
    for i, q in enumerate(quantiles):
        np.testing.assert_array_almost_equal(arr[:, i], np.full(5, q))


# ==============================================================================
# Tests TSICLAdapter.predict — multi-series
# ==============================================================================
@pytest.mark.parametrize(
    "series_input",
    [y_wide, y_dict],
    ids=["wide_dataframe", "dict"]
)
def test_TSICLAdapter_predict_point_forecast_multi_series(series_input):
    """
    Test point forecast on multi-series: returns a dict with one array per
    series, each of shape (steps, 1) with value 0.5.
    """
    adapter = TSICLAdapter(
        model_id="taharnbl/TS-ICL", model=FakeTSICL()
    )
    ctx, ctx_exog = prepare_fit_args(series_input)
    adapter.fit(context=ctx, context_exog=ctx_exog)

    ctx_p, ctx_exog_p, exog_p = prepare_predict_args(adapter, steps=5)
    raw = adapter.predict(
        steps=5, context=ctx_p, context_exog=ctx_exog_p,
        exog=exog_p, quantiles=None
    )

    assert set(raw.keys()) == {"s1", "s2"}
    for name in ["s1", "s2"]:
        assert raw[name].shape == (5, 1)
        np.testing.assert_array_almost_equal(raw[name][:, 0], np.full(5, 0.5))


def test_TSICLAdapter_predict_quantile_forecast_multi_series():
    """
    Test quantile forecast on multi-series: returns a dict with one array
    per series, each of shape (steps, n_quantiles) with correct values.
    """
    quantiles = [0.1, 0.5, 0.9]
    adapter = TSICLAdapter(
        model_id="taharnbl/TS-ICL", model=FakeTSICL()
    )
    ctx, ctx_exog = prepare_fit_args(y_dict)
    adapter.fit(context=ctx, context_exog=ctx_exog)

    ctx_p, ctx_exog_p, exog_p = prepare_predict_args(adapter, steps=4)
    raw = adapter.predict(
        steps=4, context=ctx_p, context_exog=ctx_exog_p,
        exog=exog_p, quantiles=quantiles
    )

    for name in ["s1", "s2"]:
        assert raw[name].shape == (4, 3)
        for i, q in enumerate(quantiles):
            np.testing.assert_array_almost_equal(raw[name][:, i], np.full(4, q))


@pytest.mark.parametrize(
    "lengths, stacked_output",
    [((30, 30), True), ((30, 20), False)],
    ids=["same length: stacked output", "different lengths: list output"]
)
def test_TSICLAdapter_predict_output_when_backend_returns_array_or_list(
    lengths, stacked_output
):
    """
    Test that predict returns one array of shape (steps, n_quantiles) per
    series both when the backend returns one stacked array (series of the
    same length) and when it returns a list with one array per series
    (series of different lengths).
    """
    quantiles = [0.1, 0.5, 0.9]
    model = FakeTSICL()
    adapter = TSICLAdapter(model_id="taharnbl/TS-ICL", model=model)
    ctx = {
        name: pd.Series(
            np.arange(length, dtype=float),
            index=pd.date_range("2020-01-01", periods=length, freq="D"),
            name=name,
        )
        for name, length in zip(["s1", "s2"], lengths)
    }
    backend_output = model.forecast(
        inputs=[{"target": series.to_numpy()} for series in ctx.values()],
        prediction_length=4,
        quantile_levels=quantiles,
        squeeze_output=False,
    )[1]
    assert isinstance(backend_output, np.ndarray) is stacked_output

    raw = adapter.predict(
        steps=4, context=ctx, context_exog=None, exog=None, quantiles=quantiles
    )

    assert list(raw.keys()) == ["s1", "s2"]
    for name in ["s1", "s2"]:
        assert raw[name].shape == (4, 3)
        np.testing.assert_array_almost_equal(
            raw[name], np.tile(quantiles, (4, 1))
        )


# ==============================================================================
# Tests TSICLAdapter.predict — model receives correct args
# ==============================================================================
def test_TSICLAdapter_predict_model_receives_correct_args():
    """
    Test that the model's forecast() receives the correct steps,
    quantile_levels, number of inputs, and context_length.
    """
    model = FakeTSICL()
    context_length = 30
    adapter = TSICLAdapter(
        model_id="taharnbl/TS-ICL", model=model, context_length=context_length
    )
    ctx, ctx_exog = prepare_fit_args(y)
    adapter.fit(context=ctx, context_exog=ctx_exog)

    # Point forecast → quantile_levels=[0.5], single input
    ctx_p, ctx_exog_p, exog_p = prepare_predict_args(adapter, steps=9)
    adapter.predict(
        steps=9, context=ctx_p, context_exog=ctx_exog_p,
        exog=exog_p, quantiles=None
    )
    assert model.last_prediction_length == 9
    assert model.last_quantile_levels == [0.5]
    assert len(model.last_inputs) == 1
    assert model.last_context_length == context_length

    # Custom quantiles → forwarded
    adapter.predict(
        steps=3, context=ctx_p, context_exog=ctx_exog_p,
        exog=exog_p, quantiles=[0.05, 0.95],
    )
    assert model.last_quantile_levels == [0.05, 0.95]
    # `tta` is not passed: the test-time adjustments are the default of tsicl
    assert model.last_kwargs == {}


@pytest.mark.parametrize(
    "device, expected_device",
    [("auto", "cpu"), ("mps", "mps"), ("cpu", "cpu")],
    ids=lambda value: f"{value}"
)
def test_TSICLAdapter_predict_device_when_only_mps_is_available(
    device, expected_device
):
    """
    Test that, on a machine with MPS and without CUDA, the backend receives
    the CPU device with `device="auto"` (MPS is experimental in tsicl, so
    it is not selected automatically) and the MPS device only when it is
    requested explicitly.
    """
    mock_torch = MagicMock()
    mock_torch.cuda.is_available.return_value = False
    mock_torch.backends.mps.is_available.return_value = True
    mock_torch.device.side_effect = lambda name: f"torch.device({name})"

    model = FakeTSICL()
    adapter = TSICLAdapter(model_id="taharnbl/TS-ICL", model=model, device=device)
    ctx, ctx_exog = prepare_fit_args(y)
    adapter.fit(context=ctx, context_exog=ctx_exog)
    ctx_p, ctx_exog_p, exog_p = prepare_predict_args(adapter, steps=3)

    with patch.dict("sys.modules", {"torch": mock_torch}):
        adapter.predict(
            steps=3, context=ctx_p, context_exog=ctx_exog_p,
            exog=exog_p, quantiles=None
        )

    assert adapter._resolved_device == expected_device
    assert model.last_device == f"torch.device({expected_device})"


def test_TSICLAdapter_predict_caches_resolved_device_across_calls(monkeypatch):
    """
    Test that `_resolve_torch_device` is invoked at most once across
    multiple predict calls (the resolved device is cached), and that it
    is re-invoked after `set_params(device=...)` invalidates the cache and
    discards the model.
    """
    import skforecast.foundation._adapters._tsicl as adapters_module

    call_count = {"n": 0}
    original = adapters_module._resolve_torch_device

    def counting_resolve(device):
        call_count["n"] += 1
        return original(device)

    monkeypatch.setattr(adapters_module, "_resolve_torch_device", counting_resolve)

    adapter = TSICLAdapter(model_id="taharnbl/TS-ICL", model=FakeTSICL())
    ctx, ctx_exog = prepare_fit_args(y)
    adapter.fit(context=ctx, context_exog=ctx_exog)

    ctx_p, ctx_exog_p, exog_p = prepare_predict_args(adapter, steps=3)
    adapter.predict(
        steps=3, context=ctx_p, context_exog=ctx_exog_p,
        exog=exog_p, quantiles=None
    )
    adapter.predict(
        steps=3, context=ctx_p, context_exog=ctx_exog_p,
        exog=exog_p, quantiles=None
    )
    assert call_count["n"] == 1

    adapter.set_params(device="cpu")
    assert adapter._resolved_device is None
    assert adapter._model is None

    # The model is injected again so that predict does not load the backend
    adapter._model = FakeTSICL()
    adapter.predict(
        steps=3, context=ctx_p, context_exog=ctx_exog_p,
        exog=exog_p, quantiles=None
    )
    assert call_count["n"] == 2


# ==============================================================================
# Tests TSICLAdapter.predict — exog forwarding
# ==============================================================================
def test_TSICLAdapter_predict_past_and_future_covariates_forwarded():
    """
    Test that past exog (from fit history) is forwarded as past_covariates,
    future exog is forwarded as future_covariates, and absent exog results
    in no covariates key.
    """
    model = FakeTSICL()
    adapter = TSICLAdapter(
        model_id="taharnbl/TS-ICL", model=model
    )

    # Fit with exog → predict should pass past_covariates
    ctx, ctx_exog = prepare_fit_args(y, exog=exog)
    adapter.fit(context=ctx, context_exog=ctx_exog)

    future = pd.DataFrame(
        {"feat_a": np.arange(6, dtype=float)},
        index=pd.date_range("2024-03-01", periods=6, freq="ME")
    )
    ctx_p, ctx_exog_p, exog_p = prepare_predict_args(adapter, steps=6, exog=future)
    adapter.predict(
        steps=6, context=ctx_p, context_exog=ctx_exog_p,
        exog=exog_p, quantiles=None
    )
    assert "past_covariates" in model.last_inputs[0]
    assert "future_covariates" in model.last_inputs[0]
    assert set(model.last_inputs[0]["past_covariates"].keys()) == {"feat_a", "feat_b"}
    assert len(model.last_inputs[0]["future_covariates"]["feat_a"]) == 6


def test_TSICLAdapter_predict_context_length_trims_history():
    """
    Test that the history passed to the model is trimmed to
    context_length when longer.
    """
    context_length = 10
    model = FakeTSICL()
    adapter = TSICLAdapter(
        model_id="taharnbl/TS-ICL",
        model=model,
        context_length=context_length
    )
    ctx, ctx_exog = prepare_fit_args(y, context_length=context_length)
    adapter.fit(context=ctx, context_exog=ctx_exog)

    ctx_p, ctx_exog_p, exog_p = prepare_predict_args(adapter, steps=5)
    adapter.predict(
        steps=5, context=ctx_p, context_exog=ctx_exog_p,
        exog=exog_p, quantiles=None
    )
    assert len(model.last_inputs[0]["target"]) == context_length


# ==============================================================================
# Tests TSICLAdapter._build_tsicl_input
# ==============================================================================
_past_exog_idx = pd.date_range("2020-01-01", periods=30, freq="ME")
_future_exog_idx = pd.date_range("2022-07-01", periods=12, freq="ME")
_adapter_for_build = TSICLAdapter(model_id="taharnbl/TS-ICL")
_target_30 = np.arange(30, dtype=float)


def test_TSICLAdapter_build_tsicl_input_target_only():
    """
    Test _build_tsicl_input returns only 'target' key when no exog is passed,
    and converts integer target to float32.
    """
    int_target = np.arange(10, dtype=int)
    result = _adapter_for_build._build_tsicl_input(context=int_target)
    assert set(result.keys()) == {"target"}
    assert result["target"].dtype == np.float32
    np.testing.assert_array_equal(result["target"], int_target.astype(np.float32))


@pytest.mark.parametrize(
    "past_exog, future_exog, expected_keys",
    [
        (
            pd.DataFrame(
                {"feat_a": np.arange(30, dtype=float)}, index=_past_exog_idx
            ),
            None,
            {"target", "past_covariates"}
        ),
        (
            pd.Series(
                np.arange(30, dtype=float), index=_past_exog_idx, name="feat_a"
            ),
            None,
            {"target", "past_covariates"}
        ),
        (
            None,
            pd.DataFrame(
                {"feat_a": np.arange(12, dtype=float)}, index=_future_exog_idx
            ),
            {"target", "future_covariates"}
        ),
        (
            pd.DataFrame(
                {"feat_a": np.arange(30, dtype=float)}, index=_past_exog_idx
            ),
            pd.DataFrame(
                {"feat_a": np.arange(12, dtype=float)}, index=_future_exog_idx
            ),
            {"target", "past_covariates", "future_covariates"}
        ),
    ],
    ids=["past_df", "past_series", "future_df", "both"]
)
def test_TSICLAdapter_build_tsicl_input_with_covariates(
    past_exog, future_exog, expected_keys
):
    """
    Test _build_tsicl_input includes the correct covariate keys depending
    on which exog arguments are provided (DataFrame, Series, or None).
    """
    result = _adapter_for_build._build_tsicl_input(
        context=_target_30, context_exog=past_exog, exog=future_exog
    )
    assert set(result.keys()) == expected_keys
    if "past_covariates" in result:
        assert "feat_a" in result["past_covariates"]
    if "future_covariates" in result:
        assert "feat_a" in result["future_covariates"]


@pytest.mark.parametrize(
    "col_data",
    [
        pd.Series(np.arange(30, dtype=int)),
        pd.Series(np.arange(30, dtype=float)),
        pd.Series([True, False, True] * 10),
        pd.array([1, 2, None, 4, 5] * 6, dtype="Int64"),
        pd.array([1.1, 2.2, None, 4.4, 5.5] * 6, dtype="Float64"),
        pd.array([True, False, None, True, False] * 6, dtype="boolean"),
    ],
    ids=[
        "int→float32", "float→float32", "bool→float32",
        "nullable_int→float32", "nullable_float→float32", "nullable_bool→float32",
    ]
)
def test_TSICLAdapter_build_tsicl_input_dtype_handling(col_data):
    """
    Test _to_covariate_array and _build_tsicl_input handle numeric dtype
    conversion: numeric/bool → float32, nullable pandas dtypes → float32
    with NaN.
    """
    if isinstance(col_data, (pd.arrays.IntegerArray, pd.arrays.FloatingArray,
                             pd.arrays.BooleanArray)):
        df = pd.DataFrame({"feat": col_data}, index=_past_exog_idx)
    else:
        df = pd.DataFrame({"feat": col_data.values}, index=_past_exog_idx)

    result = _adapter_for_build._build_tsicl_input(
        context=_target_30, context_exog=df
    )
    arr = result["past_covariates"]["feat"]
    assert arr.dtype == np.float32

    if isinstance(col_data, (pd.arrays.IntegerArray, pd.arrays.FloatingArray,
                             pd.arrays.BooleanArray)):
        assert np.isnan(arr[2])


@pytest.mark.parametrize(
    "col_data",
    [
        pd.Series(["sunny", "cloudy", "rainy"] * 10),
        pd.Categorical(["spring", "summer", "fall", "winter"] * 7 + ["spring", "summer"]),
    ],
    ids=["string_series", "categorical"]
)
def test_TSICLAdapter_build_tsicl_input_ValueError_non_numeric_covariate(col_data):
    """
    Test _build_tsicl_input raises ValueError when a covariate column is
    neither numeric nor boolean (TS-ICL only supports numeric covariates).
    """
    df = pd.DataFrame({"feat": col_data}, index=_past_exog_idx) if not isinstance(col_data, pd.Series) \
        else pd.DataFrame({"feat": col_data.values}, index=_past_exog_idx)

    with pytest.raises(ValueError, match="TSICLAdapter supports only numeric covariates"):
        _adapter_for_build._build_tsicl_input(context=_target_30, context_exog=df)


@pytest.mark.parametrize(
    "col_data, expected_error",
    [
        (np.arange(10, dtype=int), False),
        (np.arange(10, dtype=float), False),
        (np.array([True, False] * 5), False),
        (np.array(["sunny", "cloudy"] * 5), True),
    ],
    ids=["np_int", "np_float", "np_bool", "np_str"],
)
def test_TSICLAdapter_to_covariate_array_non_pandas_inputs(col_data, expected_error):
    """
    Test _to_covariate_array fallback path for non-pandas inputs: numpy
    numeric/bool arrays convert to float32, non-numeric arrays raise
    ValueError.
    """
    if expected_error:
        with pytest.raises(ValueError, match="TSICLAdapter supports only numeric covariates"):
            TSICLAdapter._to_covariate_array(col_data)
    else:
        arr = TSICLAdapter._to_covariate_array(col_data)
        assert arr.dtype == np.float32


# ==============================================================================
# Tests TSICLAdapter._load_model
# ==============================================================================
def test_TSICLAdapter_load_model_ImportError_no_LicenseWarning(monkeypatch):
    """
    Test that _load_model raises ImportError with the install command (the
    requirement between quotes, so that the shell does not read `>=` as a
    redirection) when tsicl is not installed, and that no LicenseWarning is
    issued in that case, since the warning is only relevant once the model
    is actually about to be instantiated.
    """
    real_import = builtins.__import__

    def mock_import(name, *args, **kwargs):
        if name.startswith("tsicl"):
            raise ImportError("No module named 'tsicl'")
        return real_import(name, *args, **kwargs)

    adapter = TSICLAdapter(model_id="taharnbl/TS-ICL")

    monkeypatch.setattr(builtins, "__import__", mock_import)
    err_msg = re.escape(
        "tsicl is required for TSICLAdapter. "
        'Install it with `pip install "tsicl>=0.3.0"`.'
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pytest.raises(ImportError, match=err_msg):
            adapter._load_model()
    assert not any(issubclass(w.category, LicenseWarning) for w in caught)


@pytest.mark.parametrize(
    "installed", ["0.2.1", "0.1.3"], ids=lambda v: f"tsicl={v}"
)
def test_TSICLAdapter_load_model_ImportError_when_tsicl_older_than_0_3_0(
    monkeypatch, installed
):
    """
    Test that _load_model raises an ImportError with the upgrade command
    when the installed tsicl is older than 0.3.0, before the LicenseWarning
    and without creating the model.
    """
    fake_tsicl_module(monkeypatch, version=installed)
    adapter = TSICLAdapter(model_id="taharnbl/TS-ICL", device="cpu")

    err_msg = re.escape(
        f"TSICLAdapter requires `tsicl>=0.3.0`, but tsicl {installed} is "
        f'installed. Upgrade with `pip install -U "tsicl>=0.3.0"`.'
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pytest.raises(ImportError, match=err_msg):
            adapter._load_model()
    assert adapter._model is None
    assert not any(issubclass(w.category, LicenseWarning) for w in caught)


@pytest.mark.parametrize(
    "installed",
    ["0.3.0", "0.3.0rc1", "0.3.1", None],
    ids=lambda v: f"tsicl={v}",
)
def test_TSICLAdapter_load_model_LicenseWarning_on_successful_load(
    monkeypatch, installed
):
    """
    Test that _load_model accepts tsicl 0.3.0, a pre-release of it, a later
    version and a package without metadata (`None`, where the version check
    is skipped), and that it issues a LicenseWarning (TS-ICL weights are
    non-commercial) once the model is about to be instantiated. The warning
    is suppressible via warnings.simplefilter, the mechanism used by the
    `suppress_warnings` argument across skforecast. The `tsicl` package is
    mocked so no network call happens.
    """
    fake_tsicl_module(monkeypatch, version=installed)

    adapter = TSICLAdapter(model_id="taharnbl/TS-ICL", device="cpu")
    with pytest.warns(LicenseWarning, match="non-commercial"):
        adapter._load_model()
    assert isinstance(adapter._model, FakeTSICL)

    adapter2 = TSICLAdapter(model_id="taharnbl/TS-ICL", device="cpu")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("ignore", category=LicenseWarning)
        adapter2._load_model()
    assert not any(issubclass(w.category, LicenseWarning) for w in caught)


@pytest.mark.parametrize(
    "device, cuda_available, mps_available, expected_device, expected_precision",
    [
        ("auto", True, False, "cuda", None),
        ("auto", False, False, "cpu", "fp32"),
        ("auto", False, True, "cpu", "fp32"),
        ("cpu", True, False, "cpu", "fp32"),
        ("cuda", True, False, "cuda", None),
        ("cuda:1", True, False, "cuda:1", None),
        ("mps", False, True, "mps", "fp32"),
    ],
    ids=[
        "auto with CUDA", "auto without CUDA", "auto with MPS", "cpu with CUDA",
        "cuda", "cuda:1", "mps",
    ],
)
def test_TSICLAdapter_load_model_precision_depends_on_resolved_device(
    monkeypatch, device, cuda_available, mps_available, expected_device,
    expected_precision
):
    """
    Test that _load_model creates the model with the default checkpoint and
    with `precision="fp32"` whenever the resolved device is not CUDA (also
    with `device="cpu"` on a machine with CUDA, where tsicl would choose
    bfloat16), that on CUDA it does not pass `precision` (the choice is left
    to tsicl), that `"auto"` never resolves to MPS, and that it is a no-op
    once the model is loaded.
    """
    fake_tsicl_module(monkeypatch)
    mock_torch = MagicMock()
    mock_torch.cuda.is_available.return_value = cuda_available
    mock_torch.backends.mps.is_available.return_value = mps_available
    adapter = TSICLAdapter(model_id="taharnbl/TS-ICL", device=device)

    expected_kwargs = {
        "checkpoint_version": "tsicl-v2.ckpt",
        "allow_auto_download": True,
    }
    if expected_precision is not None:
        expected_kwargs["precision"] = expected_precision

    with patch.dict("sys.modules", {"torch": mock_torch}):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=LicenseWarning)
            adapter._load_model()

    assert isinstance(adapter._model, FakeTSICL)
    assert adapter._model.init_kwargs == expected_kwargs
    assert adapter._resolved_device == expected_device

    loaded = adapter._model
    adapter._load_model()
    assert adapter._model is loaded


def test_TSICLAdapter_load_model_precision_after_set_params_device(monkeypatch):
    """
    Test that changing `device` with set_params discards the loaded model,
    so that the next load uses the precision of the new device: a model
    loaded for CUDA (precision left to tsicl) is created again with
    `precision="fp32"` for CPU.
    """
    fake_tsicl_module(monkeypatch)
    mock_torch = MagicMock()
    mock_torch.cuda.is_available.return_value = True
    adapter = TSICLAdapter(model_id="taharnbl/TS-ICL", device="auto")

    with patch.dict("sys.modules", {"torch": mock_torch}):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=LicenseWarning)
            adapter._load_model()
            assert "precision" not in adapter._model.init_kwargs

            adapter.set_params(device="cpu")
            assert adapter._model is None
            adapter._load_model()

    assert adapter._model.init_kwargs["precision"] == "fp32"
    assert adapter._resolved_device == "cpu"


def test_TSICLAdapter_predict_series_without_exog_key_has_no_covariates():
    """
    Test that a series missing from the context_exog and exog dicts (as in
    the backtesting path) is forwarded without covariate keys instead of
    raising KeyError.
    """
    model = FakeTSICL()
    adapter = TSICLAdapter(model_id="taharnbl/TS-ICL", model=model)
    ctx, _ = prepare_fit_args(y)
    adapter.fit(context=ctx, context_exog=None)

    adapter.predict(
        steps=3, context=ctx, context_exog={}, exog={}, quantiles=None
    )
    assert "past_covariates" not in model.last_inputs[0]
    assert "future_covariates" not in model.last_inputs[0]


# Tests TSICLAdapter with the location of the weights in `model`
# ==============================================================================
@pytest.mark.parametrize("location", ["file", "repository"], ids=lambda x: x)
def test_TSICLAdapter_load_model_loads_the_weights_from_the_location_passed_in_model(
    monkeypatch, tmp_path, location
):
    """
    Test that _load_model forwards a checkpoint file passed in `model` as
    `model_path`, with `allow_auto_download=False` (so a missing file is
    never replaced by the default checkpoint), and a Hugging Face repository
    as `hf_repo_id`, with `checkpoint_version` as the name of the file.
    """
    fake_tsicl_module(monkeypatch)
    if location == "file":
        checkpoint = tmp_path / "tsicl.ckpt"
        checkpoint.write_bytes(b"")
        model = str(checkpoint)
        expected = {"model_path": model, "allow_auto_download": False}
    else:
        model = "my-user/my-tsicl"
        expected = {"hf_repo_id": model, "allow_auto_download": True}

    adapter = TSICLAdapter("taharnbl/TS-ICL", model=model, device="cpu")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=LicenseWarning)
        adapter._load_model()

    init_kwargs = adapter._model.init_kwargs
    assert init_kwargs["checkpoint_version"] == "tsicl-v2.ckpt"
    assert {key: init_kwargs[key] for key in expected} == expected
    assert "hf_repo_id" not in init_kwargs or location == "repository"
    assert "model_path" not in init_kwargs or location == "file"
