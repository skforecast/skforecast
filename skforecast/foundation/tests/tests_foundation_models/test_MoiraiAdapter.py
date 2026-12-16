# Unit test MoiraiAdapter
# ==============================================================================
import re
import sys
import types
import pickle
import builtins
import warnings
import pytest
import numpy as np
import pandas as pd
from sklearn.base import clone
from skforecast.foundation._adapters import MoiraiAdapter
from skforecast.foundation._foundation_model import FoundationModel
from skforecast.exceptions import LicenseWarning
from .fixtures_adapters import (
    y, y_wide, y_dict,
    prepare_fit_args, prepare_predict_args
)
from .fixtures_moirai import FakeMoirai2Forecast


# Helpers
# ==============================================================================
def make_adapter(**kwargs) -> MoiraiAdapter:
    """
    Return a MoiraiAdapter pre-loaded with FakeMoirai2Forecast.
    """
    adapter = MoiraiAdapter(
        model_id=kwargs.pop("model_id", "Salesforce/moirai-2.0-R-small"),
        **kwargs
    )
    adapter._forecast_obj = FakeMoirai2Forecast()
    return adapter


# ==============================================================================
# Tests MoiraiAdapter.__init__
# ==============================================================================
def test_MoiraiAdapter_init_default_params():
    """
    Test that default parameter values are set correctly and class-level
    attributes are properly initialised.
    """
    adapter = MoiraiAdapter(model_id="Salesforce/moirai-2.0-R-small")
    assert adapter.model_id == "Salesforce/moirai-2.0-R-small"
    assert adapter.context_length == 2048
    assert adapter.device == "auto"
    assert adapter._model is None
    assert adapter._forecast_obj is None
    assert adapter.context_ is None
    assert adapter.is_fitted is False
    assert MoiraiAdapter.allow_exog is False
    assert MoiraiAdapter.supported_quantiles == [
        0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9
    ]


@pytest.mark.parametrize(
    "context_length",
    [0, -1, None],
    ids=lambda cl: f"context_length={cl}"
)
def test_MoiraiAdapter_init_ValueError_when_context_length_invalid(context_length):
    """
    Test that __init__ raises ValueError for non-positive-integer
    context_length values.
    """
    with pytest.raises(ValueError, match=re.escape("`context_length` must be a positive integer")):
        MoiraiAdapter(
            model_id="Salesforce/moirai-2.0-R-small",
            context_length=context_length
        )


def test_MoiraiAdapter_init_custom_module_stored():
    """
    Test that a pre-loaded module is stored in _model.
    """
    fake_module = object()
    adapter = MoiraiAdapter(
        model_id="Salesforce/moirai-2.0-R-small", model=fake_module
    )
    assert adapter._model is fake_module


@pytest.mark.parametrize(
    "estimator_cls",
    [MoiraiAdapter, FoundationModel],
    ids=lambda cls: f"estimator: {cls.__name__}",
)
def test_MoiraiAdapter_init_FutureWarning_when_deprecated_module_argument(
    estimator_cls
):
    """
    Test that the deprecated `module` argument stores the module in _model
    with a FutureWarning that points to the code of the user, also through
    FoundationModel, which then shares it with its clones, and that passing
    it together with `model` raises a ValueError.
    """
    fake_module = object()
    warn_msg = re.escape(
        "`module` is deprecated since version 0.28.0 and will be removed in "
        "version 0.30.0. Use `model` instead."
    )
    with pytest.warns(FutureWarning, match=warn_msg) as record:
        estimator = estimator_cls(
            model_id="Salesforce/moirai-2.0-R-small", module=fake_module
        )

    assert record[0].filename == __file__
    assert "module" not in estimator.get_params()
    if estimator_cls is FoundationModel:
        assert estimator.adapter._model is fake_module
        assert clone(estimator).adapter._model is fake_module
    else:
        assert estimator._model is fake_module

    err_msg = re.escape(
        "Pass the loaded module in `model` only: `module` is a deprecated "
        "alias of `model`."
    )
    with pytest.raises(ValueError, match=err_msg):
        estimator_cls(
            model_id="Salesforce/moirai-2.0-R-small",
            model=fake_module,
            module=fake_module,
        )


def test_MoiraiAdapter_init_deprecated_module_argument_with_a_location():
    """
    Test that the deprecated `module` argument also accepts the location of
    the weights, which is stored in _model_path as with `model`.
    """
    warn_msg = re.escape(
        "`module` is deprecated since version 0.28.0 and will be removed in "
        "version 0.30.0. Use `model` instead."
    )
    with pytest.warns(FutureWarning, match=warn_msg):
        adapter = MoiraiAdapter(
            model_id="Salesforce/moirai-2.0-R-small", module="my-user/my-moirai"
        )

    assert adapter._model_path == "my-user/my-moirai"
    assert adapter._model is None


def test_MoiraiAdapter_pickle_moves_module_saved_with_previous_versions_to_model():
    """
    Test that an adapter saved with a version before 0.28.0, which stores
    the module in `_module`, is loaded with the module in `_model`.
    """
    adapter = MoiraiAdapter(model_id="Salesforce/moirai-2.0-R-small", model=[1, 2])
    adapter.__dict__["_module"] = adapter.__dict__.pop("_model")

    loaded = pickle.loads(pickle.dumps(adapter))

    assert loaded._model == [1, 2]
    assert "_module" not in vars(loaded)


def test_MoiraiAdapter_pickle_drops_forecast_obj():
    """
    Test that the inference wrapper is not pickled, so that it is built again
    on the first predict after loading, and that the adapter keeps it.
    """
    adapter = MoiraiAdapter(model_id="Salesforce/moirai-2.0-R-small", model=[1, 2])
    forecast_obj = FakeMoirai2Forecast()
    adapter._forecast_obj = forecast_obj

    loaded = pickle.loads(pickle.dumps(adapter))

    assert loaded._forecast_obj is None
    assert loaded._model == [1, 2]
    assert adapter._forecast_obj is forecast_obj


# ==============================================================================
# Tests MoiraiAdapter.get_params / set_params
# ==============================================================================
def test_MoiraiAdapter_get_params_returns_expected_keys_and_values():
    """
    Test that get_params returns all expected keys with correct values.
    """
    adapter = MoiraiAdapter(
        model_id="Salesforce/moirai-2.0-R-base", context_length=1024
    )
    params = adapter.get_params()
    assert set(params.keys()) == {"model_id", "context_length", "device"}
    assert params["model_id"] == "Salesforce/moirai-2.0-R-base"
    assert params["context_length"] == 1024
    assert params["device"] == "auto"


@pytest.mark.parametrize(
    "params, match",
    [
        ({"context_length": 0}, "`context_length` must be a positive integer"),
        ({"unknown_param": 42}, "Invalid parameter"),
    ],
    ids=["context_length=0", "unknown_param"]
)
def test_MoiraiAdapter_set_params_ValueError_when_invalid(params, match):
    """
    Test that set_params raises ValueError for invalid values or unknown
    parameter names.
    """
    adapter = make_adapter()
    with pytest.raises(ValueError, match=re.escape(match)):
        adapter.set_params(**params)


@pytest.mark.parametrize(
    "param, value, module_kept",
    [
        ("model_id", "Salesforce/moirai-2.0-R-large", False),
        ("context_length", 512, True),
        ("device", "cpu", False),
    ],
    ids=lambda x: str(x)
)
def test_MoiraiAdapter_set_params_updates_and_resets_module(param, value, module_kept):
    """
    Test that set_params updates the given parameter, resets _forecast_obj
    and returns self. The module (_model) is reset by `model_id` and
    `device`, but kept by `context_length`, which is only an argument of the
    wrapper, so the weights are not loaded again.
    """
    adapter = make_adapter()
    module = object()
    adapter._model = module
    result = adapter.set_params(**{param: value})
    assert result is adapter
    assert getattr(adapter, param) == value
    assert adapter._forecast_obj is None
    if module_kept:
        assert adapter._model is module
    else:
        assert adapter._model is None


def test_MoiraiAdapter_set_params_no_reset_when_value_unchanged():
    """
    Test that set_params does not reset _model or _forecast_obj when reset
    keys are set to their current values (no actual change).
    """
    adapter = make_adapter()
    adapter._model = object()

    adapter.set_params(
        model_id="Salesforce/moirai-2.0-R-small",
        context_length=2048,
        device="auto",
    )

    assert adapter._model is not None  # not reset because values unchanged
    assert adapter._forecast_obj is not None


def test_MoiraiAdapter_set_params_context_length_does_not_reload_weights(monkeypatch):
    """
    Test that changing context_length between two predict calls rebuilds the
    Moirai2Forecast wrapper with the new value around the same module,
    instead of loading the weights again.
    """
    loaded = []
    wrappers = []

    class _FakeMoirai2Module:
        @classmethod
        def from_pretrained(cls, model_id):
            module = cls()
            loaded.append(module)
            return module

        def eval(self):
            return self

    class _FakeMoirai2ForecastWrapper(FakeMoirai2Forecast):
        def __init__(self, module, context_length, **kwargs):
            super().__init__()
            self.module = module
            self.context_length = context_length
            wrappers.append(self)

        def eval(self):
            return self

        def to(self, device):
            return self

    mock_moirai2 = types.ModuleType("uni2ts.model.moirai2")
    mock_moirai2.Moirai2Module = _FakeMoirai2Module
    mock_moirai2.Moirai2Forecast = _FakeMoirai2ForecastWrapper
    mock_model = types.ModuleType("uni2ts.model")
    mock_model.moirai2 = mock_moirai2
    mock_uni2ts = types.ModuleType("uni2ts")
    mock_uni2ts.model = mock_model
    monkeypatch.setitem(sys.modules, "uni2ts", mock_uni2ts)
    monkeypatch.setitem(sys.modules, "uni2ts.model", mock_model)
    monkeypatch.setitem(sys.modules, "uni2ts.model.moirai2", mock_moirai2)

    adapter = MoiraiAdapter(
        model_id="Salesforce/moirai-2.0-R-small", context_length=40, device="cpu"
    )
    ctx, ctx_exog = prepare_fit_args(y)
    adapter.fit(context=ctx, context_exog=ctx_exog)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=LicenseWarning)
        for context_length in (40, 20):
            adapter.set_params(context_length=context_length)
            ctx_p, ctx_exog_p, exog_p = prepare_predict_args(adapter, steps=5)
            adapter.predict(
                steps=5, context=ctx_p, context_exog=ctx_exog_p,
                exog=exog_p, quantiles=None
            )

    assert len(loaded) == 1
    assert adapter._model is loaded[0]
    assert [wrapper.context_length for wrapper in wrappers] == [40, 20]
    assert all(wrapper.module is loaded[0] for wrapper in wrappers)


# ==============================================================================
# Tests MoiraiAdapter.fit
# ==============================================================================
@pytest.mark.parametrize(
    "context_length, expected_len",
    [(10, 10), (20, 20), (50, 50), (100, 50)],
    ids=lambda x: f"{x}"
)
def test_MoiraiAdapter_fit_output_single_series(context_length, expected_len):
    """
    Test fit on a single series: returns self, sets is_fitted=True,
    stores history trimmed to context_length,
    and does not modify the input series.
    """
    adapter = make_adapter(context_length=context_length)
    y_copy = y.copy()
    ctx, ctx_exog = prepare_fit_args(y, context_length=context_length)
    result = adapter.fit(
        context=ctx, context_exog=ctx_exog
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
def test_MoiraiAdapter_fit_output_multi_series(series_input):
    """
    Test fit on multi-series input: sets is_fitted=True,
    stores a dict of Series keyed by series names,
    each trimmed to context_length.
    """
    context_length = 10
    adapter = make_adapter(context_length=context_length)
    ctx, ctx_exog = prepare_fit_args(series_input, context_length=context_length)
    adapter.fit(context=ctx, context_exog=ctx_exog)

    assert adapter.is_fitted is True
    assert set(adapter.context_.keys()) == {"s1", "s2"}
    for name, s in adapter.context_.items():
        assert isinstance(s, pd.Series)
        assert len(s) == context_length


def test_MoiraiAdapter_fit_exog_ignored_silently():
    """
    Test that passing exog to fit completes successfully (exog handling is
    done upstream by FoundationModel, which passes None to Moirai).
    """
    exog_df = pd.DataFrame({"feat": np.arange(50, dtype=float)}, index=y.index)
    adapter = make_adapter()
    ctx, ctx_exog = prepare_fit_args(y, exog=exog_df)
    adapter.fit(context=ctx, context_exog=ctx_exog)
    assert adapter.is_fitted is True


# ==============================================================================
# Tests MoiraiAdapter.predict — error handling
# ==============================================================================
@pytest.mark.parametrize(
    "bad_quantile",
    [0.05, 0.15, 0.25, 0.95, 1.1, -0.1],
    ids=lambda x: f"q={x}"
)
def test_MoiraiAdapter_predict_ValueError_for_unsupported_quantile(bad_quantile):
    """
    Test predict raises ValueError for quantile levels not in
    supported_quantiles.
    """
    adapter = make_adapter()
    ctx, ctx_exog = prepare_fit_args(y)
    adapter.fit(context=ctx, context_exog=ctx_exog)

    ctx_p, ctx_exog_p, exog_p = prepare_predict_args(adapter, steps=3)
    with pytest.raises(ValueError, match=re.escape("Moirai only supports quantile levels")):
        adapter.predict(
            steps=3, context=ctx_p, context_exog=ctx_exog_p,
            exog=exog_p, quantiles=[0.5, bad_quantile],
            
        )


# ==============================================================================
# Tests MoiraiAdapter.predict — single series
# ==============================================================================
def test_MoiraiAdapter_predict_point_forecast_single_series():
    """
    Test point forecast (quantiles=None) on a single series: returns dict
    with one key, shape (steps, 1), values = 0.5 (FakeMoirai2Forecast
    q_idx=4 → 0.5).
    """
    adapter = make_adapter()
    ctx, ctx_exog = prepare_fit_args(y)
    adapter.fit(context=ctx, context_exog=ctx_exog)

    ctx_p, ctx_exog_p, exog_p = prepare_predict_args(adapter, steps=6)
    raw = adapter.predict(
        steps=6, context=ctx_p, context_exog=ctx_exog_p,
        exog=exog_p, quantiles=None
    )

    assert list(raw.keys()) == ["sales"]
    arr = raw["sales"]
    assert arr.shape == (6, 1)
    np.testing.assert_array_almost_equal(arr[:, 0], np.full(6, 0.5))


def test_MoiraiAdapter_predict_quantile_forecast_single_series():
    """
    Test quantile forecast on a single series: returns dict with correct
    shape and values matching FakeMoirai2Forecast output.
    """
    quantiles = [0.1, 0.5, 0.9]
    adapter = make_adapter()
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


def test_MoiraiAdapter_predict_all_supported_quantiles():
    """
    Test that all 9 supported quantile levels are accepted without error.
    """
    adapter = make_adapter()
    ctx, ctx_exog = prepare_fit_args(y)
    adapter.fit(context=ctx, context_exog=ctx_exog)

    ctx_p, ctx_exog_p, exog_p = prepare_predict_args(adapter, steps=3)
    raw = adapter.predict(
        steps=3, context=ctx_p, context_exog=ctx_exog_p,
        exog=exog_p,
        quantiles=MoiraiAdapter.supported_quantiles,
        
    )
    assert raw["sales"].shape == (3, 9)


# ==============================================================================
# Tests MoiraiAdapter.predict — multi-series
# ==============================================================================
@pytest.mark.parametrize(
    "series_input",
    [y_wide, y_dict],
    ids=["wide_dataframe", "dict"]
)
def test_MoiraiAdapter_predict_point_forecast_multi_series(series_input):
    """
    Test point forecast on multi-series: returns dict with one array per
    series, each of shape (steps, 1) with value 0.5.
    """
    adapter = make_adapter()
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


def test_MoiraiAdapter_predict_quantile_forecast_multi_series():
    """
    Test quantile forecast on multi-series: returns dict with one array per
    series, each of shape (steps, n_quantiles) with correct values.
    """
    quantiles = [0.1, 0.5, 0.9]
    adapter = make_adapter()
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


# ==============================================================================
# Tests MoiraiAdapter.predict — pipeline receives correct args
# ==============================================================================
def test_MoiraiAdapter_predict_model_receives_correct_args():
    """
    Test that the model's predict receives the correct number of inputs and
    each input has shape (T, 1). Steps forwarded via hparams_context.
    """
    fake_forecast = FakeMoirai2Forecast()
    adapter = make_adapter()
    adapter._forecast_obj = fake_forecast
    ctx, ctx_exog = prepare_fit_args(y)
    adapter.fit(context=ctx, context_exog=ctx_exog)

    ctx_p, ctx_exog_p, exog_p = prepare_predict_args(adapter, steps=7)
    adapter.predict(
        steps=7, context=ctx_p, context_exog=ctx_exog_p,
        exog=exog_p, quantiles=None
    )
    assert fake_forecast._last_steps == 7
    assert len(fake_forecast.last_inputs) == 1
    assert fake_forecast.last_inputs[0].shape == (len(y), 1)


def test_MoiraiAdapter_predict_multiseries_batched_inputs():
    """
    Test that all series are batched into a single predict call (one array
    per series in inputs_list) with shape (T, 1).
    """
    fake_forecast = FakeMoirai2Forecast()
    adapter = make_adapter()
    adapter._forecast_obj = fake_forecast
    ctx, ctx_exog = prepare_fit_args(y_wide)
    adapter.fit(context=ctx, context_exog=ctx_exog)

    ctx_p, ctx_exog_p, exog_p = prepare_predict_args(adapter, steps=3)
    adapter.predict(
        steps=3, context=ctx_p, context_exog=ctx_exog_p,
        exog=exog_p, quantiles=None
    )
    assert len(fake_forecast.last_inputs) == 2
    for arr in fake_forecast.last_inputs:
        assert arr.ndim == 2
        assert arr.shape[1] == 1


def test_MoiraiAdapter_predict_context_length_trims_history():
    """
    Test that the history passed to the model is trimmed to context_length.
    """
    context_length = 10
    fake_forecast = FakeMoirai2Forecast()
    adapter = make_adapter(context_length=context_length)
    adapter._forecast_obj = fake_forecast
    ctx, ctx_exog = prepare_fit_args(y, context_length=context_length)
    adapter.fit(context=ctx, context_exog=ctx_exog)

    ctx_p, ctx_exog_p, exog_p = prepare_predict_args(adapter, steps=5)
    adapter.predict(
        steps=5, context=ctx_p, context_exog=ctx_exog_p,
        exog=exog_p, quantiles=None
    )
    assert fake_forecast.last_inputs[0].shape == (context_length, 1)


# ==============================================================================
# Tests MoiraiAdapter._load_module — LicenseWarning
# ==============================================================================
def test_MoiraiAdapter_load_module_ImportError_no_LicenseWarning(monkeypatch):
    """
    Test that _load_module raises ImportError when uni2ts is not installed,
    with the two installation steps that keep the numpy and scipy versions
    skforecast requires, and that no LicenseWarning is issued in that case,
    since the warning is only relevant once the module is actually about to
    be loaded.
    """
    real_import = builtins.__import__

    def mock_import(name, *args, **kwargs):
        if name.startswith("uni2ts"):
            raise ImportError("No module named 'uni2ts'")
        return real_import(name, *args, **kwargs)

    adapter = MoiraiAdapter(model_id="Salesforce/moirai-2.0-R-small")

    monkeypatch.setattr(builtins, "__import__", mock_import)
    err_msg = re.escape(
        "uni2ts is required for MoiraiAdapter. Install it with "
        '`pip install uni2ts "pandas>=2.3"` and then run '
        '`pip install "numpy>=2" "scipy>=1.13"`: uni2ts downgrades numpy '
        "and scipy below the versions skforecast requires, but works with "
        "the newer ones."
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pytest.raises(ImportError, match=err_msg):
            adapter._load_module()
    assert not any(issubclass(w.category, LicenseWarning) for w in caught)


def test_MoiraiAdapter_load_module_LicenseWarning_on_successful_load():
    """
    Test that _load_module issues a LicenseWarning (Moirai weights are
    CC-BY-NC-4.0) once uni2ts is available and the module is about to be
    loaded, and that the warning is suppressible via warnings.simplefilter,
    the mechanism used by the `suppress_warnings` argument across
    skforecast. The real `uni2ts` package is mocked so no network call
    happens.
    """

    class _FakeMoirai2Module:
        @classmethod
        def from_pretrained(cls, model_id):
            return cls()

        def eval(self):
            pass

    mock_moirai2 = types.ModuleType("uni2ts.model.moirai2")
    mock_moirai2.Moirai2Module = _FakeMoirai2Module
    mock_model = types.ModuleType("uni2ts.model")
    mock_model.moirai2 = mock_moirai2
    mock_uni2ts = types.ModuleType("uni2ts")
    mock_uni2ts.model = mock_model

    module_names = ("uni2ts", "uni2ts.model", "uni2ts.model.moirai2")
    originals = {name: sys.modules.get(name) for name in module_names}
    sys.modules["uni2ts"] = mock_uni2ts
    sys.modules["uni2ts.model"] = mock_model
    sys.modules["uni2ts.model.moirai2"] = mock_moirai2
    try:
        adapter = MoiraiAdapter(model_id="Salesforce/moirai-2.0-R-small")
        with pytest.warns(LicenseWarning, match="CC-BY-NC-4.0"):
            adapter._load_module()
        assert isinstance(adapter._model, _FakeMoirai2Module)

        adapter2 = MoiraiAdapter(model_id="Salesforce/moirai-2.0-R-small")
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("ignore", category=LicenseWarning)
            adapter2._load_module()
        assert not any(issubclass(w.category, LicenseWarning) for w in caught)
    finally:
        for name, mod in originals.items():
            if mod is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = mod


# Tests MoiraiAdapter._load_model with the location of the weights in `model`
# ==============================================================================
@pytest.mark.parametrize("location", ["folder", "repository"], ids=lambda x: x)
def test_MoiraiAdapter_load_model_loads_the_weights_from_the_location_passed_in_model(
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

    loaded_from = []

    class FakeMoirai2Module:
        @classmethod
        def from_pretrained(cls, source):
            loaded_from.append(source)
            return cls()

        def eval(self):
            pass

    mock_moirai2 = types.ModuleType("uni2ts.model.moirai2")
    mock_moirai2.Moirai2Module = FakeMoirai2Module
    mock_model = types.ModuleType("uni2ts.model")
    mock_model.moirai2 = mock_moirai2
    mock_uni2ts = types.ModuleType("uni2ts")
    mock_uni2ts.model = mock_model
    monkeypatch.setitem(sys.modules, "uni2ts", mock_uni2ts)
    monkeypatch.setitem(sys.modules, "uni2ts.model", mock_model)
    monkeypatch.setitem(sys.modules, "uni2ts.model.moirai2", mock_moirai2)

    adapter = MoiraiAdapter("Salesforce/moirai-2.0-R-small", model=model)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=LicenseWarning)
        adapter._load_module()

    assert loaded_from == [model]
    assert isinstance(adapter._model, FakeMoirai2Module)
