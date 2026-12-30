# Unit test Chronos3Adapter
# ==============================================================================
import re
import sys
import types
import importlib.metadata
import pytest
import numpy as np
import pandas as pd
from skforecast.foundation._adapter_base import _AdapterBase
from skforecast.foundation._adapters import ChronosAdapter, Chronos3Adapter
from skforecast.foundation._foundation_model import FoundationModel
from .fixtures_adapters import y, y_dict, prepare_fit_args, prepare_predict_args
from .fixtures_chronos3 import FakeChronos3Pipeline


def _fake_chronos_module(monkeypatch, loaded):
    """
    Replace `chronos` with a module whose `BaseChronosPipeline.from_pretrained`
    records its arguments in `loaded` and returns a fake Chronos-3 pipeline.
    """

    class FakeBaseChronosPipeline:
        @classmethod
        def from_pretrained(cls, source, **kwargs):
            loaded.append((source, kwargs))
            return FakeChronos3Pipeline()

    fake_chronos = types.ModuleType("chronos")
    fake_chronos.BaseChronosPipeline = FakeBaseChronosPipeline
    monkeypatch.setitem(sys.modules, "chronos", fake_chronos)


# ==============================================================================
# Tests Chronos3Adapter class attributes and __init__
# ==============================================================================
def test_Chronos3Adapter_class_attributes():
    """
    Test that Chronos3Adapter is a subclass of ChronosAdapter that declares
    every attribute of the adapter contract in its own class body, with the
    minimum version of the backend and the checkpoint that represents
    Chronos-3 in list_adapters, and that ChronosAdapter (Chronos-2) keeps
    declaring no minimum version.
    """
    expected = {
        "supported_quantiles": None,
        "point_forecast_source": "median_quantile",
        "allow_exog": True,
        "supports_past_only_covariates": True,
        "supports_categorical_covariates": True,
        "supports_heterogeneous_covariates": False,
        "requires_equal_length_context": False,
        "max_series_per_call": None,
        "supports_nan_in_series": True,
        "requires_hf_auth": False,
        "requires_provider_auth": False,
        "weights_repo_id": None,
        "weights_in_hf_cache": True,
        "backend_package": "chronos-forecasting>=3.0",
        "representative_model_id": "amazon/chronos-3-small",
        "model_path_sources": ("directory", "hub"),
    }

    assert issubclass(Chronos3Adapter, ChronosAdapter)
    assert set(expected) == set(_AdapterBase._required_class_attributes)
    assert {name: vars(Chronos3Adapter)[name] for name in expected} == expected
    assert ChronosAdapter.backend_package == "chronos-forecasting"


def test_Chronos3Adapter_init_default_params():
    """
    Test that default parameter values are set correctly: the context length
    is the maximum of Chronos-3 and cross_learning is disabled, as in
    ChronosAdapter.
    """
    adapter = Chronos3Adapter(model_id="amazon/chronos-3-tiny")
    assert adapter.model_id == "amazon/chronos-3-tiny"
    assert adapter.context_length == 32768
    assert adapter.predict_kwargs == {}
    assert adapter.device_map == "auto"
    assert adapter.torch_dtype is None
    assert adapter.cross_learning is False
    assert adapter._model is None
    assert adapter._model_path is None
    assert adapter.context_ is None
    assert adapter.context_exog_ is None
    assert adapter.is_fitted is False


def test_Chronos3Adapter_init_custom_params_stored():
    """
    Test that custom constructor parameters are stored correctly, and that a
    pipeline or the location of the weights passed in `model` is stored in
    _model or in _model_path.
    """
    pipeline = FakeChronos3Pipeline()
    adapter = Chronos3Adapter(
        model_id="amazon/chronos-3-tiny",
        model=pipeline,
        context_length=512,
        cross_learning=True,
        predict_kwargs={"snap_integers": False},
        device_map="cpu",
        torch_dtype="bfloat16",
    )
    assert adapter._model is pipeline
    assert adapter.context_length == 512
    assert adapter.cross_learning is True
    assert adapter.predict_kwargs == {"snap_integers": False}
    assert adapter.device_map == "cpu"
    assert adapter.torch_dtype == "bfloat16"

    adapter = Chronos3Adapter("amazon/chronos-3-tiny", model="my-user/my-chronos-3")
    assert adapter._model is None
    assert adapter._model_path == "my-user/my-chronos-3"


@pytest.mark.parametrize(
    "context_length",
    [0, -1, None, 1.5, "not_int"],
    ids=lambda cl: f"context_length={cl}"
)
def test_Chronos3Adapter_init_ValueError_when_context_length_invalid(context_length):
    """
    Test that __init__ raises ValueError for non-positive-integer
    context_length values.
    """
    err_msg = re.escape("`context_length` must be a positive integer")
    with pytest.raises(ValueError, match=err_msg):
        Chronos3Adapter(
            model_id="amazon/chronos-3-tiny", context_length=context_length
        )


def test_Chronos3Adapter_init_TypeError_when_pipeline_argument():
    """
    Test that Chronos3Adapter does not accept `pipeline`, the deprecated
    alias of `model` that ChronosAdapter keeps until version 0.30.0.
    """
    err_msg = re.escape("got an unexpected keyword argument 'pipeline'")
    with pytest.raises(TypeError, match=err_msg):
        Chronos3Adapter("amazon/chronos-3-tiny", pipeline=FakeChronos3Pipeline())


# ==============================================================================
# Tests Chronos3Adapter.get_params / set_params
# ==============================================================================
def test_Chronos3Adapter_get_params_returns_expected_keys_and_values():
    """
    Test that get_params returns the constructor parameters, without `model`,
    and that predict_kwargs is None when empty.
    """
    adapter = Chronos3Adapter(
        model_id="amazon/chronos-3-tiny", model=FakeChronos3Pipeline()
    )
    expected = {
        "model_id": "amazon/chronos-3-tiny",
        "cross_learning": False,
        "context_length": 32768,
        "device_map": "auto",
        "torch_dtype": None,
        "predict_kwargs": None,
    }

    assert adapter.get_params() == expected


@pytest.mark.parametrize(
    "param, value, resets_pipeline",
    [
        ("model_id", "amazon/chronos-3-small", True),
        ("device_map", "cpu", True),
        ("torch_dtype", "bfloat16", True),
        ("cross_learning", True, False),
        ("context_length", 128, False),
        ("predict_kwargs", {"snap_integers": False}, False),
    ],
    ids=lambda x: str(x)
)
def test_Chronos3Adapter_set_params_updates_and_resets_pipeline(
    param, value, resets_pipeline
):
    """
    Test that set_params updates the given parameter, returns the adapter,
    and resets _model only when model_id, device_map, or torch_dtype changes.
    """
    adapter = Chronos3Adapter(
        model_id="amazon/chronos-3-tiny", model=FakeChronos3Pipeline()
    )
    result = adapter.set_params(**{param: value})

    assert result is adapter
    assert adapter.get_params()[param] == value
    assert (adapter._model is None) is resets_pipeline


@pytest.mark.parametrize(
    "params, match",
    [
        ({"context_length": 0}, "`context_length` must be a positive integer"),
        ({"unknown_param": 42}, "Invalid parameter"),
        ({"pipeline": None}, "Invalid parameter"),
    ],
    ids=["context_length=0", "unknown_param", "pipeline"]
)
def test_Chronos3Adapter_set_params_ValueError_when_invalid(params, match):
    """
    Test that set_params raises ValueError for invalid parameter values or
    unknown parameter names.
    """
    adapter = Chronos3Adapter(model_id="amazon/chronos-3-tiny")
    with pytest.raises(ValueError, match=re.escape(match)):
        adapter.set_params(**params)


# ==============================================================================
# Tests Chronos3Adapter.predict
# ==============================================================================
def test_Chronos3Adapter_predict_output_and_arguments_received_by_the_pipeline():
    """
    Test that predict returns one array of shape (steps, n_quantiles) per
    series, with the 0.5 quantile as point forecast, and that the pipeline
    receives the horizon, the quantile levels, `cross_learning=False` (so
    that the default of the Chronos-3 pipeline, True, is not used) and the
    keyword arguments of predict_kwargs.
    """
    pipeline = FakeChronos3Pipeline()
    adapter = Chronos3Adapter(
        model_id="amazon/chronos-3-tiny",
        model=pipeline,
        predict_kwargs={"snap_integers": False, "batch_size": 16},
    )
    ctx, ctx_exog = prepare_fit_args(y)
    adapter.fit(context=ctx, context_exog=ctx_exog)
    ctx_p, ctx_exog_p, exog_p = prepare_predict_args(adapter, steps=4)

    point = adapter.predict(
        steps=4, context=ctx_p, context_exog=ctx_exog_p, exog=exog_p, quantiles=None
    )
    assert list(point) == ["sales"]
    np.testing.assert_array_almost_equal(point["sales"], np.full((4, 1), 0.5))
    assert pipeline.last_quantile_levels == [0.5]

    quantiles = adapter.predict(
        steps=4, context=ctx_p, context_exog=ctx_exog_p, exog=exog_p,
        quantiles=[0.001, 0.5, 0.999]
    )
    expected = np.tile(np.array([0.001, 0.5, 0.999]), (4, 1))
    np.testing.assert_array_almost_equal(quantiles["sales"], expected)
    assert pipeline.last_prediction_length == 4
    assert pipeline.last_quantile_levels == [0.001, 0.5, 0.999]
    assert len(pipeline.last_inputs) == 1
    assert pipeline.last_inputs[0]["target"].dtype == np.float32
    np.testing.assert_array_equal(pipeline.last_inputs[0]["target"], y.to_numpy())
    assert pipeline.last_kwargs == {
        "cross_learning": False, "snap_integers": False, "batch_size": 16
    }


@pytest.mark.parametrize(
    "cross_learning",
    [True, False],
    ids=lambda cl: f"cross_learning: {cl}"
)
def test_Chronos3Adapter_predict_cross_learning_forwarded_multiseries(cross_learning):
    """
    Test that the value of cross_learning is forwarded to predict_quantiles
    when several series are predicted in the same call.
    """
    pipeline = FakeChronos3Pipeline()
    adapter = Chronos3Adapter(
        model_id="amazon/chronos-3-tiny", model=pipeline, cross_learning=cross_learning
    )
    ctx, ctx_exog = prepare_fit_args(y_dict)
    adapter.fit(context=ctx, context_exog=ctx_exog)
    ctx_p, ctx_exog_p, exog_p = prepare_predict_args(adapter, steps=3)

    predictions = adapter.predict(
        steps=3, context=ctx_p, context_exog=ctx_exog_p, exog=exog_p,
        quantiles=[0.1, 0.9]
    )

    assert list(predictions) == ["s1", "s2"]
    for name in ["s1", "s2"]:
        np.testing.assert_array_almost_equal(
            predictions[name], np.tile(np.array([0.1, 0.9]), (3, 1))
        )
    assert len(pipeline.last_inputs) == 2
    assert pipeline.last_kwargs == {"cross_learning": cross_learning}


# ==============================================================================
# Tests Chronos3Adapter._load_pipeline
# ==============================================================================
def test_Chronos3Adapter_load_pipeline_ImportError_when_chronos_not_installed(
    monkeypatch
):
    """
    Test that _load_pipeline raises an ImportError with the quoted install
    command, which includes the minimum version, when `chronos` cannot be
    imported.
    """
    monkeypatch.setitem(sys.modules, "chronos", None)  # `import chronos` fails

    adapter = Chronos3Adapter(model_id="amazon/chronos-3-tiny")
    err_msg = re.escape(
        "chronos-forecasting is required for Chronos3Adapter. Install it with "
        '`pip install "chronos-forecasting>=3.0"`.'
    )
    with pytest.raises(ImportError, match=err_msg):
        adapter._load_pipeline()
    assert adapter._model is None


@pytest.mark.parametrize(
    "installed",
    ["2.0.0", "2.3.2"],
    ids=lambda installed: f"chronos-forecasting: {installed}"
)
def test_Chronos3Adapter_load_pipeline_ImportError_when_chronos_older_than_3_0(
    monkeypatch, installed
):
    """
    Test that _load_pipeline raises an ImportError asking to upgrade when the
    installed `chronos-forecasting` predates 3.0, which has no Chronos-3
    pipeline. The weights are never loaded.
    """
    loaded = []
    _fake_chronos_module(monkeypatch, loaded)
    monkeypatch.setattr(importlib.metadata, "version", lambda name: installed)

    adapter = Chronos3Adapter(model_id="amazon/chronos-3-tiny")
    err_msg = re.escape(
        f"Chronos3Adapter requires `chronos-forecasting>=3.0`, but "
        f"chronos-forecasting {installed} is installed. Upgrade with "
        f'`pip install -U "chronos-forecasting>=3.0"`.'
    )
    with pytest.raises(ImportError, match=err_msg):
        adapter._load_pipeline()
    assert adapter._model is None
    assert loaded == []


@pytest.mark.parametrize(
    "installed",
    ["3.0.0rc1", "3.0.0", "3.1.0"],
    ids=lambda installed: f"chronos-forecasting: {installed}"
)
@pytest.mark.parametrize(
    "model, torch_dtype, expected",
    [
        (None, None, ("amazon/chronos-3-tiny", {"device_map": "cpu"})),
        (
            None,
            "bfloat16",
            ("amazon/chronos-3-tiny", {"device_map": "cpu", "torch_dtype": "bfloat16"}),
        ),
        ("my-user/my-chronos-3", None, ("my-user/my-chronos-3", {"device_map": "cpu"})),
    ],
    ids=["model_id", "model_id and torch_dtype", "location in model"]
)
def test_Chronos3Adapter_load_pipeline_loads_the_weights_when_version_is_valid(
    monkeypatch, installed, model, torch_dtype, expected
):
    """
    Test that _load_pipeline loads the pipeline once, with
    `BaseChronosPipeline.from_pretrained`, from `model_id` or from the
    location passed in `model`, and forwards `device_map` and `torch_dtype`,
    when the installed `chronos-forecasting` is 3.0 or later (also a
    pre-release of 3.0).
    """
    loaded = []
    _fake_chronos_module(monkeypatch, loaded)
    monkeypatch.setattr(importlib.metadata, "version", lambda name: installed)

    adapter = Chronos3Adapter(
        "amazon/chronos-3-tiny", model=model, device_map="cpu", torch_dtype=torch_dtype
    )
    adapter._load_pipeline()
    adapter._load_pipeline()

    assert loaded == [expected]
    assert isinstance(adapter._model, FakeChronos3Pipeline)


@pytest.mark.parametrize(
    "installed, device_map, cuda, mps, expected",
    [
        ("3.0.0", "auto", False, True, "cpu"),
        ("3.0.0rc1", "auto", False, True, "cpu"),
        ("3.0.0", "auto", True, False, "auto"),
        ("3.0.0", "auto", False, False, "auto"),
        ("3.0.0", "mps", False, True, "mps"),
        ("3.0.1", "auto", False, True, "auto"),
        ("3.0.1.dev7", "auto", False, True, "auto"),
        ("3.1.0", "auto", False, True, "auto"),
        (None, "auto", False, True, "auto"),
    ],
)
def test_Chronos3Adapter_load_pipeline_device_map_on_mps(
    monkeypatch, installed, device_map, cuda, mps, expected
):
    """
    Test that the pipeline is loaded on CPU when `device_map='auto'` would
    select MPS and the installed `chronos-forecasting` is older than 3.0.1,
    which cannot predict on MPS. In any other case (newer or unknown version,
    other devices, explicit device) `device_map` is forwarded unchanged.
    """
    loaded = []
    _fake_chronos_module(monkeypatch, loaded)
    monkeypatch.setattr(importlib.metadata, "version", lambda name: installed)
    fake_torch = types.SimpleNamespace(
        cuda=types.SimpleNamespace(is_available=lambda: cuda),
        backends=types.SimpleNamespace(
            mps=types.SimpleNamespace(is_available=lambda: mps)
        ),
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    adapter = Chronos3Adapter("amazon/chronos-3-small", device_map=device_map)
    adapter._load_pipeline()

    assert loaded == [("amazon/chronos-3-small", {"device_map": expected})]
    assert adapter.device_map == device_map
    assert adapter.get_params()["device_map"] == device_map


# ==============================================================================
# Tests Chronos3Adapter through FoundationModel
# ==============================================================================
def test_Chronos3Adapter_FoundationModel_predict_output():
    """
    Test that FoundationModel resolves Chronos3Adapter for a Chronos-3 model
    ID, forwards the adapter arguments and returns the predictions of the
    pipeline, for a point forecast and for quantiles.
    """
    pipeline = FakeChronos3Pipeline()
    model = FoundationModel(
        "amazon/chronos-3-tiny",
        model=pipeline,
        predict_kwargs={"context_upsampling": False},
    )
    model.fit(series=y)

    assert isinstance(model.adapter, Chronos3Adapter)
    assert model.context_length == 32768
    assert model.adapter._model is pipeline

    index = pd.date_range("2024-03-31", periods=3, freq="ME")
    predictions = model.predict(steps=3)
    expected = pd.DataFrame(
        {"level": ["sales"] * 3, "pred": [0.5, 0.5, 0.5]}, index=index
    )
    pd.testing.assert_frame_equal(predictions, expected)

    predictions = model.predict(steps=3, quantiles=[0.1, 0.9])
    expected = pd.DataFrame(
        {"level": ["sales"] * 3, "q_0.1": [0.1] * 3, "q_0.9": [0.9] * 3},
        index=index,
    )
    pd.testing.assert_frame_equal(predictions, expected)
    assert pipeline.last_kwargs == {
        "cross_learning": False, "context_upsampling": False
    }


@pytest.mark.parametrize(
    "model_id, model, served_by, selected",
    [
        (
            "autogluon/chronos-2-small",
            "amazon/chronos-3-tiny",
            "Chronos3Adapter",
            "ChronosAdapter",
        ),
        (
            "amazon/chronos-3-tiny",
            "amazon/chronos-2",
            "ChronosAdapter",
            "Chronos3Adapter",
        ),
    ],
    ids=["Chronos-3 weights in Chronos-2", "Chronos-2 weights in Chronos-3"]
)
def test_Chronos3Adapter_FoundationModel_ValueError_when_repository_of_other_family(
    model_id, model, served_by, selected
):
    """
    Test that FoundationModel raises a ValueError when the Hugging Face
    repository passed in `model` belongs to the other Chronos family than
    `model_id`, and when `set_params` changes `model_id` to the other family.
    """
    err_msg = re.escape(
        f"The repository passed in `model`, '{model}', is served by "
        f"{served_by}, but `model_id` selects {selected}. "
        f"Pass the weights of a model of the same family as `model_id`."
    )
    with pytest.raises(ValueError, match=err_msg):
        FoundationModel(model_id, model=model)

    err_msg = re.escape(
        f"`model_id` '{model}' is served by {served_by}, but this "
        f"FoundationModel uses {selected}."
    )
    with pytest.raises(ValueError, match=err_msg):
        FoundationModel(model_id).set_params(model_id=model)


def test_Chronos3Adapter_FoundationModel_location_of_another_Chronos3_checkpoint():
    """
    Test that another Chronos-3 checkpoint passed in `model` is accepted and
    stored as the location of the weights.
    """
    model = FoundationModel("amazon/chronos-3-tiny", model="amazon/chronos-3-small")

    assert isinstance(model.adapter, Chronos3Adapter)
    assert model.adapter._model_path == "amazon/chronos-3-small"
    assert model.adapter._model is None
