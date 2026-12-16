# Unit test set_model FoundationModel
# ==============================================================================
import re
import sys
import types
import pickle
import warnings
import pytest
import pandas as pd
from sklearn.base import clone
from skforecast.exceptions import IgnoredArgumentWarning, SaveLoadSkforecastWarning
from skforecast.foundation._adapters import ChronosAdapter
from skforecast.foundation._foundation_model import FoundationModel
from .fixtures_adapters import y, MODEL_IDS, UnpicklableBackend
from .fixtures_chronos import FakePipeline
from .fixtures_moirai import FakeMoirai2Forecast
from .fixtures_timesfm import (
    FakeTimesFM25ForecastConfig,
    FakeTimesFM25UncompiledModel,
)


def _pickle_and_load(model):
    """
    Pickle and load a model, without the warnings about the backend object
    passed by the user, which is not saved.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=SaveLoadSkforecastWarning)
        return pickle.loads(pickle.dumps(model))


@pytest.mark.parametrize(
    "model_id, kwargs, location, error, match",
    [
        ("autogluon/chronos-2-small", {}, "does_not_exist", FileNotFoundError,
         "The path passed in `model` does not exist"),
        ("autogluon/chronos-2-small", {}, "google/timesfm-2.5-200m-pytorch",
         ValueError,
         "is served by TimesFM25Adapter, but `model_id` selects ChronosAdapter"),
        ("soda-inria/tabicl", {"tabicl_config": {"model_path": "x.ckpt"}},
         "model.ckpt", ValueError,
         "so `tabicl_config` cannot also set ['model_path']"),
    ],
    ids=["path_does_not_exist", "repository_of_other_adapter", "config_conflict"],
)
def test_set_model_nothing_changes_when_the_location_is_not_valid(
    tmp_path, model_id, kwargs, location, error, match
):
    """
    Test that set_model raises the errors of the constructor when the
    location of the weights is not valid (a path that does not exist, a
    repository of another adapter, a configuration that also selects the
    weights) and leaves the model unchanged.
    """
    (tmp_path / "model.ckpt").write_bytes(b"")
    if "/" not in location:
        location = str(tmp_path / location)
    backend = UnpicklableBackend()
    model = FoundationModel(model_id, model=backend, **kwargs)
    model.fit(series=y)
    adapter = model.adapter

    with pytest.raises(error, match=re.escape(match)):
        model.set_model(location)

    assert model.adapter is adapter
    assert model.adapter._model is backend
    assert model._get_user_model() is backend
    assert model.is_fitted is True


def test_set_model_keeps_the_type_of_a_model_not_restored_when_it_fails():
    """
    Test that a model loaded without the backend object passed by the user
    keeps the type of that object, and still raises in predict, when
    set_model fails.
    """
    model = FoundationModel("autogluon/chronos-2-small", model=FakePipeline())
    model.fit(series=y)
    loaded = _pickle_and_load(model)
    user_model_type = loaded._user_model_type

    with pytest.raises(FileNotFoundError):
        loaded.set_model("./not_a_directory/model")

    assert user_model_type is not None
    assert loaded._user_model_type == user_model_type
    with pytest.raises(ValueError, match="was not saved"):
        loaded.predict(steps=3)


def test_set_model_restores_the_model_and_same_predictions_after_loading():
    """
    Test that, after loading a fitted model that was saved without the
    backend object passed by the user, set_model returns the same object,
    which keeps its parameters and context, no longer raises in predict and
    predicts the same values as before saving, without warnings.
    """
    backend = FakePipeline()
    model = FoundationModel(
        "autogluon/chronos-2-small", model=backend, context_length=24
    )
    model.fit(series=y)
    predictions = model.predict(steps=3, quantiles=[0.1, 0.9])
    loaded = _pickle_and_load(model)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = loaded.set_model(backend)
        predictions_loaded = loaded.predict(steps=3, quantiles=[0.1, 0.9])

    assert result is loaded
    assert loaded._user_model_type is None
    assert loaded._get_user_model() is backend
    assert loaded.get_params() == model.get_params()
    assert loaded.is_fitted is True
    assert loaded.fit_date == model.fit_date
    pd.testing.assert_frame_equal(predictions_loaded, predictions)


@pytest.mark.parametrize(
    "model_id", list(MODEL_IDS.values()), ids=list(MODEL_IDS)
)
def test_set_model_keeps_parameters_and_context_every_adapter(model_id):
    """
    Test that set_model replaces the backend object with every registered
    adapter, also by one that cannot be copied, in a new adapter that keeps
    the parameters and the context stored by fit, and that the copies made
    afterwards share the new object.
    """
    backend = UnpicklableBackend()
    model = FoundationModel(model_id, model=object())
    model.fit(series=y)
    adapter = model.adapter
    params = model.get_params()

    model.set_model(backend)

    assert model.adapter is not adapter
    assert type(model.adapter) is type(adapter)
    assert model.adapter._model is backend
    assert model._get_user_model() is backend
    assert model.get_params() == params
    assert model.is_fitted is True
    assert model.adapter.context_ is adapter.context_
    assert model.adapter.context_exog_ is adapter.context_exog_
    assert clone(model).adapter._model is backend


def test_set_model_after_set_params_discarded_the_model_passed_by_the_user():
    """
    Test that set_model passes again the backend object that set_params
    discarded, keeping the new value of the parameter, in a model that is
    not fitted.
    """
    backend = FakePipeline()
    model = FoundationModel("autogluon/chronos-2-small", model=backend)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=IgnoredArgumentWarning)
        model.set_params(device_map="cpu")

    model.set_model(backend)

    assert model.adapter._model is backend
    assert model._get_user_model() is backend
    assert model.get_params()["device_map"] == "cpu"
    assert model.is_fitted is False


@pytest.mark.parametrize(
    "use_location", [True, False], ids=lambda value: f"use_location: {value}"
)
def test_set_model_location_of_the_weights_or_None_after_loading(
    monkeypatch, tmp_path, use_location
):
    """
    Test that set_model also accepts the location of the weights, or `None`
    to use the weights of `model_id`: the model loaded without the backend
    object of the user predicts with the backend that the adapter loads from
    that source.
    """
    sources = []

    def load_pipeline(self):
        if self._model is None:
            sources.append(self._weights_source())
            self._model = FakePipeline()

    monkeypatch.setattr(ChronosAdapter, "_load_pipeline", load_pipeline)

    model = FoundationModel("autogluon/chronos-2-small", model=FakePipeline())
    model.fit(series=y)
    loaded = _pickle_and_load(model)
    location = str(tmp_path) if use_location else None

    loaded.set_model(location)
    predictions = loaded.predict(steps=3)

    assert loaded._user_model_type is None
    assert loaded._user_model is None
    assert loaded._model_path == location
    assert sources == [location if use_location else "autogluon/chronos-2-small"]
    assert len(predictions) == 3


def test_set_model_discards_what_the_adapter_derived_from_the_previous_model():
    """
    Test that set_model does not keep what the adapter derived from the
    previous backend (the forecast object of Moirai-2).
    """
    backend = object()
    model = FoundationModel("Salesforce/moirai-2.0-R-small", model=object())
    model.adapter._forecast_obj = FakeMoirai2Forecast()

    model.set_model(backend)

    assert model.adapter._model is backend
    assert model.adapter._forecast_obj is None


def test_set_model_timesfm25_starts_from_the_compilation_of_the_model_passed(
    monkeypatch
):
    """
    Test that, with TimesFM 2.5, a model loaded and restored with set_model
    uses the model compiled by the user as it is passed, as a clone does,
    also when set_params had changed a compilation parameter before saving
    (the adapter had then compiled its own copy).
    """
    mock_timesfm = types.ModuleType("timesfm")
    mock_timesfm.ForecastConfig = FakeTimesFM25ForecastConfig
    monkeypatch.setitem(sys.modules, "timesfm", mock_timesfm)

    user_model = FakeTimesFM25UncompiledModel()
    user_config = FakeTimesFM25ForecastConfig(max_context=512, max_horizon=100)
    user_model.forecast_config = user_config
    model = FoundationModel("google/timesfm-2.5-200m-pytorch", model=user_model)
    model.set_params(context_length=64)
    model.fit(series=y)
    model.predict(steps=12)
    compiled_config = model.adapter._compiled_model.forecast_config
    loaded = _pickle_and_load(model)

    loaded.set_model(user_model)
    loaded.predict(steps=12)

    assert (compiled_config.max_context, compiled_config.max_horizon) == (64, 12)
    assert loaded.context_length == 64
    assert loaded.adapter._compiled_model is None
    assert loaded.adapter._ensure_compiled(steps=12) is user_model
    assert user_model.forecast_config is user_config
