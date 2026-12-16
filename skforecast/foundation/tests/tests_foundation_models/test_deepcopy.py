# Unit test __deepcopy__ FoundationModel
# ==============================================================================
import copy
import pickle
import warnings
import pytest
import pandas as pd
from skforecast.exceptions import SaveLoadSkforecastWarning
from skforecast.foundation._foundation_model import FoundationModel
from .fixtures_adapters import y, MODEL_IDS, UnpicklableBackend
from .fixtures_chronos import FakePipeline
from .fixtures_moirai import FakeMoirai2Forecast
from .fixtures_timesfm import FakeTimesFM25Model


@pytest.mark.parametrize(
    "model_id", list(MODEL_IDS.values()), ids=list(MODEL_IDS)
)
def test_deepcopy_shares_the_model_passed_by_the_user_every_adapter(model_id):
    """
    Test that copy.deepcopy shares the backend object passed by the user in
    `model` with the copy (the same object, also when it cannot be copied)
    with every registered adapter, without warnings, and that the copy has
    its own adapter with the same parameters and context.
    """
    backend = UnpicklableBackend()
    model = FoundationModel(model_id, model=backend)
    model.fit(series=y)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        copied = copy.deepcopy(model)

    assert copied is not model
    assert copied.adapter is not model.adapter
    assert copied.adapter._model is backend
    assert copied._get_user_model() is backend
    assert copied._user_model_type is None
    assert copied.get_params() == model.get_params()
    assert copied.is_fitted is True
    assert list(copied.context_) == list(model.context_)
    for name in model.context_:
        assert copied.context_[name] is not model.context_[name]
        pd.testing.assert_series_equal(copied.context_[name], model.context_[name])
    assert model.adapter._model is backend


@pytest.mark.parametrize(
    "model_id", list(MODEL_IDS.values()), ids=list(MODEL_IDS)
)
def test_deepcopy_drops_backend_loaded_by_the_adapter_every_adapter(model_id):
    """
    Test that the backend loaded by the adapter is not deep-copied with every
    registered adapter, also when it cannot be copied, and that the original
    object keeps it.
    """
    model = FoundationModel(model_id)
    backend = UnpicklableBackend()
    model.adapter._model = backend  # As the lazy load in `predict` does

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        copied = copy.deepcopy(model)

    assert copied.adapter._model is None
    assert copied._user_model is None
    assert copied.adapter.get_params() == model.adapter.get_params()
    assert model.adapter._model is backend


@pytest.mark.parametrize(
    "model_first", [True, False], ids=lambda value: f"model_first: {value}"
)
def test_deepcopy_copies_other_references_to_the_model_passed_by_the_user(
    model_first
):
    """
    Test that, when the object being deep-copied also holds the backend
    object outside the FoundationModel, that reference is copied as usual,
    whatever the order, while the copy of the FoundationModel shares the
    original backend.
    """
    backend = FakePipeline()
    model = FoundationModel("autogluon/chronos-2-small", model=backend)

    if model_first:
        copied_model, copied_backend = copy.deepcopy((model, backend))
    else:
        copied_backend, copied_model = copy.deepcopy((backend, model))

    assert isinstance(copied_backend, FakePipeline)
    assert copied_backend is not backend
    assert copied_model.adapter._model is backend
    assert copied_model._get_user_model() is backend


@pytest.mark.parametrize(
    "model_id, attribute",
    [
        ("Salesforce/moirai-2.0-R-small", "_forecast_obj"),
        ("google/timesfm-2.5-200m-pytorch", "_compiled_model"),
    ],
    ids=["moirai", "timesfm"],
)
def test_deepcopy_does_not_copy_what_the_adapter_derived_from_the_model(
    model_id, attribute
):
    """
    Test that what the adapter derived from the backend object passed by the
    user (the forecast object of Moirai-2, the compiled model of TimesFM 2.5,
    which is compiled again in the copy) is not copied, and that the original
    adapter keeps it.
    """
    backend = object()
    derived = (
        FakeMoirai2Forecast() if attribute == "_forecast_obj" else FakeTimesFM25Model()
    )
    model = FoundationModel(model_id, model=backend)
    setattr(model.adapter, attribute, derived)

    copied = copy.deepcopy(model)

    assert copied.adapter._model is backend
    assert getattr(copied.adapter, attribute) is None
    assert getattr(model.adapter, attribute) is derived
    if attribute == "_compiled_model":
        assert copied.adapter._recompile_pending is True
        assert model.adapter._recompile_pending is False


def test_deepcopy_keeps_the_type_of_a_model_not_restored():
    """
    Test that the deep copy of a model loaded without the backend object
    passed by the user keeps the type of that object, without warnings.
    """
    model = FoundationModel("autogluon/chronos-2-small", model=FakePipeline())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=SaveLoadSkforecastWarning)
        loaded = pickle.loads(pickle.dumps(model))

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        copied = copy.deepcopy(loaded)

    assert copied._user_model_type == f"{FakePipeline.__module__}.FakePipeline"
    assert copied.adapter._model is None
