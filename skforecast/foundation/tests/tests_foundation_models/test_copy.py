# Unit test __copy__ FoundationModel
# ==============================================================================
import copy
import pickle
import warnings
import pytest
from skforecast.exceptions import SaveLoadSkforecastWarning
from skforecast.foundation._foundation_model import FoundationModel
from .fixtures_adapters import UnpicklableBackend
from .fixtures_chronos import FakePipeline


@pytest.mark.parametrize(
    "passed_by_user", [True, False], ids=lambda value: f"passed_by_user: {value}"
)
def test_copy_shares_the_adapter_and_its_backend(passed_by_user):
    """
    Test that copy.copy creates a new object that shares the adapter and its
    backend, passed by the user or loaded by the adapter, without warnings.
    """
    backend = UnpicklableBackend()
    if passed_by_user:
        model = FoundationModel("autogluon/chronos-2-small", model=backend)
    else:
        model = FoundationModel("autogluon/chronos-2-small")
        model.adapter._model = backend  # As the lazy load in `predict` does

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        copied = copy.copy(model)

    assert copied is not model
    assert copied.adapter is model.adapter
    assert copied.adapter._model is backend
    assert copied._get_user_model() is (backend if passed_by_user else None)
    assert copied._user_model_type is None


def test_copy_keeps_the_type_of_a_model_not_restored():
    """
    Test that the shallow copy of a model loaded without the backend object
    passed by the user keeps the type of that object, without warnings.
    """
    model = FoundationModel("autogluon/chronos-2-small", model=FakePipeline())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=SaveLoadSkforecastWarning)
        loaded = pickle.loads(pickle.dumps(model))

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        copied = copy.copy(loaded)

    assert copied._user_model_type == f"{FakePipeline.__module__}.FakePipeline"
    assert copied.adapter._model is None
