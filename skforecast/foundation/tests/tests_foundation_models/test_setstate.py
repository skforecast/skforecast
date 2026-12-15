# Unit test __setstate__ FoundationModel
# ==============================================================================
import re
import pickle
import warnings
import pytest
from skforecast.exceptions import SaveLoadSkforecastWarning
from skforecast.foundation._foundation_model import FoundationModel
from .fixtures_chronos import FakePipeline


def test_setstate_SaveLoadSkforecastWarning_when_saved_without_the_model_of_the_user():
    """
    Test that loading a model pickled without the backend object passed by
    the user in `model` warns once and keeps the type of that object.
    """
    model = FoundationModel("autogluon/chronos-2-small", model=FakePipeline())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=SaveLoadSkforecastWarning)
        pickled = pickle.dumps(model)

    backend_type = f"{FakePipeline.__module__}.FakePipeline"
    warn_msg = re.escape(
        f"This FoundationModel was saved without the model passed in `model` "
        f"({backend_type}). Before predicting, pass the model again with "
        f"`set_model`, or the location of its weights if they were written to "
        f"disk: `predict` raises an error until then."
    )
    with pytest.warns(SaveLoadSkforecastWarning, match=warn_msg) as record:
        loaded = pickle.loads(pickled)

    assert len(record) == 1
    assert loaded._user_model_type == backend_type
    assert loaded.adapter._model is None


def test_setstate_state_of_a_previous_version_with_the_model_passed_by_the_user():
    """
    Test that the state of a model saved with a version without
    `_user_model_type` (class-level default), which holds the backend object
    passed by the user, is loaded with that object and without warnings.
    """
    backend = FakePipeline()
    model = FoundationModel("autogluon/chronos-2-small", model=backend)
    state = model.__dict__.copy()
    del state["_user_model_type"]

    loaded = FoundationModel.__new__(FoundationModel)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        loaded.__setstate__(state)

    assert "_user_model_type" not in vars(loaded)
    assert loaded._user_model_type is None
    assert loaded._get_user_model() is backend


def test_setstate_backend_saved_with_version_027_is_treated_as_loaded_by_the_adapter():
    """
    Test that a backend saved with skforecast 0.27 (in `_pipeline` of the
    adapter, with no `_user_model` nor `_user_model_type` in the model) is
    used after loading and, as a backend loaded by the adapter, is not
    pickled again, without warnings.
    """
    backend = FakePipeline()
    model = FoundationModel("autogluon/chronos-2-small")
    adapter_state = model.adapter.__dict__.copy()
    del adapter_state["_model"]
    adapter_state["_pipeline"] = backend
    adapter = type(model.adapter).__new__(type(model.adapter))
    adapter.__setstate__(adapter_state)
    state = model.__dict__.copy()
    del state["_user_model"], state["_user_model_type"]
    state["adapter"] = adapter

    loaded = FoundationModel.__new__(FoundationModel)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        loaded.__setstate__(state)
        loaded_again = pickle.loads(pickle.dumps(loaded))

    assert loaded.adapter._model is backend
    assert loaded._get_user_model() is None
    assert loaded._user_model_type is None
    assert loaded_again.adapter._model is None
    assert loaded_again._user_model_type is None
