# Unit test __getstate__ FoundationModel
# ==============================================================================
import copy
import pickle
import pytest
import pandas as pd
from skforecast.foundation._adapters import ChronosAdapter
from skforecast.foundation._foundation_model import FoundationModel
from .fixtures_adapters import y, MODEL_IDS
from .fixtures_chronos import FakePipeline


class UnpicklableBackend:
    """
    Backend object that cannot be pickled or deep-copied.
    """

    def __reduce_ex__(self, protocol):
        raise TypeError("cannot pickle 'UnpicklableBackend' object")


@pytest.mark.parametrize(
    "model_id", list(MODEL_IDS.values()), ids=list(MODEL_IDS)
)
def test_getstate_drops_backend_loaded_by_the_adapter(model_id):
    """
    Test that the backend loaded by the adapter is not pickled nor deep-copied
    with every registered adapter, and that the original object keeps it.
    """
    model = FoundationModel(model_id)
    backend = UnpicklableBackend()
    model.adapter._model = backend

    loaded = pickle.loads(pickle.dumps(model))
    copied = copy.deepcopy(model)

    assert loaded.adapter._model is None
    assert copied.adapter._model is None
    assert type(loaded.adapter) is type(model.adapter)
    assert loaded.adapter.get_params() == model.adapter.get_params()
    assert model.adapter._model is backend


def test_getstate_backend_loaded_again_and_same_predictions_after_loading(
    monkeypatch
):
    """
    Test that a model pickled after predict loads the weights again on its
    first predict after loading, and that it predicts the same values.
    """
    def load_pipeline(self):
        if self._model is None:
            self._model = FakePipeline()

    monkeypatch.setattr(ChronosAdapter, "_load_pipeline", load_pipeline)

    model = FoundationModel("autogluon/chronos-2-small")
    model.fit(series=y)
    predictions = model.predict(steps=3, quantiles=[0.1, 0.9])

    loaded = pickle.loads(pickle.dumps(model))
    assert loaded.adapter._model is None

    predictions_loaded = loaded.predict(steps=3, quantiles=[0.1, 0.9])

    assert isinstance(loaded.adapter._model, FakePipeline)
    assert loaded.adapter._model is not model.adapter._model
    pd.testing.assert_frame_equal(predictions_loaded, predictions)


def test_getstate_keeps_model_passed_by_the_user():
    """
    Test that the backend object passed by the user in `model` is pickled and
    deep-copied, and that it is the same object in the adapter and in
    `_user_model` after loading.
    """
    model = FoundationModel("autogluon/chronos-2-small", model=FakePipeline())

    for loaded in (pickle.loads(pickle.dumps(model)), copy.deepcopy(model)):
        assert isinstance(loaded.adapter._model, FakePipeline)
        assert loaded._get_user_model() is loaded.adapter._model


def test_getstate_drops_model_passed_by_the_user_once_discarded():
    """
    Test that the backend object passed by the user is not pickled once the
    adapter has discarded it (here, `set_params` of the adapter called
    directly, which does not update `_user_model`).
    """
    model = FoundationModel("autogluon/chronos-2-small", model=FakePipeline())
    model.adapter.set_params(device_map="cpu")

    loaded = pickle.loads(pickle.dumps(model))

    assert loaded.adapter._model is None
    assert loaded._user_model is None


def test_getstate_keeps_the_location_of_the_weights_and_drops_the_backend(
    tmp_path
):
    """
    Test that a model whose `model` is the location of the weights is pickled
    with the location and without the backend loaded from it, and that an
    adapter pickled with a version without `_model_path` (class-level
    default) is loaded without a location.
    """
    model = FoundationModel("autogluon/chronos-2-small", model=str(tmp_path))
    model.adapter._model = UnpicklableBackend()  # As the lazy load does

    loaded = pickle.loads(pickle.dumps(model))

    assert loaded.adapter._model_path == str(tmp_path)
    assert loaded.adapter._model is None
    assert loaded._user_model is None

    del loaded.adapter._model_path
    reloaded = pickle.loads(pickle.dumps(loaded))
    assert reloaded.adapter._model_path is None
    assert reloaded.adapter._weights_source() == "autogluon/chronos-2-small"
