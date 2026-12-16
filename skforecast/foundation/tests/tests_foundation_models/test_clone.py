# Unit test clone FoundationModel
# ==============================================================================
import pickle
import warnings
import pytest
from sklearn.base import clone
from skforecast.exceptions import IgnoredArgumentWarning, SaveLoadSkforecastWarning
from skforecast.foundation._foundation_model import FoundationModel
from .fixtures_adapters import MODEL_IDS
from .fixtures_chronos import FakePipeline


# Tests sklearn.base.clone compatibility
# ==============================================================================
@pytest.mark.parametrize(
    "model_id", list(MODEL_IDS.values()), ids=list(MODEL_IDS)
)
def test_clone_round_trip_every_adapter_default_params(model_id):
    """
    Test that sklearn.base.clone succeeds for every registered adapter built
    with default parameters, producing an independent, unfitted copy with
    identical parameters.
    """
    model = FoundationModel(model_id)
    cloned = clone(model)

    assert cloned is not model
    assert isinstance(cloned, FoundationModel)
    assert cloned.get_params() == model.get_params()
    assert cloned.is_fitted is False


@pytest.mark.parametrize(
    "model_id, config_kwargs",
    [
        ("autogluon/chronos-2-small",       {"predict_kwargs": {"num_samples": 20}}),
        ("amazon/chronos-3-tiny",           {"predict_kwargs": {"snap_integers": False}}),
        ("google/timesfm-2.5-200m-pytorch", {"forecast_config_kwargs": {"normalize_inputs": True}}),
        ("google/timesfm-3.0-pytorch",      {"predict_kwargs": {"use_znorm": True}}),
        ("soda-inria/tabicl",               {"tabicl_config": {"n_estimators": 4}}),
        ("priorlabs/tabpfn-ts",             {"tabpfn_model_config": {"device": "cpu"}}),
        ("Synthefy/Nori",                   {"nori_config": {"model_path": "dummy"}}),
        ("mistralai/Timestral-28M",         {"predict_kwargs": {"symmetric_averaging": False}}),
        ("h2oai/timeh2o-v1",                {"predict_kwargs": {"patch_ensemble": False}}),
    ],
    ids=[
        "chronos", "chronos3", "timesfm", "timesfm3", "tabicl", "tabpfn", "nori",
        "timestral", "timeh2o",
    ],
)
def test_clone_round_trip_with_non_empty_config_dict(model_id, config_kwargs):
    """
    Test that sklearn.base.clone produces an independent, unfitted
    FoundationModel with identical parameters when a non-empty config dict is
    passed. Adapters store config dicts by reference (not copied), so clone's
    identity check on the reconstructed parameters succeeds instead of raising
    RuntimeError.
    """
    model = FoundationModel(model_id, **config_kwargs)
    cloned = clone(model)

    key = next(iter(config_kwargs))
    assert cloned is not model
    assert isinstance(cloned, FoundationModel)
    assert cloned.get_params() == model.get_params()
    assert cloned.is_fitted is False
    # clone deep-copies params, so the config of the clone is an independent
    # object with equal content (mutating one must not affect the other).
    assert cloned.get_params()[key] == model.get_params()[key]
    assert cloned.get_params()[key] is not model.get_params()[key]


@pytest.mark.parametrize(
    "model_id, past_only_exog",
    [
        ("autogluon/chronos-2-small", ["comp", "price"]),
        ("autogluon/chronos-2-small", "comp"),
        ("soda-inria/tabicl", ["comp"]),
    ],
    ids=lambda value: f"{value}",
)
def test_clone_keeps_past_only_exog_without_repeating_the_warning(
    model_id, past_only_exog
):
    """
    Test that sklearn.base.clone keeps `past_only_exog` (a list is copied,
    not shared) and does not issue again the warning of the constructor for
    adapters that cannot use past-only covariates (TabICL).
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=IgnoredArgumentWarning)
        model = FoundationModel(model_id, past_only_exog=past_only_exog)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        cloned = clone(model)

    assert cloned is not model
    assert cloned.get_params() == model.get_params()
    assert cloned.past_only_exog == past_only_exog
    if isinstance(past_only_exog, list):
        assert cloned.past_only_exog is not model.past_only_exog
    assert cloned.is_fitted is False


@pytest.mark.parametrize(
    "model_id", list(MODEL_IDS.values()), ids=list(MODEL_IDS)
)
def test_clone_shares_the_model_passed_by_the_user_every_adapter(model_id):
    """
    Test that sklearn.base.clone passes the backend object given in `model`
    to the copy (the same object, not a copy), also when a copy is cloned
    again, without exposing it in `get_params`.
    """
    backend = object()
    model = FoundationModel(model_id, model=backend)
    cloned = clone(model)
    cloned_twice = clone(cloned)

    assert cloned.adapter._model is backend
    assert cloned_twice.adapter._model is backend
    assert "model" not in cloned.get_params()
    assert cloned.get_params() == model.get_params()


@pytest.mark.parametrize(
    "model_id", list(MODEL_IDS.values()), ids=list(MODEL_IDS)
)
def test_clone_does_not_pass_a_backend_loaded_by_the_adapter_every_adapter(model_id):
    """
    Test that a backend loaded lazily by the adapter is not passed to the
    copy, which loads its own weights, and that a model saved with a version
    without `_user_model` (class-level default) is cloned without error.
    """
    model = FoundationModel(model_id)
    model.adapter._model = object()  # As the lazy load in `predict` does
    cloned = clone(model)

    assert cloned.adapter._model is None

    model.__dict__.pop("_user_model", None)
    cloned = clone(model)

    assert cloned.adapter._model is None


@pytest.mark.parametrize(
    "model_id", list(MODEL_IDS.values()), ids=list(MODEL_IDS)
)
def test_clone_passes_the_location_of_the_weights_every_adapter(model_id, tmp_path):
    """
    Test that sklearn.base.clone passes the location of the weights given in
    `model` to the copy, also when a copy is cloned again, without exposing
    it in `get_params`, and that the backend loaded from it is not passed.
    """
    adapter_cls = FoundationModel(model_id).adapter.__class__
    if "directory" in adapter_cls.model_path_sources:
        location = str(tmp_path)
    else:
        location = str(tmp_path / "model.ckpt")
        (tmp_path / "model.ckpt").write_bytes(b"")
    model = FoundationModel(model_id, model=location)
    model.adapter._model = object()  # As the lazy load in `predict` does
    cloned = clone(model)
    cloned_twice = clone(cloned)

    assert cloned.adapter._model_path == location
    assert cloned_twice.adapter._model_path == location
    assert cloned.adapter._model is None
    assert "model" not in cloned.get_params()
    assert cloned.get_params() == model.get_params()


def test_clone_FileNotFoundError_when_the_local_path_in_model_is_deleted(tmp_path):
    """
    Test that cloning a model whose local folder passed in `model` no longer
    exists raises a FileNotFoundError, as its first `predict` would, instead
    of creating a copy that loads other weights.
    """
    weights = tmp_path / "weights"
    weights.mkdir()
    model = FoundationModel("autogluon/chronos-2-small", model=str(weights))
    weights.rmdir()

    with pytest.raises(FileNotFoundError, match="does not exist"):
        clone(model)


def test_clone_keeps_the_type_of_a_model_not_restored():
    """
    Test that the clone of a model loaded without the backend object passed
    by the user in `model` keeps the type of that object, also when it is
    cloned again, so that it does not load the weights of `model_id`.
    """
    model = FoundationModel("autogluon/chronos-2-small", model=FakePipeline())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=SaveLoadSkforecastWarning)
        loaded = pickle.loads(pickle.dumps(model))

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        cloned = clone(loaded)
        cloned_twice = clone(cloned)

    backend_type = f"{FakePipeline.__module__}.FakePipeline"
    assert cloned._user_model_type == backend_type
    assert cloned_twice._user_model_type == backend_type
    assert cloned.adapter._model is None
    assert clone(model)._user_model_type is None
