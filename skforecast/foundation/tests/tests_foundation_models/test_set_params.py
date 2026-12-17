# Unit test set_params FoundationModel
# ==============================================================================
import re
import pickle
import warnings
import pytest
from sklearn.base import clone
from skforecast.exceptions import IgnoredArgumentWarning, SaveLoadSkforecastWarning
from skforecast.foundation._foundation_model import FoundationModel
from .fixtures_adapters import y, exog
from .fixtures_chronos import FakePipeline
from .fixtures_timesfm import FakeTimesFM25Model


# Tests set_params
# ==============================================================================
def test_set_params_model_id_resets_pipeline():
    """
    Test that set_params(model_id=...) updates model_id on the adapter
    and resets the cached pipeline, warning that the pipeline passed by the
    user is discarded.
    """
    m = FoundationModel("autogluon/chronos-2-small", model=FakePipeline())
    assert m.adapter._model is not None

    with pytest.warns(IgnoredArgumentWarning, match="has been discarded"):
        m.set_params(model_id="autogluon/chronos-2-large")

    assert m.adapter.model_id == "autogluon/chronos-2-large"
    assert m.model_id == "autogluon/chronos-2-large"
    assert m.adapter._model is None
    assert m.is_fitted is False


def test_set_params_updates_context_length_and_model_id_attributes():
    """
    Test that set_params keeps context_length and model_id attributes in
    sync with the adapter.
    """
    m = FoundationModel("autogluon/chronos-2-small", context_length=512)
    assert m.context_length == 512
    assert m.model_id == "autogluon/chronos-2-small"

    m.set_params(context_length=256)
    assert m.context_length == 256
    assert m.adapter.context_length == 256

    m.set_params(model_id="autogluon/chronos-2-tiny")
    assert m.model_id == "autogluon/chronos-2-tiny"
    assert m.adapter.model_id == "autogluon/chronos-2-tiny"


def test_set_params_non_pipeline_key_no_reset():
    """
    Test that set_params with a non-pipeline key (cross_learning) does
    not reset the cached pipeline.
    """
    m = FoundationModel("autogluon/chronos-2-small", model=FakePipeline())
    m.set_params(cross_learning=True)
    assert m.adapter.cross_learning is True
    assert m.adapter._model is not None
    assert m.is_fitted is False


def test_set_params_ValueError_when_invalid_key():
    """
    Test that set_params raises ValueError for invalid keys and the error
    message names 'FoundationModel', not the internal adapter class.
    """
    m = FoundationModel("autogluon/chronos-2-small")
    err_msg = re.escape("Invalid parameter")
    with pytest.raises(ValueError, match=err_msg) as exc_info:
        m.set_params(bad_param=1)
    assert "FoundationModel" in str(exc_info.value)
    assert "ChronosAdapter" not in str(exc_info.value)


def test_set_params_ValueError_invalid_key_matching_adapter_name_not_mangled():
    """
    Test that when the invalid parameter name itself equals the adapter's
    class name, the anchored message rewrite still lists it correctly in
    the invalid-key list (only the leading class-name token is rewritten).
    """
    m = FoundationModel("autogluon/chronos-2-small")
    with pytest.raises(ValueError, match=re.escape("Invalid parameter")) as exc_info:
        m.set_params(**{"ChronosAdapter": 1})
    message = str(exc_info.value)
    assert message.startswith("Invalid parameter(s) for FoundationModel:")
    assert "ChronosAdapter" in message
    assert "'ChronosAdapter'" in message


def test_set_params_resets_fitted_state_and_metadata():
    """
    Test that set_params resets is_fitted, fit_date, and all metadata
    attributes to their initial state after a model has been fitted.
    """
    m = FoundationModel("autogluon/chronos-2-small", model=FakePipeline())
    m.fit(series=y, exog=exog)

    assert m.is_fitted is True
    assert m.fit_date is not None
    assert m.series_names_in_ is not None
    assert m.exog_in_ is True
    assert m.context_ is not None
    assert m.context_exog_ is not None

    m.set_params(context_length=256)

    assert m.is_fitted is False
    assert m.fit_date is None
    assert m.index_type_ is None
    assert m.index_freq_ is None
    assert m.context_range_ is None
    assert m.series_names_in_ is None
    assert m.is_multiple_series_ is False
    assert m.exog_in_ is False
    assert m.exog_names_in_ is None
    assert m.exog_names_in_per_series_ is None
    assert m.exog_type_in_ is None
    assert m.context_ is None
    assert m.context_exog_ is None


@pytest.mark.parametrize(
    "model_id, match",
    [
        ("google/timesfm-3.0-pytorch", "is served by TimesFM3Adapter"),
        ("Salesforce/moirai-2.0-R-small", "is served by MoiraiAdapter"),
        ("mistralai/Timestral-28M", "is served by TimestralAdapter"),
        ("h2oai/timeh2o-v1", "is served by TimeH2OAdapter"),
        ("unknown/my-model", "No adapter found for model"),
    ],
    ids=[
        "other_adapter", "another_adapter", "timestral_adapter",
        "timeh2o_adapter", "unknown_prefix",
    ],
)
def test_set_params_ValueError_when_model_id_served_by_other_adapter(model_id, match):
    """
    Test that set_params rejects a model_id served by a different adapter
    than the one fixed at construction, or by no adapter at all, and leaves
    the model untouched (pipeline kept, fitted state not reset).
    """
    m = FoundationModel("autogluon/chronos-2-small", model=FakePipeline())
    m.fit(series=y)

    with pytest.raises(ValueError, match=re.escape(match)):
        m.set_params(model_id=model_id)

    assert m.model_id == "autogluon/chronos-2-small"
    assert m.adapter._model is not None
    assert m.is_fitted is True


def test_set_params_ValueError_when_model_id_is_not_supported():
    """
    Test that set_params rejects a model_id served by the same adapter whose
    weights cannot be loaded, and leaves the model untouched.
    """
    m = FoundationModel(
        "google/timesfm-2.5-200m-pytorch", model=FakeTimesFM25Model()
    )
    m.fit(series=y)

    err_msg = re.escape(
        "Model 'google/timesfm-2.5-200m-flax' is not supported: only the "
        "PyTorch checkpoint"
    )
    with pytest.raises(ValueError, match=err_msg):
        m.set_params(model_id="google/timesfm-2.5-200m-flax")

    assert m.model_id == "google/timesfm-2.5-200m-pytorch"
    assert m.is_fitted is True


# Tests set_params past_only_exog
# ==============================================================================
def test_set_params_past_only_exog_updated_and_kept_when_other_params_change():
    """
    Test that set_params stores the new `past_only_exog` as given and resets
    the fitted state without discarding the loaded pipeline, and that setting
    other parameters keeps the declaration.
    """
    m = FoundationModel("autogluon/chronos-2-small", model=FakePipeline())
    m.fit(series=y, exog=exog)
    past_only_exog = ["feat_b"]

    m.set_params(past_only_exog=past_only_exog)

    assert m.past_only_exog is past_only_exog
    assert m.get_params()["past_only_exog"] is past_only_exog
    assert m.is_fitted is False
    assert m.adapter._model is not None

    m.set_params(context_length=64)
    assert m.past_only_exog is past_only_exog
    assert m.context_length == 64

    m.set_params(past_only_exog=None)
    assert m.past_only_exog is None


def test_set_params_ValueError_when_invalid_key_lists_past_only_exog_as_valid():
    """
    Test that the error for an invalid key lists `past_only_exog` among the
    valid parameters, and that no parameter of the call is applied.
    """
    m = FoundationModel("autogluon/chronos-2-small")
    err_msg = re.escape(
        "Invalid parameter(s) for FoundationModel: ['bad_param']. Valid "
        "parameters are: ['context_length', 'cross_learning', 'device_map', "
        "'model_id', 'past_only_exog', 'predict_kwargs', 'torch_dtype']."
    )
    with pytest.raises(ValueError, match=err_msg):
        m.set_params(bad_param=1, past_only_exog="feat_a")

    assert m.past_only_exog is None


@pytest.mark.parametrize(
    "params, error",
    [
        ({"past_only_exog": 5, "context_length": 64}, TypeError),
        ({"past_only_exog": ["feat_b"], "context_length": -1}, ValueError),
    ],
    ids=["invalid_past_only_exog", "invalid_adapter_param"],
)
def test_set_params_nothing_changes_when_a_value_is_invalid(params, error):
    """
    Test that, when the value of `past_only_exog` or of an adapter parameter
    is invalid, set_params raises and changes neither of them.
    """
    m = FoundationModel(
        "autogluon/chronos-2-small", context_length=128, past_only_exog="feat_a"
    )
    with pytest.raises(error):
        m.set_params(**params)

    assert m.context_length == 128
    assert m.past_only_exog == "feat_a"


# Tests set_params with the model passed by the user
# ==============================================================================
@pytest.mark.parametrize(
    "params",
    [{"device_map": "cpu"}, {"model_id": "amazon/chronos-2", "cross_learning": True}],
    ids=lambda params: f"params: {params}",
)
def test_set_params_IgnoredArgumentWarning_when_it_discards_the_model_passed_by_the_user(
    params
):
    """
    Test that set_params warns, pointing to the code of the user, when a
    parameter that resets the backend discards the model passed in `model`,
    and that the copies made afterwards do not receive it.
    """
    m = FoundationModel("autogluon/chronos-2-small", model=FakePipeline())

    warn_msg = re.escape(
        f"Setting {sorted(params)} resets the backend of ChronosAdapter: the "
        f"model passed in `model` has been discarded, and the adapter will "
        f"load its own weights on the next call to `predict`."
    )
    with pytest.warns(IgnoredArgumentWarning, match=warn_msg) as record:
        m.set_params(**params)

    assert record[0].filename == __file__
    assert m.adapter._model is None
    assert clone(m).adapter._model is None
    assert m._user_model is None


@pytest.mark.parametrize(
    "user_model, params",
    [
        (True, {"device_map": "auto"}),
        (True, {"cross_learning": True, "context_length": 64}),
        (True, {"past_only_exog": "feat_a"}),
        (False, {"device_map": "cpu"}),
    ],
    ids=["same_value", "params_not_in_backend", "past_only_exog", "loaded_by_adapter"],
)
def test_set_params_no_warning_when_the_model_of_the_user_is_kept_or_not_passed(
    user_model, params
):
    """
    Test that set_params does not warn when the model passed by the user is
    kept (same value or parameters that do not reset the backend), or when
    the discarded backend was loaded by the adapter.
    """
    backend = FakePipeline()
    if user_model:
        m = FoundationModel("autogluon/chronos-2-small", model=backend)
    else:
        m = FoundationModel("autogluon/chronos-2-small")
        m.adapter._model = backend  # As the lazy load in `predict` does

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        m.set_params(**params)

    if user_model:
        assert m.adapter._model is backend
        assert clone(m).adapter._model is backend
    else:
        assert m.adapter._model is None


def test_set_params_of_the_adapter_drops_the_model_passed_by_the_user():
    """
    Test that, when the backend passed by the user is discarded by calling
    `set_params` of the adapter directly (without the warning of the
    FoundationModel), the next copy does not receive it and the reference is
    dropped.
    """
    m = FoundationModel("autogluon/chronos-2-small", model=FakePipeline())
    m.adapter.set_params(device_map="cpu")
    cloned = clone(m)

    assert cloned.adapter._model is None
    assert m._user_model is None


@pytest.mark.parametrize(
    "params, n_warnings",
    [
        ({"past_only_exog": ["feat_b"]}, 1),
        ({"past_only_exog": ["feat_a"]}, 0),
        ({"past_only_exog": None}, 0),
        ({"context_length": 64}, 0),
    ],
    ids=["new_names", "same_names", "None", "other_param"],
)
def test_set_params_IgnoredArgumentWarning_only_when_past_only_exog_changes(
    params, n_warnings
):
    """
    Test that, for an adapter that cannot use past-only covariates (TabICL),
    set_params warns only when it changes the names declared in
    `past_only_exog` to a non-empty list.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=IgnoredArgumentWarning)
        m = FoundationModel("soda-inria/tabicl", past_only_exog="feat_a")

    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        m.set_params(**params)

    messages = [
        str(w.message) for w in record
        if issubclass(w.category, IgnoredArgumentWarning)
    ]
    assert len(messages) == n_warnings
    if n_warnings:
        assert (
            "TabICLAdapter does not use past-only covariates. The columns "
            "declared in `past_only_exog`, ['feat_b'], are not used."
        ) in messages[0]



# Tests set_params with the location of the weights in `model`
# ==============================================================================
def test_set_params_keeps_the_location_of_the_weights_unless_model_id_changes():
    """
    Test that a parameter that resets the backend keeps the location of the
    weights passed in `model`, without a warning (the weights are loaded
    again from it), and that a change of `model_id` discards it with an
    IgnoredArgumentWarning, so that the copies made afterwards do not
    receive it.
    """
    m = FoundationModel("autogluon/chronos-2-small", model="my-user/my-chronos")
    m.adapter._model = FakePipeline()  # As the lazy load in `predict` does

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        m.set_params(device_map="cpu", model_id="autogluon/chronos-2-small")
    assert m.adapter._model is None
    assert m.adapter._model_path == "my-user/my-chronos"
    assert clone(m).adapter._model_path == "my-user/my-chronos"

    warn_msg = re.escape(
        "Setting ['model_id'] resets the backend of ChronosAdapter: the model "
        "passed in `model` has been discarded, and the adapter will load its "
        "own weights on the next call to `predict`."
    )
    with pytest.warns(IgnoredArgumentWarning, match=warn_msg):
        m.set_params(model_id="amazon/chronos-2")
    assert m.adapter._model_path is None
    assert clone(m).adapter._model_path is None


# Tests set_params in a model loaded without the model passed by the user
# ==============================================================================
@pytest.mark.parametrize(
    "params",
    [{"context_length": 64}, {"device_map": "cpu"}, {"model_id": "amazon/chronos-2"}],
    ids=lambda params: f"params: {params}",
)
def test_set_params_keeps_the_type_of_a_model_not_restored(params):
    """
    Test that set_params, in a model loaded without the backend object
    passed by the user in `model`, keeps the type of that object whatever
    the parameter, without warnings, so that predict still raises until the
    model is passed again with set_model.
    """
    m = FoundationModel("autogluon/chronos-2-small", model=FakePipeline())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=SaveLoadSkforecastWarning)
        loaded = pickle.loads(pickle.dumps(m))

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        loaded.set_params(**params)

    assert loaded._user_model_type == f"{FakePipeline.__module__}.FakePipeline"
    with pytest.raises(ValueError, match="was not saved"):
        loaded.predict(steps=3, context=y)
