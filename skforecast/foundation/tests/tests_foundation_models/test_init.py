# Unit test __init__ FoundationModel
# ==============================================================================
import re
import inspect
import warnings
import pytest
from skforecast.exceptions import IgnoredArgumentWarning
from skforecast.foundation._adapters import ChronosAdapter
from skforecast.foundation._foundation_model import FoundationModel


# Tests FoundationModel.__init__
# ==============================================================================
def test_init_output_when_default_params():
    """
    Test that FoundationModel creates the correct adapter with default
    attribute values: adapter type, model_id, context_length, allow_exog,
    is_fitted, and metadata attributes.
    """
    m = FoundationModel("autogluon/chronos-2-small")

    assert isinstance(m.adapter, ChronosAdapter)
    assert m.model_id == "autogluon/chronos-2-small"
    assert m.model_id == m.adapter.model_id
    assert m.context_length == 8192
    assert m.context_length == m.adapter.context_length
    assert m.allow_exog is True
    assert m.allow_exog is m.adapter.allow_exog
    assert m.is_fitted is False
    assert m.is_multiple_series_ is False
    assert m.index_type_ is None
    assert m.index_freq_ is None
    assert m.context_range_ is None
    assert m.series_names_in_ is None
    assert m.exog_in_ is False
    assert m.exog_names_in_ is None
    assert m.exog_names_in_per_series_ is None
    assert m.fit_date is None
    assert m.creation_date is not None


@pytest.mark.parametrize(
    "kwargs, expected",
    [
        (
            {"context_length": 128, "device_map": "cpu"},
            {"context_length": 128, "device_map": "cpu", "cross_learning": False},
        ),
        (
            {"context_length": 512, "cross_learning": True},
            {"context_length": 512, "cross_learning": True},
        ),
    ],
    ids=["context_length+device_map", "context_length+cross_learning"],
)
def test_init_output_when_custom_params(kwargs, expected):
    """
    Test that keyword arguments are correctly forwarded to the adapter.
    """
    m = FoundationModel("autogluon/chronos-2-small", **kwargs)

    for attr, value in expected.items():
        assert getattr(m.adapter, attr) == value
    assert m.context_length == m.adapter.context_length


def test_init_model_argument_is_passed_to_the_adapter_and_not_in_get_params():
    """
    Test that `model` is a keyword-only argument of FoundationModel with
    default None, that the object is passed to the adapter and kept as the
    model of the user, and that it is not a parameter of `get_params` nor of
    `set_params`.
    """
    parameter = inspect.signature(FoundationModel).parameters["model"]
    assert parameter.kind is inspect.Parameter.KEYWORD_ONLY
    assert parameter.default is None

    backend = object()
    m = FoundationModel("autogluon/chronos-2-small", model=backend)

    assert m.adapter._model is backend
    assert m._get_user_model() is backend
    assert "model" not in m.get_params()
    assert FoundationModel("autogluon/chronos-2-small").adapter._model is None

    err_msg = re.escape("Invalid parameter(s) for FoundationModel: ['model'].")
    with pytest.raises(ValueError, match=err_msg):
        m.set_params(model=object())


def test_init_ValueError_when_unknown_model():
    """
    Test that FoundationModel raises ValueError when the model ID does
    not match any registered adapter prefix.
    """
    err_msg = re.escape("No adapter found for model 'unknown/unsupported-model'.")
    with pytest.raises(ValueError, match=err_msg):
        FoundationModel("unknown/unsupported-model")


def test_init_ValueError_when_model_id_is_not_supported():
    """
    Test that FoundationModel raises ValueError, with the reason, when the
    model ID matches a registered prefix but its weights cannot be loaded.
    """
    err_msg = re.escape(
        "Model 'theforecastingcompany/t0-alpha-onnx-fp16' is not supported: "
        "ONNX exports"
    )
    with pytest.raises(ValueError, match=err_msg):
        FoundationModel("theforecastingcompany/t0-alpha-onnx-fp16")


# Tests FoundationModel.__init__ past_only_exog
# ==============================================================================
@pytest.mark.parametrize(
    "past_only_exog",
    [None, "comp", ["comp", "price"]],
    ids=lambda value: f"past_only_exog: {value}",
)
def test_init_past_only_exog_correctly_stored(past_only_exog):
    """
    Test that `past_only_exog` is stored as given (neither copied nor
    converted), is None by default and is returned by get_params.
    """
    m = FoundationModel("autogluon/chronos-2-small", past_only_exog=past_only_exog)

    assert FoundationModel("autogluon/chronos-2-small").past_only_exog is None
    assert m.past_only_exog is past_only_exog
    assert m.get_params()["past_only_exog"] is past_only_exog


@pytest.mark.parametrize(
    "past_only_exog",
    [3, ["comp", 1], ("comp",), {"comp"}],
    ids=lambda value: f"past_only_exog: {value}",
)
def test_init_TypeError_when_past_only_exog_is_not_str_list_or_None(past_only_exog):
    """
    Test that a `past_only_exog` that is not a string, a list of strings or
    None raises TypeError.
    """
    err_msg = re.escape(
        f"`past_only_exog` must be a string, a list of strings or None. "
        f"Got {past_only_exog!r}."
    )
    with pytest.raises(TypeError, match=err_msg):
        FoundationModel("autogluon/chronos-2-small", past_only_exog=past_only_exog)


@pytest.mark.parametrize(
    "model_id, adapter_name",
    [
        ("soda-inria/tabicl", "TabICLAdapter"),
        ("google/timesfm-2.5-200m-pytorch", "TimesFM25Adapter"),
    ],
    ids=lambda value: f"{value}",
)
def test_init_IgnoredArgumentWarning_when_past_only_exog_and_adapter_does_not_use_it(
    model_id, adapter_name
):
    """
    Test that declaring columns in `past_only_exog` warns when the adapter
    cannot use past-only covariates, whether it only uses covariates with
    future values (TabICL) or no covariates at all (TimesFM 2.5).
    """
    warn_msg = re.escape(
        f"{adapter_name} does not use past-only covariates. The columns "
        f"declared in `past_only_exog`, ['comp'], are not used."
    )
    with pytest.warns(IgnoredArgumentWarning, match=warn_msg):
        m = FoundationModel(model_id, past_only_exog="comp")

    assert m.past_only_exog == "comp"


@pytest.mark.parametrize(
    "model_id, past_only_exog",
    [
        ("autogluon/chronos-2-small", ["comp"]),
        ("soda-inria/tabicl", None),
        ("soda-inria/tabicl", []),
    ],
    ids=lambda value: f"{value}",
)
def test_init_no_warning_when_past_only_exog_is_supported_or_empty(
    model_id, past_only_exog
):
    """
    Test that no warning is issued when the adapter uses past-only
    covariates, or when nothing is declared.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        FoundationModel(model_id, past_only_exog=past_only_exog)


@pytest.mark.parametrize(
    "model, err_msg",
    [
        (
            "Synthefy/Nori-Causal",
            "Model 'Synthefy/Nori-Causal' is not supported: it is a causal "
            "discovery model, not a forecasting model.",
        ),
        (
            "google/timesfm-3.0-pytorch",
            "The repository passed in `model`, 'google/timesfm-3.0-pytorch', is "
            "served by TimesFM3Adapter, but `model_id` selects NoriAdapter. "
            "Pass the weights of a model of the same family as `model_id`.",
        ),
    ],
    ids=["unsupported_repository", "repository_of_another_adapter"],
)
def test_init_ValueError_when_the_repository_in_model_cannot_be_loaded(
    model, err_msg
):
    """
    Test that FoundationModel raises a ValueError when the Hugging Face
    repository passed in `model` is a known repository that cannot be loaded
    or is served by another adapter than the one selected by `model_id`.
    """
    with pytest.raises(ValueError, match=re.escape(err_msg)):
        FoundationModel("Synthefy/Nori", model=model)


@pytest.mark.parametrize(
    "model",
    ["my-user/my-chronos", "amazon/chronos-2"],
    ids=lambda model: f"model: {model}",
)
def test_init_location_of_the_weights_in_model(model):
    """
    Test that a Hugging Face repository passed in `model` (a fine-tuned model
    of the user, or another checkpoint of the same family) is stored in the
    adapter as the location of the weights, that `model_id` still selects the
    adapter, and that it is not a model passed by the user (`_user_model`).
    """
    m = FoundationModel("autogluon/chronos-2-small", model=model)
    assert isinstance(m.adapter, ChronosAdapter)
    assert m.model_id == "autogluon/chronos-2-small"
    assert m.adapter._model_path == model
    assert m.adapter._model is None
    assert m._user_model is None
    assert "model" not in m.get_params()
