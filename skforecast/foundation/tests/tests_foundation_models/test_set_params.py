# Unit test set_params FoundationModel
# ==============================================================================
import re
import pytest
from skforecast.foundation._foundation_model import FoundationModel
from .fixtures_adapters import y, exog
from .fixtures_chronos import FakePipeline


# Tests set_params
# ==============================================================================
def test_set_params_model_id_resets_pipeline():
    """
    Test that set_params(model_id=...) updates model_id on the adapter
    and resets the cached pipeline.
    """
    m = FoundationModel("autogluon/chronos-2-small", pipeline=FakePipeline())
    assert m.adapter._pipeline is not None

    m.set_params(model_id="autogluon/chronos-2-large")

    assert m.adapter.model_id == "autogluon/chronos-2-large"
    assert m.model_id == "autogluon/chronos-2-large"
    assert m.adapter._pipeline is None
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
    m = FoundationModel("autogluon/chronos-2-small", pipeline=FakePipeline())
    m.set_params(cross_learning=True)
    assert m.adapter.cross_learning is True
    assert m.adapter._pipeline is not None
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
    m = FoundationModel("autogluon/chronos-2-small", pipeline=FakePipeline())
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
    m = FoundationModel("autogluon/chronos-2-small", pipeline=FakePipeline())
    m.fit(series=y)

    with pytest.raises(ValueError, match=re.escape(match)):
        m.set_params(model_id=model_id)

    assert m.model_id == "autogluon/chronos-2-small"
    assert m.adapter._pipeline is not None
    assert m.is_fitted is True
