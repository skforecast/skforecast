# Unit test set_params ForecasterFoundation
# ==============================================================================
import re
import pytest
from skforecast.exceptions import IgnoredArgumentWarning
from skforecast.foundation import ForecasterFoundation, FoundationModel

# Fixtures
from .fixtures_forecaster_foundation import make_forecaster, y


# Tests set_params — errors
# ==============================================================================

def test_set_params_ValueError_when_invalid_key():
    """
    Raise ValueError when an invalid parameter key is provided.
    """
    forecaster = make_forecaster()
    err_msg = re.escape("Invalid parameter")
    with pytest.raises(ValueError, match=err_msg):
        forecaster.set_params({"bad_param": 42})


# Tests set_params — updates
# ==============================================================================

def test_set_params_updates_context_length_and_window_size():
    """
    set_params updates adapter.context_length, forecaster.context_length,
    and synchronises window_size.
    """
    forecaster = make_forecaster()
    forecaster.set_params({"context_length": 256})

    assert forecaster.estimator.adapter.context_length == 256
    assert forecaster.context_length == 256
    assert forecaster.window_size == 256


def test_set_params_updates_adapter_params():
    """
    set_params updates cross_learning, predict_kwargs individually and
    multiple params at once.
    """
    forecaster = make_forecaster()

    # cross_learning
    assert forecaster.estimator.adapter.cross_learning is False
    forecaster.set_params({"cross_learning": True})
    assert forecaster.estimator.adapter.cross_learning is True

    # predict_kwargs
    forecaster.set_params({"predict_kwargs": {"num_samples": 20}})
    assert forecaster.estimator.adapter.predict_kwargs == {"num_samples": 20}

    # Multiple params at once
    forecaster.set_params({"context_length": 512, "cross_learning": False})
    assert forecaster.estimator.adapter.context_length == 512
    assert forecaster.estimator.adapter.cross_learning is False
    assert forecaster.window_size == 512


def test_set_params_resets_fitted_state():
    """
    After set_params, is_fitted is reset to False and all training-related
    metadata attributes are cleared.
    """
    forecaster = make_forecaster()
    forecaster.fit(series=y)
    assert forecaster.is_fitted is True

    forecaster.set_params({"context_length": 32})

    assert forecaster.is_fitted is False
    assert forecaster.fit_date is None
    assert forecaster.context_range_ is None
    assert forecaster.index_type_ is None
    assert forecaster.index_freq_ is None
    assert forecaster.context_ is None
    assert forecaster.series_names_in_ is None
    assert forecaster.is_multiple_series_ is False
    assert forecaster.exog_in_ is False
    assert forecaster.exog_names_in_ is None
    assert forecaster.exog_type_in_ is None


def test_set_params_does_not_mutate_original_estimator():
    """
    set_params must not mutate the FoundationModel instance the caller
    originally passed to the constructor, since it was cloned at __init__.
    """
    estimator = FoundationModel("autogluon/chronos-2-small", context_length=8)
    forecaster = ForecasterFoundation(estimator=estimator)

    forecaster.set_params({"context_length": 999})

    assert estimator.context_length == 8
    assert forecaster.context_length == 999


def test_set_params_device_map_resets_pipeline():
    """
    Changing device_map resets the cached pipeline to None, with an
    IgnoredArgumentWarning that points to the code of the user, since the
    pipeline was passed by the user in `model`.
    """
    forecaster = make_forecaster()
    assert forecaster.estimator.adapter._model is not None

    with pytest.warns(IgnoredArgumentWarning, match="has been discarded") as record:
        forecaster.set_params({"device_map": "cpu"})

    assert record[0].filename == __file__
    assert forecaster.estimator.adapter._model is None


def test_set_params_past_only_exog_updated_and_kept_when_other_params_change():
    """
    Test that set_params updates `past_only_exog`, resets the fitted state,
    and that setting other parameters keeps the declaration.
    """
    forecaster = make_forecaster()
    forecaster.fit(series=y)

    forecaster.set_params({"past_only_exog": "feat_a"})

    assert forecaster.past_only_exog == "feat_a"
    assert forecaster.is_fitted is False

    forecaster.set_params({"context_length": 64})
    assert forecaster.past_only_exog == "feat_a"
    assert forecaster.context_length == 64


def test_set_params_IgnoredArgumentWarning_when_adapter_ignores_past_only_exog():
    """
    Test that declaring `past_only_exog` through the forecaster issues the
    warning of the adapters that cannot use past-only covariates (TabICL).
    """
    forecaster = ForecasterFoundation(
        estimator=FoundationModel("soda-inria/tabicl")
    )

    warn_msg = re.escape(
        "TabICLAdapter does not use past-only covariates. The columns "
        "declared in `past_only_exog`, ['feat_a'], are not used."
    )
    with pytest.warns(IgnoredArgumentWarning, match=warn_msg):
        forecaster.set_params({"past_only_exog": "feat_a"})

    assert forecaster.past_only_exog == "feat_a"
