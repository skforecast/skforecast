# Unit test __init__ ForecasterFoundation
# ==============================================================================
import re
import sys
import warnings
import pytest
from sklearn.linear_model import LinearRegression
from skforecast.exceptions import IgnoredArgumentWarning
from skforecast.foundation import ForecasterFoundation, FoundationModel
from skforecast.foundation._adapters import ChronosAdapter

# Fixtures
from .fixtures_forecaster_foundation import make_forecaster, FakePipeline, y


# Tests __init__
# ==============================================================================

@pytest.mark.parametrize(
    "estimator",
    [LinearRegression(), ChronosAdapter(model_id="autogluon/chronos-2-small")],
    ids=lambda e: f"estimator: {type(e).__name__}",
)
def test_init_TypeError_when_estimator_is_not_FoundationModel(estimator):
    """
    Raise TypeError if `estimator` is not a FoundationModel instance.
    """
    err_msg = re.escape(
        f"`estimator` must be a `FoundationModel` instance. "
        f"Got {type(estimator)}."
    )
    with pytest.raises(TypeError, match=err_msg):
        ForecasterFoundation(estimator=estimator)


def test_init_estimator_is_cloned_and_derived_attributes_correctly_stored():
    """
    estimator is cloned (not aliased) so that two forecasters wrapping the
    same FoundationModel do not share fit-derived state, the clone shares the
    pipeline passed by the user in `model` and predicts with it, and
    context_length, model_id, and window_size are correctly derived from the
    clone.
    """
    pipeline = FakePipeline()
    estimator = FoundationModel(
        "autogluon/chronos-2-small", context_length=128, model=pipeline
    )
    forecaster = ForecasterFoundation(estimator=estimator)

    assert forecaster.estimator is not estimator
    assert isinstance(forecaster.estimator, FoundationModel)
    assert forecaster.estimator.adapter._model is pipeline
    forecaster.fit(series=y)
    assert forecaster.predict(steps=3).shape == (3, 2)
    assert forecaster.context_length == 128
    assert forecaster.model_id == "autogluon/chronos-2-small"
    assert forecaster.model_id == estimator.model_id
    assert forecaster.window_size == 128


@pytest.mark.parametrize(
    "model_id, config_kwargs",
    [
        ("google/timesfm-2.5-200m-pytorch", {"forecast_config_kwargs": {"normalize_inputs": True}}),
        ("soda-inria/tabicl",               {"tabicl_config": {"n_estimators": 4}}),
        ("priorlabs/tabpfn-ts",             {"tabpfn_model_config": {"device": "cpu"}}),
        ("Synthefy/Nori",                   {"nori_config": {"model_path": "dummy"}}),
    ],
    ids=["timesfm", "tabicl", "tabpfn", "nori"],
)
def test_init_clones_estimator_with_non_empty_config_dict(model_id, config_kwargs):
    """
    __init__ clones the estimator, which must not raise when the underlying
    adapter was built with a non-empty config dict. The cloned estimator
    preserves the config values.
    """
    estimator = FoundationModel(model_id, **config_kwargs)
    forecaster = ForecasterFoundation(estimator=estimator)

    assert forecaster.estimator is not estimator
    assert isinstance(forecaster.estimator, FoundationModel)
    assert forecaster.estimator.get_params() == estimator.get_params()


def test_init_two_forecasters_sharing_estimator_do_not_leak_state():
    """
    Two ForecasterFoundation instances built from the same FoundationModel
    instance must not share fit-derived state: fitting one must not affect
    the other's series_names_in_, context_range_, or exog_in_.
    """
    estimator = FoundationModel(
        "autogluon/chronos-2-small", context_length=8, model=FakePipeline()
    )
    forecaster_1 = ForecasterFoundation(estimator=estimator)
    forecaster_2 = ForecasterFoundation(estimator=estimator)

    forecaster_1.fit(series=y)

    assert forecaster_1.is_fitted is True
    assert forecaster_2.is_fitted is False
    assert forecaster_2.series_names_in_ is None
    assert forecaster_2.context_range_ is None
    assert forecaster_2.exog_in_ is False


def test_init_default_attributes_before_fit():
    """
    All fit-time attributes are initialised to their 'unfitted' defaults.
    """
    forecaster = make_forecaster()

    assert forecaster.context_ is None
    assert forecaster.index_type_ is None
    assert forecaster.index_freq_ is None
    assert forecaster.context_range_ is None
    assert forecaster.series_names_in_ is None
    assert forecaster.is_multiple_series_ is False
    assert forecaster.exog_in_ is False
    assert forecaster.exog_names_in_ is None
    assert forecaster.exog_names_in_per_series_ is None
    assert forecaster.exog_type_in_ is None
    assert forecaster.is_fitted is False
    assert forecaster.fit_date is None


def test_init_delegated_properties_gated_on_is_fitted_when_estimator_state_is_stale():
    """
    Test that when `is_fitted` is manually reset to False after a real fit
    (simulating a stale/inconsistent state), all delegated properties
    consistently return their unfitted default instead of leaking stale
    data, and repr/_repr_html_ do not raise.
    """
    forecaster = make_forecaster()
    forecaster.fit(series=y)
    assert forecaster.is_fitted is True

    forecaster.is_fitted = False

    assert forecaster.context_ is None
    assert forecaster.context_exog_ is None
    assert forecaster.index_type_ is None
    assert forecaster.index_freq_ is None
    assert forecaster.context_range_ is None
    assert forecaster.series_names_in_ is None
    assert forecaster.is_multiple_series_ is False
    assert forecaster.exog_in_ is False
    assert forecaster.exog_names_in_ is None
    assert forecaster.exog_names_in_per_series_ is None
    assert forecaster.exog_type_in_ is None
    assert forecaster.fit_date is None

    assert "Context range: None" in repr(forecaster)
    assert "Not fitted" in forecaster._repr_html_()


@pytest.mark.parametrize(
    "forecaster_id, expected",
    [(None, None), ("my_forecaster", "my_forecaster")],
    ids=lambda v: f"forecaster_id={v}",
)
def test_init_forecaster_id_correctly_stored(forecaster_id, expected):
    """
    forecaster_id is stored exactly as provided (or defaults to None).
    """
    estimator = FoundationModel(
        "autogluon/chronos-2-small", model=FakePipeline()
    )
    forecaster = ForecasterFoundation(
        estimator=estimator, forecaster_id=forecaster_id
    )
    assert forecaster.forecaster_id == expected


def test_init_metadata_and_tags_correctly_stored():
    """
    Metadata attributes (skforecast_version, python_version, creation_date)
    and __skforecast_tags__ are set with expected keys and values.
    """
    from skforecast import __version__ as sfv

    forecaster = make_forecaster()

    # Metadata
    assert forecaster.skforecast_version == sfv
    assert forecaster.python_version == sys.version.split(" ")[0]
    assert forecaster.creation_date is not None

    # Tags
    tags = forecaster.__skforecast_tags__
    assert tags["forecaster_name"] == "ForecasterFoundation"
    assert tags["supports_exog"] is True
    assert tags["supports_lags"] is False
    assert tags["supports_probabilistic"] is True
    assert "quantile_native" in tags["probabilistic_methods"]


@pytest.mark.parametrize(
    "model_id, expected",
    [
        ("autogluon/chronos-2-small", True),
        ("google/timesfm-3.0-pytorch", False),
        ("soda-inria/tabicl", False),
        ("mistralai/Timestral-28M", True),
        ("h2oai/timeh2o-v1", True),
    ],
    ids=lambda x: str(x),
)
def test_init_tag_supports_categorical_features_follows_adapter(model_id, expected):
    """
    Test that the `supports_categorical_features` tag is read from the
    `supports_categorical_covariates` attribute of the adapter instead of
    being fixed for every foundation model.
    """
    forecaster = ForecasterFoundation(estimator=FoundationModel(model_id=model_id))

    assert forecaster.__skforecast_tags__["supports_categorical_features"] is expected


def test_init_adapter_capability_properties_delegate_to_estimator():
    """
    Test that the adapter capability flags are exposed by the forecaster,
    delegate to the estimator and are available before fitting.
    """
    forecaster = make_forecaster()

    assert forecaster.is_fitted is False
    for attr in (
        "allow_exog",
        "supports_past_only_covariates",
        "supports_heterogeneous_covariates",
        "supports_nan_in_series",
    ):
        assert getattr(forecaster, attr) == getattr(forecaster.estimator, attr)
    assert forecaster.allow_exog is True
    assert forecaster.supports_past_only_covariates is True
    assert forecaster.supports_heterogeneous_covariates is False
    assert forecaster.supports_nan_in_series is True


def test_init_past_only_exog_delegates_to_estimator_and_is_read_only():
    """
    Test that `past_only_exog` is exposed by the forecaster, delegates to the
    estimator, is None when nothing is declared and cannot be assigned.
    """
    forecaster = make_forecaster(past_only_exog=["comp"])

    assert forecaster.past_only_exog == ["comp"]
    assert forecaster.past_only_exog is forecaster.estimator.past_only_exog
    assert make_forecaster().past_only_exog is None
    with pytest.raises(AttributeError):
        forecaster.past_only_exog = ["price"]


def test_init_no_warning_when_estimator_declares_past_only_exog_without_support():
    """
    Test that creating the forecaster does not issue again the warning that
    the FoundationModel already issued when columns were declared in
    `past_only_exog` for an adapter that cannot use them (TabICL), and that
    the declaration is kept in the cloned estimator.
    """
    with pytest.warns(IgnoredArgumentWarning, match="does not use past-only"):
        estimator = FoundationModel("soda-inria/tabicl", past_only_exog="comp")

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        forecaster = ForecasterFoundation(estimator=estimator)

    assert forecaster.estimator is not estimator
    assert forecaster.past_only_exog == "comp"
