# Unit test clone FoundationModel
# ==============================================================================
import warnings
import pytest
from sklearn.base import clone
from skforecast.exceptions import IgnoredArgumentWarning
from skforecast.foundation._foundation_model import FoundationModel


# Tests sklearn.base.clone compatibility
# ==============================================================================
@pytest.mark.parametrize(
    "model_id",
    [
        "autogluon/chronos-2-small",
        "google/timesfm-2.5-200m-pytorch",
        "google/timesfm-3.0-pytorch",
        "Salesforce/moirai-2.0-R-small",
        "soda-inria/tabicl",
        "priorlabs/tabpfn-ts",
        "theforecastingcompany/t0-alpha",
        "taharnbl/TS-ICL",
        "Synthefy/Nori",
        "mistralai/Timestral-28M",
        "NX-AI/TiRex-2",
        "h2oai/timeh2o-v1",
        "yhatlabs/ChakraTS-OS-10M",
        "ContinuousIntelligence/ci-proto",
    ],
    ids=[
        "chronos", "timesfm", "timesfm3", "moirai", "tabicl", "tabpfn", "t0",
        "tsicl", "nori", "timestral", "tirex2", "timeh2o", "chakrats",
        "ciproto",
    ],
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
        ("google/timesfm-2.5-200m-pytorch", {"forecast_config_kwargs": {"normalize_inputs": True}}),
        ("google/timesfm-3.0-pytorch",      {"predict_kwargs": {"use_znorm": True}}),
        ("soda-inria/tabicl",               {"tabicl_config": {"n_estimators": 4}}),
        ("priorlabs/tabpfn-ts",             {"tabpfn_model_config": {"device": "cpu"}}),
        ("Synthefy/Nori",                   {"nori_config": {"model_path": "dummy"}}),
        ("mistralai/Timestral-28M",         {"predict_kwargs": {"symmetric_averaging": False}}),
        ("h2oai/timeh2o-v1",                {"predict_kwargs": {"patch_ensemble": False}}),
    ],
    ids=[
        "chronos", "timesfm", "timesfm3", "tabicl", "tabpfn", "nori", "timestral",
        "timeh2o",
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
