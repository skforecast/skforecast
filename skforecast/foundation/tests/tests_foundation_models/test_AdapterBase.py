# Unit test _AdapterBase
# ==============================================================================
import re
import inspect
import pytest
import numpy as np
import pandas as pd
from skforecast.foundation._adapter_base import _AdapterBase
from skforecast.foundation._adapters import _ADAPTER_REGISTRY

# Backend object loaded by the user, passed to `__init__` in `model` and not
# exposed by `get_params`. `pipeline` and `module` are its deprecated aliases
# in ChronosAdapter and MoiraiAdapter.
# TODO: Remove `pipeline` and `module` in version 0.30.0.
INJECTED_BACKEND_PARAMS = {"model", "pipeline", "module"}


# ==============================================================================
# Tests _AdapterBase.__init_subclass__
# ==============================================================================
def test_AdapterBase_TypeError_when_subclass_misses_required_class_attributes():
    """
    Test that defining an adapter that does not declare every required class
    attribute in its own class body raises TypeError listing the missing ones.
    """
    err_msg = re.escape(
        "`IncompleteAdapter` must define the class attribute(s) "
        "['point_forecast_source', 'requires_equal_length_context', "
        "'max_series_per_call', "
        "'supports_nan_in_series', 'requires_hf_auth', 'requires_provider_auth', "
        "'weights_repo_id', 'weights_in_hf_cache', 'backend_package', "
        "'default_model_id'] in its class body."
    )
    with pytest.raises(TypeError, match=err_msg):

        class IncompleteAdapter(_AdapterBase):
            supported_quantiles = None
            allow_exog = True
            supports_past_only_covariates = False
            supports_categorical_covariates = False
            supports_heterogeneous_covariates = True


# ==============================================================================
# Tests contract of every registered adapter
# ==============================================================================
@pytest.mark.parametrize(
    "adapter_cls",
    list(dict.fromkeys(_ADAPTER_REGISTRY.values())),
    ids=lambda cls: cls.__name__,
)
def test_AdapterBase_every_registered_adapter_honors_the_contract(adapter_cls):
    """
    Contract test: every registered adapter inherits from _AdapterBase, can be
    created from its default model ID without the backend installed, accepts
    an already loaded backend object in `model` and stores it in `_model`
    (`None` until the lazy load), exposes every constructor parameter (except
    that object) through `get_params`, survives a `set_params(**get_params())`
    round trip without any change, and `fit` stores the context and historical exog it receives
    (FoundationModel decides what to pass) and returns the adapter. An adapter
    that requires an equal-length context also accepts NaN in the series,
    since FoundationModel left-pads the context with NaN. `max_series_per_call`
    is `None` or a positive integer. `point_forecast_source` is one of its three
    values and, with `"median_quantile"` and a fixed grid of levels, the grid holds
    0.5, which FoundationModel requests to get the point forecast.
    """
    assert issubclass(adapter_cls, _AdapterBase)
    assert adapter_cls.point_forecast_source in (
        "median_quantile", "same_call", "extra_call"
    )
    if (
        adapter_cls.point_forecast_source == "median_quantile"
        and adapter_cls.supported_quantiles is not None
    ):
        assert 0.5 in adapter_cls.supported_quantiles
    assert isinstance(adapter_cls.requires_equal_length_context, bool)
    if adapter_cls.requires_equal_length_context:
        assert adapter_cls.supports_nan_in_series is True
    max_series_per_call = adapter_cls.max_series_per_call
    assert max_series_per_call is None or (
        isinstance(max_series_per_call, int)
        and not isinstance(max_series_per_call, bool)
        and max_series_per_call > 0
    )

    adapter = adapter_cls(adapter_cls.default_model_id)
    assert adapter._model is None

    backend = object()
    assert adapter_cls(adapter_cls.default_model_id, model=backend)._model is backend

    init_params = set(inspect.signature(adapter_cls).parameters)
    assert "model" in init_params
    params = adapter.get_params()
    assert set(params) == init_params - INJECTED_BACKEND_PARAMS

    state_before = dict(vars(adapter))
    returned = adapter.set_params(**params)
    assert returned is adapter
    assert adapter.get_params() == params
    assert vars(adapter).keys() == state_before.keys()
    for name, value in state_before.items():
        assert vars(adapter)[name] is value, name

    index = pd.date_range("2020-01-01", periods=10, freq="D")
    context = {"s1": pd.Series(np.arange(10, dtype=float), index=index, name="s1")}
    context_exog = {
        "s1": pd.DataFrame({"feat": np.arange(10, dtype=float)}, index=index)
    }

    returned = adapter.fit(context=context, context_exog=None)
    assert returned is adapter
    assert adapter.is_fitted is True
    assert adapter.context_ is context
    assert adapter.context_exog_ is None

    adapter.fit(context=context, context_exog=context_exog)
    assert adapter.context_exog_ is context_exog
