# Unit test _AdapterBase
# ==============================================================================
import os
import re
import inspect
import pathlib
import pytest
import numpy as np
import pandas as pd
from skforecast.foundation._adapter_base import _AdapterBase
from skforecast.foundation._adapters import (
    _ADAPTER_REGISTRY,
    ChronosAdapter,
    NoriAdapter,
    TimesFM3Adapter,
)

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
        "'representative_model_id', 'model_path_sources'] in its class body."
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
    created from its representative model ID without the backend installed, accepts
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
    `model_path_sources` is a non-empty tuple of the three known locations.
    """
    assert issubclass(adapter_cls, _AdapterBase)
    model_path_sources = adapter_cls.model_path_sources
    assert isinstance(model_path_sources, tuple)
    assert len(model_path_sources) > 0
    assert set(model_path_sources) <= {"directory", "file", "hub"}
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

    adapter = adapter_cls(adapter_cls.representative_model_id)
    assert adapter._model is None

    backend = object()
    adapter_with_backend = adapter_cls(
        adapter_cls.representative_model_id, model=backend
    )
    assert adapter_with_backend._model is backend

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


# ==============================================================================
# Tests _AdapterBase._set_model and _AdapterBase._weights_source
# ==============================================================================
@pytest.mark.parametrize(
    "location",
    ["folder", "file", "pathlib", "relative", "relative_dot"],
    ids=lambda location: f"location: {location}",
)
def test_AdapterBase_set_model_stores_an_existing_local_path_as_absolute(
    monkeypatch, tmp_path, location
):
    """
    Test that an existing local folder or file passed in `model` (as a str or
    a pathlib.Path, absolute or relative to the working directory) is stored
    as an absolute str in `_model_path`, that `_model` stays `None` until the
    lazy load, and that `_weights_source` returns that path.
    """
    weights = tmp_path / "weights"
    weights.mkdir()
    checkpoint = weights / "model.safetensors"
    checkpoint.write_bytes(b"")
    monkeypatch.chdir(tmp_path)
    model, expected = {
        "folder": (str(weights), str(weights)),
        "file": (str(checkpoint), str(checkpoint)),
        "pathlib": (weights, str(weights)),
        "relative": ("weights", str(weights)),
        "relative_dot": ("./weights/model.safetensors", str(checkpoint)),
    }[location]

    adapter = TimesFM3Adapter("google/timesfm-3.0-pytorch", model=model)

    assert adapter._model is None
    assert adapter._model_path == expected
    assert isinstance(adapter._model_path, str)
    assert os.path.isabs(adapter._model_path)
    assert adapter._weights_source() == expected


def test_AdapterBase_set_model_stores_a_repository_or_an_object():
    """
    Test that a string with the form 'owner/name' that does not exist
    locally is stored as a Hugging Face repository id, that a backend object
    is stored in `_model` without a location, and that `_weights_source`
    returns the repository or `model_id`.
    """
    adapter = TimesFM3Adapter("google/timesfm-3.0-pytorch", model="my-user/my-model")
    assert adapter._model is None
    assert adapter._model_path == "my-user/my-model"
    assert adapter._weights_source() == "my-user/my-model"

    backend = object()
    adapter = TimesFM3Adapter("google/timesfm-3.0-pytorch", model=backend)
    assert adapter._model is backend
    assert adapter._model_path is None
    assert adapter._weights_source() == "google/timesfm-3.0-pytorch"


@pytest.mark.parametrize(
    "model",
    [
        "./missing", "/missing/weights", "missing\\weights", "~missing",
        "Z:/missing", "missing.ckpt", "owner/missing.safetensors",
        "a/b/c", "missing", "s3://bucket/weights", "owner/", "owner/na me",
        "owner/name ",
        pathlib.Path("owner/missing"),
    ],
    ids=lambda model: f"model: {model!r}",
)
def test_AdapterBase_set_model_FileNotFoundError_when_local_path_does_not_exist(
    model
):
    """
    Test that a location that does not exist and does not have the form of a
    Hugging Face repository id ('owner/name') raises a FileNotFoundError at
    construction, so that the backend never falls back to the weights of
    `model_id`. Remote URLs are not supported.
    """
    err_msg = re.escape(
        f"The path passed in `model` does not exist: '{os.fspath(model)}' (a "
        f"relative path is resolved from the working directory, "
        f"'{os.getcwd()}'). To load the weights from a Hugging Face "
        f"repository, pass its id as 'owner/name'."
    )
    with pytest.raises(FileNotFoundError, match=err_msg):
        TimesFM3Adapter("google/timesfm-3.0-pytorch", model=model)


def test_AdapterBase_set_model_ValueError_when_location_is_not_valid(tmp_path):
    """
    Test that an empty string, and a local path whose kind (folder or file)
    is not in `model_path_sources`, raise a ValueError that lists the
    locations the adapter accepts.
    """
    err_msg = re.escape(
        "`model` must be a backend object or the location of the weights (a "
        "local path or a Hugging Face repository id). Got ' '."
    )
    with pytest.raises(ValueError, match=err_msg):
        ChronosAdapter("autogluon/chronos-2-small", model=" ")

    checkpoint = tmp_path / "model.safetensors"
    checkpoint.write_bytes(b"")
    err_msg = re.escape(
        f"ChronosAdapter cannot load the weights from a local checkpoint file "
        f"('{checkpoint}'). Pass a local folder or a Hugging Face repository "
        f"('owner/name')."
    )
    with pytest.raises(ValueError, match=err_msg):
        ChronosAdapter("autogluon/chronos-2-small", model=str(checkpoint))


def test_AdapterBase_weights_source_FileNotFoundError_when_local_path_is_deleted(
    tmp_path
):
    """
    Test that _weights_source raises a FileNotFoundError naming the path when
    the local folder passed in `model` no longer exists (for example, a
    forecaster loaded on another machine), before the backend is called.
    """
    weights = tmp_path / "weights"
    weights.mkdir()
    adapter = ChronosAdapter("autogluon/chronos-2-small", model=str(weights))
    weights.rmdir()

    err_msg = re.escape(
        f"The weights of ChronosAdapter cannot be loaded: the path passed in "
        f"`model`, '{weights}', does not exist. If the forecaster was saved "
        f"on another machine, copy the weights to the same path."
    )
    with pytest.raises(FileNotFoundError, match=err_msg):
        adapter._weights_source()


@pytest.mark.parametrize(
    "model_path",
    ["/missing/chronos-ft", "Z:\\missing\\chronos-ft"],
    ids=lambda model_path: f"model_path: {model_path!r}",
)
def test_AdapterBase_weights_source_FileNotFoundError_when_path_of_another_os(
    model_path
):
    """
    Test that _weights_source raises a FileNotFoundError when the location
    stored in _model_path is an absolute path of another operating system (a
    forecaster saved on Linux and loaded on Windows, or the other way round),
    instead of passing it to the backend as a Hugging Face repository.
    """
    adapter = ChronosAdapter("autogluon/chronos-2-small")
    adapter._model_path = model_path

    err_msg = re.escape(
        f"The weights of ChronosAdapter cannot be loaded: the path passed in "
        f"`model`, '{model_path}', does not exist. If the forecaster was "
        f"saved on another machine, copy the weights to the same path."
    )
    with pytest.raises(FileNotFoundError, match=err_msg):
        adapter._weights_source()


# Tests _AdapterBase._check_model_path_config and _AdapterBase._update_model_path
# ==============================================================================
def test_AdapterBase_update_model_path_ValueError_leaves_the_adapter_unchanged():
    """
    Test that set_params raises a ValueError when the configuration declared
    in `_model_path_config_keys` selects the weights while a location is
    passed in `model`, before any parameter is set, so that the adapter is
    left unchanged.
    """
    backend = object()
    adapter = NoriAdapter("Synthefy/Nori", model="my-user/my-nori")
    adapter._model = backend

    err_msg = re.escape(
        "The weights are loaded from the location passed in `model` "
        "('my-user/my-nori'), so `nori_config` cannot also set ['model_path']. "
        "Remove them from `nori_config`."
    )
    with pytest.raises(ValueError, match=err_msg):
        adapter.set_params(context_length=512, nori_config={"model_path": "a.pt"})

    assert adapter.context_length == 4096
    assert adapter.nori_config == {}
    assert adapter._model_path == "my-user/my-nori"
    assert adapter._model is backend


def test_AdapterBase_update_model_path_accepts_the_config_when_model_id_changes():
    """
    Test that set_params accepts a configuration that selects the weights in
    the same call that changes `model_id`, since the change of `model_id`
    discards the location passed in `model`.
    """
    adapter = NoriAdapter("Synthefy/Nori", model="my-user/my-nori")
    adapter.set_params(model_id="Synthefy/Nori-v2", nori_config={"model_path": "a.pt"})

    assert adapter.model_id == "Synthefy/Nori-v2"
    assert adapter.nori_config == {"model_path": "a.pt"}
    assert adapter._model_path is None
    assert adapter._model is None


def test_AdapterBase_check_model_path_config_accepts_any_config_without_location():
    """
    Test that _check_model_path_config does not raise when no location is
    passed in `model`, nor for adapters that do not declare
    `_model_path_config_keys`.
    """
    adapter = NoriAdapter("Synthefy/Nori", nori_config={"model_path": "a.pt"})
    adapter._check_model_path_config()
    adapter.set_params(nori_config={"model": "nori-6m"})
    assert adapter.nori_config == {"model": "nori-6m"}

    adapter = ChronosAdapter("autogluon/chronos-2-small", model="my-user/my-chronos")
    assert adapter._model_path_config_keys is None
    adapter._check_model_path_config()
