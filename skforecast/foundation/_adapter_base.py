################################################################################
#                     skforecast.foundation._adapter_base                      #
#                                                                              #
# This work by skforecast team is licensed under the BSD 3-Clause License.     #
################################################################################
# Contract shared by every foundation model adapter. `FoundationModel` and
# `get_model_info` rely on it, so a change here affects all the adapters:
# modify it only when the contract itself changes. To add a new backend,
# subclass `_AdapterBase` in a module of its own inside `_adapters/`, declare
# every class attribute in `_required_class_attributes`, and import the class
# and register it in `_ADAPTER_REGISTRY` in `_adapters/__init__.py`. Every
# adapter accepts in the keyword argument `model` the backend object already
# loaded by the user, or the location of the weights to load, stores it with
# `_set_model` (`_model` is `None` until the lazy load, which reads the
# weights from `_weights_source()`) and leaves it out of `get_params`:
# `FoundationModel` relies on that to pass it to its clones.

from __future__ import annotations
from abc import ABC, abstractmethod
from typing import Any
import os
import pathlib
import numpy as np
import pandas as pd
from ._utils import _is_local_path, _looks_like_local_path


_MODEL_PATH_SOURCE_NAMES = {
    "directory": "a local folder",
    "file": "a local checkpoint file",
    "hub": "a Hugging Face repository ('owner/name')",
}


class _AdapterBase(ABC):
    """
    Base class for all foundation model adapters. It declares the contract
    that `FoundationModel` relies on: the class attributes listed in
    `_required_class_attributes`, which every adapter must define in its own
    class body (checked when the subclass is defined), the abstract methods
    `predict`, `get_params` and `set_params`, and the shared `fit`.

    Adapters only translate already-normalized per-series inputs into the
    backend call. Generic handling of the inputs belongs to `FoundationModel`,
    driven by the capability class attributes.

    Every adapter accepts in `__init__` the keyword argument `model`: a
    backend object already loaded by the user (for example a fine-tuned
    model) or the location of the weights to load instead of those of
    `model_id` (a `str` or `pathlib.Path`). The adapter stores it with
    `_set_model`: the object in the attribute `_model`, a location in
    `_model_path`. It loads its own backend in `_model`, lazily, only when
    `_model` is `None`, reading the weights from `_weights_source()`. `model`
    is not returned by `get_params`: `FoundationModel` passes the object or
    the location to its clones itself, and detects that `set_params`
    discarded it when the adapter no longer holds it.

    `model_path_sources` (tuple of str) declares where the backend can load
    the weights from, as passed in `model`: `"directory"` (a local folder),
    `"file"` (a local checkpoint file) and `"hub"` (a Hugging Face
    repository). `_set_model` rejects any other location, so that the
    backend never falls back to the weights of `model_id`.

    `_model_path_config_keys` (tuple, None), optional, declares the backend
    configuration that can also select the weights, as `(name of the
    configuration argument, keys that select the weights)`. Setting those
    keys together with a location in `model` raises an error, in `__init__`
    (the adapter calls `_check_model_path_config`) and in `set_params`
    (through `_update_model_path`). `None` (default) when the backend
    configuration cannot select the weights.

    `requires_equal_length_context` (bool) declares whether the backend needs
    every series of a call to have the same context length. If `True`,
    `FoundationModel` left-pads `context` and `context_exog` of every call
    with NaN to the length of the longest series of the call, so the adapter
    receives the context with a positional pandas RangeIndex and must not
    rely on its timestamps. The same applies to `context_exog`, while the
    future `exog` keeps the index of the forecast horizon: history and future
    must be joined by position, never aligned by index. Boolean exog columns
    arrive as float, and NumPy integer columns of the padded series as float
    (nullable `Int64` and `Float64` columns keep their dtype and hold
    `pd.NA`). Requires `supports_nan_in_series=True`; adapters that derive
    features from the timestamps must keep it `False`.

    `supports_past_only_covariates` (bool) declares whether the backend uses
    the historical exog columns that have no future values (past-only
    covariates). If `False`, `FoundationModel` removes those columns from
    `context_exog` before every call, so the adapter only receives
    covariates that also have future values in `exog` and needs no filtering
    of its own. The columns that the user declares in `past_only_exog` of
    `FoundationModel` are removed from the future `exog` before the call,
    so every adapter receives them, at most, in `context_exog`.

    `max_series_per_call` (int, None) caps the number of series sent to the
    backend in one call. If it is an integer, `FoundationModel` splits each
    group of series into consecutive chunks of at most that size and calls
    `predict` once per chunk (the left padding above is applied per chunk).
    `None` sends every series of a group in one call. Declare it for
    backends whose cost per series, or memory, grows with the size of the
    batch.

    `point_forecast_source` (str) declares how `FoundationModel` obtains the
    point forecast of `predict` (the one returned with `quantiles=None`) in a
    call that also asks for quantiles, so that the point is the same in every
    method of the forecaster:

    - `"median_quantile"`: the point forecast is the 0.5 level of the adapter's own
    quantile path. `FoundationModel` adds 0.5 to the requested levels when it
    is missing and uses that column.
    - `"same_call"`: the point forecast is an output of its own that the
    backend returns together with the quantiles. With quantiles, `predict`
    returns the point forecast as the first column, followed by the
    quantiles.
    - `"extra_call"`: the backend cannot return both in one call.
    `FoundationModel` calls `predict` again with `quantiles=None`.
    """

    _required_class_attributes = (
        "supported_quantiles",
        "point_forecast_source",
        "allow_exog",
        "supports_past_only_covariates",
        "supports_categorical_covariates",
        "supports_heterogeneous_covariates",
        "requires_equal_length_context",
        "max_series_per_call",
        "supports_nan_in_series",
        "requires_hf_auth",
        "requires_provider_auth",
        "weights_repo_id",
        "weights_in_hf_cache",
        "backend_package",
        "representative_model_id",
        "model_path_sources",
    )

    # NOTE: Class-level default, so that adapters saved with a version without
    # `_model_path` still have the attribute when they are loaded.
    _model_path = None
    _model_path_config_keys: tuple[str, tuple[str, ...]] | None = None

    def __init_subclass__(cls, **kwargs) -> None:
        """
        Check that the subclass defines every required class attribute in its
        own class body. Inherited values do not count, so each adapter states
        its capabilities explicitly.
        """

        super().__init_subclass__(**kwargs)
        missing = [
            name for name in cls._required_class_attributes
            if name not in vars(cls)
        ]
        if missing:
            raise TypeError(
                f"`{cls.__name__}` must define the class attribute(s) "
                f"{missing} in its class body."
            )

    def _set_model(self, model: Any) -> None:
        """
        Store the `model` argument of `__init__`: a backend object already
        loaded by the user, or the location of the weights to load.

        A `str` or `pathlib.Path` is a location. An existing local folder or
        file is stored as an absolute path. A location that does not exist
        locally is a Hugging Face repository id unless it looks like a local
        path (see `_looks_like_local_path`), in which case it is a missing
        local path. The location must be one of `model_path_sources`. No
        network access is made: the backend checks that a repository exists
        when it loads it.

        Parameters
        ----------
        model : object, str, pathlib.Path, None
            Backend object already loaded by the user, location of the
            weights, or `None`.

        Returns
        -------
        None

        Raises
        ------
        ValueError
            If `model` is an empty string, or a location that the backend
            cannot load the weights from.
        FileNotFoundError
            If `model` is a local path that does not exist.

        """

        if not isinstance(model, (str, pathlib.PurePath)):
            self._model = model
            return

        path = os.fspath(model)
        if not path.strip():
            raise ValueError(
                f"`model` must be a backend object or the location of the "
                f"weights (a local path or a Hugging Face repository id). "
                f"Got {model!r}."
            )

        name = type(self).__name__
        accepted = " or ".join(
            _MODEL_PATH_SOURCE_NAMES[source] for source in self.model_path_sources
        )
        expanded = os.path.expanduser(path)
        if os.path.exists(expanded):
            source = "directory" if os.path.isdir(expanded) else "file"
            if source not in self.model_path_sources:
                raise ValueError(
                    f"{name} cannot load the weights from "
                    f"{_MODEL_PATH_SOURCE_NAMES[source]} ('{path}'). "
                    f"Pass {accepted}."
                )
            model_path = os.path.abspath(expanded)
        else:
            if _looks_like_local_path(model):
                raise FileNotFoundError(
                    f"The path passed in `model` does not exist: '{path}' "
                    f"(a relative path is resolved from the working directory, "
                    f"'{os.getcwd()}'). To load the weights from a Hugging "
                    f"Face repository, pass its id as 'owner/name'."
                )
            if "hub" not in self.model_path_sources:
                raise ValueError(
                    f"{name} cannot load the weights from a Hugging Face "
                    f"repository ('{path}'). Pass {accepted}."
                )
            model_path = path

        self._model = None
        self._model_path = model_path

    def _weights_source(self) -> str:
        """
        Location of the weights that the loader of the adapter reads.

        Returns
        -------
        source : str
            The location passed in `model` (an absolute local path or a
            Hugging Face repository id), or `model_id` if none was passed.

        Raises
        ------
        FileNotFoundError
            If the local path passed in `model` no longer exists (for
            example, a forecaster loaded on another machine). It is raised
            before the backend is called, so that the backend never falls
            back to the weights of `model_id`.

        """

        if self._model_path is None:
            return self.model_id

        if _is_local_path(self._model_path) and not os.path.exists(
            self._model_path
        ):
            raise FileNotFoundError(
                f"The weights of {type(self).__name__} cannot be loaded: the "
                f"path passed in `model`, '{self._model_path}', does not "
                f"exist. If the forecaster was saved on another machine, copy "
                f"the weights to the same path."
            )

        return self._model_path

    def _check_model_path_config(self, changed: dict[str, Any] | None = None) -> None:
        """
        Raise an error if the backend configuration declared in
        `_model_path_config_keys` also selects the weights passed in `model`.

        Parameters
        ----------
        changed : dict, default None
            Parameters that `set_params` is about to change. The check uses
            the values they leave: the configuration in `changed`, if it
            changes, and no location if `model_id` changes. If `None`, the
            current values are checked.

        Returns
        -------
        None

        Raises
        ------
        ValueError
            If the configuration sets any of the keys that select the weights
            while a location is passed in `model`.

        """

        changed = changed or {}
        if (
            self._model_path is None
            or self._model_path_config_keys is None
            or "model_id" in changed
        ):
            return

        config_name, keys = self._model_path_config_keys
        config = changed.get(config_name, getattr(self, config_name))
        conflicting_keys = sorted(set(keys) & set(config or {}))
        if conflicting_keys:
            raise ValueError(
                f"The weights are loaded from the location passed in `model` "
                f"('{self._model_path}'), so `{config_name}` cannot also set "
                f"{conflicting_keys}. Remove them from `{config_name}`."
            )

    def _update_model_path(self, changed: dict[str, Any]) -> None:
        """
        Apply to the location of the weights passed in `model` the parameters
        that `set_params` is about to change. `_apply_set_params` calls it
        before any of them is set, so that an error leaves the adapter
        unchanged.

        The new backend configuration is checked against the location (see
        `_check_model_path_config`). A change of `model_id` discards the
        location and the backend loaded from it, since those weights belong
        to the previous model: the adapter loads the weights of the new
        `model_id`.

        Parameters
        ----------
        changed : dict
            Parameters that `set_params` is about to change.

        Returns
        -------
        None

        """

        self._check_model_path_config(changed)
        if "model_id" in changed and self._model_path is not None:
            self._model_path = None
            self._model = None

    def fit(
        self,
        context: dict[str, pd.Series],
        context_exog: dict[str, pd.DataFrame | pd.Series | None] | None,
    ) -> _AdapterBase:
        """
        Store the training series and historical exogenous variables, and
        mark the adapter as fitted. Zero-shot adapters do no training, so
        they override `fit` only to document it and delegate here with
        `super().fit(...)`.

        Parameters
        ----------
        context : dict pandas Series
            Normalized training series, one entry per series.
        context_exog : dict pandas DataFrame, pandas Series, or None
            Per-series historical exogenous variables (past covariates).
            `FoundationModel` passes `None` when no exog was given or the
            adapter does not support exogenous variables (`allow_exog=False`).

        Returns
        -------
        self : _AdapterBase

        """

        self.context_ = context
        self.context_exog_ = context_exog
        self.is_fitted = True

        return self

    @abstractmethod
    def predict(
        self,
        steps: int,
        context: dict[str, pd.Series],
        context_exog: dict[str, pd.DataFrame | pd.Series | None] | None,
        exog: dict[str, pd.DataFrame | pd.Series | None] | None,
        quantiles: list[float] | tuple[float, ...] | None
    ) -> dict[str, np.ndarray]:
        """
        Generate predictions with the backend.

        Parameters
        ----------
        steps : int
            Number of steps ahead to forecast.
        context : dict pandas Series
            Per-series context windows (already trimmed to `context_length`),
            left-padded with NaN to a common length and indexed by a
            positional pandas RangeIndex when `requires_equal_length_context`
            is `True`. It holds at most `max_series_per_call` series when that
            attribute is not `None`.
        context_exog : dict pandas DataFrame, pandas Series, or None
            Per-series past covariates (already trimmed), left-padded and
            indexed like `context` when `requires_equal_length_context` is
            `True`. When `supports_past_only_covariates` is `False`, they
            only hold columns that also have future values in `exog`.
        exog : dict pandas DataFrame, pandas Series, or None
            Per-series future covariates for the forecast horizon.
        quantiles : list of float, tuple of float, None
            Quantile levels to return, as Python `float` (`FoundationModel`
            converts them before the call). If `None`, a point forecast is
            produced.

        Returns
        -------
        predictions : dict
            Keys are series names. Each value is a 2-D array of shape
            `(steps, 1)` when `quantiles` is `None` and `(steps, n_quantiles)`
            otherwise, with one column per requested level, in the requested
            order. When `point_forecast_source` is `"same_call"` and
            `quantiles` is not `None`, the shape is
            `(steps, 1 + n_quantiles)`, with the point forecast first.

        """

        pass

    @abstractmethod
    def get_params(self) -> dict:
        """
        Return the adapter's constructor parameters, except the backend
        object loaded by the user (`model`).

        Returns
        -------
        params : dict
            Parameter names mapped to their current values.

        """

        pass

    @abstractmethod
    def set_params(self, **params) -> _AdapterBase:
        """
        Set adapter parameters.

        Parameters
        ----------
        **params :
            Valid keys are the ones returned by `get_params`.

        Returns
        -------
        self : _AdapterBase

        """

        pass
