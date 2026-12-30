################################################################################
#                   skforecast.foundation._adapters._moirai                    #
#                                                                              #
# This work by skforecast team is licensed under the BSD 3-Clause License.     #
################################################################################

from __future__ import annotations
from typing import Any
import warnings
import numpy as np
import pandas as pd

from ...utils import _find_stack_level
from .._adapter_base import _AdapterBase
from .._utils import (
    _validate_positive_int,
    _validate_supported_quantiles,
    _resolve_torch_device,
    _apply_set_params,
    _warn_if_non_commercial,
)


class MoiraiAdapter(_AdapterBase):
    """
    Adapter for Salesforce Moirai foundation models.

    Parameters
    ----------
    model_id : str
        HuggingFace model ID, e.g. `"Salesforce/moirai-2.0-R-small"`.
        Must be a `Salesforce/moirai-2.0-R-{small,base,large}` variant.
    model : Moirai2Module, str, pathlib.Path, default None
        `Moirai2Module` already loaded by the user, for example a fine-tuned
        model. If `None`, the module is loaded lazily on the first call to
        `predict`.
        A `str` or `pathlib.Path` is the location of the weights to load
        lazily instead of those of `model_id`: a local folder or a Hugging
        Face repository (`'owner/name'`).
        **Changed in version 0.28.0:** renamed from `module`, and accepts
        the location of the weights.
    context_length : int, default 2048
        Maximum number of historical observations to use as context. At fit
        time only the last `context_length` observations are stored. At
        predict time, if `context` is longer than `context_length`
        it is trimmed to this length; if it is shorter, all available
        observations are used as-is. Must be a positive integer.
    device : str, default 'auto'
        Device placement for the model. `"auto"` selects CUDA when it is
        available, otherwise CPU. Also accepts explicit values such as
        `"cuda"` or `"cpu"`. MPS is not supported by Moirai (the uni2ts
        library uses float64 operations internally): `"mps"` (also with an
        index, or selected by `"auto"` on Apple Silicon without CUDA) falls
        back to CPU with a warning.
    module : Moirai2Module, default None
        **Deprecated** since version 0.28.0, alias of `model`. It will be
        removed in version 0.30.0.

    Attributes
    ----------
    model_id : str
        HuggingFace model ID.
    context_ : dict
        Stored training series after fitting.
    context_exog_ : dict
        Not used, present here for API consistency by convention.
    context_length : int
        Maximum number of historical observations used as context.
    device : str
        Device placement for the model.
    _forecast_obj : object
        Internal Moirai forecast object, populated at the first call to
        `predict`.
    supports_heterogeneous_covariates : bool
        Whether series with different covariate columns can be forecast in
        the same backend call. `True`, since covariates are ignored.
    requires_equal_length_context : bool
        Whether the backend needs every series of a call to have the same
        context length, so that `FoundationModel` left-pads them with NaN.
        `False`: each series is passed with its own length.
    max_series_per_call : int, None
        Maximum number of series sent to the backend in one call. `None`:
        `FoundationModel` sends every series of a group in one call.
    supports_nan_in_series : bool
        Whether the backend accepts NaN values in the series used as
        context.
    supports_categorical_covariates : bool
        Whether the backend supports non-numeric covariates natively, so
        they do not have to be encoded as numbers. `False` also when the
        adapter forwards them unchanged but skforecast does not verify how
        the backend handles them.
    supported_quantiles : list, None
        Quantile levels accepted by the backend. `None` means any level in
        `(0, 1)`.
    point_forecast_source : str
        How `FoundationModel` obtains the point forecast of `predict` in a
        call that also asks for quantiles.
        `"median_quantile"` for Moirai: the point forecast is the 0.5 quantile.
    requires_hf_auth : bool
        Whether the checkpoints served by this adapter are gated on the
        Hugging Face Hub, so an authenticated account that has accepted the
        model license is needed. Declared per adapter, not per checkpoint.
    requires_provider_auth : bool
        Whether the model provider requires its own account or license
        acceptance, outside the Hugging Face Hub, before the weights can be
        used.
    weights_repo_id : str, None
        Hugging Face repository the backend downloads the weights from when
        it is not `model_id`. `None` means the repository is `model_id`.
        `None` for Moirai: the weights are downloaded from `model_id`.
    weights_in_hf_cache : bool
        Whether the downloaded weights are stored in the Hugging Face Hub
        cache, under `weights_repo_id`.
    backend_package : str
        Package that provides the backend, as passed to `pip install`.
    representative_model_id : str
        Model ID that represents this adapter in `list_adapters` and in the
        tools that need a concrete checkpoint. It is not a default value:
        `FoundationModel` always requires `model_id`.
    model_path_sources : tuple
        Where the backend can load the weights passed in `model` from:
        `"directory"` (a local folder), `"file"` (a local checkpoint file)
        and `"hub"` (a Hugging Face repository).
        `("directory", "hub")` for Moirai 2.0.
    is_fitted : bool
        Whether the adapter has been fitted.

    Notes
    -----
    Moirai supports only the fixed quantile levels
    `[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]`. Requesting any
    other level raises a `ValueError`.

    Covariate support via the high-level `Moirai2Forecast.predict()` API
    is not functional: the padding/truncation loop inside `predict()`
    clips every list-valued field (including `feat_dynamic_real`) to
    `context_length`, discarding the future portion that future
    covariates require. Passing `exog` or `context_exog` issues an
    `IgnoredArgumentWarning` and the values are discarded.

    `uni2ts` declares `numpy~=1.26.0` and `scipy~=1.11.3`, older than the
    versions skforecast requires, but it works with numpy 2. Install it with
    `pip install uni2ts "pandas>=2.3"` and then restore numpy and scipy with
    `pip install "numpy>=2" "scipy>=1.13"` (pip reports a conflict with the
    pins of `uni2ts`, which can be ignored), or with uv in a single command,
    `uv pip install skforecast uni2ts --override overrides.txt`, with
    `numpy>=2` and `scipy>=1.13` in `overrides.txt`.

    References
    ----------
    .. [1] https://github.com/SalesforceAIResearch/uni2ts

    .. [2] https://huggingface.co/Salesforce/moirai-2.0-R-small

    """

    supported_quantiles: list[float] = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    point_forecast_source: str = "median_quantile"
    allow_exog: bool = False
    supports_past_only_covariates: bool = False
    supports_categorical_covariates: bool = False
    supports_heterogeneous_covariates: bool = True
    requires_equal_length_context: bool = False
    max_series_per_call: int | None = None
    supports_nan_in_series: bool = True
    requires_hf_auth: bool = False
    requires_provider_auth: bool = False
    weights_repo_id: str | None = None
    weights_in_hf_cache: bool = True
    backend_package: str = "uni2ts"
    representative_model_id: str = "Salesforce/moirai-2.0-R-small"
    model_path_sources: tuple[str, ...] = ("directory", "hub")

    def __init__(
        self,
        model_id: str,
        *,
        model: Any | None = None,
        context_length: int = 2048,
        device: str = "auto",
        module: Any | None = None,
    ) -> None:
        """
        Initialise the adapter.

        Parameters
        ----------
        model_id : str
            HuggingFace model ID, e.g. `"Salesforce/moirai-2.0-R-small"`.
        model : Moirai2Module, str, pathlib.Path, default None
            `Moirai2Module` already loaded by the user. If `None`, the
            module is loaded lazily on the first call to `predict`.
            A `str` or `pathlib.Path` is the location of the weights to
            load (see the class docstring).
        context_length : int, default 2048
            Maximum number of historical observations to retain as context.
            At `fit` time only the last `context_length` observations of
            `series` are stored. At `predict` time, if `context`
            is longer than `context_length` it is trimmed to this length;
            if it is shorter, all available observations are passed as-is.
            Must be a positive integer.
        device : str, default 'auto'
            Device placement for the model. `"auto"` selects CUDA when it
            is available, otherwise CPU. Also accepts explicit values such
            as `"cuda"` or `"cpu"`. MPS is not supported by Moirai (the
            uni2ts library uses float64 operations internally): `"mps"`
            (also with an index, or selected by `"auto"` on Apple Silicon
            without CUDA) falls back to CPU with a warning.
        module : Moirai2Module, default None
            **Deprecated** since version 0.28.0, alias of `model`. It will be
            removed in version 0.30.0.

        """

        # TODO: Remove in version 0.30.0 together with the `module` argument.
        if module is not None:
            if model is not None:
                raise ValueError(
                    "Pass the loaded module in `model` only: `module` is a "
                    "deprecated alias of `model`."
                )
            warnings.warn(
                "`module` is deprecated since version 0.28.0 and will be "
                "removed in version 0.30.0. Use `model` instead.",
                FutureWarning,
                stacklevel=_find_stack_level(),
            )
            model = module

        _validate_positive_int("context_length", context_length)

        self.model_id       = model_id
        self._set_model(model)
        self.context_       = None
        self.context_exog_  = None
        self.context_length = context_length
        self.device         = device
        self._forecast_obj  = None
        self.is_fitted      = False

    def __getstate__(self) -> dict:
        """
        Return the state to pickle, without the inference wrapper.

        Returns
        -------
        state : dict
            Attributes of the adapter, with `_forecast_obj` set to `None`.
            The wrapper holds the module and is built again on the first
            `predict` after loading.

        """

        state = self.__dict__.copy()
        state["_forecast_obj"] = None

        return state

    def __setstate__(self, state: dict) -> None:
        """
        Restore the adapter from a pickled state.

        Parameters
        ----------
        state : dict
            Attributes of the pickled adapter.

        Returns
        -------
        None

        Notes
        -----
        Adapters saved with versions before 0.28.0 store the module in
        `_module`; it is moved to `_model`.

        """

        # TODO: Remove in version 0.30.0.
        if "_module" in state:
            state["_model"] = state.pop("_module")
        self.__dict__.update(state)

    def get_params(self) -> dict:
        """
        Return the adapter's constructor parameters.

        Returns
        -------
        params : dict
            Keys: `model_id`, `context_length`, `device`.
        """
        return {
            'model_id':       self.model_id,
            'context_length': self.context_length,
            'device':         self.device,
        }

    def set_params(self, **params) -> MoiraiAdapter:
        """
        Set adapter parameters. Resets the module and forecast object when
        `model_id` or `device` changes, and only the forecast object when
        `context_length` changes, so the weights are not loaded again.

        Parameters
        ----------
        **params :
            Valid keys: `model_id`, `context_length`, `device`.

        Returns
        -------
        self : MoiraiAdapter

        """

        def validate(candidate_params: dict) -> dict:
            if "context_length" in candidate_params:
                _validate_positive_int(
                    "context_length", candidate_params["context_length"]
                )
            return candidate_params

        def _reset_module() -> None:
            self._model = None
            self._forecast_obj = None

        # NOTE: `device` also discards the module, since the wrapper moves
        # it to the device in place and it can be shared with other
        # estimators (the clones share the module passed by the user).
        return _apply_set_params(
            self, params,
            validate=validate,
            resets=(
                ({"model_id", "device"}, _reset_module),
                ({"context_length"}, lambda: setattr(self, "_forecast_obj", None)),
            ),
        )

    def fit(
        self,
        context: dict[str, pd.Series],
        context_exog: dict[str, pd.DataFrame | pd.Series | None] | None,
    ) -> MoiraiAdapter:
        """
        Store the training series and optional historical exogenous variables.
        No model training occurs since Moirai is a zero-shot inference model.

        All input normalization and validation is performed upstream by
        `FoundationModel`; this method receives canonical dicts only.

        Parameters
        ----------
        context : dict pandas Series
            Normalized training series, one entry per series.
        context_exog : dict pandas DataFrame, pandas Series, or None
            Per-series historical exogenous variables. `FoundationModel`
            passes `None`, since Moirai does not support covariates.

        Returns
        -------
        self : MoiraiAdapter

        """

        return super().fit(context=context, context_exog=context_exog)

    def predict(
        self,
        steps: int,
        context: dict[str, pd.Series],
        context_exog: Any,
        exog: Any,
        quantiles: list[float] | tuple[float, ...] | None,
    ) -> dict[str, np.ndarray]:
        """
        Generate predictions using Moirai.

        All input normalization, validation, and context trimming is
        performed upstream by `FoundationModel`; this method receives
        pre-processed dicts only.

        Parameters
        ----------
        steps : int
            Number of steps ahead to forecast.
        context : dict pandas Series
            Per-series context windows (already trimmed to
            `context_length`).
        context_exog : Any
            Not used, present here for API consistency by convention.
        exog : Any
            Not used, present here for API consistency by convention.
        quantiles : list of float or None
            Quantile levels. Must be a subset of `supported_quantiles`.

        Returns
        -------
        predictions : dict
            Keys are series names. Each value is a 2-D array of shape
            `(steps, n_quantiles)`.

        Notes
        -----
        A `ValueError` is raised if a requested quantile level is not in
        `supported_quantiles`.

        """

        quantile_list = _validate_supported_quantiles(
            quantiles, self.supported_quantiles, "Moirai"
        )

        quantile_levels = quantile_list if quantile_list is not None else [0.5]
        quantile_indices = [
            next(
                i for i, supported_quantile in enumerate(self.supported_quantiles)
                if abs(q - supported_quantile) < 1e-9
            )
            for q in quantile_levels
        ]

        series_names_in = list(context.keys())
        inputs_list = [
            context[series_name].to_numpy(dtype=np.float32, na_value=np.nan).reshape(-1, 1)
            for series_name in series_names_in
        ]

        raw = self._run_inference(inputs_list, steps)

        predictions: dict[str, np.ndarray] = {}
        for i, series_name in enumerate(series_names_in):
            # (steps, n_quantiles)
            predictions[series_name] = raw[i][quantile_indices, :].T

        return predictions

    def _load_module(self) -> None:
        """
        Load the `Moirai2Module` into `self._model` if not already set.

        Returns
        -------
        None

        Notes
        -----
        The module is imported lazily from `uni2ts` and instantiated via
        `Moirai2Module.from_pretrained`, then set to evaluation mode.
        This method is a no-op when `self._model` is already populated. A
        `LicenseWarning` is issued after the import succeeds, immediately
        before the weights are loaded. `uni2ts` must be installed; an
        `ImportError` is raised otherwise.
        """

        if self._model is not None:
            return
        try:
            from uni2ts.model.moirai2 import Moirai2Module
        except ImportError as exc:
            raise ImportError(
                f"{self.backend_package} is required for MoiraiAdapter. "
                f"Install it with `pip install {self.backend_package} "
                f'"pandas>=2.3"` and then run `pip install "numpy>=2" '
                f'"scipy>=1.13"`: {self.backend_package} downgrades numpy '
                f"and scipy below the versions skforecast requires, but "
                f"works with the newer ones."
            ) from exc
        _warn_if_non_commercial(self.model_id)
        self._model = Moirai2Module.from_pretrained(self._weights_source())
        self._model.eval()

    def _ensure_forecast_obj(self) -> None:
        """
        Build the `Moirai2Forecast` inference wrapper if not already set.

        Returns
        -------
        None

        Notes
        -----
        Calls `_load_module`, which requires `uni2ts`, then wraps `self._model` in a
        `Moirai2Forecast` with `prediction_length=1` (overridden
        per-call via `hparams_context`), sets it to evaluation mode,
        and moves it to the device specified by `self.device`.
        This method is a no-op when `self._forecast_obj` is already
        populated.
        """

        if self._forecast_obj is not None:
            return
        
        self._load_module()
        from uni2ts.model.moirai2 import Moirai2Forecast

        self._forecast_obj = Moirai2Forecast(
            module                     = self._model,
            prediction_length          = 1,
            context_length             = self.context_length,
            target_dim                 = 1,
            feat_dynamic_real_dim      = 0,
            past_feat_dynamic_real_dim = 0,
        ).eval()

        resolved_device = _resolve_torch_device(
            self.device,
            mps_fallback_message = (
                "MPS device is not supported by Moirai because the uni2ts "
                "library uses float64 operations internally. Falling back "
                "to CPU."
            ),
            stacklevel           = 7,
        )
        self._forecast_obj.to(resolved_device)

    def _run_inference(
        self,
        inputs_list: list[np.ndarray],
        steps: int,
    ) -> np.ndarray:
        """
        Run batched inference with `Moirai2Forecast`.

        Parameters
        ----------
        inputs_list : list of numpy ndarray
            List of 2-D arrays with shape `(T, 1)`, one per series.
            Each array holds `float32` values.
        steps : int
            Forecast horizon.

        Returns
        -------
        raw : numpy ndarray
            Array of shape `(n_series, 9, steps)` containing quantile
            forecasts for the 9 fixed levels in `supported_quantiles`
            order.
        
        """

        self._ensure_forecast_obj()
        with self._forecast_obj.hparams_context(prediction_length=steps):
            raw = self._forecast_obj.predict(inputs_list)
        
        return raw
