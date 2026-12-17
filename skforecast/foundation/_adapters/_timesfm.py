################################################################################
#                   skforecast.foundation._adapters._timesfm                   #
#                                                                              #
# This work by skforecast team is licensed under the BSD 3-Clause License.     #
################################################################################

from __future__ import annotations
from typing import Any
import copy
import numpy as np
import pandas as pd

from .._adapter_base import _AdapterBase
from .._utils import (
    _validate_positive_int,
    _validate_model_id_prefix,
    _validate_supported_quantiles,
    _resolve_torch_device,
    _apply_set_params,
    _warn_if_non_commercial,
    _match_quantile_indices,
    get_exog_signature,
)


def _import_timesfm(adapter_cls: type) -> Any:
    """
    Import the `timesfm` package lazily.

    Parameters
    ----------
    adapter_cls : type
        Adapter class, whose name and `backend_package` are used in the raised
        error message.

    Returns
    -------
    timesfm : module
        The imported `timesfm` package.

    """

    try:
        import timesfm
    except ImportError as exc:
        raise ImportError(
            f"timesfm is required for {adapter_cls.__name__}. "
            f'Install it with `pip install "{adapter_cls.backend_package}"`.'
        ) from exc

    return timesfm


class TimesFM25Adapter(_AdapterBase):
    """
    Adapter for Google TimesFM 2.5 foundation models.

    Parameters
    ----------
    model_id : str
        HuggingFace model ID, e.g. `"google/timesfm-2.5-200m-pytorch"`. Must
        start with `"google/timesfm-2.5"`.
    model : object, str, pathlib.Path, default None
        Model already loaded by the user (`TimesFM_2p5_200M_torch`),
        compiled or not. It is not modified: when the adapter needs to
        compile it, it compiles a copy that shares the weights. If `None`,
        the model is loaded lazily on the first `predict` call.
        A `str` or `pathlib.Path` is the location of the weights to load
        lazily instead of those of `model_id`: a local folder or a Hugging
        Face repository (`'owner/name'`).
        **Changed in version 0.28.0:** accepts the location of the weights.
    context_length : int, default 512
        Maximum number of historical observations to use as context. At fit
        time only the last `context_length` observations are stored. At
        predict time, if `context` is longer than `context_length` it
        is trimmed to this length; if it is shorter, all available
        observations are used as-is. Must be a positive integer.
    max_horizon : int, default 512
        Maximum forecast horizon. If `predict` is called with
        `steps > max_horizon`, a `ValueError` is raised. The model is
        compiled lazily for the exact requested `steps` (up to this
        ceiling) to avoid unnecessary decode iterations. Must be a
        positive integer.
    forecast_config_kwargs : dict, default None
        Additional keyword arguments forwarded verbatim to
        `timesfm.ForecastConfig` at compile time. Supported keys:
        `normalize_inputs`, `use_continuous_quantile_head`,
        `force_flip_invariance`, `infer_is_positive`,
        `fix_quantile_crossing`. Do **not** include `max_context` or
        `max_horizon` here, since those are controlled by the corresponding
        adapter parameters.

    Attributes
    ----------
    model_id : str
        HuggingFace model ID.
    context_ : dict
        Stored training series after fitting.
    context_exog_ : dict, None
        Stored historical exogenous variables after fitting. Never used by
        this adapter, since TimesFM 2.5 does not support covariates.
    context_length : int
        Maximum number of historical observations used as context.
    max_horizon : int
        Maximum forecast horizon.
    forecast_config_kwargs : dict
        Additional keyword arguments forwarded to `ForecastConfig`.
    allow_exog : bool
        Whether this adapter accepts exogenous variables. Always `False`.
    supports_past_only_covariates : bool
        Whether historical exog columns without future values are used as
        past-only covariates. Always `False`.
    supports_heterogeneous_covariates : bool
        Whether series with different covariate columns can be forecast in
        the same backend call. Always `True`, since covariates are ignored.
    requires_equal_length_context : bool
        Whether the backend needs every series of a call to have the same
        context length, so that `FoundationModel` left-pads them with NaN.
        `False`: each series is passed with its own length.
    max_series_per_call : int, None
        Maximum number of series sent to the backend in one call. `None`:
        `FoundationModel` sends every series of a group in one call.
    supports_nan_in_series : bool
        Whether the backend accepts NaN values in the series used as
        context. Always `True`.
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
        `"same_call"` for TimesFM 2.5: the backend returns its point
        forecast (the median) together with the quantiles.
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
        `None` for TimesFM 2.5: the weights are downloaded from `model_id`.
    weights_in_hf_cache : bool
        Whether the downloaded weights are stored in the Hugging Face Hub
        cache, under `weights_repo_id`.
    backend_package : str
        Package that provides the backend, as passed to `pip install`.
    default_model_id : str
        Model ID that represents this adapter in `list_adapters` and in the
        tools that need a concrete checkpoint. It is not a default value:
        `FoundationModel` always requires `model_id`.
    model_path_sources : tuple
        Where the backend can load the weights passed in `model` from:
        `"directory"` (a local folder), `"file"` (a local checkpoint file)
        and `"hub"` (a Hugging Face repository).
        `("directory", "hub")` for TimesFM 2.5.
    is_fitted : bool
        Whether the adapter has been fitted.

    Notes
    -----
    TimesFM 2.5 supports only the fixed quantile levels
    `[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]`. Requesting any other
    level raises a `ValueError`. The point forecast is the point output of
    the backend, returned together with the quantiles, and it is the median
    (quantile 0.5).

    Compilation behavior. The model is compiled lazily on the first `predict`
    call, sized for the exact number of `steps` requested (not for
    `max_horizon`, which only acts as an upper bound and validation
    ceiling). When `steps` is constant across calls, as in a typical
    backtesting loop, compilation happens only once, on the first fold. A
    later `predict` that requests more `steps` than any previous call
    triggers a single recompilation for the larger horizon. Changing
    `context_length`, `max_horizon` or `forecast_config_kwargs` with
    `set_params` also recompiles the model on the next `predict`, without
    loading the weights again. To avoid any runtime compilation
    altogether, pass an already-compiled model via the `model` argument.
    The adapter never compiles the model passed in `model`: it compiles a
    copy that shares the weights, so estimators that share the model (such
    as the clones of a `FoundationModel`) do not change each other's
    compilation.

    References
    ----------
    .. [1] https://github.com/google-research/timesfm

    .. [2] https://huggingface.co/google/timesfm-2.5-200m-pytorch

    """

    supported_quantiles: list[float] = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    point_forecast_source: str = "same_call"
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
    backend_package: str = "timesfm[torch]"
    default_model_id: str = "google/timesfm-2.5-200m-pytorch"
    model_path_sources: tuple[str, ...] = ("directory", "hub")

    _model_id_prefix: str = "google/timesfm-2.5"

    # NOTE: Class-level defaults, so that adapters saved with a version
    # without these attributes still have them when they are loaded.
    _recompile_pending: bool = False
    _compiled_model: Any = None

    def __init__(
        self,
        model_id: str,
        *,
        model: Any | None = None,
        context_length: int = 512,
        max_horizon: int = 512,
        forecast_config_kwargs: dict[str, Any] | None = None,
    ) -> None:
        """
        Initialise the adapter.

        Parameters
        ----------
        model_id : str
            HuggingFace model ID, e.g. `"google/timesfm-2.5-200m-pytorch"`.
            Must start with `"google/timesfm-2.5"`.
        model : object, str, pathlib.Path, default None
            Model already loaded by the user (`TimesFM_2p5_200M_torch`),
            compiled or not. It is not modified: when the adapter needs to
            compile it, it compiles a copy that shares the weights. If
            `None`, the model is loaded lazily on the first `predict` call.
            A `str` or `pathlib.Path` is the location of the weights to
            load (see the class docstring).
        context_length : int, default 512
            Maximum number of historical observations to retain as context.
            At `fit` time only the last `context_length` observations of
            `series` are stored. At `predict` time, if `context` is
            longer than `context_length` it is trimmed to this length;
            if it is shorter, all available observations are passed as-is.
            Must be a positive integer.
        max_horizon : int, default 512
            Maximum forecast horizon. If `predict` is called with
            `steps > max_horizon`, a `ValueError` is raised. The model is
            compiled lazily for the exact requested `steps` (up to this
            ceiling) to avoid unnecessary decode iterations. Must be a
            positive integer.
        forecast_config_kwargs : dict, default None
            Additional keyword arguments forwarded verbatim to
            `timesfm.ForecastConfig` at compile time.

        """

        _validate_model_id_prefix(model_id, self._model_id_prefix, type(self).__name__)
        _validate_positive_int("context_length", context_length)
        _validate_positive_int("max_horizon", max_horizon)

        self.model_id               = model_id
        self._set_model(model)
        self.context_               = None
        self.context_exog_          = None
        self.context_length         = context_length
        self.max_horizon            = max_horizon
        self.forecast_config_kwargs = forecast_config_kwargs or {}
        self.is_fitted              = False
        self._recompile_pending     = False
        self._compiled_model        = None

    def __getstate__(self) -> dict:
        """
        Return the state to pickle, without the compiled copy of the model.

        Returns
        -------
        state : dict
            Attributes of the adapter. If the model was compiled by the
            adapter, `_compiled_model` is set to `None` and
            `_recompile_pending` to `True`, so that the model is compiled
            again on the first `predict` after loading.

        Notes
        -----
        The compiled copy holds a decode function defined inside `compile`,
        which cannot be pickled. `_recompile_pending` is set so that, in a
        copy made with `copy.deepcopy` or after loading an adapter pickled on
        its own, a model passed by the user and compiled with other settings
        is not used as it is. A `FoundationModel` is saved without the model
        passed by the user: `set_model` creates the adapter again, which
        starts from the model as it is passed.

        """

        state = self.__dict__.copy()
        if state.get("_compiled_model") is not None:
            state["_compiled_model"] = None
            state["_recompile_pending"] = True

        return state

    def get_params(self) -> dict:
        """
        Return the adapter's constructor parameters.

        Returns
        -------
        params : dict
            Keys: `model_id`, `context_length`, `max_horizon`,
            `forecast_config_kwargs`.

        """

        return {
            'model_id':               self.model_id,
            'context_length':         self.context_length,
            'max_horizon':            self.max_horizon,
            'forecast_config_kwargs': self.forecast_config_kwargs or None,
        }

    def set_params(self, **params) -> TimesFM25Adapter:
        """
        Set adapter parameters. Discards the model when `model_id` changes,
        and marks it for recompilation when a compilation parameter changes.

        Parameters
        ----------
        **params :
            Valid keys: `model_id`, `context_length`, `max_horizon`,
            `forecast_config_kwargs`.

        Returns
        -------
        self : TimesFM25Adapter

        Notes
        -----
        Changing `model_id` discards the cached model, which is reloaded and
        compiled lazily on the next `predict` call. `context_length` and
        `forecast_config_kwargs` are compilation arguments
        (`timesfm.ForecastConfig`) and `max_horizon` only bounds `steps`, so
        changing any of them keeps the loaded weights and recompiles on the
        next `predict` call. This avoids loading the weights again in each
        trial of a hyperparameter search. A model passed through the `model`
        argument is kept and not modified: the adapter compiles its own copy,
        which shares the weights.

        """

        def validate(candidate_params: dict) -> dict:
            if "model_id" in candidate_params:
                _validate_model_id_prefix(
                    candidate_params["model_id"],
                    self._model_id_prefix,
                    type(self).__name__,
                )
            if "context_length" in candidate_params:
                _validate_positive_int(
                    "context_length", candidate_params["context_length"]
                )
            if "max_horizon" in candidate_params:
                _validate_positive_int("max_horizon", candidate_params["max_horizon"])
            if "forecast_config_kwargs" in candidate_params:
                candidate_params["forecast_config_kwargs"] = (
                    candidate_params["forecast_config_kwargs"] or {}
                )
            return candidate_params

        def _reset_model() -> None:
            self._model = None
            self._compiled_model = None

        return _apply_set_params(
            self, params,
            validate=validate,
            resets=(
                ({"model_id"}, _reset_model),
                (
                    {"context_length", "max_horizon", "forecast_config_kwargs"},
                    lambda: setattr(self, "_recompile_pending", True),
                ),
            ),
        )

    def fit(
        self,
        context: dict[str, pd.Series],
        context_exog: dict[str, pd.DataFrame | pd.Series | None] | None,
    ) -> TimesFM25Adapter:
        """
        Store the training series and optional historical exogenous variables.
        No model training occurs since TimesFM is a zero-shot inference model.

        All input normalization and validation is performed upstream by
        `FoundationModel`; this method receives canonical dicts only.

        Parameters
        ----------
        context : dict pandas Series
            Normalized training series, one entry per series.
        context_exog : dict pandas DataFrame, pandas Series, or None
            Per-series historical exogenous variables. `FoundationModel`
            passes `None`, since TimesFM 2.5 does not support covariates.

        Returns
        -------
        self : TimesFM25Adapter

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
        Generate predictions using the TimesFM 2.5 model.

        All input normalization, validation, and context trimming is
        performed upstream by `FoundationModel`; this method receives
        pre-processed dicts only.

        Parameters
        ----------
        steps : int
            Number of steps ahead to forecast.
        context : dict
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
            `(steps, 1)` when `quantiles` is `None` and
            `(steps, 1 + n_quantiles)` otherwise, with the point forecast
            first.

        Notes
        -----
        A `ValueError` is raised if a requested quantile level is not in
        `supported_quantiles` or if `steps` exceeds `max_horizon`.

        """

        quantile_list = _validate_supported_quantiles(
            quantiles, self.supported_quantiles, "TimesFM"
        )

        if steps > self.max_horizon:
            raise ValueError(
                f"`steps` ({steps}) exceeds `max_horizon` ({self.max_horizon})."
            )

        self._load_model()
        model = self._ensure_compiled(steps)

        series_names_in = list(context.keys())
        inputs_list = [
            context[series_name].to_numpy() for series_name in series_names_in
        ]

        point_forecast, quantile_forecast = model.forecast(
            horizon=steps,
            inputs=inputs_list,
        )
        # point_forecast  : (n_series, steps)
        # quantile_forecast: (n_series, steps, 10), idx 0 = mean, 1-9 = q0.1-q0.9

        predictions: dict[str, np.ndarray] = {}
        for i, series_name in enumerate(series_names_in):
            if quantile_list is None:
                # Point forecast: shape (steps, 1)
                predictions[series_name] = np.asarray(point_forecast[i]).reshape(-1, 1)
            else:
                quantile_indices = [round(q * 10) for q in quantile_list]
                qf = np.asarray(quantile_forecast[i])
                # (steps, 1 + n_quantiles): the point forecast comes first
                # (point_forecast_source="same_call")
                predictions[series_name] = np.column_stack(
                    [np.asarray(point_forecast[i]), qf[:, quantile_indices]]
                )

        return predictions

    def _load_model(self) -> None:
        """
        Load (but do not compile) the TimesFM 2.5 model into `self._model`
        if not already set.

        Returns
        -------
        None

        Notes
        -----
        This method is a no-op when `self._model` is already populated
        (either by a prior call or by the `model` constructor argument).
        The model is imported lazily from `timesfm` and loaded via
        `TimesFM_2p5_200M_torch.from_pretrained`. Compilation is deferred to
        `_ensure_compiled`, which is called from `predict` with the actual
        forecast horizon so that the compiled decode graph is sized exactly
        for the requested number of steps rather than the (much larger)
        `max_horizon` ceiling. `timesfm` must be installed. A
        `LicenseWarning` is issued after the import succeeds, immediately
        before the weights are loaded, if `model_id` resolves to weights
        released under a non-commercial license.

        """

        if self._model is not None:
            return

        timesfm = _import_timesfm(type(self))

        _warn_if_non_commercial(self.model_id)

        # Workaround for a compatibility issue between huggingface_hub and
        # timesfm: huggingface_hub's `from_pretrained` passes `proxies` and
        # `resume_download` to `_from_pretrained`, but timesfm's
        # `_from_pretrained` does not declare them as explicit parameters, so
        # they fall into **model_kwargs and are forwarded to __init__, raising
        # a TypeError. A local subclass overrides `_from_pretrained` to absorb
        # those kwargs without modifying any global state.
        class _TimesFMCompat(timesfm.TimesFM_2p5_200M_torch):
            @classmethod
            def _from_pretrained(cls, *, proxies=None, resume_download=None, **kwargs):  # type: ignore[override]
                return super()._from_pretrained(**kwargs)

        self._model = _TimesFMCompat.from_pretrained(self._weights_source())

    def _ensure_compiled(self, steps: int) -> Any:
        """
        Compile the model for the given forecast horizon if not already
        compiled for at least `steps` steps, and return the model to predict
        with.

        Parameters
        ----------
        steps : int
            The forecast horizon that the model must support.

        Returns
        -------
        model : TimesFM_2p5_200M_torch
            The copy compiled by the adapter, if there is one, or else
            `self._model`.

        Notes
        -----
        This is separated from `_load_model` so that compilation uses
        the *actual* number of requested forecast steps rather than
        `max_horizon`. TimesFM's compiled decode always runs
        `forecast_config.max_horizon` autoregressive decode iterations
        regardless of the requested horizon; the true horizon is only used
        to *slice* the output afterwards. When the compiled `max_horizon`
        is large (e.g. the default 512) but `steps` is small (e.g. 12),
        the model performs up to `(max_horizon - 1) // output_patch_len`
        unnecessary extra transformer forward passes per inference call.
        Compiling here with `max_horizon = steps` reduces those wasted
        passes to zero for the typical backtesting case where `steps` is
        constant across folds.

        If the model was already compiled for a horizon `>= steps` (e.g. a
        pre-compiled model passed via the `model` constructor argument), this
        method is a no-op, unless `set_params` changed a compilation
        parameter since the last compilation.

        `compile` stores its configuration and compiled decode function in
        the model object, which other estimators can share (the clones of a
        `FoundationModel` share the model passed by the user). The adapter
        therefore compiles a shallow copy of `self._model`, which shares the
        weights, and keeps it in `self._compiled_model`; later compilations
        reuse that copy, so the previous decode function is released at once.

        """

        model = self._model
        if self._compiled_model is not None:
            model = self._compiled_model
        fc = getattr(model, 'forecast_config', None)
        if not self._recompile_pending and fc is not None and steps <= fc.max_horizon:
            return model

        if self._compiled_model is None:
            self._compiled_model = copy.copy(self._model)

        timesfm = _import_timesfm(type(self))
        self._compiled_model.compile(
            timesfm.ForecastConfig(
                max_context = self.context_length,
                max_horizon = steps,
                **self.forecast_config_kwargs,
            )
        )
        self._recompile_pending = False

        return self._compiled_model


class TimesFM3Adapter(_AdapterBase):
    """
    Adapter for Google TimesFM 3.0 foundation models.

    Parameters
    ----------
    model_id : str
        HuggingFace model ID, e.g. `"google/timesfm-3.0-pytorch"`. Must
        start with `"google/timesfm-3.0"`.
    model : object, str, pathlib.Path, default None
        Pre-loaded `TimesFM3Forecaster` instance. If `None`, the model is
        loaded lazily on the first `predict` call.
        A `str` or `pathlib.Path` is the location of the weights to load
        lazily instead of those of `model_id`: a local folder, a local
        checkpoint file (`.safetensors`, `.pth` or `.pt`, loaded into the
        default architecture) or a Hugging Face repository
        (`'owner/name'`).
        **Changed in version 0.28.0:** accepts the location of the weights.
    context_length : int, default 2048
        Maximum number of historical observations to use as context. At fit
        time only the last `context_length` observations are stored. At
        predict time, if `context` is longer than `context_length` it
        is trimmed to this length; if it is shorter, all available
        observations are used as-is. Must be a positive integer. TimesFM 3.0
        supports context lengths up to roughly 15,360.
    device : str, default 'auto'
        Device placement for the model. `"auto"` selects the best available
        accelerator (CUDA > MPS > CPU). Also accepts explicit values such as
        `"cuda"`, `"mps"`, or `"cpu"`, forwarded to
        `TimesFM3Forecaster.from_pretrained`.
    predict_kwargs : dict, default None
        Additional keyword arguments forwarded verbatim to `predict_batch`
        (e.g. `use_znorm`, `make_positive`, `use_symmetric_averaging`,
        `sort_quantiles`). Cannot include `contexts`, `horizon`,
        `return_quantiles`, `past_only_covariates`,
        `past_future_covariates`, `padding_mode`, or `ts_ids`, which are
        managed internally.

    Attributes
    ----------
    model_id : str
        HuggingFace model ID.
    context_ : dict
        Stored training series after fitting.
    context_exog_ : dict, None
        Stored historical exogenous variables after fitting.
    context_length : int
        Maximum number of historical observations used as context.
    device : str
        Device placement for the model.
    predict_kwargs : dict
        Additional keyword arguments forwarded to `predict_batch`.
    allow_exog : bool
        Whether this adapter accepts exogenous variables. Always `True`.
    supports_past_only_covariates : bool
        Whether historical exog columns without future values are used as
        past-only covariates. Always `True`.
    supports_heterogeneous_covariates : bool
        Whether series with different covariate columns can be forecast in
        the same backend call. Always `False`: `predict_batch` stacks the
        covariate arrays of every series in a call, so `FoundationModel`
        groups the series by covariate signature and calls `predict` once
        per group.
    requires_equal_length_context : bool
        Whether the backend needs every series of a call to have the same
        context length, so that `FoundationModel` left-pads them with NaN.
        `False`: each series is passed with its own length.
    max_series_per_call : int, None
        Maximum number of series sent to the backend in one call. `None`:
        `FoundationModel` sends every series of a group in one call.
    supports_nan_in_series : bool
        Whether the backend accepts NaN values in the series used as
        context. Always `True`.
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
        `"same_call"` for TimesFM 3: the backend returns its point
        forecast (the median) together with the quantiles.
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
        `None` for TimesFM 3.0: the weights are downloaded from `model_id`.
    weights_in_hf_cache : bool
        Whether the downloaded weights are stored in the Hugging Face Hub
        cache, under `weights_repo_id`.
    backend_package : str
        Package that provides the backend, as passed to `pip install`.
    default_model_id : str
        Model ID that represents this adapter in `list_adapters` and in the
        tools that need a concrete checkpoint. It is not a default value:
        `FoundationModel` always requires `model_id`.
    model_path_sources : tuple
        Where the backend can load the weights passed in `model` from:
        `"directory"` (a local folder), `"file"` (a local checkpoint file)
        and `"hub"` (a Hugging Face repository).
        `("directory", "file", "hub")` for TimesFM 3.0.
    is_fitted : bool
        Whether the adapter has been fitted.

    Notes
    -----
    TimesFM 3.0 supports only the fixed quantile levels
    `[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]`. Requesting any other
    level raises a `ValueError`. The point forecast is the median
    (quantile 0.5).

    For each series, columns present in its future `exog` become
    known-future covariates spanning `context + horizon`, built by
    concatenating the matching historical column from `context_exog` with
    the future values; columns present only in its `context_exog` become
    past-only covariates. Every series is forwarded with its own covariate
    columns only: `FoundationModel` batches together the series that share
    the same set of past-only and known-future columns and calls `predict`
    once per group, so the prediction of a series never depends on the
    covariates of the other series in the batch. Covariates must be numeric;
    encode categoricals as numbers before passing them. NaN values inside
    covariates and inside the target series are linearly interpolated by the
    backend, and leading NaNs in the target trim the context and its
    covariates accordingly.

    There is no compile step and no horizon ceiling: context length and
    horizon are handled internally by `predict_batch`.

    The pre-trained weights are released under a non-commercial license, so
    loading them raises a `LicenseWarning`.

    References
    ----------
    .. [1] https://github.com/google-research/timesfm

    .. [2] https://huggingface.co/google/timesfm-3.0-pytorch

    """

    supported_quantiles: list[float] = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    point_forecast_source: str = "same_call"
    allow_exog: bool = True
    supports_past_only_covariates: bool = True
    supports_categorical_covariates: bool = False
    supports_heterogeneous_covariates: bool = False
    requires_equal_length_context: bool = False
    max_series_per_call: int | None = None
    supports_nan_in_series: bool = True
    requires_hf_auth: bool = False
    requires_provider_auth: bool = False
    weights_repo_id: str | None = None
    weights_in_hf_cache: bool = True
    backend_package: str = "timesfm[torch]"
    default_model_id: str = "google/timesfm-3.0-pytorch"
    model_path_sources: tuple[str, ...] = ("directory", "file", "hub")

    _model_id_prefix: str = "google/timesfm-3.0"
    _reserved_predict_kwargs: frozenset[str] = frozenset({
        "contexts", "horizon", "return_quantiles", "past_only_covariates",
        "past_future_covariates", "padding_mode", "ts_ids",
    })

    def __init__(
        self,
        model_id: str,
        *,
        model: Any | None = None,
        context_length: int = 2048,
        device: str = "auto",
        predict_kwargs: dict[str, Any] | None = None,
    ) -> None:
        """
        Initialise the adapter.

        Parameters
        ----------
        model_id : str
            HuggingFace model ID, e.g. `"google/timesfm-3.0-pytorch"`. Must
            start with `"google/timesfm-3.0"`.
        model : object, str, pathlib.Path, default None
            Pre-loaded `TimesFM3Forecaster` instance. If `None`, the model
            is loaded lazily on the first `predict` call.
            A `str` or `pathlib.Path` is the location of the weights to
            load (see the class docstring).
        context_length : int, default 2048
            Maximum number of historical observations to retain as context.
            At `fit` time only the last `context_length` observations of
            `series` are stored. At `predict` time, if `context` is
            longer than `context_length` it is trimmed to this length;
            if it is shorter, all available observations are passed as-is.
            Must be a positive integer.
        device : str, default 'auto'
            Device placement for the model. `"auto"` selects the best
            available accelerator (CUDA > MPS > CPU).
        predict_kwargs : dict, default None
            Additional keyword arguments forwarded verbatim to
            `predict_batch`.

        """

        _validate_model_id_prefix(model_id, self._model_id_prefix, type(self).__name__)
        _validate_positive_int("context_length", context_length)
        predict_kwargs = predict_kwargs or {}
        self._validate_predict_kwargs(predict_kwargs)

        self.model_id       = model_id
        self._set_model(model)
        self.context_       = None
        self.context_exog_  = None
        self.context_length = context_length
        self.device         = device
        self.predict_kwargs = predict_kwargs
        self.is_fitted      = False

    @classmethod
    def _validate_predict_kwargs(cls, predict_kwargs: dict[str, Any]) -> None:
        """
        Reject `predict_kwargs` keys that the adapter manages itself.

        Parameters
        ----------
        predict_kwargs : dict
            Candidate `predict_kwargs` value.

        Returns
        -------
        None

        Notes
        -----
        A `ValueError` naming the offending keys is raised if any key in
        `_reserved_predict_kwargs` is present. `contexts`, `horizon`,
        `return_quantiles`, `past_only_covariates`, `past_future_covariates`
        and `padding_mode` are built internally from `context`,
        `context_exog`, `exog`, `steps`, and `quantiles`, so passing them
        explicitly would collide with the internal `predict_batch` call.
        `ts_ids` is reserved because the adapter maps the `predict_batch`
        output back to the series by position.

        """

        reserved = cls._reserved_predict_kwargs & set(predict_kwargs)
        if reserved:
            raise ValueError(
                f"`predict_kwargs` cannot include {sorted(reserved)}. These "
                f"arguments are managed internally by {cls.__name__}."
            )

    def get_params(self) -> dict:
        """
        Return the adapter's constructor parameters.

        Returns
        -------
        params : dict
            Keys: `model_id`, `context_length`, `device`, `predict_kwargs`.

        """

        return {
            'model_id':       self.model_id,
            'context_length': self.context_length,
            'device':         self.device,
            'predict_kwargs': self.predict_kwargs or None,
        }

    def set_params(self, **params) -> TimesFM3Adapter:
        """
        Set adapter parameters. Resets the model when parameters that affect
        loading change.

        Parameters
        ----------
        **params :
            Valid keys: `model_id`, `context_length`, `device`,
            `predict_kwargs`.

        Returns
        -------
        self : TimesFM3Adapter

        Notes
        -----
        Only `model_id` and `device` affect the loaded model, so only those
        discard the cached model. `context_length` and `predict_kwargs` are
        applied at predict time and never trigger a reload.

        """

        def validate(candidate_params: dict) -> dict:
            if "model_id" in candidate_params:
                _validate_model_id_prefix(
                    candidate_params["model_id"],
                    self._model_id_prefix,
                    type(self).__name__,
                )
            if "context_length" in candidate_params:
                _validate_positive_int(
                    "context_length", candidate_params["context_length"]
                )
            if "predict_kwargs" in candidate_params:
                candidate_params["predict_kwargs"] = (
                    candidate_params["predict_kwargs"] or {}
                )
                self._validate_predict_kwargs(candidate_params["predict_kwargs"])
            return candidate_params

        return _apply_set_params(
            self, params,
            validate=validate,
            resets=(
                ({"model_id", "device"}, lambda: setattr(self, "_model", None)),
            ),
        )

    def fit(
        self,
        context: dict[str, pd.Series],
        context_exog: dict[str, pd.DataFrame | pd.Series | None] | None,
    ) -> TimesFM3Adapter:
        """
        Store the training series and optional historical exogenous variables.
        No model training occurs since TimesFM is a zero-shot inference model.

        All input normalization and validation is performed upstream by
        `FoundationModel`; this method receives canonical dicts only.

        Parameters
        ----------
        context : dict pandas Series
            Normalized training series, one entry per series.
        context_exog : dict pandas DataFrame, pandas Series, or None
            Per-series historical exogenous variables (past covariates).

        Returns
        -------
        self : TimesFM3Adapter

        """

        return super().fit(context=context, context_exog=context_exog)

    def predict(
        self,
        steps: int,
        context: dict[str, pd.Series],
        context_exog: dict[str, pd.DataFrame | pd.Series | None] | None,
        exog: dict[str, pd.DataFrame | pd.Series | None] | None,
        quantiles: list[float] | tuple[float, ...] | None,
    ) -> dict[str, np.ndarray]:
        """
        Generate predictions using the TimesFM 3.0 model.

        All input normalization, validation, and context trimming is
        performed upstream by `FoundationModel`; this method receives
        pre-processed dicts only.

        Parameters
        ----------
        steps : int
            Number of steps ahead to forecast.
        context : dict
            Per-series context windows (already trimmed to
            `context_length`).
        context_exog : dict, None
            Per-series historical exogenous variables (already trimmed).
            For each series, columns not also present in its `exog` are
            forwarded as past-only covariates.
        exog : dict, None
            Per-series future exogenous variables for the forecast
            horizon. Each column is forwarded as a known-future covariate
            of that series, concatenated with its historical values.
        quantiles : list of float or None
            Quantile levels. Must be a subset of `supported_quantiles`.

        Returns
        -------
        predictions : dict
            Keys are series names, in the same order as `context`. Each
            value is a 2-D array of shape `(steps, 1)` when `quantiles` is
            `None` and `(steps, 1 + n_quantiles)` otherwise, with the point
            forecast first.

        Notes
        -----
        A `ValueError` is raised if a requested quantile level is not in
        `supported_quantiles`. There is no horizon ceiling.

        `predict_batch` requires all series in one call to share the same
        covariate layout. `FoundationModel` guarantees it by grouping the
        series by covariate signature (`get_exog_signature`) and calling
        `predict` once per group, so the signature of the first series sets
        the column order for the whole batch. Series of different lengths
        are accepted: `predict_batch` left-pads every series and its
        covariates to the batch context length.

        With covariates present, `padding_mode="edge"` is passed to
        `predict_batch` (the default chosen here); with no covariates,
        `padding_mode="none"` is used. `predict_batch` internally rounds the
        horizon up to a multiple of the output patch length. `"edge"` repeats
        the last known-future covariate value up to that rounded length, so
        those extra positions enter the final patch unmasked, whereas
        `"none"` leaves them masked. Both modes return `steps` rows for any
        `steps` ("edge" is not required); `"edge"` matches the default used by
        TimesFM's own `predict()` and can shift the last patch's predictions
        relative to `"none"`. The point forecast (`quantiles is None`) is the
        model's median quantile.

        """

        quantile_list = _validate_supported_quantiles(
            quantiles, self.supported_quantiles, "TimesFM"
        )

        self._load_model()

        names = list(context.keys())

        # Every series in a call shares the same covariate columns
        # (`FoundationModel` groups them by covariate signature), so the
        # signature of the first series sets the column order for the batch.
        past_only_cols, fut_cols = get_exog_signature(
            context_exog = context_exog.get(names[0]) if context_exog is not None else None,
            exog         = exog.get(names[0]) if exog is not None else None,
        )
        has_covariates = bool(past_only_cols) or bool(fut_cols)
        contexts = [context[series_name].to_numpy() for series_name in names]

        past_only_list: list[np.ndarray | None] = []
        past_future_list: list[np.ndarray | None] = []
        for series_name in names:
            past_only, past_future = self._build_covariates(
                context_exog   = (
                    context_exog.get(series_name) if context_exog is not None else None
                ),
                exog           = exog.get(series_name) if exog is not None else None,
                past_only_cols = past_only_cols,
                fut_cols       = fut_cols,
            )
            past_only_list.append(past_only)
            past_future_list.append(past_future)

        results = self._model.predict_batch(
            contexts               = contexts,
            horizon                = steps,
            past_only_covariates   = past_only_list if has_covariates else None,
            past_future_covariates = past_future_list if has_covariates else None,
            return_quantiles       = quantile_list is not None,
            padding_mode           = "edge" if has_covariates else "none",
            **self.predict_kwargs,
        )
        outs = dict(zip(names, results))

        if quantile_list is not None:
            quantile_indices = _match_quantile_indices(
                list(self._model.config.quantiles), quantile_list
            )

        predictions: dict[str, np.ndarray] = {}
        for series_name in names:
            out = outs[series_name]
            if quantile_list is None:
                predictions[series_name] = np.asarray(out.forecast).reshape(-1, 1)
            else:
                # The point forecast comes first (point_forecast_source="same_call")
                predictions[series_name] = np.column_stack(
                    [
                        np.asarray(out.forecast),
                        np.asarray(out.quantiles)[:, quantile_indices],
                    ]
                )

        return predictions

    @staticmethod
    def _to_covariate_array(col_data: Any) -> np.ndarray:
        """
        Convert a covariate column to a `float32` numpy array.

        Parameters
        ----------
        col_data : array-like
            A single covariate column (e.g. a pandas Series or 1-D array).

        Returns
        -------
        col_array : numpy ndarray
            A 1-D `float32` numpy array.

        Notes
        -----
        Only numeric or boolean columns are accepted; a `ValueError` naming
        the offending column is raised otherwise. `predict_batch` casts
        covariates to `float32` internally and has no native categorical
        support, unlike Chronos. Encode categorical covariates as numeric
        values before passing them.

        """

        if isinstance(col_data, pd.Series):
            if pd.api.types.is_numeric_dtype(col_data) or pd.api.types.is_bool_dtype(col_data):
                return col_data.to_numpy(dtype=np.float32, na_value=np.nan)
            raise ValueError(
                f"TimesFM3Adapter supports only numeric covariates. Column "
                f"{col_data.name!r} has dtype {col_data.dtype}. Encode "
                f"categorical covariates as numeric values before passing them."
            )

        arr = np.asarray(col_data)
        if arr.dtype.kind in ("i", "u", "f", "b"):  # integer, unsigned int, float, bool
            return arr.astype(np.float32)

        raise ValueError(
            f"TimesFM3Adapter supports only numeric covariates. Got array of "
            f"dtype {arr.dtype}. Encode categorical covariates as numeric "
            f"values before passing them."
        )

    @classmethod
    def _build_covariates(
        cls,
        context_exog: pd.DataFrame | pd.Series | None,
        exog: pd.DataFrame | pd.Series | None,
        past_only_cols: tuple,
        fut_cols: tuple,
    ) -> tuple[np.ndarray | None, np.ndarray | None]:
        """
        Build the past-only and known-future covariate arrays for one
        series from its own exogenous variables.

        Parameters
        ----------
        context_exog : pandas DataFrame, pandas Series, default None
            Historical exogenous variables aligned to the context for this
            series. Must contain every column in `past_only_cols` and
            `fut_cols`.
        exog : pandas DataFrame, pandas Series, default None
            Future-known exogenous variables covering the forecast horizon
            for this series. Must contain every column in `fut_cols`.
        past_only_cols : tuple
            Past-only covariate columns of this series, as returned by
            `get_exog_signature`.
        fut_cols : tuple
            Known-future covariate columns of this series, as returned by
            `get_exog_signature`.

        Returns
        -------
        past_only : numpy ndarray, None
            Array of shape `(len(past_only_cols), context_len)`, or `None`
            if `past_only_cols` is empty.
        past_future : numpy ndarray, None
            Array of shape `(len(fut_cols), context_len + steps)`, one row
            per column with the historical values followed by the future
            values, or `None` if `fut_cols` is empty.

        Notes
        -----
        No placeholder values are ever generated: every row comes from the
        series' own data. TimesFM 3.0's `predict_batch` linearly interpolates
        NaN values inside covariates, so any NaN present in the user's exog
        is filled by the backend, not by skforecast.

        """

        ctx_df = (
            context_exog.to_frame()
            if isinstance(context_exog, pd.Series)
            else context_exog
        )
        fut_df = (
            exog.to_frame()
            if isinstance(exog, pd.Series)
            else exog
        )

        past_only = (
            np.stack([cls._to_covariate_array(ctx_df[col]) for col in past_only_cols])
            if past_only_cols
            else None
        )
        past_future = (
            np.stack([
                np.concatenate([
                    cls._to_covariate_array(ctx_df[col]),
                    cls._to_covariate_array(fut_df[col]),
                ])
                for col in fut_cols
            ])
            if fut_cols
            else None
        )

        return past_only, past_future

    def _load_model(self) -> None:
        """
        Load the TimesFM 3.0 model into `self._model` if not already set.

        Returns
        -------
        None

        Notes
        -----
        This method is a no-op when `self._model` is already populated
        (either by a prior call or by the `model` constructor argument).
        The model is imported lazily from `timesfm` and loaded via
        `TimesFM3Forecaster.from_pretrained`, resolving `self.device` to a
        concrete device name first. There is no separate compile step:
        context length and horizon are handled internally by
        `predict_batch`. If the installed `timesfm` package predates 3.0
        and does not provide `TimesFM3Forecaster`, an `ImportError` prompts
        the user to upgrade. A `LicenseWarning` is issued only after both
        checks succeed, immediately before the weights are loaded.

        """

        if self._model is not None:
            return

        timesfm = _import_timesfm(type(self))

        if not hasattr(timesfm, "TimesFM3Forecaster"):
            from importlib.metadata import PackageNotFoundError, version

            try:
                installed = version("timesfm")
            except PackageNotFoundError:
                installed = None

            try:
                major = int(installed.split(".")[0]) if installed else 0
            except ValueError:
                major = 0

            if major < 3:
                raise ImportError(
                    f"TimesFM 3.0 requires `timesfm>=3.0`, but timesfm "
                    f"{installed} is installed and does not provide "
                    f"`TimesFM3Forecaster`. Upgrade with "
                    f'`pip install -U "{self.backend_package}"`.'
                )

            # timesfm>=3 is installed but TimesFM3Forecaster is missing. The
            # usual cause is that torch (an optional extra) is absent, so
            # `timesfm/__init__.py` silently skipped importing its 3.0 backend.
            # Surface the real ImportError instead of a misleading "upgrade".
            try:
                import timesfm3  # noqa: F401
            except ImportError as exc:
                raise ImportError(
                    f"TimesFM 3.0 is installed (timesfm {installed}) but its "
                    f"backend could not be imported ({exc}). This usually means "
                    f"torch is missing. Install it with "
                    f'`pip install "{self.backend_package}"`.'
                ) from exc

            raise ImportError(
                f"TimesFM 3.0 is installed (timesfm {installed}) but does not "
                f"provide `TimesFM3Forecaster`. Reinstall with "
                f'`pip install -U "{self.backend_package}"`.'
            )

        _warn_if_non_commercial(self.model_id)

        self._model = timesfm.TimesFM3Forecaster.from_pretrained(
            self._weights_source(),
            device=_resolve_torch_device(self.device),
        )
