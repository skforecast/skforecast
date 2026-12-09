################################################################################
#                         Foundation Model Adapters                            #
#                                                                              #
# This work by skforecast team is licensed under the BSD 3-Clause License.     #
################################################################################
# Each adapter imports its own backend library lazily (i.e. inside the method
# that first needs it) rather than at module level. This means that only the
# library required by the adapter you actually use needs to be installed, other
# foundation-model backends remain optional.

from __future__ import annotations
from typing import Any
import contextlib
import io
import re
import numpy as np
import pandas as pd
import warnings

from ..exceptions import FeatureOutOfRangeWarning
from ..utils import expand_index
from ._adapter_base import _AdapterBase
from ._utils import (
    _validate_positive_int,
    _validate_model_id_prefix,
    _validate_supported_quantiles,
    _tensor_to_numpy,
    _apply_set_params,
    _warn_if_non_commercial,
    _match_quantile_indices,
    get_exog_signature,
)


def _resolve_torch_device(
    device: str,
    mps_fallback_message: str | None = None,
    stacklevel: int = 2,
) -> str:
    """
    Resolve a device string to a concrete PyTorch device name.

    If `device` is `"auto"`, the best available accelerator is selected
    in priority order: CUDA > MPS (Apple Silicon) > CPU.

    Parameters
    ----------
    device : str
        Device string. Use `"auto"` for automatic selection, or an
        explicit name such as `"cuda"`, `"mps"`, or `"cpu"`.
    mps_fallback_message : str, default None
        For backends that do not run on MPS. If given and the resolved
        device is MPS (`"auto"` on Apple Silicon without CUDA, or an
        explicit `"mps"` or `"mps:<index>"`), this message is issued as a
        `UserWarning` and `"cpu"` is returned. If `None`, MPS is allowed.
    stacklevel : int, default 2
        `stacklevel` of the warning, so that it points to the user's call.

    Returns
    -------
    device : str
        Resolved device name.

    """

    if device == "auto":
        import torch

        if torch.cuda.is_available():
            device = "cuda"
        elif torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"

    if mps_fallback_message is not None and device.startswith("mps"):
        warnings.warn(mps_fallback_message, stacklevel=stacklevel)
        device = "cpu"

    return device


class ChronosAdapter(_AdapterBase):
    """
    Adapter for Amazon Chronos-2 foundation models.

    Parameters
    ----------
    model_id : str
        HuggingFace model ID, e.g. "autogluon/chronos-2-small".
    pipeline : BaseChronosPipeline, default None
        Pre-loaded pipeline instance. If `None`, the pipeline is loaded
        lazily on the first call to `predict`.
    context_length : int, default 8192
        Maximum number of historical observations to use as context. At fit
        time only the last `context_length` observations are stored. At
        predict time, if `context` is longer than `context_length` it is
        trimmed to this length; if it is shorter, all available observations
        are used as-is. Defaults to 8192, which matches the maximum context
        window of Chronos. Must be a positive integer.
    predict_kwargs : dict, default None
        Additional keyword arguments forwarded to the pipeline's
        `predict_quantiles` method.
    device_map : str, default 'auto'
        Device placement for the model. `"auto"` selects the best
        available accelerator (CUDA > MPS > CPU). Also accepts explicit
        values such as `"cuda"`, `"mps"`, or `"cpu"`, forwarded to
        `BaseChronosPipeline.from_pretrained`.
    torch_dtype : object, default None
        Torch dtype forwarded to `BaseChronosPipeline.from_pretrained`.
    cross_learning : bool, default False
        If `True`, Chronos shares information across the series that are
        forecast in the same batch when predicting in multi-series mode.
        Forwarded directly to `predict_quantiles`. Ignored in single-series
        mode. `FoundationModel` batches together only the series that share
        the same covariate columns, so cross-learning applies within each of
        those groups.

    Attributes
    ----------
    model_id : str
        HuggingFace model ID.
    context_ : dict
        Stored training series after fitting.
    context_exog_ : dict
        Stored historical exogenous variables after fitting.
    context_length : int
        Maximum number of historical observations used as context.
    predict_kwargs : dict
        Additional keyword arguments forwarded to `predict_quantiles`.
    device_map : str
        Device map string for model loading.
    torch_dtype : object
        Torch dtype for model loading.
    cross_learning : bool
        Whether cross-series learning is enabled.
    supports_heterogeneous_covariates : bool
        Whether series with different covariate columns can be forecast in
        the same backend call. `False` for Chronos: `FoundationModel` groups
        the series by covariate signature and calls `predict` once per group.
    requires_equal_length_context : bool
        Whether the backend needs every series of a call to have the same
        context length, so that `FoundationModel` left-pads them with NaN.
        `False`: each series is passed with its own length.
    max_series_per_call : int, None
        Maximum number of series sent to the backend in one call. `None`:
        `FoundationModel` sends every series of a group in one call.
    supports_nan_in_series : bool
        Whether the backend accepts NaN values in the series used as
        context. `True` for Chronos, which treats them as missing values.
    supports_categorical_covariates : bool
        Whether the backend supports non-numeric covariates natively, so
        they do not have to be encoded as numbers. `False` also when the
        adapter forwards them unchanged but skforecast does not verify how
        the backend handles them.
    supported_quantiles : list, None
        Quantile levels accepted by the backend. `None` means any level in
        `(0, 1)`.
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
        `None` for Chronos: the weights are downloaded from `model_id`.
    weights_in_hf_cache : bool
        Whether the downloaded weights are stored in the Hugging Face Hub
        cache, under `weights_repo_id`.
    backend_package : str
        Package that provides the backend, as passed to `pip install`.
    default_model_id : str
        Model ID used by default for this adapter (e.g. by skforecast
        documentation and tools that need a concrete checkpoint).
    is_fitted : bool
        Whether the adapter has been fitted.

    Notes
    -----
    NaN values in covariates are treated by Chronos as missing values.

    References
    ----------
    .. [1] https://github.com/amazon-science/chronos-forecasting

    .. [2] https://huggingface.co/amazon/chronos-2

    """

    supported_quantiles: list[float] | None = None
    allow_exog: bool = True
    supports_past_only_covariates: bool = True
    supports_categorical_covariates: bool = True
    supports_heterogeneous_covariates: bool = False
    requires_equal_length_context: bool = False
    max_series_per_call: int | None = None
    supports_nan_in_series: bool = True
    requires_hf_auth: bool = False
    requires_provider_auth: bool = False
    weights_repo_id: str | None = None
    weights_in_hf_cache: bool = True
    backend_package: str = "chronos-forecasting"
    default_model_id: str = "autogluon/chronos-2-small"

    def __init__(
        self,
        model_id: str,
        *,
        pipeline: Any | None = None,
        context_length: int = 8192,
        predict_kwargs: dict[str, Any] | None = None,
        device_map: str = "auto",
        torch_dtype: Any | None = None,
        cross_learning: bool = False,
    ) -> None:
        """
        Initialise the adapter.

        Parameters
        ----------
        model_id : str
            HuggingFace model ID, e.g. "autogluon/chronos-2-small".
        pipeline : BaseChronosPipeline, default None
            Pre-loaded pipeline instance. If `None`, the pipeline is
            loaded lazily on the first call to `predict`.
        context_length : int, default 8192
            Maximum number of historical observations to retain as context.
            At `fit` time only the last `context_length` observations of
            `series` (and `exog`) are stored. At `predict` time, if
            `context` is longer than `context_length` it is trimmed to
            this length before inference; if it is shorter, all available
            observations are passed as-is and the model handles reduced
            context gracefully. Defaults to 8192, which matches the
            maximum context window of Chronos. Must be a positive
            integer.
        predict_kwargs : dict, default None
            Additional keyword arguments forwarded verbatim to the
            pipeline's `predict_quantiles` method.
        device_map : str, default 'auto'
            Device placement for the model. `"auto"` selects the best
            available accelerator (CUDA > MPS > CPU). Also accepts
            explicit values such as `"cuda"`, `"mps"`, or `"cpu"`,
            forwarded to `BaseChronosPipeline.from_pretrained`.
        torch_dtype : object, default None
            Torch dtype forwarded to `BaseChronosPipeline.from_pretrained`
            (e.g. `torch.bfloat16`).
        cross_learning : bool, default False
            If `True`, Chronos shares information across all series in
            the batch when predicting in multi-series mode. Forwarded
            directly to `predict_quantiles`. Ignored in single-series mode.
        
        """

        _validate_positive_int("context_length", context_length)

        self.model_id       = model_id
        self._pipeline      = pipeline
        self.context_       = None
        self.context_exog_  = None
        self.context_length = context_length
        self.predict_kwargs = predict_kwargs or {}
        self.device_map     = device_map
        self.torch_dtype    = torch_dtype
        self.cross_learning = cross_learning
        self.is_fitted      = False

    def get_params(self) -> dict:
        """
        Return the adapter's constructor parameters.

        Returns
        -------
        params : dict
            Keys: `model_id`, `cross_learning`, `context_length`,
            `device_map`, `torch_dtype`, `predict_kwargs`.
        
        """
        return {
            'model_id':       self.model_id,
            'cross_learning': self.cross_learning,
            'context_length': self.context_length,
            'device_map':     self.device_map,
            'torch_dtype':    self.torch_dtype,
            'predict_kwargs': self.predict_kwargs or None,
        }

    def set_params(self, **params) -> ChronosAdapter:
        """
        Set adapter parameters. Resets the pipeline when `model_id`,
        `device_map`, or `torch_dtype` changes, since those are baked into the
        loaded pipeline.

        Parameters
        ----------
        **params :
            Valid keys: `model_id`, `cross_learning`, `context_length`,
            `device_map`, `torch_dtype`, `predict_kwargs`.

        Returns
        -------
        self : ChronosAdapter

        """

        def validate(candidate_params: dict) -> dict:
            if "context_length" in candidate_params:
                _validate_positive_int(
                    "context_length", candidate_params["context_length"]
                )
            if "predict_kwargs" in candidate_params:
                candidate_params["predict_kwargs"] = (
                    candidate_params["predict_kwargs"] or {}
                )
            return candidate_params

        return _apply_set_params(
            self, params,
            validate=validate,
            resets=(
                (
                    {"model_id", "device_map", "torch_dtype"},
                    lambda: setattr(self, "_pipeline", None),
                ),
            ),
        )

    def fit(
        self,
        context: dict[str, pd.Series],
        context_exog: dict[str, pd.DataFrame | pd.Series | None] | None,
    ) -> ChronosAdapter:
        """
        Store the training series and optional historical exogenous variables.
        No model training occurs since Chronos is a zero-shot inference model.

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
        self : ChronosAdapter

        """

        return super().fit(context=context, context_exog=context_exog)

    def predict(
        self,
        steps: int,
        context: dict[str, pd.Series],
        context_exog: dict[str, pd.DataFrame | pd.Series | None] | None,
        exog: dict[str, pd.DataFrame | pd.Series | None] | None,
        quantiles: list[float] | tuple[float, ...] | None
    ) -> dict[str, np.ndarray]:
        """
        Generate predictions using the Chronos pipeline.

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
        context_exog : dict
            Per-series past covariates (already trimmed).
        exog : dict
            Per-series future covariates for the forecast horizon.
        quantiles : list of float or None
            Quantile levels to return. If `None`, a point forecast
            (median, quantile 0.5) is produced.

        Returns
        -------
        predictions : dict
            Keys are series names. Each value is a 2-D array of shape
            `(steps, n_quantiles)`.
        
        """

        # NOTE: the pipeline is loaded lazily here so that the adapter can be
        # instantiated and fitted without requiring Chronos to be installed.
        self._load_pipeline()

        series_names_in = list(context.keys())
        quantile_levels = list(quantiles) if quantiles is not None else [0.5]

        inputs_list = [
            self._build_chronos_input(
                context      = context[series_name].to_numpy(),
                context_exog = (
                    context_exog.get(series_name) if context_exog is not None else None
                ),
                exog         = exog.get(series_name) if exog is not None else None,
            )
            for series_name in series_names_in
        ]

        quantile_preds, _ = self._pipeline.predict_quantiles(
            inputs            = inputs_list,
            prediction_length = steps,
            quantile_levels   = quantile_levels,
            cross_learning    = self.cross_learning if len(series_names_in) > 1 else False,
            **self.predict_kwargs,
        )

        predictions: dict[str, np.ndarray] = {}
        for i, series_name in enumerate(series_names_in):
            q_arr = _tensor_to_numpy(quantile_preds[i].squeeze(0))
            predictions[series_name] = q_arr

        return predictions

    def _load_pipeline(self) -> None:
        """
        Load the Chronos pipeline into `self._pipeline` if not already set.

        Returns
        -------
        None

        Notes
        -----
        The pipeline is imported lazily from `chronos` and instantiated via
        `BaseChronosPipeline.from_pretrained`, which auto-dispatches to the
        correct pipeline class based on the model config. Optional
        `device_map` and `torch_dtype` stored at initialisation are
        forwarded to the constructor. This method is a no-op when
        `self._pipeline` is already populated. `chronos-forecasting` >=2.0
        must be installed; an `ImportError` is raised otherwise.

        """

        if self._pipeline is not None:
            return
        try:
            from chronos import BaseChronosPipeline
        except ImportError as exc:
            raise ImportError(
                f"{self.backend_package} >=2.0 is required. "
                f"Install it with `pip install {self.backend_package}`."
            ) from exc

        kwargs: dict[str, Any] = {}
        kwargs["device_map"] = self.device_map
        if self.torch_dtype is not None:
            kwargs["torch_dtype"] = self.torch_dtype
        
        self._pipeline = BaseChronosPipeline.from_pretrained(self.model_id, **kwargs)

    @staticmethod
    def _to_covariate_array(col_data: Any) -> np.ndarray:
        """
        Convert a covariate column to a numpy array.

        Numeric columns (int, float) and boolean columns are cast to
        `float32`. All other dtypes (object, string, Categorical) are left
        as-is so that Chronos can handle them as categorical covariates
        natively.

        Parameters
        ----------
        col_data : array-like
            A single covariate column (e.g. a pandas Series or 1-D array).

        Returns
        -------
        col_array : numpy ndarray
            A 1-D numpy array. Numeric/bool are cast to `float32`. Others
            keep their original dtype (typically `object` for string and
            categorical data).
        
        """

        # Handle pandas Series first to correctly process nullable extension
        # dtypes (pd.Int64Dtype, pd.Float64Dtype, pd.BooleanDtype): np.asarray()
        # on those produces dtype=object with pd.NA sentinels instead of float32.
        if isinstance(col_data, pd.Series):
            if pd.api.types.is_numeric_dtype(col_data) or pd.api.types.is_bool_dtype(col_data):
                return col_data.to_numpy(dtype=np.float32, na_value=np.nan)
            return col_data.to_numpy()

        # Fallback for numpy arrays, lists, etc.
        arr = np.asarray(col_data)
        if arr.dtype.kind in ("i", "u", "f", "b"):  # integer, unsigned int, float, bool
            return arr.astype(np.float32)
        
        return arr

    def _build_chronos_input(
        self,
        context: np.ndarray,
        context_exog: pd.DataFrame | pd.Series | None = None,
        exog: pd.DataFrame | pd.Series | None = None,
    ) -> dict[str, Any]:
        """
        Build the input dict consumed by the pipeline's `predict_quantiles` method.

        Parameters
        ----------
        context : numpy ndarray
            1-D array of observed time series values used as context. Must be
            castable to `float32`.
        context_exog : pandas DataFrame, pandas Series, default None
            Historical exogenous variables whose index is aligned to
            `context`. Each column (or the single Series, referenced by
            its name) becomes an entry in the returned
            "past_covariates" dict. Numeric and boolean columns are
            cast to `float32`; string and categorical columns are passed
            as-is and handled natively by Chronos.
        exog : pandas DataFrame, pandas Series, default None
            Future-known exogenous variables covering the forecast horizon.
            Must have exactly `prediction_length` rows. Each column
            becomes an entry in the returned "future_covariates" dict.
            Numeric and boolean columns are cast to `float32`; string and
            categorical columns are passed as-is.

        Returns
        -------
        input_dict : dict
            Dictionary with mandatory key "target" (1-D `float32`
            `numpy ndarray`) and optional keys "past_covariates" and
            "future_covariates", each mapping column names to 1-D
            arrays (`float32` for numeric/bool columns, `object` dtype
            for string/categorical columns).
        
        """

        input_dict = {"target": np.asarray(context, dtype=np.float32)}
        if context_exog is not None:
            df = (
                context_exog
                if isinstance(context_exog, pd.DataFrame)
                else context_exog.to_frame()
            )
            input_dict["past_covariates"] = {
                col: ChronosAdapter._to_covariate_array(df[col]) for col in df.columns
            }
        if exog is not None:
            df = (
                exog
                if isinstance(exog, pd.DataFrame)
                else exog.to_frame()
            )
            input_dict["future_covariates"] = {
                col: ChronosAdapter._to_covariate_array(df[col]) for col in df.columns
            }
        
        return input_dict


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
    model : object, default None
        Pre-loaded model instance. If `None`, the model is loaded lazily on
        the first `predict` call. If passed directly, it should already be
        compiled.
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
        Model ID used by default for this adapter (e.g. by skforecast
        documentation and tools that need a concrete checkpoint).
    is_fitted : bool
        Whether the adapter has been fitted.

    Notes
    -----
    TimesFM 2.5 supports only the fixed quantile levels
    `[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]`. Requesting any other
    level raises a `ValueError`. The point forecast is documented by TimesFM
    as the mean (in practice the 2.5 checkpoint returns a value equal to
    quantile 0.5).

    Compilation behavior. The model is compiled lazily on the first `predict`
    call, sized for the exact number of `steps` requested (not for
    `max_horizon`, which only acts as an upper bound and validation
    ceiling). When `steps` is constant across calls, as in a typical
    backtesting loop, compilation happens only once, on the first fold. A
    later `predict` that requests more `steps` than any previous call
    triggers a single recompilation for the larger horizon. To avoid any
    runtime compilation altogether, pass an already-compiled model via the
    `model` argument.

    References
    ----------
    .. [1] https://github.com/google-research/timesfm

    .. [2] https://huggingface.co/google/timesfm-2.5-200m-pytorch

    """

    supported_quantiles: list[float] = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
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

    _model_id_prefix: str = "google/timesfm-2.5"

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
        model : object, default None
            Pre-loaded model instance. If `None`, the model is loaded
            lazily on the first `predict` call.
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
        self._model                 = model
        self.context_               = None
        self.context_exog_          = None
        self.context_length         = context_length
        self.max_horizon            = max_horizon
        self.forecast_config_kwargs = forecast_config_kwargs or {}
        self.is_fitted              = False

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
        Set adapter parameters. Resets the model when parameters that affect
        loading or compilation change.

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
        All four parameters affect the loaded (and compiled) model, so
        changing any of them discards the cached model, which is reloaded
        and recompiled lazily on the next `predict` call.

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

        return _apply_set_params(
            self, params,
            validate=validate,
            resets=(
                (
                    {"model_id", "context_length", "max_horizon",
                     "forecast_config_kwargs"},
                    lambda: setattr(self, "_model", None),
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
            `(steps, n_quantiles)`.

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
        self._ensure_compiled(steps)

        series_names_in = list(context.keys())
        inputs_list = [
            context[series_name].to_numpy() for series_name in series_names_in
        ]

        point_forecast, quantile_forecast = self._model.forecast(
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
                # (steps, n_quantiles)
                predictions[series_name] = qf[:, quantile_indices]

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

        self._model = _TimesFMCompat.from_pretrained(self.model_id)

    def _ensure_compiled(self, steps: int) -> None:
        """
        Compile the model for the given forecast horizon if not already
        compiled for at least `steps` steps.

        Parameters
        ----------
        steps : int
            The forecast horizon that the model must support.

        Returns
        -------
        None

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
        method is a no-op.

        """

        fc = getattr(self._model, 'forecast_config', None)
        if fc is not None and steps <= fc.max_horizon:
            return

        timesfm = _import_timesfm(type(self))
        self._model.compile(
            timesfm.ForecastConfig(
                max_context = self.context_length,
                max_horizon = steps,
                **self.forecast_config_kwargs,
            )
        )


class TimesFM3Adapter(_AdapterBase):
    """
    Adapter for Google TimesFM 3.0 foundation models.

    Parameters
    ----------
    model_id : str
        HuggingFace model ID, e.g. `"google/timesfm-3.0-pytorch"`. Must
        start with `"google/timesfm-3.0"`.
    model : object, default None
        Pre-loaded `TimesFM3Forecaster` instance. If `None`, the model is
        loaded lazily on the first `predict` call.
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
        Model ID used by default for this adapter (e.g. by skforecast
        documentation and tools that need a concrete checkpoint).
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
        model : object, default None
            Pre-loaded `TimesFM3Forecaster` instance. If `None`, the model
            is loaded lazily on the first `predict` call.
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
        self._model         = model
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
            value is a 2-D array of shape `(steps, n_quantiles)`.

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
                predictions[series_name] = (
                    np.asarray(out.quantiles)[:, quantile_indices]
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
            self.model_id,
            device=_resolve_torch_device(self.device),
        )


class MoiraiAdapter(_AdapterBase):
    """
    Adapter for Salesforce Moirai foundation models.

    Parameters
    ----------
    model_id : str
        HuggingFace model ID, e.g. `"Salesforce/moirai-2.0-R-small"`.
        Must be a `Salesforce/moirai-2.0-R-{small,base,large}` variant.
    module : object, default None
        Pre-loaded `Moirai2Module` instance. If `None`, the module is
        loaded lazily on the first call to `predict`.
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
    default_model_id : str
        Model ID used by default for this adapter (e.g. by skforecast
        documentation and tools that need a concrete checkpoint).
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
    default_model_id: str = "Salesforce/moirai-2.0-R-small"

    def __init__(
        self,
        model_id: str,
        *,
        module: Any | None = None,
        context_length: int = 2048,
        device: str = "auto",
    ) -> None:
        """
        Initialise the adapter.

        Parameters
        ----------
        model_id : str
            HuggingFace model ID, e.g. `"Salesforce/moirai-2.0-R-small"`.
        module : object, default None
            Pre-loaded `Moirai2Module` instance. If `None`, the module
            is loaded lazily on the first call to `predict`.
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

        """

        _validate_positive_int("context_length", context_length)

        self.model_id       = model_id
        self._module        = module
        self.context_       = None
        self.context_exog_  = None
        self.context_length = context_length
        self.device         = device
        self._forecast_obj  = None
        self.is_fitted      = False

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
        `model_id`, `context_length`, or `device` changes.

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
            self._module = None
            self._forecast_obj = None

        return _apply_set_params(
            self, params,
            validate=validate,
            resets=(
                ({"model_id", "context_length", "device"}, _reset_module),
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
        Load the `Moirai2Module` into `self._module` if not already set.

        Returns
        -------
        None

        Notes
        -----
        The module is imported lazily from `uni2ts` and instantiated via
        `Moirai2Module.from_pretrained`, then set to evaluation mode.
        This method is a no-op when `self._module` is already populated. A
        `LicenseWarning` is issued after the import succeeds, immediately
        before the weights are loaded. `uni2ts` must be installed; an
        `ImportError` is raised otherwise.
        """

        if self._module is not None:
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
        self._module = Moirai2Module.from_pretrained(self.model_id)
        self._module.eval()

    def _ensure_forecast_obj(self) -> None:
        """
        Build the `Moirai2Forecast` inference wrapper if not already set.

        Returns
        -------
        None

        Notes
        -----
        Calls `_load_module`, which requires `uni2ts`, then wraps `self._module` in a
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
            module                     = self._module,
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


class TabICLAdapter(_AdapterBase):
    """
    Adapter for TabICL zero-shot time-series foundation models.

    Parameters
    ----------
    model_id : str
        HuggingFace model ID, e.g. `"soda-inria/tabicl"`.
    model : object, default None
        Pre-instantiated `TabICLForecaster` instance. If `None`, a new
        instance is created lazily on the first call to `predict`. Intended
        for testing only.
    context_length : int, default 4096
        Maximum number of historical observations to use as context. At fit
        time only the last `context_length` observations are stored. At
        predict time, if `context` is longer than `context_length` it is
        trimmed to this length; if it is shorter, all available observations
        are used as-is. Must be a positive integer.
    point_estimate : str, default 'mean'
        Method used to derive the point forecast from the TabICL output.
        Accepted values: `'mean'`, `'median'`.
    tabicl_config : dict, default None
        Additional keyword arguments forwarded verbatim to
        `TabICLRegressor` at inference time. If `None`, defaults to empty
        dict (TabICL's own defaults).
    temporal_features : list, default None
        List of `TimeTransform` instances applied to the time series before
        inference. If `None`, TabICL uses its default transforms:
        `[IndexEncoder(), DatetimeEncoder(), AutoPeriodicEncoder()]`. Pass
        an empty list to disable all temporal feature engineering.
    show_progress : bool, default False
        If `False`, the tqdm progress bar emitted by the underlying TabICL
        dispatch loop (`GPU 0: ...`) is suppressed.

    Attributes
    ----------
    model_id : str
        HuggingFace model ID.
    context_ : dict
        Stored training series after fitting.
    context_exog_ : dict
        Stored historical exogenous variables after fitting.
    context_length : int
        Maximum number of historical observations used as context.
    point_estimate : str
        Point forecast method.
    tabicl_config : dict
        Additional configuration forwarded to `TabICLRegressor`.
    temporal_features : list
        Temporal feature transforms applied to the series.
    show_progress : bool
        Whether the TabICL dispatch progress bar is shown.
    supports_heterogeneous_covariates : bool
        Whether series with different covariate columns can be forecast in
        the same backend call. `False` for TabICL, whose long-format input
        frame holds one column set for every series: `FoundationModel`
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
        context. `True`: TabICL drops the rows whose target is NaN.
    supports_categorical_covariates : bool
        Whether the backend supports non-numeric covariates natively, so
        they do not have to be encoded as numbers. `False` also when the
        adapter forwards them unchanged but skforecast does not verify how
        the backend handles them.
    supported_quantiles : list, None
        Quantile levels accepted by the backend. `None` means any level in
        `(0, 1)`.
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
        `'jingang/TabICL'` for TabICL: the backend downloads its checkpoints
        from that repository whatever the `model_id`.
    weights_in_hf_cache : bool
        Whether the downloaded weights are stored in the Hugging Face Hub
        cache, under `weights_repo_id`.
    backend_package : str
        Package that provides the backend, as passed to `pip install`.
    default_model_id : str
        Model ID used by default for this adapter (e.g. by skforecast
        documentation and tools that need a concrete checkpoint).
    is_fitted : bool
        Whether the adapter has been fitted.
    _model : object
        Internal `TabICLForecaster` instance. `None` until the first call
        to `predict`, after which it is cached for reuse.

    Notes
    -----
    TabICL supports arbitrary quantile levels (any float in `[0, 1]`),
    unlike models with fixed quantile sets such as TimesFM or Moirai.

    Covariate support is available for *known-future* covariates: columns
    present in both the historical context and the forecast horizon are
    forwarded as covariates. Historical columns without future values are
    removed by `FoundationModel` before calling the adapter, because TabICL
    does not discard them. NaN values in the future covariates are accepted
    by TabICL with a warning.

    Series with a `RangeIndex` are accepted. Internally, TabICL requires
    datetime timestamps, so a synthetic daily `DatetimeIndex` (starting
    2000-01-01) is used. Calendar-based transforms
    (`DatetimeEncoder`, `AutoPeriodicEncoder`) will not be meaningful for
    such series; consider passing `temporal_features=[]` or
    `temporal_features=[IndexEncoder()]` in that case.

    References
    ----------
    .. [1] https://github.com/soda-inria/tabicl

    .. [2] https://tabicl.readthedocs.io/en/latest/

    """

    supported_quantiles: list[float] | None = None
    allow_exog: bool = True
    supports_past_only_covariates: bool = False
    supports_categorical_covariates: bool = False
    supports_heterogeneous_covariates: bool = False
    requires_equal_length_context: bool = False
    max_series_per_call: int | None = None
    supports_nan_in_series: bool = True
    requires_hf_auth: bool = False
    requires_provider_auth: bool = False
    weights_repo_id: str | None = "jingang/TabICL"
    weights_in_hf_cache: bool = True
    backend_package: str = "tabicl[forecast]"
    default_model_id: str = "soda-inria/tabicl"

    def __init__(
        self,
        model_id: str,
        *,
        model: Any | None = None,
        context_length: int = 4096,
        point_estimate: str = "mean",
        tabicl_config: dict[str, Any] | None = None,
        temporal_features: list[Any] | None = None,
        show_progress: bool = False,
    ) -> None:
        """
        Initialise the adapter.

        Parameters
        ----------
        model_id : str
            HuggingFace model ID, e.g. `"soda-inria/tabicl"`.
        model : object, default None
            Pre-instantiated `TabICLForecaster` instance. If `None`, a new
            instance is created lazily on the first call to `predict`.
            Intended for testing only.
        context_length : int, default 4096
            Maximum number of historical observations to retain as context.
            At `fit` time only the last `context_length` observations of
            `series` (and `exog`) are stored. At `predict` time, if
            `context` is longer than `context_length` it is trimmed to
            this length before inference; if it is shorter, all available
            observations are passed as-is. Must be a positive integer.
        point_estimate : str, default 'mean'
            Method used to derive the point forecast. Accepted values:
            `'mean'`, `'median'`.
        tabicl_config : dict, default None
            Additional keyword arguments forwarded verbatim to
            `TabICLRegressor` at inference time.
        temporal_features : list, default None
            List of `TimeTransform` instances applied before inference. If
            `None`, TabICL uses its defaults. Pass `[]` to disable all
            temporal feature engineering.
        show_progress : bool, default False
            If `False`, the tqdm progress bar emitted by the underlying
            TabICL dispatch loop (`GPU 0: ...`) is suppressed by
            redirecting stderr during the `predict_df` call.

        """

        _validate_positive_int("context_length", context_length)
        if point_estimate not in ("mean", "median"):
            raise ValueError(
                f"`point_estimate` must be 'mean' or 'median'. Got {point_estimate!r}."
            )

        self.model_id          = model_id
        self._model            = model
        self.context_          = None
        self.context_exog_     = None
        self.context_length    = context_length
        self.point_estimate    = point_estimate
        self.tabicl_config     = tabicl_config or {}
        self.temporal_features = temporal_features
        self.show_progress     = show_progress
        self.is_fitted         = False

    def get_params(self) -> dict:
        """
        Return the adapter's constructor parameters.

        Returns
        -------
        params : dict
            Keys: `model_id`, `context_length`, `point_estimate`,
            `tabicl_config`, `temporal_features`, `show_progress`.
            `tabicl_config` is returned as `None` when no additional
            config was set (i.e. when the internal dict is empty).

        """
        return {
            "model_id":          self.model_id,
            "context_length":    self.context_length,
            "point_estimate":    self.point_estimate,
            "tabicl_config":     self.tabicl_config or None,
            "temporal_features": self.temporal_features,
            "show_progress":     self.show_progress,
        }

    def set_params(self, **params) -> TabICLAdapter:
        """
        Set adapter parameters. Resets the model when a parameter that affects
        the `TabICLForecaster` instance changes; toggling `show_progress` does
        not reset the model.

        Parameters
        ----------
        **params :
            Valid keys: `model_id`, `context_length`, `point_estimate`,
            `tabicl_config`, `temporal_features`, `show_progress`.

        Returns
        -------
        self : TabICLAdapter

        """

        def validate(candidate_params: dict) -> dict:
            if "context_length" in candidate_params:
                _validate_positive_int(
                    "context_length", candidate_params["context_length"]
                )
            if "point_estimate" in candidate_params and candidate_params[
                "point_estimate"
            ] not in ("mean", "median"):
                raise ValueError(
                    f"`point_estimate` must be 'mean' or 'median'. "
                    f"Got {candidate_params['point_estimate']!r}."
                )
            if "tabicl_config" in candidate_params:
                candidate_params["tabicl_config"] = (
                    candidate_params["tabicl_config"] or {}
                )
            if "show_progress" in candidate_params and not isinstance(
                candidate_params["show_progress"], bool
            ):
                raise ValueError(
                    f"`show_progress` must be a bool. "
                    f"Got {candidate_params['show_progress']!r}."
                )
            return candidate_params

        return _apply_set_params(
            self, params,
            validate=validate,
            resets=(
                (
                    {"model_id", "context_length", "point_estimate",
                     "tabicl_config", "temporal_features"},
                    lambda: setattr(self, "_model", None),
                ),
            ),
        )

    def fit(
        self,
        context: dict[str, pd.Series],
        context_exog: dict[str, pd.DataFrame | pd.Series | None] | None,
    ) -> TabICLAdapter:
        """
        Store the training series and optional historical exogenous variables.
        No model training occurs since TabICL is a zero-shot inference model.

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
        self : TabICLAdapter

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
        Generate predictions using TabICL.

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
        context_exog : dict pandas DataFrame, or None
            Per-series past covariates (already trimmed). They only hold
            columns that also have future values in `exog`: `FoundationModel`
            removes the others.
        exog : dict pandas DataFrame, pandas Series, or None
            Per-series future covariates for the forecast horizon.
        quantiles : list of float or None
            Quantile levels to return. If `None`, a point forecast is
            produced (shape `(steps, 1)`). Accepts any float in `[0, 1]`.

        Returns
        -------
        predictions : dict
            Keys are series names. Each value is a 2-D numpy ndarray of
            shape `(steps, n_quantiles)`.

        """

        self._load_model()

        quantile_list = list(quantiles) if quantiles is not None else None
        tabicl_quantiles = (
            quantile_list
            if quantile_list is not None
            else [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
        )

        series_names_in = list(context.keys())

        first_series = next(iter(context.values()))
        is_datetime = isinstance(first_series.index, pd.DatetimeIndex)

        if not is_datetime:
            warnings.warn(
                "TabICLAdapter received series with a non-DatetimeIndex. "
                "TabICL requires datetime timestamps internally; a synthetic "
                "daily DatetimeIndex (starting 2000-01-01) will be used. "
                "Calendar-based temporal features (DatetimeEncoder, "
                "AutoPeriodicEncoder) will not be meaningful for "
                "integer-indexed data. Consider passing "
                "`temporal_features=[]` to disable calendar feature "
                "transforms.",
                # stacklevel=3: TabICLAdapter.predict → FoundationModel.predict → user
                stacklevel=3,
            )

        context_df = self._build_context_df(
                         series_names = series_names_in, 
                         context      = context, 
                         context_exog = context_exog, 
                         is_datetime  = is_datetime
                     )
        
        future_df = self._build_future_df(
                        series_names = series_names_in, 
                        context      = context, 
                        exog         = exog, 
                        steps        = steps, 
                        is_datetime  = is_datetime
                    )

        _stderr_cm = (
            contextlib.redirect_stderr(io.StringIO())
            if not self.show_progress
            else contextlib.nullcontext()
        )
        with _stderr_cm:
            result_df = self._model.predict_df(
                            context_df = context_df,
                            future_df  = future_df,
                            quantiles  = tabicl_quantiles,
                        )

        # result_df is a plain DataFrame with MultiIndex (item_id, timestamp).
        # columns: "target" (str) and quantile levels as float column names.
        predictions: dict[str, np.ndarray] = {}
        for series_name in series_names_in:
            group = result_df.loc[series_name]  # DataFrame indexed by timestamp
            if quantile_list is None:
                predictions[series_name] = group["target"].to_numpy().reshape(-1, 1)
            else:
                predictions[series_name] = group[quantile_list].to_numpy()

        return predictions

    def _load_model(self) -> None:
        """
        Load the `TabICLForecaster` into `self._model` if not already set.

        Returns
        -------
        None

        Notes
        -----
        The model is imported lazily from `tabicl` and instantiated with
        the current adapter parameters. This method is a no-op when
        `self._model` is already populated (either by a prior call or by
        the `model` test-injection parameter). `tabicl[forecast]` must be
        installed; an `ImportError` is raised otherwise.
        """

        if self._model is not None:
            return
        try:
            from tabicl.forecast import TabICLForecaster
        except ImportError as exc:
            raise ImportError(
                f"{self.backend_package} is required for TabICLAdapter. "
                f"Install it with `pip install {self.backend_package}`."
            ) from exc
        
        self._model = TabICLForecaster(
                          max_context_length = self.context_length,
                          temporal_features  = self.temporal_features,
                          point_estimate     = self.point_estimate,
                          tabicl_config      = self.tabicl_config or {},
                      )

    def _get_timestamps(
        self, series: pd.Series, is_datetime: bool
    ) -> pd.DatetimeIndex:
        """
        Return datetime timestamps for a context series.

        For `DatetimeIndex` series the original index is returned. For
        `RangeIndex` series a synthetic daily `DatetimeIndex` starting at
        2000-01-01 is created so that TabICL's requirement for datetime
        timestamps is satisfied.

        Parameters
        ----------
        series : pandas Series
            The context series.
        is_datetime : bool
            Whether the series has a `DatetimeIndex`.

        Returns
        -------
        timestamps : pandas DatetimeIndex
            Datetime timestamps aligned with the series values.

        """

        if is_datetime:
            return series.index
        
        return pd.date_range("2000-01-01", periods=len(series), freq="D")

    def _get_future_timestamps(
        self, series: pd.Series, steps: int, is_datetime: bool
    ) -> pd.DatetimeIndex:
        """
        Return datetime timestamps for the forecast horizon.

        For `DatetimeIndex` series the horizon is appended at the inferred
        frequency. For `RangeIndex` series the synthetic daily timeline
        (2000-01-01 + len(context) days) is extended by `steps` days.

        Parameters
        ----------
        series : pandas Series
            The context series (used to determine the end timestamp and
            frequency).
        steps : int
            Number of steps ahead.
        is_datetime : bool
            Whether the series has a `DatetimeIndex`.

        Returns
        -------
        timestamps : pandas DatetimeIndex
            Datetime timestamps for the `steps` forecast steps.

        """

        if is_datetime:
            timestamps = expand_index(series.index, steps=steps)
        else:
            n = len(series)
            timestamps = pd.date_range(
                             start   = pd.Timestamp("2000-01-01") + pd.Timedelta(days=n),
                             periods = steps,
                             freq    = "D",
                         )
        
        return timestamps

    def _build_context_df(
        self,
        series_names: list,
        context: dict[str, pd.Series],
        context_exog: dict[str, pd.DataFrame | None] | None,
        is_datetime: bool,
    ) -> pd.DataFrame:
        """
        Build a long-format context DataFrame expected by TabICL.

        Each series' observations become rows with `item_id`, `timestamp`,
        `target`, and optional exogenous covariate columns.

        Parameters
        ----------
        series_names : list
            Ordered list of series names.
        context : dict pandas Series
            Per-series context windows.
        context_exog : dict or None
            Per-series historical exogenous variables.
        is_datetime : bool
            Whether the series have a `DatetimeIndex`.

        Returns
        -------
        context_df : pandas DataFrame
            Long-format DataFrame with columns `item_id`, `timestamp`,
            `target`, and any exogenous columns.

        """

        context_df = []
        for series_name in series_names:
            series = context[series_name]
            n = len(series)
            part = pd.DataFrame({
                "item_id":   np.full(n, series_name),
                "timestamp": np.asarray(self._get_timestamps(series, is_datetime)),
                "target":    series.to_numpy(dtype=float),
            })
            exog_entry = (
                context_exog.get(series_name) if context_exog is not None else None
            )
            if exog_entry is not None:
                part = pd.concat(
                    [part, exog_entry.reset_index(drop=True)], axis=1
                )
            context_df.append(part)

        context_df = pd.concat(context_df, ignore_index=True)

        return context_df

    def _build_future_df(
        self,
        series_names: list,
        context: dict[str, pd.Series],
        exog: dict[str, pd.DataFrame | None] | None,
        steps: int,
        is_datetime: bool,
    ) -> pd.DataFrame:
        """
        Build a long-format future DataFrame expected by TabICL.

        Each series' forecast horizon becomes rows with `item_id`,
        `timestamp`, and optional future exogenous covariate columns.

        Parameters
        ----------
        series_names : list
            Ordered list of series names.
        context : dict pandas Series
            Per-series context windows (used to derive future timestamps).
        exog : dict or None
            Per-series future exogenous variables covering the forecast
            horizon.
        steps : int
            Number of steps ahead.
        is_datetime : bool
            Whether the series have a `DatetimeIndex`.

        Returns
        -------
        future_df : pandas DataFrame
            Long-format DataFrame with columns `item_id`, `timestamp`, and
            any future exogenous columns.

        """

        future_df = []
        for series_name in series_names:
            series = context[series_name]
            part = pd.DataFrame({
                "item_id":   np.full(steps, series_name),
                "timestamp": np.asarray(
                    self._get_future_timestamps(series, steps, is_datetime)
                ),
            })
            future_exog = exog.get(series_name) if exog is not None else None
            if future_exog is not None:
                part = pd.concat(
                    [part, future_exog.reset_index(drop=True)], axis=1
                )
            future_df.append(part)

        future_df = pd.concat(future_df, ignore_index=True)

        return future_df


class TabPFNAdapter(_AdapterBase):
    """
    Adapter for Prior Labs TabPFN-TS zero-shot time-series foundation models.

    TabPFN-TS frames forecasting as tabular regression: the series is
    featurized (running index, calendar features, automatically detected
    seasonal features) and a TabPFN regressor predicts the forecast horizon
    zero-shot.

    Parameters
    ----------
    model_id : str
        Model ID, e.g. `"priorlabs/tabpfn-ts"`. Used only to resolve this
        adapter; the underlying checkpoint is controlled by
        `tabpfn_model_config` (key `model_path`).
    model : object, default None
        Pre-instantiated `TabPFNTSPipeline` instance. If `None`, a new
        instance is created lazily on the first call to `predict`. Intended
        for testing only.
    context_length : int, default 32768
        Maximum number of historical observations to use as context. At fit
        time only the last `context_length` observations are stored. At
        predict time, if `context` is longer than `context_length` it is
        trimmed to this length; if it is shorter, all available observations
        are used as-is. Defaults to 32768, which matches the TabPFN-TS ship
        configuration; lower values (e.g. 4096) speed up inference at a small
        accuracy cost. Must be a positive integer.
    mode : str, default 'local'
        Inference mode. `'local'` runs the TabPFN model locally (CUDA > MPS >
        CPU selected automatically by the library; the checkpoint is
        downloaded on first use). `'client'` sends the featurized data to the
        Prior Labs cloud API via `tabpfn-client` (no GPU needed, requires an
        account/API key).
    point_estimate : str, default 'median'
        Method used to aggregate the TabPFN ensemble output into the point
        forecast. Accepted values: `'mean'`, `'median'`, `'mode'`.
    tabpfn_model_config : dict, default None
        Additional configuration forwarded verbatim to the underlying TabPFN
        regressor (e.g. `model_path`, `device`). If `None`, the library
        defaults are used.
    temporal_features : list, default None
        List of `FeatureGenerator` instances applied to the time series
        before inference. If `None`, TabPFN-TS uses its default transforms:
        `[RunningIndexFeature(), CalendarFeature(), AutoSeasonalFeature()]`.
        Pass an empty list to disable all temporal feature engineering.
    show_progress : bool, default False
        If `False`, the tqdm progress bar emitted by the underlying TabPFN-TS
        dispatch loop (`Predicting time series: ...` on CPU, `GPU 0: ...` on
        GPU) is suppressed.

    Attributes
    ----------
    model_id : str
        Model ID.
    context_ : dict
        Stored training series after fitting.
    context_exog_ : dict
        Stored historical exogenous variables after fitting.
    context_length : int
        Maximum number of historical observations used as context.
    mode : str
        Inference mode, `'local'` or `'client'`.
    point_estimate : str
        Point forecast aggregation method.
    tabpfn_model_config : dict
        Additional configuration forwarded to the TabPFN regressor.
    temporal_features : list
        Temporal feature transforms applied to the series.
    show_progress : bool
        Whether the tqdm progress bar is shown during inference.
    supports_heterogeneous_covariates : bool
        Whether series with different covariate columns can be forecast in
        the same backend call. `True`: the library handles the missing cells
        of the long-format input frame.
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
    requires_hf_auth : bool
        Whether the checkpoints served by this adapter are gated on the
        Hugging Face Hub, so an authenticated account that has accepted the
        model license is needed. Declared per adapter, not per checkpoint.
    requires_provider_auth : bool
        Whether the model provider requires its own account or license
        acceptance, outside the Hugging Face Hub, before the weights can be
        used. `True` for TabPFN: Prior Labs
        requires an account token and accepting the license in a browser
        before the weights are downloaded (`mode='local'`) or the API is
        called (`mode='client'`).
    weights_repo_id : str, None
        Hugging Face repository the backend downloads the weights from when
        it is not `model_id`. `None` means the repository is `model_id`.
        `'Prior-Labs/tabpfn_3_5'` for TabPFN: the repository of the TabPFN
        version pinned by tabpfn-time-series 1.3, whatever the `model_id`.
        Earlier versions of the backend download other weights, with a
        different license, hence the minimum version in `backend_package`.
    weights_in_hf_cache : bool
        Whether the downloaded weights are stored in the Hugging Face Hub
        cache, under `weights_repo_id`. `False` for
        TabPFN, which keeps them in its own cache directory.
    backend_package : str
        Package that provides the backend, as passed to `pip install`.
    default_model_id : str
        Model ID used by default for this adapter (e.g. by skforecast
        documentation and tools that need a concrete checkpoint).
    is_fitted : bool
        Whether the adapter has been fitted.
    _model : object
        Internal `TabPFNTSPipeline` instance. `None` until the first call
        to `predict`, after which it is cached for reuse.

    Notes
    -----
    TabPFN-TS supports arbitrary quantile levels (any float in `(0, 1)`),
    unlike models with fixed quantile sets such as TimesFM or Moirai.

    Covariate support is available for *known-future* covariates: extra
    columns present in both the historical context and the forecast horizon
    are used by the model. Historical columns without future values are
    removed by `FoundationModel` before calling the adapter, because the
    library does not discard them.

    Series with a `RangeIndex` are accepted. Internally, TabPFN-TS requires
    datetime timestamps, so a synthetic daily `DatetimeIndex` (starting
    2000-01-01) is used. Calendar-based transforms (`CalendarFeature`) will
    not be meaningful for such series; consider passing
    `temporal_features=[]` or `[RunningIndexFeature()]` in that case.

    References
    ----------
    .. [1] https://github.com/PriorLabs/tabpfn-time-series

    .. [2] https://priorlabs.ai/

    """

    supported_quantiles: list[float] | None = None
    allow_exog: bool = True
    supports_past_only_covariates: bool = False
    supports_categorical_covariates: bool = False
    supports_heterogeneous_covariates: bool = True
    requires_equal_length_context: bool = False
    max_series_per_call: int | None = None
    supports_nan_in_series: bool = True
    requires_hf_auth: bool = False
    requires_provider_auth: bool = True
    weights_repo_id: str | None = "Prior-Labs/tabpfn_3_5"
    weights_in_hf_cache: bool = False
    backend_package: str = "tabpfn-time-series>=1.3"
    default_model_id: str = "priorlabs/tabpfn-ts"

    def __init__(
        self,
        model_id: str,
        *,
        model: Any | None = None,
        context_length: int = 32768,
        mode: str = "local",
        point_estimate: str = "median",
        tabpfn_model_config: dict[str, Any] | None = None,
        temporal_features: list[Any] | None = None,
        show_progress: bool = False,
    ) -> None:
        """
        Initialise the adapter.

        Parameters
        ----------
        model_id : str
            Model ID, e.g. `"priorlabs/tabpfn-ts"`.
        model : object, default None
            Pre-instantiated `TabPFNTSPipeline` instance. If `None`, a new
            instance is created lazily on the first call to `predict`.
            Intended for testing only.
        context_length : int, default 32768
            Maximum number of historical observations to retain as context.
            At `fit` time only the last `context_length` observations of
            `series` (and `exog`) are stored. At `predict` time, if
            `context` is longer than `context_length` it is trimmed to
            this length before inference; if it is shorter, all available
            observations are passed as-is. Must be a positive integer.
        mode : str, default 'local'
            Inference mode. Accepted values: `'local'`, `'client'`.
        point_estimate : str, default 'median'
            Method used to aggregate the TabPFN ensemble output into the
            point forecast. Accepted values: `'mean'`, `'median'`, `'mode'`.
        tabpfn_model_config : dict, default None
            Additional configuration forwarded verbatim to the underlying
            TabPFN regressor.
        temporal_features : list, default None
            List of `FeatureGenerator` instances applied before inference.
            If `None`, TabPFN-TS uses its defaults. Pass `[]` to disable all
            temporal feature engineering.
        show_progress : bool, default False
            If `False`, the tqdm progress bar emitted by the underlying
            TabPFN-TS dispatch loop (`Predicting time series: ...` on CPU,
            `GPU 0: ...` on GPU) is suppressed.

        """

        _validate_positive_int("context_length", context_length)
        if mode not in ("local", "client"):
            raise ValueError(
                f"`mode` must be 'local' or 'client'. Got {mode!r}."
            )
        if point_estimate not in ("mean", "median", "mode"):
            raise ValueError(
                f"`point_estimate` must be 'mean', 'median' or 'mode'. "
                f"Got {point_estimate!r}."
            )

        self.model_id            = model_id
        self._model              = model
        self.context_            = None
        self.context_exog_       = None
        self.context_length      = context_length
        self.mode                = mode
        self.point_estimate      = point_estimate
        self.tabpfn_model_config = tabpfn_model_config or {}
        self.temporal_features   = temporal_features
        self.show_progress       = show_progress
        self.is_fitted           = False

    def get_params(self) -> dict:
        """
        Return the adapter's constructor parameters.

        Returns
        -------
        params : dict
            Keys: `model_id`, `context_length`, `mode`, `point_estimate`,
            `tabpfn_model_config`, `temporal_features`, `show_progress`.
            `tabpfn_model_config` is returned as `None` when no additional
            config was set (i.e. when the internal dict is empty).

        """
        return {
            "model_id":            self.model_id,
            "context_length":      self.context_length,
            "mode":                self.mode,
            "point_estimate":      self.point_estimate,
            "tabpfn_model_config": self.tabpfn_model_config or None,
            "temporal_features":   self.temporal_features,
            "show_progress":       self.show_progress,
        }

    def set_params(self, **params) -> TabPFNAdapter:
        """
        Set adapter parameters. Resets the model when a parameter that affects
        the `TabPFNTSPipeline` instance changes; toggling `show_progress` does
        not reset the model.

        Parameters
        ----------
        **params :
            Valid keys: `model_id`, `context_length`, `mode`,
            `point_estimate`, `tabpfn_model_config`, `temporal_features`,
            `show_progress`.

        Returns
        -------
        self : TabPFNAdapter

        """

        def validate(candidate_params: dict) -> dict:
            if "context_length" in candidate_params:
                _validate_positive_int(
                    "context_length", candidate_params["context_length"]
                )
            if "mode" in candidate_params and candidate_params["mode"] not in (
                "local", "client"
            ):
                raise ValueError(
                    f"`mode` must be 'local' or 'client'. "
                    f"Got {candidate_params['mode']!r}."
                )
            if "point_estimate" in candidate_params and candidate_params[
                "point_estimate"
            ] not in ("mean", "median", "mode"):
                raise ValueError(
                    f"`point_estimate` must be 'mean', 'median' or 'mode'. "
                    f"Got {candidate_params['point_estimate']!r}."
                )
            if "tabpfn_model_config" in candidate_params:
                candidate_params["tabpfn_model_config"] = (
                    candidate_params["tabpfn_model_config"] or {}
                )
            if "show_progress" in candidate_params and not isinstance(
                candidate_params["show_progress"], bool
            ):
                raise ValueError(
                    f"`show_progress` must be a bool. "
                    f"Got {candidate_params['show_progress']!r}."
                )
            return candidate_params

        return _apply_set_params(
            self, params,
            validate=validate,
            resets=(
                (
                    {"model_id", "context_length", "mode", "point_estimate",
                     "tabpfn_model_config", "temporal_features"},
                    lambda: setattr(self, "_model", None),
                ),
            ),
        )

    def fit(
        self,
        context: dict[str, pd.Series],
        context_exog: dict[str, pd.DataFrame | pd.Series | None] | None,
    ) -> TabPFNAdapter:
        """
        Store the training series and optional historical exogenous variables.
        No model training occurs since TabPFN-TS is a zero-shot inference
        model.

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
        self : TabPFNAdapter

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
        Generate predictions using TabPFN-TS.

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
        context_exog : dict pandas DataFrame, or None
            Per-series past covariates (already trimmed). They only hold
            columns that also have future values in `exog`: `FoundationModel`
            removes the others.
        exog : dict pandas DataFrame, pandas Series, or None
            Per-series future covariates for the forecast horizon.
        quantiles : list of float or None
            Quantile levels to return. If `None`, a point forecast is
            produced (shape `(steps, 1)`). Accepts any float in `[0, 1]`.

        Returns
        -------
        predictions : dict
            Keys are series names. Each value is a 2-D numpy ndarray of
            shape `(steps, n_quantiles)`.

        """

        self._load_model()

        quantile_list = list(quantiles) if quantiles is not None else None
        tabpfn_quantiles = (
            quantile_list
            if quantile_list is not None
            else [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
        )

        series_names_in = list(context.keys())

        first_series = next(iter(context.values()))
        is_datetime = isinstance(first_series.index, pd.DatetimeIndex)

        if not is_datetime:
            warnings.warn(
                "TabPFNAdapter received series with a non-DatetimeIndex. "
                "TabPFN-TS requires datetime timestamps internally; a "
                "synthetic daily DatetimeIndex (starting 2000-01-01) will be "
                "used. Calendar-based temporal features (CalendarFeature) "
                "will not be meaningful for integer-indexed data. Consider "
                "passing `temporal_features=[]` to disable calendar feature "
                "transforms.",
                # stacklevel=3: TabPFNAdapter.predict → FoundationModel.predict → user
                stacklevel=3,
            )

        context_df = self._build_context_df(
                         series_names = series_names_in,
                         context      = context,
                         context_exog = context_exog,
                         is_datetime  = is_datetime
                     )

        future_df = self._build_future_df(
                        series_names = series_names_in,
                        context      = context,
                        exog         = exog,
                        steps        = steps,
                        is_datetime  = is_datetime
                    )

        _stderr_cm = (
            contextlib.redirect_stderr(io.StringIO())
            if not self.show_progress
            else contextlib.nullcontext()
        )
        with _stderr_cm:
            result_df = self._model.predict_df(
                            context_df = context_df,
                            future_df  = future_df,
                            quantiles  = tabpfn_quantiles,
                        )

        # result_df is a DataFrame with MultiIndex (item_id, timestamp).
        # columns: "target" (str) and quantile levels as float column names.
        predictions: dict[str, np.ndarray] = {}
        for series_name in series_names_in:
            group = result_df.loc[series_name]  # DataFrame indexed by timestamp
            if quantile_list is None:
                predictions[series_name] = group["target"].to_numpy().reshape(-1, 1)
            else:
                predictions[series_name] = group[quantile_list].to_numpy()

        return predictions

    def _load_model(self) -> None:
        """
        Load the `TabPFNTSPipeline` into `self._model` if not already set.

        Returns
        -------
        None

        Notes
        -----
        The pipeline is imported lazily from `tabpfn_time_series` and
        instantiated with the current adapter parameters. This method is a
        no-op when `self._model` is already populated (either by a prior
        call or by the `model` test-injection parameter). A
        `LicenseWarning` is issued after the import succeeds, immediately
        before the pipeline is instantiated. `tabpfn-time-series` must be
        installed; an `ImportError` is raised otherwise.
        """

        if self._model is not None:
            return
        try:
            from tabpfn_time_series import TabPFNMode, TabPFNTSPipeline
        except ImportError as exc:
            raise ImportError(
                f"{self.backend_package} is required for TabPFNAdapter. "
                f'Install it with `pip install "{self.backend_package}"`.'
            ) from exc
        _warn_if_non_commercial(self.model_id)

        kwargs: dict[str, Any] = {
            "max_context_length": self.context_length,
            "tabpfn_mode": (
                TabPFNMode.LOCAL if self.mode == "local" else TabPFNMode.CLIENT
            ),
            "tabpfn_output_selection": self.point_estimate,
        }
        if self.tabpfn_model_config:
            kwargs["tabpfn_model_config"] = self.tabpfn_model_config
        if self.temporal_features is not None:
            kwargs["temporal_features"] = self.temporal_features

        self._model = TabPFNTSPipeline(**kwargs)

    def _get_timestamps(
        self, series: pd.Series, is_datetime: bool
    ) -> pd.DatetimeIndex:
        """
        Return datetime timestamps for a context series.

        For `DatetimeIndex` series the original index is returned. For
        `RangeIndex` series a synthetic daily `DatetimeIndex` starting at
        2000-01-01 is created so that TabPFN-TS's requirement for datetime
        timestamps is satisfied.

        Parameters
        ----------
        series : pandas Series
            The context series.
        is_datetime : bool
            Whether the series has a `DatetimeIndex`.

        Returns
        -------
        timestamps : pandas DatetimeIndex
            Datetime timestamps aligned with the series values.

        """

        if is_datetime:
            return series.index

        return pd.date_range("2000-01-01", periods=len(series), freq="D")

    def _get_future_timestamps(
        self, series: pd.Series, steps: int, is_datetime: bool
    ) -> pd.DatetimeIndex:
        """
        Return datetime timestamps for the forecast horizon.

        For `DatetimeIndex` series the horizon is appended at the inferred
        frequency. For `RangeIndex` series the synthetic daily timeline
        (2000-01-01 + len(context) days) is extended by `steps` days.

        Parameters
        ----------
        series : pandas Series
            The context series (used to determine the end timestamp and
            frequency).
        steps : int
            Number of steps ahead.
        is_datetime : bool
            Whether the series has a `DatetimeIndex`.

        Returns
        -------
        timestamps : pandas DatetimeIndex
            Datetime timestamps for the `steps` forecast steps.

        """

        if is_datetime:
            timestamps = expand_index(series.index, steps=steps)
        else:
            n = len(series)
            timestamps = pd.date_range(
                             start   = pd.Timestamp("2000-01-01") + pd.Timedelta(days=n),
                             periods = steps,
                             freq    = "D",
                         )

        return timestamps

    def _build_context_df(
        self,
        series_names: list,
        context: dict[str, pd.Series],
        context_exog: dict[str, pd.DataFrame | None] | None,
        is_datetime: bool,
    ) -> pd.DataFrame:
        """
        Build a long-format context DataFrame expected by TabPFN-TS.

        Each series' observations become rows with `item_id`, `timestamp`,
        `target`, and optional exogenous covariate columns.

        Parameters
        ----------
        series_names : list
            Ordered list of series names.
        context : dict pandas Series
            Per-series context windows.
        context_exog : dict or None
            Per-series historical exogenous variables.
        is_datetime : bool
            Whether the series have a `DatetimeIndex`.

        Returns
        -------
        context_df : pandas DataFrame
            Long-format DataFrame with columns `item_id`, `timestamp`,
            `target`, and any exogenous columns.

        """

        context_df = []
        for series_name in series_names:
            series = context[series_name]
            n = len(series)
            part = pd.DataFrame({
                "item_id":   np.full(n, series_name),
                "timestamp": np.asarray(self._get_timestamps(series, is_datetime)),
                "target":    series.to_numpy(dtype=float),
            })
            exog_entry = (
                context_exog.get(series_name) if context_exog is not None else None
            )
            if exog_entry is not None:
                part = pd.concat(
                    [part, exog_entry.reset_index(drop=True)], axis=1
                )
            context_df.append(part)

        context_df = pd.concat(context_df, ignore_index=True)

        return context_df

    def _build_future_df(
        self,
        series_names: list,
        context: dict[str, pd.Series],
        exog: dict[str, pd.DataFrame | None] | None,
        steps: int,
        is_datetime: bool,
    ) -> pd.DataFrame:
        """
        Build a long-format future DataFrame expected by TabPFN-TS.

        Each series' forecast horizon becomes rows with `item_id`,
        `timestamp`, and optional future exogenous covariate columns.

        Parameters
        ----------
        series_names : list
            Ordered list of series names.
        context : dict pandas Series
            Per-series context windows (used to derive future timestamps).
        exog : dict or None
            Per-series future exogenous variables covering the forecast
            horizon.
        steps : int
            Number of steps ahead.
        is_datetime : bool
            Whether the series have a `DatetimeIndex`.

        Returns
        -------
        future_df : pandas DataFrame
            Long-format DataFrame with columns `item_id`, `timestamp`, and
            any future exogenous columns.

        """

        future_df = []
        for series_name in series_names:
            series = context[series_name]
            part = pd.DataFrame({
                "item_id":   np.full(steps, series_name),
                "timestamp": np.asarray(
                    self._get_future_timestamps(series, steps, is_datetime)
                ),
            })
            future_exog = exog.get(series_name) if exog is not None else None
            if future_exog is not None:
                part = pd.concat(
                    [part, future_exog.reset_index(drop=True)], axis=1
                )
            future_df.append(part)

        future_df = pd.concat(future_df, ignore_index=True)

        return future_df


class T0Adapter(_AdapterBase):
    """
    Adapter for The Forecasting Company T0 foundation models.

    Parameters
    ----------
    model_id : str
        HuggingFace model ID, e.g. "theforecastingcompany/t0-alpha".
    model : T0Forecaster, default None
        Pre-loaded model instance. If `None`, the model is loaded lazily
        on the first call to `predict`.
    context_length : int, default 8192
        Maximum number of historical observations to use as context. At fit
        time only the last `context_length` observations are stored. At
        predict time, if `context` is longer than `context_length` it is
        trimmed to this length; if it is shorter, all available observations
        are used as-is. Must be a positive integer.
    device_map : str, default 'auto'
        Device placement for the model. `"auto"` selects the best
        available accelerator (CUDA > MPS > CPU). Also accepts explicit
        values such as `"cuda"`, `"mps"`, or `"cpu"`.
    torch_dtype : object, default None
        Torch dtype used for mixed-precision inference, passed to
        `T0Forecaster.from_pretrained` as `dtype`. With `torch.bfloat16` or
        `torch.float16` the predictions are computed under autocast, while
        the weights stay in `float32`. With `None`, or any other dtype,
        inference runs in `float32`.

    Attributes
    ----------
    model_id : str
        HuggingFace model ID.
    context_ : dict
        Stored training series after fitting.
    context_exog_ : dict
        Stored historical exogenous variables after fitting.
    context_length : int
        Maximum number of historical observations used as context.
    device_map : str
        Device map string for model loading.
    torch_dtype : object
        Torch dtype for model loading.
    supports_heterogeneous_covariates : bool
        Whether series with different covariate columns can be forecast in
        the same backend call. `False` for T0, which takes the covariates of
        all the series as a single array: a covariate that a series lacks
        would be a row of missing values that can change its forecast, so
        `FoundationModel` groups the series by covariate signature and calls
        `predict` once per group.
    requires_equal_length_context : bool
        Whether the backend needs every series of a call to have the same
        context length. `True` for T0, which takes the context of all the
        series as a single array: `FoundationModel` left-pads `context` and
        `context_exog` with NaN to the length of the longest series of the
        call, and indexes them by a positional pandas RangeIndex. T0 reads
        that padding as padding, not as missing observations
        (`trim_leading_missing=True`), so the forecast of a series does not
        depend on the length of the others. History and future exog are
        joined by position.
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
        `None` for T0: the weights are downloaded from `model_id`.
    weights_in_hf_cache : bool
        Whether the downloaded weights are stored in the Hugging Face Hub
        cache, under `weights_repo_id`.
    backend_package : str
        Package that provides the backend, as passed to `pip install`.
    default_model_id : str
        Model ID used by default for this adapter (e.g. by skforecast
        documentation and tools that need a concrete checkpoint).
    is_fitted : bool
        Whether the adapter has been fitted.

    Notes
    -----
    T0 conditions on covariates that are known over both the context and the
    forecast horizon (future-known covariates). skforecast exogenous variables
    map exactly onto this channel: their historical values (`context_exog`,
    aligned to the context) are concatenated with their future values (`exog`,
    aligned to the horizon) to form the `[context + horizon]` covariate stream
    that T0 expects. Covariates must be numeric; encode categoricals as numbers
    before passing them. A series with no future exog is forecast without
    covariates.

    NaN values before the first observation of a series are treated as
    padding (`trim_leading_missing=True`), the rest as missing observations.
    The other inference options of `T0Forecaster.predict` keep the default
    of the installed `tfc-t0`. Since `tfc-t0` 0.6.1, a covariate whose
    observed values are all equal over the context of a series is ignored
    for that series (`drop_constant_covariates`).

    `tfc-t0` 0.6 or later is required, with its PyTorch runtime (the `torch`
    extra).

    References
    ----------
    .. [1] https://github.com/theforecastingcompany/tfc-t0
    
    .. [2] https://huggingface.co/theforecastingcompany/t0-alpha

    """

    supported_quantiles: list[float] | None = None
    allow_exog: bool = True
    supports_past_only_covariates: bool = False
    supports_categorical_covariates: bool = False
    supports_heterogeneous_covariates: bool = False
    requires_equal_length_context: bool = True
    max_series_per_call: int | None = None
    supports_nan_in_series: bool = True
    requires_hf_auth: bool = False
    requires_provider_auth: bool = False
    weights_repo_id: str | None = None
    weights_in_hf_cache: bool = True
    backend_package: str = "tfc-t0[torch]>=0.6"
    default_model_id: str = "theforecastingcompany/t0-alpha"

    def __init__(
        self,
        model_id: str,
        *,
        model: Any | None = None,
        context_length: int = 8192,
        device_map: str = "auto",
        torch_dtype: Any | None = None,
    ) -> None:
        """
        Initialise the adapter.

        Parameters
        ----------
        model_id : str
            HuggingFace model ID, e.g. "theforecastingcompany/t0-alpha".
        model : T0Forecaster, default None
            Pre-loaded model instance. If `None`, the model is loaded
            lazily on the first call to `predict`.
        context_length : int, default 8192
            Maximum number of historical observations to retain as context.
            At `fit` time only the last `context_length` observations of
            `series` (and `exog`) are stored. At `predict` time, if `context`
            is longer than `context_length` it is trimmed to this length
            before inference; if it is shorter, all available observations
            are passed as-is. Must be a positive integer.
        device_map : str, default 'auto'
            Device placement for the model. `"auto"` selects the best
            available accelerator (CUDA > MPS > CPU). Also accepts explicit
            values such as `"cuda"`, `"mps"`, or `"cpu"`.
        torch_dtype : object, default None
            Torch dtype used for mixed-precision inference, passed to
            `T0Forecaster.from_pretrained` as `dtype`. With `torch.bfloat16`
            or `torch.float16` the predictions are computed under autocast,
            while the weights stay in `float32`. With `None`, or any other
            dtype, inference runs in `float32`.

        """

        _validate_positive_int("context_length", context_length)

        self.model_id       = model_id
        self._model         = model
        self.context_       = None
        self.context_exog_  = None
        self.context_length = context_length
        self.device_map     = device_map
        self.torch_dtype    = torch_dtype
        self.is_fitted      = False

    def get_params(self) -> dict:
        """
        Return the adapter's constructor parameters.

        Returns
        -------
        params : dict
            Keys: `model_id`, `context_length`, `device_map`, `torch_dtype`.

        """
        return {
            'model_id':       self.model_id,
            'context_length': self.context_length,
            'device_map':     self.device_map,
            'torch_dtype':    self.torch_dtype,
        }

    def set_params(self, **params) -> T0Adapter:
        """
        Set adapter parameters. Resets the model when a device, dtype, or
        model_id param changes, since those are baked into the loaded model.

        Parameters
        ----------
        **params :
            Valid keys: `model_id`, `context_length`, `device_map`,
            `torch_dtype`.

        Returns
        -------
        self : T0Adapter

        """

        def validate(candidate_params: dict) -> dict:
            if "context_length" in candidate_params:
                _validate_positive_int(
                    "context_length", candidate_params["context_length"]
                )
            return candidate_params

        return _apply_set_params(
            self, params,
            validate=validate,
            resets=(
                (
                    {"model_id", "device_map", "torch_dtype"},
                    lambda: setattr(self, "_model", None),
                ),
            ),
        )

    def fit(
        self,
        context: dict[str, pd.Series],
        context_exog: dict[str, pd.DataFrame | pd.Series | None] | None,
    ) -> T0Adapter:
        """
        Store the training series and optional historical exogenous variables.
        No model training occurs since T0 is a zero-shot inference model.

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
        self : T0Adapter

        """

        return super().fit(context=context, context_exog=context_exog)

    def predict(
        self,
        steps: int,
        context: dict[str, pd.Series],
        context_exog: dict[str, pd.DataFrame | pd.Series | None] | None,
        exog: dict[str, pd.DataFrame | pd.Series | None] | None,
        quantiles: list[float] | tuple[float, ...] | None
    ) -> dict[str, np.ndarray]:
        """
        Generate predictions using the T0 model.

        All input normalization, validation, context trimming, padding and
        grouping of the series by covariate signature is performed upstream
        by `FoundationModel`; this method receives pre-processed dicts only.

        Parameters
        ----------
        steps : int
            Number of steps ahead to forecast.
        context : dict
            Per-series context windows (already trimmed to `context_length`),
            left-padded with NaN to a common length and indexed by a
            positional pandas RangeIndex.
        context_exog : dict
            Per-series past covariates (already trimmed), left-padded and
            indexed like `context`. They only hold columns that also have
            future values in `exog`: `FoundationModel` removes the others.
        exog : dict
            Per-series future covariates for the forecast horizon. Every
            series of a call has the same covariate columns.
        quantiles : list of float or None
            Quantile levels to return, in the requested order. If `None`, a
            point forecast (median, quantile 0.5) is produced.

        Returns
        -------
        predictions : dict
            Keys are series names. Each value is a 2-D array of shape
            `(steps, n_quantiles)` with columns ordered to match `quantiles`.

        """

        # NOTE: the model is loaded lazily here so that the adapter can be
        # instantiated and fitted without requiring tfc-t0 to be installed.
        self._load_model()

        requested = list(quantiles) if quantiles is not None else [0.5]
        # T0 requires sorted, unique levels in (0, 1); query those, then
        # reindex the columns back to the order the caller asked for.
        query_levels = sorted(set(requested))

        # All series of the call are forecast in a single batched call.
        # `FoundationModel` left-pads the context of every series to the same
        # length (`requires_equal_length_context=True`) with NaN, so the
        # forecast origin aligns at the end of the window for every series.
        series_names = list(context.keys())
        context_batch = np.stack([
            context[series_name].to_numpy(dtype=np.float32, na_value=np.nan)
            for series_name in series_names
        ])
        context_length = context_batch.shape[1]

        future_covariates = self._build_future_covariates(
            series_names   = series_names,
            context_exog   = context_exog,
            exog           = exog,
            context_length = context_length,
            steps          = steps,
        )

        # `trim_leading_missing=True` makes T0 read the NaN before the first
        # observation of a series as padding instead of missing observations:
        # otherwise the forecast of a series depends on how much it was
        # padded, that is, on the length of the other series of the call.
        forecast = self._model.predict(
            context_batch,
            horizon              = steps,
            quantile_levels      = query_levels,
            future_covariates    = future_covariates,
            trim_leading_missing = True,
        )

        q_arr = _tensor_to_numpy(forecast.quantiles)

        quantile_column_indices = [query_levels.index(q) for q in requested]
        return {
            series_name: q_arr[i][:, quantile_column_indices]
            for i, series_name in enumerate(series_names)
        }

    def _load_model(self) -> None:
        """
        Load the T0 model into `self._model` if not already set.

        Returns
        -------
        None

        Notes
        -----
        The model is imported lazily from `t0` and loaded via
        `T0Forecaster.from_pretrained`, then moved to the resolved device and
        switched to eval mode. This method is a no-op when `self._model` is
        already populated. An `ImportError` is raised if `tfc-t0` is not
        installed, if the installed version is older than 0.6 (the API of
        `T0Forecaster.predict` used by the adapter), or if its PyTorch
        runtime cannot be imported (since `tfc-t0` 0.6 it is the optional
        `torch` extra). An `OSError` is raised if
        `T0Forecaster.from_pretrained` fails to build the model because the
        configuration of the checkpoint could not be downloaded.

        `torch_dtype` is passed to `T0Forecaster.from_pretrained` as `dtype`
        and not applied with `model.to(dtype)`: T0 keeps its weights in
        `float32` and runs the forward pass under autocast, so casting the
        weights makes `predict` fail.

        When the repository's `config.json` cannot be downloaded (e.g. a
        wrong model ID, no network connection, or a gated repository whose
        license has not been accepted),
        `huggingface_hub`'s `from_pretrained` silently swallows the download
        failure and falls back to instantiating the model with no
        constructor arguments, raising a confusing `TypeError` about missing
        hyperparameters. That `TypeError` is caught here and re-raised as a
        clearer `OSError` pointing to the likely cause.

        """

        if self._model is not None:
            return

        try:
            import t0  # noqa: F401
        except ImportError as exc:
            raise ImportError(
                f"tfc-t0 is required for T0Adapter. "
                f'Install it with `pip install "{self.backend_package}"`.'
            ) from exc

        from importlib.metadata import PackageNotFoundError, version

        try:
            installed = version("tfc-t0")
        except PackageNotFoundError:
            installed = None

        # Only the numeric components are compared, so that pre-releases
        # (`0.6.0rc1`) are accepted. Without metadata the check is skipped.
        release = tuple(
            int(part) for part in re.findall(r"\d+", installed or "")[:2]
        )
        if release and release < (0, 6):
            raise ImportError(
                f"T0Adapter requires `tfc-t0>=0.6`, but tfc-t0 {installed} is "
                f"installed. Upgrade with "
                f'`pip install -U "{self.backend_package}"`.'
            )

        # Since tfc-t0 0.6 the PyTorch runtime is an optional extra: `t0`
        # imports without torch, but `T0Forecaster` does not.
        try:
            from t0 import T0Forecaster
        except ImportError as exc:
            raise ImportError(
                f"tfc-t0 is installed but its PyTorch runtime could not be "
                f"imported ({exc}). Install it with "
                f'`pip install "{self.backend_package}"`.'
            ) from exc

        model_kwargs = {} if self.torch_dtype is None else {"dtype": self.torch_dtype}
        try:
            model = T0Forecaster.from_pretrained(self.model_id, **model_kwargs)
        except TypeError as exc:
            raise OSError(
                f"Could not load model '{self.model_id}' from the Hugging "
                f"Face Hub. Its configuration could not be downloaded: "
                f"check the model ID and the network connection. If the "
                f"repository is gated, visit "
                f"https://huggingface.co/{self.model_id} while logged in "
                f"to accept its license, then authenticate locally (`hf "
                f"auth login` or the `HF_TOKEN` environment variable) "
                f"before retrying."
            ) from exc

        device = _resolve_torch_device(self.device_map)
        model = model.to(device)
        self._model = model.eval()

    def _build_future_covariates(
        self,
        series_names: list[str],
        context_exog: dict[str, pd.DataFrame | pd.Series | None] | None,
        exog: dict[str, pd.DataFrame | pd.Series | None] | None,
        context_length: int,
        steps: int,
    ) -> np.ndarray | None:
        """
        Assemble T0's batched `[n_series, n_covariates, context_length + steps]`
        covariate array from per-series past and future exogenous values.

        Every series of a call has the same covariate columns
        (`FoundationModel` removes the historical columns without future
        values and groups the series by covariate signature), so the
        columns, and their order, are those of the first series. For each
        series and column the historical values (from `context_exog`) are
        placed flush against the forecast origin and the future values (from
        `exog`) cover the horizon. Every unfilled cell (a padded timestep, or
        a column without historical values) stays NaN.

        Parameters
        ----------
        series_names : list of str
            Series order defining the batch rows.
        context_exog : dict or None
            Per-series historical exogenous values aligned to each context.
        exog : dict or None
            Per-series future-known exogenous values covering the horizon.
        context_length : int
            Width of the (left-padded) context window.
        steps : int
            Number of forecast steps.

        Returns
        -------
        future_covariates : numpy ndarray or None
            Array of shape `(n_series, n_covariates, context_length + steps)`,
            or `None` when the series have no future exog.

        """

        if exog is None or exog.get(series_names[0]) is None:
            return None

        future_frames = {
            series_name: (
                exog[series_name]
                if isinstance(exog[series_name], pd.DataFrame)
                else exog[series_name].to_frame()
            )
            for series_name in series_names
        }
        columns = list(future_frames[series_names[0]].columns)

        total_length = context_length + steps
        covariates = np.full(
            (len(series_names), len(columns), total_length), np.nan, dtype=np.float32
        )
        for row, series_name in enumerate(series_names):
            future_df = future_frames[series_name]
            past_df = None
            if context_exog is not None and context_exog.get(series_name) is not None:
                ctx = context_exog[series_name]
                past_df = ctx if isinstance(ctx, pd.DataFrame) else ctx.to_frame()
            for j, col in enumerate(columns):
                future_values = self._to_float_array(future_df[col])
                covariates[row, j, context_length:context_length + future_values.shape[0]] = future_values
                if past_df is not None and col in past_df.columns:
                    past_values = self._to_float_array(past_df[col])
                    covariates[row, j, context_length - past_values.shape[0]:context_length] = past_values

        return covariates

    @staticmethod
    def _to_float_array(col_data: pd.Series) -> np.ndarray:
        """
        Convert a numeric or boolean covariate column to a `float32` array.

        Parameters
        ----------
        col_data : pandas Series
            A single covariate column.

        Returns
        -------
        col_array : numpy ndarray
            1-D `float32` array.

        Notes
        -----
        A `ValueError` is raised if the column is neither numeric nor
        boolean. T0 only conditions on numeric covariates; categoricals must
        be encoded as numbers.

        """

        if pd.api.types.is_numeric_dtype(col_data) or pd.api.types.is_bool_dtype(col_data):
            return col_data.to_numpy(dtype=np.float32, na_value=np.nan)

        raise ValueError(
            f"T0Adapter supports only numeric covariates. Column "
            f"{col_data.name!r} has dtype {col_data.dtype}. Encode categorical "
            f"covariates as numeric values before passing them."
        )


class TSICLAdapter(_AdapterBase):
    """
    Adapter for EDF Lab TS-ICL foundation model.

    Parameters
    ----------
    model_id : str
        Model ID, e.g. `"taharnbl/TS-ICL"`. Used only to resolve this
        adapter; the underlying checkpoint is always downloaded from the
        `taharnbl/TS-ICL` Hugging Face repository, controlled by
        `checkpoint_version`.
    model : object, default None
        Pre-instantiated `TSICL` model instance. If `None`, a new instance
        is created lazily on the first call to `predict`. Intended for
        testing only.
    checkpoint_version : str, default 'tsicl-v1.ckpt'
        Checkpoint filename to download from the `taharnbl/TS-ICL`
        Hugging Face repository.
    context_length : int, default 4096
        Maximum number of historical observations to use as context. At fit
        time only the last `context_length` observations are stored. At
        predict time, if `context` is longer than `context_length` it is
        trimmed to this length; if it is shorter, all available observations
        are used as-is. Must be a positive integer.
    device : str, default 'auto'
        Device placement for inference. `"auto"` selects the best available
        accelerator (CUDA > MPS > CPU). Also accepts explicit values such as
        `"cuda"`, `"mps"`, or `"cpu"`. Note that TS-ICL currently falls back
        to CPU whenever CUDA is unavailable, so `"mps"` has no effect on
        Apple Silicon.
    allow_auto_download : bool, default True
        Whether to allow automatic download of the checkpoint from Hugging
        Face Hub if it is not already cached locally.

    Attributes
    ----------
    model_id : str
        Model ID.
    context_ : dict
        Stored training series after fitting.
    context_exog_ : dict
        Stored historical exogenous variables after fitting.
    checkpoint_version : str
        Checkpoint filename downloaded from Hugging Face Hub.
    context_length : int
        Maximum number of historical observations used as context.
    device : str
        Device placement for inference.
    allow_auto_download : bool
        Whether automatic checkpoint download is allowed.
    supports_heterogeneous_covariates : bool
        Whether series with different covariate columns can be forecast in
        the same backend call. `False` for TS-ICL: `FoundationModel` groups
        the series by covariate signature and calls `predict` once per group.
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
        `'taharnbl/TS-ICL'` for TS-ICL: the backend downloads its
        checkpoints from that repository whatever the `model_id`.
    weights_in_hf_cache : bool
        Whether the downloaded weights are stored in the Hugging Face Hub
        cache, under `weights_repo_id`.
    backend_package : str
        Package that provides the backend, as passed to `pip install`.
    default_model_id : str
        Model ID used by default for this adapter (e.g. by skforecast
        documentation and tools that need a concrete checkpoint).
    is_fitted : bool
        Whether the adapter has been fitted.

    Notes
    -----
    TS-ICL conditions on covariates that are known over the context, the
    forecast horizon, or both. skforecast exogenous variables map directly
    onto this channel: historical values (`context_exog`) are forwarded as
    `past_covariates` and future values (`exog`) as `future_covariates`.
    Covariates must be numeric; encode categoricals as numbers before
    passing them.

    TS-ICL only supports quantile levels on a 0.01 grid in `[0.01, 0.99]`
    (i.e. a subset of `[0.01, 0.02, ..., 0.99]`); requesting any other level
    raises a `ValueError` from the underlying library.

    References
    ----------
    .. [1] https://github.com/EDF-Lab/ts-icl

    .. [2] https://huggingface.co/taharnbl/TS-ICL

    """

    # Validation of this grid is delegated to the tsicl library.
    supported_quantiles: list[float] = [round(0.01 * i, 2) for i in range(1, 100)]
    allow_exog: bool = True
    supports_past_only_covariates: bool = True
    supports_categorical_covariates: bool = False
    supports_heterogeneous_covariates: bool = False
    requires_equal_length_context: bool = False
    max_series_per_call: int | None = None
    supports_nan_in_series: bool = True
    requires_hf_auth: bool = False
    requires_provider_auth: bool = False
    weights_repo_id: str | None = "taharnbl/TS-ICL"
    weights_in_hf_cache: bool = True
    backend_package: str = "tsicl"
    default_model_id: str = "taharnbl/TS-ICL"

    def __init__(
        self,
        model_id: str,
        *,
        model: Any | None = None,
        checkpoint_version: str = "tsicl-v1.ckpt",
        context_length: int = 4096,
        device: str = "auto",
        allow_auto_download: bool = True,
    ) -> None:
        """
        Initialise the adapter.

        Parameters
        ----------
        model_id : str
            Model ID, e.g. `"taharnbl/TS-ICL"`. Used only to resolve this
            adapter.
        model : object, default None
            Pre-instantiated `TSICL` model instance. If `None`, a new
            instance is created lazily on the first call to `predict`.
        checkpoint_version : str, default 'tsicl-v1.ckpt'
            Checkpoint filename to download from the `taharnbl/TS-ICL`
            Hugging Face repository.
        context_length : int, default 4096
            Maximum number of historical observations to retain as context.
            At `fit` time only the last `context_length` observations of
            `series` (and `exog`) are stored. At `predict` time, if
            `context` is longer than `context_length` it is trimmed to
            this length before inference; if it is shorter, all available
            observations are passed as-is. Must be a positive integer.
        device : str, default 'auto'
            Device placement for inference. `"auto"` selects the best
            available accelerator (CUDA > MPS > CPU).
        allow_auto_download : bool, default True
            Whether to allow automatic download of the checkpoint from
            Hugging Face Hub if it is not already cached locally.

        """

        _validate_positive_int("context_length", context_length)

        self.model_id             = model_id
        self._model               = model
        self._resolved_device     = None
        self.context_             = None
        self.context_exog_        = None
        self.checkpoint_version   = checkpoint_version
        self.context_length       = context_length
        self.device               = device
        self.allow_auto_download  = allow_auto_download
        self.is_fitted            = False

    def get_params(self) -> dict:
        """
        Return the adapter's constructor parameters.

        Returns
        -------
        params : dict
            Keys: `model_id`, `checkpoint_version`, `context_length`,
            `device`, `allow_auto_download`.

        """
        return {
            'model_id':             self.model_id,
            'checkpoint_version':   self.checkpoint_version,
            'context_length':       self.context_length,
            'device':               self.device,
            'allow_auto_download':  self.allow_auto_download,
        }

    def set_params(self, **params) -> TSICLAdapter:
        """
        Set adapter parameters. Resets the model when `checkpoint_version`
        or `allow_auto_download` changes, since those control which
        checkpoint is loaded.

        Parameters
        ----------
        **params :
            Valid keys: `model_id`, `checkpoint_version`, `context_length`,
            `device`, `allow_auto_download`.

        Returns
        -------
        self : TSICLAdapter

        """

        def validate(candidate_params: dict) -> dict:
            if "context_length" in candidate_params:
                _validate_positive_int(
                    "context_length", candidate_params["context_length"]
                )
            return candidate_params

        return _apply_set_params(
            self, params,
            validate=validate,
            resets=(
                (
                    {"checkpoint_version", "allow_auto_download"},
                    lambda: setattr(self, "_model", None),
                ),
                ({"device"}, lambda: setattr(self, "_resolved_device", None)),
            ),
        )

    def fit(
        self,
        context: dict[str, pd.Series],
        context_exog: dict[str, pd.DataFrame | pd.Series | None] | None,
    ) -> TSICLAdapter:
        """
        Store the training series and optional historical exogenous variables.
        No model training occurs since TS-ICL is a zero-shot inference model.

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
        self : TSICLAdapter

        """

        return super().fit(context=context, context_exog=context_exog)

    def predict(
        self,
        steps: int,
        context: dict[str, pd.Series],
        context_exog: dict[str, pd.DataFrame | pd.Series | None] | None,
        exog: dict[str, pd.DataFrame | pd.Series | None] | None,
        quantiles: list[float] | tuple[float, ...] | None
    ) -> dict[str, np.ndarray]:
        """
        Generate predictions using the TS-ICL model.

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
        context_exog : dict
            Per-series past covariates (already trimmed).
        exog : dict
            Per-series future covariates for the forecast horizon.
        quantiles : list of float or None
            Quantile levels to return. If `None`, a point forecast
            (median, quantile 0.5) is produced.

        Returns
        -------
        predictions : dict
            Keys are series names. Each value is a 2-D array of shape
            `(steps, n_quantiles)`.

        """

        # NOTE: the model is loaded lazily here so that the adapter can be
        # instantiated and fitted without requiring tsicl to be installed.
        self._load_model()

        import torch

        quantile_list = list(quantiles) if quantiles is not None else None
        query_levels = quantile_list if quantile_list is not None else [0.5]

        series_names_in = list(context.keys())
        inputs_list = [
            self._build_tsicl_input(
                context      = context[series_name].to_numpy(),
                context_exog = (
                    context_exog.get(series_name) if context_exog is not None else None
                ),
                exog         = exog.get(series_name) if exog is not None else None,
            )
            for series_name in series_names_in
        ]

        if self._resolved_device is None:
            self._resolved_device = _resolve_torch_device(self.device)
        device = torch.device(self._resolved_device)

        _, quantile_preds = self._model.forecast(
            inputs            = inputs_list,
            prediction_length = steps,
            quantile_levels   = query_levels,
            context_length    = self.context_length,
            device            = device,
            denormalize       = True,
            squeeze_output    = False,
        )

        predictions: dict[str, np.ndarray] = {}
        for i, series_name in enumerate(series_names_in):
            q_arr = _tensor_to_numpy(quantile_preds[i])
            predictions[series_name] = q_arr[0]  # drop the single-variate dim

        return predictions

    def _load_model(self) -> None:
        """
        Load the TS-ICL model into `self._model` if not already set.

        Returns
        -------
        None

        Notes
        -----
        The model is imported lazily from `tsicl` and instantiated via
        `TSICL(checkpoint_version=..., allow_auto_download=...)`, which
        downloads (or loads from cache) the checkpoint from the
        `taharnbl/TS-ICL` Hugging Face repository. This method is a no-op
        when `self._model` is already populated. A `LicenseWarning` is
        issued after the import succeeds, immediately before the checkpoint
        is loaded. `tsicl` must be installed; an `ImportError` is raised
        otherwise.

        """

        if self._model is not None:
            return
        try:
            from tsicl import TSICL
        except ImportError as exc:
            raise ImportError(
                f"{self.backend_package} is required for TSICLAdapter. "
                f"Install it with `pip install {self.backend_package}`."
            ) from exc

        _warn_if_non_commercial(self.model_id)

        self._model = TSICL(
            checkpoint_version   = self.checkpoint_version,
            allow_auto_download  = self.allow_auto_download,
        )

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
        A `ValueError` is raised if the column is neither numeric nor
        boolean. TS-ICL only conditions on numeric covariates; categoricals
        must be encoded as numbers.

        """

        if isinstance(col_data, pd.Series):
            if pd.api.types.is_numeric_dtype(col_data) or pd.api.types.is_bool_dtype(col_data):
                return col_data.to_numpy(dtype=np.float32, na_value=np.nan)
            raise ValueError(
                f"TSICLAdapter supports only numeric covariates. Column "
                f"{col_data.name!r} has dtype {col_data.dtype}. Encode "
                f"categorical covariates as numeric values before passing them."
            )

        arr = np.asarray(col_data)
        if arr.dtype.kind in ("i", "u", "f", "b"):  # integer, unsigned int, float, bool
            return arr.astype(np.float32)

        raise ValueError(
            f"TSICLAdapter supports only numeric covariates. Got array of "
            f"dtype {arr.dtype}. Encode categorical covariates as numeric "
            f"values before passing them."
        )

    def _build_tsicl_input(
        self,
        context: np.ndarray,
        context_exog: pd.DataFrame | pd.Series | None = None,
        exog: pd.DataFrame | pd.Series | None = None,
    ) -> dict[str, Any]:
        """
        Build the input dict consumed by `TSICL.forecast`.

        Parameters
        ----------
        context : numpy ndarray
            1-D array of observed time series values used as context. Must be
            castable to `float32`.
        context_exog : pandas DataFrame, pandas Series, default None
            Historical exogenous variables whose index is aligned to
            `context`. Each column (or the single Series, referenced by
            its name) becomes an entry in the returned "past_covariates"
            dict. Must be numeric or boolean.
        exog : pandas DataFrame, pandas Series, default None
            Future-known exogenous variables covering the forecast horizon.
            Must have exactly `steps` rows. Each column becomes an entry in
            the returned "future_covariates" dict. Must be numeric or
            boolean.

        Returns
        -------
        input_dict : dict
            Dictionary with mandatory key "target" (1-D `float32`
            `numpy ndarray`) and optional keys "past_covariates" and
            "future_covariates", each mapping column names to 1-D
            `float32` arrays.

        """

        input_dict = {"target": np.asarray(context, dtype=np.float32)}
        if context_exog is not None:
            df = (
                context_exog
                if isinstance(context_exog, pd.DataFrame)
                else context_exog.to_frame()
            )
            input_dict["past_covariates"] = {
                col: TSICLAdapter._to_covariate_array(df[col]) for col in df.columns
            }
        if exog is not None:
            df = (
                exog
                if isinstance(exog, pd.DataFrame)
                else exog.to_frame()
            )
            input_dict["future_covariates"] = {
                col: TSICLAdapter._to_covariate_array(df[col]) for col in df.columns
            }

        return input_dict


class NoriAdapter(_AdapterBase):
    """
    Adapter for Synthefy Nori zero-shot tabular foundation models.

    Nori is a tabular regression foundation model that predicts via in-context
    learning: given labeled context rows it predicts query rows in a single
    forward pass, with no task-specific training or fine-tuning. This adapter
    frames forecasting as tabular regression: each series is featurized (running
    index, calendar features, Fourier seasonal terms, and optional known-future
    covariates) and a `NoriRegressor` predicts the forecast horizon zero-shot.

    Parameters
    ----------
    model_id : str
        Model ID, e.g. `"Synthefy/Nori"` (6M), `"Synthefy/Nori-30M"` or
        `"Synthefy/Nori-100M"`. Used to resolve this adapter and, unless
        overridden in `nori_config`, to select the checkpoint downloaded from
        HuggingFace.
    model : object, default None
        Pre-instantiated `NoriRegressor` instance. If `None`, a new instance
        is created lazily on the first call to `predict`. Intended for testing
        only.
    context_length : int, default 4096
        Maximum number of historical observations to use as context rows. At fit
        time only the last `context_length` observations are stored. At predict
        time, if `context` is longer than `context_length` it is trimmed to this
        length; if it is shorter, all available observations are used as-is. Must
        be a positive integer.
    point_estimate : str, default 'mean'
        Method used to derive the point forecast from Nori's predictive
        distribution. Accepted values: `'mean'`, `'median'`, `'mode'`.
    add_calendar_features : bool, default True
        If `True`, add calendar features (month, day, day-of-week, day-of-year,
        quarter, hour) when the series has a `DatetimeIndex`. Ignored for
        `RangeIndex` series.
    n_fourier_terms : int, default 2
        Number of Fourier (sin/cos) seasonal harmonics added on the yearly and
        weekly cycles for datetime series (or on the running index for
        `RangeIndex` series). Set `0` to disable. Must be a non-negative integer.
    nori_config : dict, default None
        Keyword arguments forwarded verbatim to `NoriRegressor` at instantiation
        (e.g. `device`, `token`, `augmentations`). The checkpoint defaults to
        `model_id` and can be overridden here with `model` (a registry name such
        as `'nori-6m'` or a HuggingFace repo id) or `model_path` (a local
        checkpoint file, which takes precedence over `model`).

    Attributes
    ----------
    model_id : str
        Model ID.
    context_ : dict
        Stored training series after fitting.
    context_exog_ : dict
        Stored historical exogenous variables after fitting.
    context_length : int
        Maximum number of historical observations used as context.
    point_estimate : str
        Point forecast method.
    add_calendar_features : bool
        Whether calendar features are added for datetime series.
    n_fourier_terms : int
        Number of Fourier seasonal harmonics added.
    nori_config : dict
        Additional configuration forwarded to `NoriRegressor`.
    supports_heterogeneous_covariates : bool
        Whether series with different covariate columns can be forecast in
        the same backend call. `True`: every series is fitted and predicted
        in its own `NoriRegressor` call.
    requires_equal_length_context : bool
        Whether the backend needs every series of a call to have the same
        context length, so that `FoundationModel` left-pads them with NaN.
        `False`: each series is passed with its own length.
    max_series_per_call : int, None
        Maximum number of series sent to the backend in one call. `None`:
        `FoundationModel` sends every series of a group in one call.
    supports_nan_in_series : bool
        Whether the backend accepts NaN values in the series used as
        context. `True`: `NoriRegressor` rejects NaN, so the adapter drops
        the context rows whose target (or any feature) is NaN before the
        in-context fit.
    supports_categorical_covariates : bool
        Whether the backend supports non-numeric covariates natively, so
        they do not have to be encoded as numbers. `False` also when the
        adapter forwards them unchanged but skforecast does not verify how
        the backend handles them.
    supported_quantiles : list, None
        Quantile levels accepted by the backend. `None` means any level in
        `(0, 1)`.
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
        `None` for Nori: `model_id` is forwarded to the backend as the
        checkpoint to load.
    weights_in_hf_cache : bool
        Whether the downloaded weights are stored in the Hugging Face Hub
        cache, under `weights_repo_id`.
    backend_package : str
        Package that provides the backend, as passed to `pip install`.
    default_model_id : str
        Model ID used by default for this adapter (e.g. by skforecast
        documentation and tools that need a concrete checkpoint).
    is_fitted : bool
        Whether the adapter has been fitted.
    _model : object
        Internal `NoriRegressor` instance. `None` until the first call to
        `predict`, after which it is cached for reuse.

    Notes
    -----
    Nori supports arbitrary quantile levels (any float strictly in `(0, 1)`),
    unlike models with fixed quantile sets such as TimesFM or Moirai. A
    `bar_distribution` checkpoint does not support quantiles.

    Covariate support is available for *known-future* covariates: columns present
    in both the historical context and the forecast horizon are used as features.
    Covariates without future values are ignored: `FoundationModel` removes
    them before calling the adapter. Covariates must be numeric; encode
    categoricals as numbers before passing them.

    Series with a `RangeIndex` are accepted; only running-index and
    Fourier(index) features are meaningful there (calendar features are skipped).

    References
    ----------
    .. [1] https://github.com/Synthefy/synthefy-nori

    .. [2] https://huggingface.co/Synthefy/Nori

    .. [3] https://docs.synthefy.com/nori/

    """

    supported_quantiles: list[float] | None = None
    allow_exog: bool = True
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
    backend_package: str = "synthefy-nori"
    default_model_id: str = "Synthefy/Nori"

    def __init__(
        self,
        model_id: str,
        *,
        model: Any | None = None,
        context_length: int = 4096,
        point_estimate: str = "mean",
        add_calendar_features: bool = True,
        n_fourier_terms: int = 2,
        nori_config: dict[str, Any] | None = None,
    ) -> None:
        """
        Initialise the adapter.

        Parameters
        ----------
        model_id : str
            Model ID, e.g. `"Synthefy/Nori"`.
        model : object, default None
            Pre-instantiated `NoriRegressor` instance. If `None`, a new
            instance is created lazily on the first call to `predict`.
            Intended for testing only.
        context_length : int, default 4096
            Maximum number of historical observations to retain as context.
            At `fit` time only the last `context_length` observations of
            `series` (and `exog`) are stored. At `predict` time, if `context`
            is longer than `context_length` it is trimmed to this length
            before inference; if it is shorter, all available observations are
            passed as-is. Must be a positive integer.
        point_estimate : str, default 'mean'
            Method used to derive the point forecast. Accepted values:
            `'mean'`, `'median'`, `'mode'`.
        add_calendar_features : bool, default True
            If `True`, add calendar features when the series has a
            `DatetimeIndex`. Ignored for `RangeIndex` series.
        n_fourier_terms : int, default 2
            Number of Fourier seasonal harmonics added. Set `0` to disable.
            Must be a non-negative integer.
        nori_config : dict, default None
            Keyword arguments forwarded verbatim to `NoriRegressor` at
            instantiation. The checkpoint defaults to `model_id` and can be
            overridden here with `model` or `model_path`.

        """

        _validate_positive_int("context_length", context_length)
        if point_estimate not in ("mean", "median", "mode"):
            raise ValueError(
                f"`point_estimate` must be 'mean', 'median' or 'mode'. "
                f"Got {point_estimate!r}."
            )
        if not isinstance(add_calendar_features, bool):
            raise ValueError(
                f"`add_calendar_features` must be a bool. "
                f"Got {add_calendar_features!r}."
            )
        if not isinstance(n_fourier_terms, int) or n_fourier_terms < 0:
            raise ValueError(
                f"`n_fourier_terms` must be a non-negative integer. "
                f"Got {n_fourier_terms!r}."
            )

        self.model_id              = model_id
        self._model                = model
        self.context_              = None
        self.context_exog_         = None
        self.context_length        = context_length
        self.point_estimate        = point_estimate
        self.add_calendar_features = add_calendar_features
        self.n_fourier_terms       = n_fourier_terms
        self.nori_config           = nori_config or {}
        self.is_fitted             = False

    def get_params(self) -> dict:
        """
        Return the adapter's constructor parameters.

        Returns
        -------
        params : dict
            Keys: `model_id`, `context_length`, `point_estimate`,
            `add_calendar_features`, `n_fourier_terms`, `nori_config`.
            `nori_config` is returned as `None` when no additional config was
            set (i.e. when the internal dict is empty).

        """
        return {
            "model_id":              self.model_id,
            "context_length":        self.context_length,
            "point_estimate":        self.point_estimate,
            "add_calendar_features": self.add_calendar_features,
            "n_fourier_terms":       self.n_fourier_terms,
            "nori_config":           self.nori_config or None,
        }

    def set_params(self, **params) -> NoriAdapter:
        """
        Set adapter parameters. Resets the loaded model when a parameter baked
        into the `NoriRegressor` instance changes (`model_id`, `nori_config`);
        featurization/inference-time parameters (`context_length`,
        `point_estimate`, `add_calendar_features`, `n_fourier_terms`) do not
        reset the model.

        Parameters
        ----------
        **params :
            Valid keys: `model_id`, `context_length`, `point_estimate`,
            `add_calendar_features`, `n_fourier_terms`, `nori_config`.

        Returns
        -------
        self : NoriAdapter

        """

        def validate(candidate_params: dict) -> dict:
            if "context_length" in candidate_params:
                _validate_positive_int(
                    "context_length", candidate_params["context_length"]
                )
            if "point_estimate" in candidate_params and candidate_params[
                "point_estimate"
            ] not in ("mean", "median", "mode"):
                raise ValueError(
                    f"`point_estimate` must be 'mean', 'median' or 'mode'. "
                    f"Got {candidate_params['point_estimate']!r}."
                )
            if "add_calendar_features" in candidate_params and not isinstance(
                candidate_params["add_calendar_features"], bool
            ):
                raise ValueError(
                    f"`add_calendar_features` must be a bool. "
                    f"Got {candidate_params['add_calendar_features']!r}."
                )
            if "n_fourier_terms" in candidate_params and (
                not isinstance(candidate_params["n_fourier_terms"], int)
                or candidate_params["n_fourier_terms"] < 0
            ):
                raise ValueError(
                    f"`n_fourier_terms` must be a non-negative integer. "
                    f"Got {candidate_params['n_fourier_terms']!r}."
                )
            if "nori_config" in candidate_params:
                candidate_params["nori_config"] = (
                    candidate_params["nori_config"] or {}
                )
            return candidate_params

        return _apply_set_params(
            self, params,
            validate=validate,
            resets=(
                ({"model_id", "nori_config"}, lambda: setattr(self, "_model", None)),
            ),
        )

    def fit(
        self,
        context: dict[str, pd.Series],
        context_exog: dict[str, pd.DataFrame | pd.Series | None] | None,
    ) -> NoriAdapter:
        """
        Store the training series and optional historical exogenous variables.
        No model training occurs since Nori is a zero-shot inference model.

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
        self : NoriAdapter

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
        Generate predictions using Nori.

        All input normalization, validation, and context trimming is
        performed upstream by `FoundationModel`; this method receives
        pre-processed dicts only.

        Parameters
        ----------
        steps : int
            Number of steps ahead to forecast.
        context : dict pandas Series
            Per-series context windows (already trimmed to `context_length`).
        context_exog : dict pandas DataFrame, or None
            Per-series past covariates (already trimmed). They only hold
            columns that also have future values in `exog`: `FoundationModel`
            removes the others.
        exog : dict pandas DataFrame, pandas Series, or None
            Per-series future covariates for the forecast horizon.
        quantiles : list of float or None
            Quantile levels to return, in the requested order. Must lie
            strictly in `(0, 1)`. If `None`, a point forecast is produced
            (shape `(steps, 1)`).

        Returns
        -------
        predictions : dict
            Keys are series names. Each value is a 2-D numpy ndarray of shape
            `(steps, n_quantiles)` with columns ordered to match `quantiles`.

        Notes
        -----
        A `ValueError` is raised if a requested quantile level is not
        strictly in `(0, 1)`.

        """

        quantile_list = list(quantiles) if quantiles is not None else None
        if quantile_list is not None and any(
            (q <= 0.0) or (q >= 1.0) for q in quantile_list
        ):
            raise ValueError(
                "NoriAdapter quantiles must lie strictly in (0, 1). "
                f"Got {quantile_list!r}."
            )

        # Nori does not guarantee that the output column order matches the
        # requested quantiles, so query sorted, unique levels and reindex the
        # columns back to the caller's order afterwards.
        if quantile_list is not None:
            query_levels = sorted(set(quantile_list))
            quantile_column_indices = [query_levels.index(q) for q in quantile_list]

        self._load_model()

        first_series = next(iter(context.values()))
        is_datetime = isinstance(first_series.index, pd.DatetimeIndex)
        if not is_datetime and self.add_calendar_features:
            warnings.warn(
                "NoriAdapter received series with a non-DatetimeIndex; "
                "calendar features are skipped. Only running-index and "
                "Fourier(index) features are used.",
                # stacklevel=3: NoriAdapter.predict → FoundationModel.predict → user
                stacklevel=3,
            )

        predictions: dict[str, np.ndarray] = {}
        for series_name, series in context.items():
            ctx_exog = (
                context_exog.get(series_name) if context_exog is not None else None
            )
            fut_exog = exog.get(series_name) if exog is not None else None
            # `FoundationModel` removes the historical columns without future
            # values, so every column of `ctx_exog` is a known-future one.
            exog_cols = list(ctx_exog.columns) if ctx_exog is not None else []

            X_ctx = self._featurize(
                series, is_datetime, ctx_exog, exog_cols, offset=0, n=len(series)
            )
            X_fut = self._featurize(
                series, is_datetime, fut_exog, exog_cols, offset=len(series), n=steps
            )
            y_ctx = series.to_numpy(dtype=float)

            # NoriRegressor rejects NaN. Rows whose target or any feature is
            # NaN are dropped from the context: the running-index feature is
            # an absolute offset, so dropping interior rows keeps the
            # remaining rows correctly positioned in time.
            valid_rows = ~np.isnan(y_ctx) & ~np.isnan(X_ctx).any(axis=1)
            if not valid_rows.any():
                raise ValueError(
                    f"Series '{series_name}' has no context rows without NaN in the "
                    f"target and the covariates. NoriAdapter cannot predict it."
                )
            X_ctx = X_ctx[valid_rows]
            y_ctx = y_ctx[valid_rows]

            # Nori fits in-context (no gradient training); the cached model is
            # re-conditioned on each series' context rows before predicting.
            self._model.fit(X_ctx, y_ctx)

            if quantile_list is None:
                y_hat = self._model.predict(X_fut, output_type=self.point_estimate)
                predictions[series_name] = self._to_numpy(y_hat).reshape(-1, 1)
            else:
                q = self._to_numpy(
                    self._model.predict(
                        X_fut, output_type="quantiles", quantiles=query_levels
                    )
                )
                # Nori returns (n_quantiles, steps); skforecast expects
                # (steps, n_quantiles). Reorder columns to the requested order.
                q = q.reshape(len(query_levels), steps).T
                predictions[series_name] = q[:, quantile_column_indices]

        return predictions

    def _load_model(self) -> None:
        """
        Load the `NoriRegressor` into `self._model` if not already set.

        Returns
        -------
        None

        Notes
        -----
        The regressor is imported lazily from `synthefy_nori` and instantiated
        with `nori_config`. This method is a no-op when `self._model` is
        already populated (either by a prior call or by the `model`
        test-injection parameter). The same instance is reused across series
        and folds; it is re-conditioned per series via its in-context `fit`.
        `synthefy-nori` must be installed; an `ImportError` is raised
        otherwise.
        """

        if self._model is not None:
            return
        try:
            from synthefy_nori import NoriRegressor
        except ImportError as exc:
            raise ImportError(
                f"{self.backend_package} is required for NoriAdapter. "
                f"Install it with `pip install {self.backend_package}`."
            ) from exc

        # synthefy-nori has no default checkpoint. Its `model` argument accepts
        # either a registry name ('nori-6m') or a raw HuggingFace repo id, so
        # `model_id` is passed through. It is ignored when `model_path` is set.
        config = dict(self.nori_config)
        config.setdefault("model", self.model_id)

        self._model = NoriRegressor(**config)

    @staticmethod
    def _to_numpy(values: Any) -> np.ndarray:
        """
        Convert a model output to a float numpy array.

        Torch tensors (including those on a non-CPU device or requiring grad)
        are detached, moved to CPU, and converted before casting to `float`.

        Parameters
        ----------
        values : array-like
            Model output, either a numpy array or a torch tensor.

        Returns
        -------
        array : numpy ndarray
            Float numpy array.

        """

        if hasattr(values, "detach"):
            values = values.detach().cpu().numpy()

        return np.asarray(values, dtype=float)

    def _featurize(
        self,
        series: pd.Series,
        is_datetime: bool,
        exog_block: pd.DataFrame | pd.Series | None,
        exog_cols: list,
        offset: int,
        n: int,
    ) -> np.ndarray:
        """
        Build the tabular feature matrix for `n` rows starting at `offset`.

        Features are a running index, optional calendar features and Fourier
        seasonal harmonics (datetime series) or Fourier(index) terms
        (`RangeIndex` series), and the known-future covariate columns.

        Parameters
        ----------
        series : pandas Series
            The context series (used for its index and length).
        is_datetime : bool
            Whether the series has a `DatetimeIndex`.
        exog_block : pandas DataFrame, pandas Series, or None
            Covariate values for the rows being featurized (`context_exog` for
            the context block, `exog` for the horizon block).
        exog_cols : list
            Known-future covariate column names to include.
        offset : int
            Row offset of the block (`0` for the context, `len(series)` for the
            forecast horizon).
        n : int
            Number of rows to featurize.

        Returns
        -------
        X : numpy ndarray
            2-D `float32` feature matrix of shape `(n, n_features)`.

        """

        idx = np.arange(offset, offset + n, dtype=float)
        feats = [idx]  # running index

        if is_datetime and (self.add_calendar_features or self.n_fourier_terms > 0):
            ts = self._timestamps(series, offset, n)
            if self.add_calendar_features:
                feats += [
                    ts.month.to_numpy(dtype=float),
                    ts.day.to_numpy(dtype=float),
                    ts.day_of_week.to_numpy(dtype=float),
                    ts.day_of_year.to_numpy(dtype=float),
                    ts.quarter.to_numpy(dtype=float),
                    ts.hour.to_numpy(dtype=float),
                ]
            doy = ts.day_of_year.to_numpy(dtype=float)
            dow = ts.day_of_week.to_numpy(dtype=float)
            for k in range(1, self.n_fourier_terms + 1):
                feats += [
                    np.sin(2 * np.pi * k * doy / 365.25),
                    np.cos(2 * np.pi * k * doy / 365.25),
                    np.sin(2 * np.pi * k * dow / 7.0),
                    np.cos(2 * np.pi * k * dow / 7.0),
                ]
        elif self.n_fourier_terms > 0:
            period = max(len(series), 1)
            for k in range(1, self.n_fourier_terms + 1):
                feats += [
                    np.sin(2 * np.pi * k * idx / period),
                    np.cos(2 * np.pi * k * idx / period),
                ]

        X = np.column_stack(feats)

        if exog_cols and exog_block is not None:
            block = (
                exog_block.to_frame()
                if isinstance(exog_block, pd.Series)
                else exog_block
            )
            exog_values = np.column_stack(
                [self._to_float_array(block[col]) for col in exog_cols]
            )
            X = np.column_stack([X, exog_values])

        return X.astype(np.float32)

    @staticmethod
    def _to_float_array(col_data: pd.Series) -> np.ndarray:
        """
        Convert a numeric or boolean covariate column to a `float32` array.

        Parameters
        ----------
        col_data : pandas Series
            A single covariate column.

        Returns
        -------
        col_array : numpy ndarray
            1-D `float32` array.

        Notes
        -----
        A `ValueError` is raised if the column is neither numeric nor
        boolean. Nori conditions only on numeric covariates; categoricals
        must be encoded as numbers.

        """

        if pd.api.types.is_numeric_dtype(col_data) or pd.api.types.is_bool_dtype(col_data):
            return col_data.to_numpy(dtype=np.float32, na_value=np.nan)

        raise ValueError(
            f"NoriAdapter supports only numeric covariates. Column "
            f"{col_data.name!r} has dtype {col_data.dtype}. Encode categorical "
            f"covariates as numeric values before passing them."
        )

    def _timestamps(
        self, series: pd.Series, offset: int, n: int
    ) -> pd.DatetimeIndex:
        """
        Return datetime timestamps for `n` rows starting at `offset`.

        For the context block (`offset == 0`) the series' own index is
        returned. For the forecast horizon the index is extended by `n` steps
        at the series' frequency (inferred when not set).

        Parameters
        ----------
        series : pandas Series
            The context series (used to determine the end timestamp and
            frequency).
        offset : int
            Row offset of the block. `0` selects the context index; any other
            value selects the extended forecast-horizon index.
        n : int
            Number of timestamps to return.

        Returns
        -------
        timestamps : pandas DatetimeIndex
            Datetime timestamps for the requested block.

        """

        if offset == 0:
            return series.index

        return expand_index(series.index, steps=n)


class TimestralAdapter(_AdapterBase):
    """
    Adapter for Mistral AI Timestral foundation models.

    Parameters
    ----------
    model_id : str
        HuggingFace model ID, e.g. `"mistralai/Timestral-28M"`. Must start
        with `"mistralai/Timestral"`.
    model : object, default None
        Pre-loaded `TimestralForecaster` instance. If `None`, the model is
        loaded lazily on the first `predict` call.
    context_length : int, default 4096
        Maximum number of historical observations to use as context. At fit
        time only the last `context_length` observations are stored. At
        predict time, if `context` is longer than `context_length` it
        is trimmed to this length; if it is shorter, all available
        observations are used as-is. Must be a positive integer. Timestral
        supports context lengths up to 32,768: with a larger value, the
        backend only uses the last 32,768 observations.
    device : str, default 'auto'
        Device placement for the model. `"auto"` selects the best available
        accelerator (CUDA > MPS > CPU). Also accepts explicit values such as
        `"cuda"`, `"mps"`, or `"cpu"`, forwarded to
        `TimestralForecaster.from_pretrained`. MPS is not supported by
        Timestral 1.0.0: it falls back to CPU with a warning.
    predict_kwargs : dict, default None
        Additional keyword arguments forwarded verbatim to `forecast` (e.g.
        `symmetric_averaging`, `clip_nonnegative`). Cannot include
        `context`, `prediction_length`, `observation_mask`,
        `past_covariates`, `known_covariates`, `categorical_past_covariates`
        or `categorical_known_covariates`, which are managed internally.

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
        Additional keyword arguments forwarded to `forecast`.
    allow_exog : bool
        Whether this adapter accepts exogenous variables. Always `True`.
    supports_past_only_covariates : bool
        Whether historical exog columns without future values are used as
        past-only covariates. Always `True`.
    supports_heterogeneous_covariates : bool
        Whether series with different covariate columns can be forecast in
        the same backend call. Always `False`: `forecast` takes the
        covariates of every series as one array, so `FoundationModel`
        groups the series by covariate signature and calls `predict` once
        per group.
    requires_equal_length_context : bool
        Whether the backend needs every series of a call to have the same
        context length. Always `True`: `forecast` takes the context of every
        series as one array, so `FoundationModel` left-pads the context and
        the historical exog of each call with NaN, which Timestral treats
        as missing values.
    max_series_per_call : int, None
        Maximum number of series sent to the backend in one call. `50`:
        the cost per series and the memory of `forecast` grow with the
        size of the batch, so `FoundationModel` splits each group into
        calls of at most 50 series, and left-pads each call separately.
    supports_nan_in_series : bool
        Whether the backend accepts NaN values in the series used as
        context. Always `True`.
    supports_categorical_covariates : bool
        Whether the backend supports non-numeric covariates natively, so
        they do not have to be encoded as numbers. `True`: the adapter maps
        the labels of each non-numeric column to integer codes and Timestral
        encodes them per series.
    supported_quantiles : list, None
        Quantile levels accepted by the backend. `None` means any level in
        `(0, 1)`.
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
        `None` for Timestral: the weights are downloaded from `model_id`.
    weights_in_hf_cache : bool
        Whether the downloaded weights are stored in the Hugging Face Hub
        cache, under `weights_repo_id`.
    backend_package : str
        Package that provides the backend, as passed to `pip install`.
    default_model_id : str
        Model ID used by default for this adapter (e.g. by skforecast
        documentation and tools that need a concrete checkpoint).
    is_fitted : bool
        Whether the adapter has been fitted.

    Notes
    -----
    Timestral supports only 21 fixed quantile levels: 0.01, 0.05, every
    multiple of 0.05 up to 0.95, and 0.99. Requesting any other level raises
    a `ValueError`. The point forecast is the median (quantile 0.5).

    Each series is forecast as an independent target. For each series,
    columns present in its future `exog` become known covariates spanning
    `context + horizon`, built by concatenating the matching historical
    column from `context_exog` with the future values; columns present only
    in its `context_exog` become past covariates. Numeric and boolean columns
    are passed as numeric covariates. Any other column is passed as a
    categorical covariate: its labels are mapped to integer codes over the
    history and the horizon of each series, and missing labels become NaN.
    Whether a column is numeric is decided by its dtype, which is the same
    in every series. NaN values in the series and in the numeric covariates
    are treated as missing values by the backend; in a categorical
    covariate, a missing label is encoded as a category of its own (except
    in the left padding, which is ignored). Infinite values in numeric
    covariates are turned into NaN.

    A known covariate that is constant over the context and changes over the
    forecast horizon (for example a price, or a 0/1 indicator that is 0 over
    the whole context) can make Timestral 1.0.0 return very large quantiles
    (mistralai/timestral#7). The adapter raises a `FeatureOutOfRangeWarning`
    naming the affected series and columns. Setting the historical values of
    those columns to NaN avoids the issue.

    The pre-trained weights are released under a license that excludes
    companies above a revenue threshold, so loading them raises a
    `LicenseWarning`.

    References
    ----------
    .. [1] https://github.com/mistralai/timestral

    .. [2] https://huggingface.co/collections/mistralai/timestral

    """

    supported_quantiles: list[float] = [
        0.01, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5,
        0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 0.99,
    ]
    allow_exog: bool = True
    supports_past_only_covariates: bool = True
    supports_categorical_covariates: bool = True
    supports_heterogeneous_covariates: bool = False
    requires_equal_length_context: bool = True
    max_series_per_call: int | None = 50
    supports_nan_in_series: bool = True
    requires_hf_auth: bool = False
    requires_provider_auth: bool = False
    weights_repo_id: str | None = None
    weights_in_hf_cache: bool = True
    backend_package: str = "timestral @ git+https://github.com/mistralai/timestral.git"
    default_model_id: str = "mistralai/Timestral-28M"

    _model_id_prefix: str = "mistralai/Timestral"
    _reserved_predict_kwargs: frozenset[str] = frozenset({
        "context", "prediction_length", "observation_mask", "past_covariates",
        "known_covariates", "categorical_past_covariates",
        "categorical_known_covariates",
    })

    def __init__(
        self,
        model_id: str,
        *,
        model: Any | None = None,
        context_length: int = 4096,
        device: str = "auto",
        predict_kwargs: dict[str, Any] | None = None,
    ) -> None:
        """
        Initialise the adapter.

        Parameters
        ----------
        model_id : str
            HuggingFace model ID, e.g. `"mistralai/Timestral-28M"`. Must
            start with `"mistralai/Timestral"`.
        model : object, default None
            Pre-loaded `TimestralForecaster` instance. If `None`, the model
            is loaded lazily on the first `predict` call.
        context_length : int, default 4096
            Maximum number of historical observations to retain as context.
            At `fit` time only the last `context_length` observations of
            `series` are stored. At `predict` time, if `context` is
            longer than `context_length` it is trimmed to this length;
            if it is shorter, all available observations are passed as-is.
            Must be a positive integer.
        device : str, default 'auto'
            Device placement for the model. `"auto"` selects the best
            available accelerator (CUDA > MPS > CPU). MPS falls back to CPU
            with a warning.
        predict_kwargs : dict, default None
            Additional keyword arguments forwarded verbatim to `forecast`.

        """

        _validate_model_id_prefix(model_id, self._model_id_prefix, type(self).__name__)
        _validate_positive_int("context_length", context_length)
        predict_kwargs = predict_kwargs or {}
        self._validate_predict_kwargs(predict_kwargs)

        self.model_id       = model_id
        self._model         = model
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
        `_reserved_predict_kwargs` is present. They are built internally
        from `context`, `context_exog`, `exog` and `steps`, so passing them
        explicitly would collide with the internal `forecast` call.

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
            "model_id":       self.model_id,
            "context_length": self.context_length,
            "device":         self.device,
            "predict_kwargs": self.predict_kwargs or None,
        }

    def set_params(self, **params) -> TimestralAdapter:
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
        self : TimestralAdapter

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
    ) -> TimestralAdapter:
        """
        Store the training series and optional historical exogenous variables.
        No model training occurs since Timestral is a zero-shot inference
        model.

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
        self : TimestralAdapter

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
        Generate predictions using the Timestral model.

        All input normalization, validation, context trimming and padding is
        performed upstream by `FoundationModel`; this method receives
        pre-processed dicts only.

        Parameters
        ----------
        steps : int
            Number of steps ahead to forecast.
        context : dict
            Per-series context windows (already trimmed to
            `context_length` and left-padded with NaN to the same length).
        context_exog : dict, None
            Per-series historical exogenous variables (already trimmed and
            padded). For each series, columns not also present in its `exog`
            are forwarded as past covariates.
        exog : dict, None
            Per-series future exogenous variables for the forecast
            horizon. Each column is forwarded as a known covariate of that
            series, concatenated with its historical values.
        quantiles : list of float or None
            Quantile levels. Must be a subset of `supported_quantiles`.

        Returns
        -------
        predictions : dict
            Keys are series names, in the same order as `context`. Each
            value is a 2-D array of shape `(steps, n_quantiles)`.

        Notes
        -----
        A `ValueError` is raised if a requested quantile level is not in
        `supported_quantiles`.

        `forecast` requires all series in one call to share the same
        context length and covariate layout. `FoundationModel` guarantees
        both: it groups the series by covariate signature
        (`get_exog_signature`), splits each group into calls of at most
        `max_series_per_call` series and left-pads each call, so the
        signature of the first series sets the column order for the whole
        batch. The point forecast
        (`quantiles is None`) is the model's median quantile.

        """

        quantile_list = _validate_supported_quantiles(
            quantiles, self.supported_quantiles, "Timestral"
        )

        # NOTE: the model is loaded lazily here so that the adapter can be
        # instantiated and fitted without requiring timestral to be installed.
        self._load_model()

        names = list(context.keys())

        # Every series in a call shares the same covariate columns
        # (`FoundationModel` groups them by covariate signature), so the
        # signature of the first series sets the column order for the batch.
        past_only_cols, fut_cols = get_exog_signature(
            context_exog = context_exog.get(names[0]) if context_exog is not None else None,
            exog         = exog.get(names[0]) if exog is not None else None,
        )
        categorical_cols = self._categorical_columns(
            context_exog   = context_exog.get(names[0]) if context_exog is not None else None,
            exog           = exog.get(names[0]) if exog is not None else None,
            past_only_cols = past_only_cols,
            fut_cols       = fut_cols,
        )
        if fut_cols:
            self._warn_if_constant_known_covariates(
                names        = names,
                context_exog = context_exog,
                exog         = exog,
                fut_cols     = fut_cols,
            )

        covariates = [
            self._build_covariates(
                context_exog     = (
                    context_exog.get(series_name) if context_exog is not None else None
                ),
                exog             = exog.get(series_name) if exog is not None else None,
                past_only_cols   = past_only_cols,
                fut_cols         = fut_cols,
                categorical_cols = categorical_cols,
            )
            for series_name in names
        ]
        covariate_kwargs = {
            key: np.stack([series_covariates[key] for series_covariates in covariates])
            for key in covariates[0]
        }

        forecast = self._model.forecast(
            context           = np.stack([
                                    context[series_name].to_numpy(dtype=np.float64, na_value=np.nan)
                                    for series_name in names
                                ])[:, np.newaxis, :],
            prediction_length = steps,
            **covariate_kwargs,
            **self.predict_kwargs,
        )

        # Shape (n_series, steps, n_levels): one target per series.
        q_arr = _tensor_to_numpy(forecast.quantiles)[:, 0]
        quantile_indices = _match_quantile_indices(
            list(forecast.quantile_levels),
            quantile_list if quantile_list is not None else [0.5],
        )

        return {
            series_name: q_arr[i][:, quantile_indices]
            for i, series_name in enumerate(names)
        }

    @staticmethod
    def _is_categorical(col_data: pd.Series) -> bool:
        """
        Whether a covariate column is passed to Timestral as categorical.

        Parameters
        ----------
        col_data : pandas Series
            A single covariate column.

        Returns
        -------
        is_categorical : bool
            `False` for numeric and boolean columns, `True` otherwise.

        """

        return not (
            pd.api.types.is_numeric_dtype(col_data)
            or pd.api.types.is_bool_dtype(col_data)
        )

    @classmethod
    def _categorical_columns(
        cls,
        context_exog: pd.DataFrame | pd.Series | None,
        exog: pd.DataFrame | pd.Series | None,
        past_only_cols: tuple,
        fut_cols: tuple,
    ) -> set:
        """
        Return the covariate columns that are passed as categorical
        covariates, from the exogenous variables of one series.

        Parameters
        ----------
        context_exog : pandas DataFrame, pandas Series, None
            Historical exogenous variables of the first series of the batch.
        exog : pandas DataFrame, pandas Series, None
            Future exogenous variables of the first series of the batch.
        past_only_cols : tuple
            Past-only covariate columns of the batch.
        fut_cols : tuple
            Known-future covariate columns of the batch.

        Returns
        -------
        categorical_cols : set
            Past-only columns that are not numeric in `context_exog` and
            known-future columns that are not numeric in `exog`.

        Notes
        -----
        One series is enough: `FoundationModel` rejects exog columns whose
        dtype differs between series (`check_preprocess_exog_multiseries`).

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

        return {
            col for col in past_only_cols if cls._is_categorical(ctx_df[col])
        } | {
            col for col in fut_cols if cls._is_categorical(fut_df[col])
        }

    @staticmethod
    def _to_float_array(col_data: pd.Series) -> np.ndarray:
        """
        Convert a numeric or boolean covariate column to a `float64` array.

        Parameters
        ----------
        col_data : pandas Series
            A single covariate column.

        Returns
        -------
        col_array : numpy ndarray
            1-D `float64` array, with NaN for missing and infinite values.

        Notes
        -----
        Timestral masks infinite values in the target but not in the
        numeric covariates, so they are turned into NaN here.

        """

        col_array = col_data.to_numpy(dtype=np.float64, na_value=np.nan)

        return np.where(np.isinf(col_array), np.nan, col_array)

    @staticmethod
    def _to_codes(col_data: pd.Series) -> np.ndarray:
        """
        Map the labels of a categorical covariate column to integer codes.

        Parameters
        ----------
        col_data : pandas Series
            A single categorical covariate column, with the history followed
            by the future values for known covariates, so that a label gets
            the same code in both.

        Returns
        -------
        col_array : numpy ndarray
            1-D `float64` array with the code of each label
            (`pandas.factorize`), and NaN for missing labels.

        """

        codes, _ = pd.factorize(col_data, use_na_sentinel=True)

        return np.where(codes < 0, np.nan, codes).astype(np.float64)

    @classmethod
    def _build_covariates(
        cls,
        context_exog: pd.DataFrame | pd.Series | None,
        exog: pd.DataFrame | pd.Series | None,
        past_only_cols: tuple,
        fut_cols: tuple,
        categorical_cols: set,
    ) -> dict[str, np.ndarray]:
        """
        Build the covariate arrays for one series from its own exogenous
        variables, keyed by the `forecast` argument they are passed to.

        Parameters
        ----------
        context_exog : pandas DataFrame, pandas Series, None
            Historical exogenous variables aligned to the context for this
            series. Must contain every column in `past_only_cols` and
            `fut_cols`.
        exog : pandas DataFrame, pandas Series, None
            Future-known exogenous variables covering the forecast horizon
            for this series. Must contain every column in `fut_cols`.
        past_only_cols : tuple
            Past-only covariate columns, as returned by `get_exog_signature`
            for the first series of the group.
        fut_cols : tuple
            Known-future covariate columns, as returned by
            `get_exog_signature` for the first series of the group.
        categorical_cols : set
            Columns passed as categorical covariates, as returned by
            `_categorical_columns`.

        Returns
        -------
        covariates : dict
            Keys among `past_covariates` (shape `(n_cols, context_len)`),
            `known_covariates` (shape `(n_cols, context_len + steps)`),
            `categorical_past_covariates` and `categorical_known_covariates`.
            A key is present only when it has at least one column.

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

        rows: dict[str, list[np.ndarray]] = {}
        for col in past_only_cols:
            if col in categorical_cols:
                key, values = "categorical_past_covariates", cls._to_codes(ctx_df[col])
            else:
                key, values = "past_covariates", cls._to_float_array(ctx_df[col])
            rows.setdefault(key, []).append(values)
        for col in fut_cols:
            if col in categorical_cols:
                key = "categorical_known_covariates"
                values = cls._to_codes(
                    pd.concat([ctx_df[col], fut_df[col]], ignore_index=True)
                )
            else:
                key = "known_covariates"
                values = np.concatenate([
                    cls._to_float_array(ctx_df[col]),
                    cls._to_float_array(fut_df[col]),
                ])
            rows.setdefault(key, []).append(values)

        return {key: np.stack(key_rows) for key, key_rows in rows.items()}

    @classmethod
    def _warn_if_constant_known_covariates(
        cls,
        names: list[str],
        context_exog: dict[str, pd.DataFrame | pd.Series | None],
        exog: dict[str, pd.DataFrame | pd.Series | None],
        fut_cols: tuple,
    ) -> None:
        """
        Warn when a numeric known covariate is constant over the context and
        takes other values over the forecast horizon.

        Parameters
        ----------
        names : list of str
            Series of the batch.
        context_exog : dict
            Per-series historical exogenous variables.
        exog : dict
            Per-series future exogenous variables.
        fut_cols : tuple
            Known-future covariate columns of the batch.

        Returns
        -------
        None

        Notes
        -----
        Timestral 1.0.0 can return very large quantiles in that case
        (mistralai/timestral#7). Only the columns passed as numeric
        covariates (`_is_categorical` is `False`) are checked.

        """

        affected = []
        for series_name in names:
            ctx_df = context_exog[series_name]
            fut_df = exog[series_name]
            if isinstance(ctx_df, pd.Series):
                ctx_df = ctx_df.to_frame()
            if isinstance(fut_df, pd.Series):
                fut_df = fut_df.to_frame()
            for col in fut_cols:
                if cls._is_categorical(fut_df[col]):
                    continue
                history = ctx_df[col].dropna()
                if (
                    history.nunique() == 1
                    and (fut_df[col].dropna() != history.iloc[0]).any()
                ):
                    affected.append((series_name, col))

        if affected:
            warnings.warn(
                f"Known covariates that are constant over the context and "
                f"change over the forecast horizon, as (series, column): "
                f"{affected}. Timestral can return very large quantiles in "
                f"this case (mistralai/timestral#7). Setting their historical "
                f"values to NaN avoids it.",
                FeatureOutOfRangeWarning,
                stacklevel=5,
            )

    def _load_model(self) -> None:
        """
        Load the Timestral model into `self._model` if not already set.

        Returns
        -------
        None

        Notes
        -----
        This method is a no-op when `self._model` is already populated
        (either by a prior call or by the `model` constructor argument).
        The model is imported lazily from `timestral` and loaded via
        `TimestralForecaster.from_pretrained`, resolving `self.device` to a
        concrete device name first. Timestral 1.0.0 computes its scaling
        statistics in float64, which MPS does not support
        (mistralai/timestral#6), so MPS falls back to CPU with a warning.
        `timestral` must be installed; an `ImportError` is raised otherwise.
        A `LicenseWarning` is issued immediately before the weights are
        loaded.

        """

        if self._model is not None:
            return
        try:
            from timestral import TimestralForecaster
        except ImportError as exc:
            raise ImportError(
                f"timestral is required for TimestralAdapter. "
                f'Install it with `pip install "{self.backend_package}"`.'
            ) from exc

        _warn_if_non_commercial(self.model_id)

        self._model = TimestralForecaster.from_pretrained(
            self.model_id,
            device=_resolve_torch_device(
                self.device,
                mps_fallback_message=(
                    "MPS device is not supported by Timestral because the "
                    "timestral library uses float64 operations internally. "
                    "Falling back to CPU."
                ),
                stacklevel=6,
            ),
        )


class TiRex2Adapter(_AdapterBase):
    """
    Adapter for the NX-AI TiRex-2 zero-shot forecaster.

    TiRex-2 forecasts one or more target variates directly from their history,
    optionally conditioned on past and future-known covariates. Each series is
    passed to the backend as its own `TimeseriesType`, with its own covariates,
    so `FoundationModel` sends every series in the same call, whatever its
    covariates, in chunks of at most `max_series_per_call` series. The backend
    keeps each series apart when it mixes the variates, so the forecast of a
    series does not depend on the other series of the call (up to float32
    rounding).

    Parameters
    ----------
    model_id : str
        Model ID, e.g. `"NX-AI/TiRex-2"`. Used to resolve this adapter and as
        the Hugging Face repository the weights are downloaded from.
    model : object, default None
        Pre-instantiated model as returned by `tirex2.load_model`. If `None`, a
        new instance is created lazily on the first call to `predict`. Intended
        for testing only.
    context_length : int, default 2048
        Maximum number of historical observations to use as context. At fit
        time only the last `context_length` observations are stored. At predict
        time, if `context` is longer than `context_length` it is trimmed to this
        length; if it is shorter, all available observations are used as-is.
        Must be a positive integer. The default is the maximum context length of
        `NX-AI/TiRex-2` and `NX-AI/TiRex-2-fevbench` (`context_len: 2048`); the
        two gifteval checkpoints accept up to 8192.
    device : str, default 'auto'
        Device placement for inference. `"auto"` selects the best available
        accelerator (CUDA > MPS > CPU). An explicit value must be exactly
        `"cuda"`, `"mps"` or `"cpu"`: the backend does not accept a device
        index such as `"cuda:1"`.
    predict_kwargs : dict, default None
        Extra keyword arguments forwarded to the backend `forecast` call, e.g.
        `{"tta_sign_flip": True}` to opt into sign-flip test-time augmentation.
        Arguments owned by the adapter (`timeseries`, `prediction_length`,
        `output_type`, `yield_per_batch`, `return_inference_time`) are rejected
        at construction time.

    Attributes
    ----------
    model_id : str
        Model ID.
    context_ : dict
        Stored training series after fitting.
    context_exog_ : dict
        Stored historical exogenous variables after fitting.
    context_length : int
        Maximum number of historical observations used as context.
    device : str
        Device placement for inference.
    predict_kwargs : dict
        Extra keyword arguments forwarded to the backend `forecast` call.
    supports_heterogeneous_covariates : bool
        Whether series with different covariate columns can be forecast in the
        same backend call. `True` for TiRex-2: every `TimeseriesType` carries its
        own covariates, so the backend accepts series with different covariate
        sets in a single call.
    requires_equal_length_context : bool
        Whether the backend needs every series of a call to have the same
        context length, so that `FoundationModel` left-pads them with NaN.
        `False`: the backend left-pads each call with NaN itself.
    max_series_per_call : int, None
        Maximum number of series sent to the backend in one call. `64`: the
        backend mixes the variates of every series of a call in one attention,
        so its memory grows faster than linearly with the size of the call,
        and `FoundationModel` splits the series into calls of at most 64.
    supports_nan_in_series : bool
        Whether the backend accepts NaN values in the series used as context.
        `True` for TiRex-2: the backend masks NaN in `forward` and pads short
        contexts with NaN itself.
    supports_categorical_covariates : bool
        Whether the backend supports non-numeric covariates natively, so they do
        not have to be encoded as numbers. `False` for TiRex-2: covariates must
        be numeric.
    supported_quantiles : list
        Quantile levels accepted by the backend. TiRex-2 forecasts the native
        nine-quantile grid `[0.1, ..., 0.9]`, so requesting any other level
        raises a `ValueError`.
    requires_hf_auth : bool
        Whether the checkpoints served by this adapter are gated on the Hugging
        Face Hub. `False` for TiRex-2.
    requires_provider_auth : bool
        Whether the model provider requires its own account or license
        acceptance, outside the Hugging Face Hub. `False` for TiRex-2, which is
        released under Apache 2.0.
    weights_repo_id : str, None
        Hugging Face repository the backend downloads the weights from when it
        is not `model_id`. `None` for TiRex-2: `load_model(self.model_id, ...)`
        downloads the weights from `model_id` itself.
    weights_in_hf_cache : bool
        Whether the downloaded weights are stored in the Hugging Face Hub cache.
    backend_package : str
        Package that provides the backend, as passed to `pip install`.
    default_model_id : str
        Model ID used by default for this adapter.
    is_fitted : bool
        Whether the adapter has been fitted.

    Notes
    -----
    TiRex-2 is a zero-shot model, so `fit` only stores the series and no training
    occurs. The `tirex-2` package is not a skforecast dependency and is imported
    lazily inside the adapter, so the adapter can be created and fitted without
    it installed. `tirex-2` requires Python >= 3.11.

    Each checkpoint forecasts at most `future_len` steps ahead (`320` for
    `NX-AI/TiRex-2` and `NX-AI/TiRex-2-fevbench`, `928` for the two gifteval
    checkpoints). The backend truncates longer horizons with only a log
    warning, so `predict` reads the limit from the loaded model and rejects
    `steps` above it with a `ValueError` before calling the backend.

    Past covariates are forwarded as `past_covariates` and future-known
    covariates as `future_covariates`, concatenated with their historical values
    as the backend expects. Covariates must be numeric; encode categoricals as
    numbers before passing them.

    References
    ----------
    .. [1] https://github.com/NX-AI/tirex-2

    .. [2] https://huggingface.co/NX-AI/TiRex-2

    """

    supported_quantiles: list[float] = [
        0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9
    ]
    allow_exog: bool = True
    supports_past_only_covariates: bool = True
    supports_categorical_covariates: bool = False
    supports_heterogeneous_covariates: bool = True
    requires_equal_length_context: bool = False
    max_series_per_call: int | None = 64
    supports_nan_in_series: bool = True
    requires_hf_auth: bool = False
    requires_provider_auth: bool = False
    weights_repo_id: str | None = None
    weights_in_hf_cache: bool = True
    backend_package: str = "tirex-2"
    default_model_id: str = "NX-AI/TiRex-2"
    _model_id_prefix: str = "NX-AI/TiRex-2"
    _reserved_predict_kwargs: frozenset[str] = frozenset({
        "timeseries",
        "prediction_length",
        "output_type",
        "yield_per_batch",
        "return_inference_time",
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
            Model ID, e.g. `"NX-AI/TiRex-2"`. Used to resolve this adapter and
            as the Hugging Face repository the weights are downloaded from.
        model : object, default None
            Pre-instantiated model as returned by `tirex2.load_model`. If
            `None`, a new instance is created lazily on the first call to
            `predict`.
        context_length : int, default 2048
            Maximum number of historical observations to retain as context.
            Must be a positive integer.
        device : str, default 'auto'
            Device placement for inference. `"auto"` selects the best available
            accelerator (CUDA > MPS > CPU). An explicit value must be exactly
            `"cuda"`, `"mps"` or `"cpu"`.
        predict_kwargs : dict, default None
            Extra keyword arguments forwarded to the backend `forecast` call.
            Adapter-managed arguments are rejected.

        """

        _validate_model_id_prefix(model_id, self._model_id_prefix, type(self).__name__)
        _validate_positive_int("context_length", context_length)
        predict_kwargs = predict_kwargs or {}
        self._validate_predict_kwargs(predict_kwargs)
        self.model_id       = model_id
        self._model         = model
        self.context_length = context_length
        self.device         = device
        self.predict_kwargs = predict_kwargs
        self.context_       = None
        self.context_exog_  = None
        self.is_fitted      = False

    def get_params(self) -> dict:
        """
        Return the adapter's constructor parameters.

        Returns
        -------
        params : dict
            Keys: `model_id`, `context_length`, `device`, `predict_kwargs`.

        """

        return {
            "model_id":       self.model_id,
            "context_length": self.context_length,
            "device":         self.device,
            "predict_kwargs": self.predict_kwargs or None,
        }

    def set_params(self, **params) -> TiRex2Adapter:
        """
        Set adapter parameters. Resets the model when `model_id` or `device`
        changes, since those control which checkpoint is loaded and where it
        runs.

        Parameters
        ----------
        **params :
            Valid keys: `model_id`, `context_length`, `device`,
            `predict_kwargs`.

        Returns
        -------
        self : TiRex2Adapter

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
            self,
            params,
            validate=validate,
            resets=(({"model_id", "device"}, lambda: setattr(self, "_model", None)),),
        )

    @classmethod
    def _validate_predict_kwargs(cls, predict_kwargs: dict[str, Any]) -> None:
        """
        Reject `predict_kwargs` keys that the adapter owns, since forwarding
        them would override the arguments built from `steps` and the
        pre-processed inputs.

        Parameters
        ----------
        predict_kwargs : dict
            Extra keyword arguments to forward to the backend `forecast` call.

        Returns
        -------
        None

        """

        reserved = cls._reserved_predict_kwargs & set(predict_kwargs)
        if reserved:
            raise ValueError(
                "TiRex2Adapter predict_kwargs cannot include adapter-managed "
                f"arguments: {sorted(reserved)}."
            )

    def fit(
        self,
        context: dict[str, pd.Series],
        context_exog: dict[str, pd.DataFrame | pd.Series | None] | None,
    ) -> TiRex2Adapter:
        """
        Store the training series and optional historical exogenous variables.
        No model training occurs since TiRex-2 is a zero-shot inference model.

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
        self : TiRex2Adapter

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
        Generate predictions using the TiRex-2 model.

        All input normalization, validation, and context trimming is performed
        upstream by `FoundationModel`; this method receives pre-processed dicts
        only.

        Parameters
        ----------
        steps : int
            Number of steps ahead to forecast. Must not exceed the maximum
            horizon of the loaded checkpoint (its `future_len`).
        context : dict
            Per-series context windows (already trimmed to `context_length`).
        context_exog : dict
            Per-series past covariates (already trimmed).
        exog : dict
            Per-series future covariates for the forecast horizon.
        quantiles : list of float, tuple of float, None
            Quantile levels to return. If `None`, a point forecast (median,
            quantile 0.5) is produced.

        Returns
        -------
        predictions : dict
            Keys are series names. Each value is a 2-D array of shape
            `(steps, n_quantiles)`.

        Notes
        -----
        A `ValueError` is raised if `steps` is larger than the maximum horizon
        of the loaded checkpoint (its `future_len`), before the backend is
        called.

        """

        quantile_list = _validate_supported_quantiles(
            quantiles, self.supported_quantiles, "TiRex-2"
        )
        self._load_model()
        # `future_len` of the loaded checkpoint. Longer horizons are truncated
        # by the backend with only a log warning, so they are rejected here.
        max_steps = self._model.future_len
        if steps > max_steps:
            raise ValueError(
                f"`steps` must be <= {max_steps}, the maximum forecast horizon "
                f"of {self.model_id} (`future_len`). Got {steps}. Longer "
                f"horizons are truncated by the backend, so the adapter rejects "
                f"them instead of returning a shorter forecast than requested."
            )
        _, TimeseriesType = self._import_backend()
        import torch

        names = list(context)
        timeseries = []
        for name in names:
            past_cols, future_cols = get_exog_signature(
                context_exog=(context_exog or {}).get(name),
                exog=(exog or {}).get(name),
            )
            past, future = self._build_covariates(
                (context_exog or {}).get(name),
                (exog or {}).get(name),
                past_cols,
                future_cols,
            )
            target = torch.as_tensor(
                context[name].to_numpy(dtype=np.float32, na_value=np.nan)[None, :],
                dtype=torch.float32,
            )
            if past is not None:
                past = torch.as_tensor(past, dtype=torch.float32)
            if future is not None:
                future = torch.as_tensor(future, dtype=torch.float32)
            timeseries.append(
                TimeseriesType(
                    target=target,
                    past_covariates=past,
                    future_covariates=future,
                )
            )

        forecasts = self._model.forecast(
            timeseries,
            prediction_length=steps,
            output_type="numpy",
            **self.predict_kwargs,
        )
        if len(forecasts) != len(names):
            raise ValueError(
                "TiRex-2 returned an unexpected number of forecasts: "
                f"{len(forecasts)}. Expected {len(names)}."
            )

        # Each forecast has shape (n_targets, n_quantiles, steps), with the
        # quantile levels of the loaded checkpoint. A point forecast is the
        # median.
        quantile_grid = [float(q) for q in self._model.quantiles]
        quantile_indices = _match_quantile_indices(
            quantile_grid, quantile_list if quantile_list is not None else [0.5]
        )
        expected_shape = (1, len(quantile_grid), steps)
        predictions = {}
        for name, forecast in zip(names, forecasts):
            values = np.asarray(forecast)
            if values.shape != expected_shape:
                raise ValueError(
                    "TiRex-2 returned an unexpected forecast shape: "
                    f"{values.shape!r}. Expected {expected_shape}."
                )
            predictions[name] = values[0, quantile_indices, :].T

        return predictions

    @staticmethod
    def _to_covariate_array(values: Any) -> np.ndarray:
        """
        Convert one covariate column into a `float32` array.

        Parameters
        ----------
        values : pandas Series, numpy array, list
            Covariate column to convert.

        Returns
        -------
        array : numpy ndarray
            Covariate values as `float32`.

        Notes
        -----
        A `ValueError` is raised if the column is not numeric or boolean.

        """

        if isinstance(values, pd.Series):
            if not (
                pd.api.types.is_numeric_dtype(values)
                or pd.api.types.is_bool_dtype(values)
            ):
                raise ValueError(
                    "TiRex2Adapter supports only numeric covariates. "
                    f"Column {values.name!r} has dtype {values.dtype}."
                )
            return values.to_numpy(dtype=np.float32, na_value=np.nan)
        array = np.asarray(values)
        if array.dtype.kind not in "iufb":
            raise ValueError(
                "TiRex2Adapter supports only numeric covariates. "
                f"Got dtype {array.dtype}."
            )
        return array.astype(np.float32)

    @classmethod
    def _build_covariates(
        cls,
        context_exog: pd.DataFrame | pd.Series | None,
        exog: pd.DataFrame | pd.Series | None,
        past_cols: tuple,
        future_cols: tuple,
    ) -> tuple[np.ndarray | None, np.ndarray | None]:
        """
        Build the past and future covariate arrays of one series.

        Parameters
        ----------
        context_exog : pandas DataFrame, pandas Series, None
            Historical exogenous variables of the series.
        exog : pandas DataFrame, pandas Series, None
            Future exogenous variables of the series.
        past_cols : tuple
            Columns known only over the context.
        future_cols : tuple
            Columns known over the context and the forecast horizon.

        Returns
        -------
        past : numpy ndarray, None
            Array of shape `(n_past_covariates, context_length)`, or `None`.
        future : numpy ndarray, None
            Array of shape `(n_future_covariates, context_length + steps)`,
            or `None`.

        """

        ctx = (
            context_exog.to_frame()
            if isinstance(context_exog, pd.Series) else context_exog
        )
        fut = exog.to_frame() if isinstance(exog, pd.Series) else exog
        past = (
            np.stack([cls._to_covariate_array(ctx[col]) for col in past_cols])
            if past_cols else None
        )
        future = (
            np.stack([
                np.concatenate([
                    cls._to_covariate_array(ctx[col]),
                    cls._to_covariate_array(fut[col]),
                ])
                for col in future_cols
            ])
            if future_cols else None
        )
        return past, future

    @classmethod
    def _import_backend(cls) -> tuple[Any, Any]:
        """
        Import the optional `tirex2` backend.

        Returns
        -------
        load_model : Callable
            `tirex2.load_model`, used to load the checkpoint.
        TimeseriesType : type
            `tirex2.TimeseriesType`, used to build the backend inputs.

        Notes
        -----
        An `ImportError` with the install instruction is raised if `tirex-2`
        is not installed. `tirex-2` requires Python >= 3.11.

        """

        try:
            from tirex2 import TimeseriesType, load_model
        except ImportError as exc:
            raise ImportError(
                f"{cls.backend_package} is required for {cls.__name__}. "
                f"Install it with `pip install {cls.backend_package}` "
                f"(requires Python >= 3.11)."
            ) from exc

        return load_model, TimeseriesType

    def _load_model(self) -> None:
        """
        Load the TiRex-2 model into `self._model` if not already set.

        Returns
        -------
        None

        Notes
        -----
        The model is imported lazily from `tirex2` and instantiated via
        `load_model(self.model_id, device=...)`, which downloads (or loads from
        cache) the checkpoint from the Hugging Face repository given by
        `model_id`. This method is a no-op when `self._model` is already
        populated. An `ImportError` with the install instruction is raised if
        `tirex-2` is not installed.

        """

        if self._model is not None:
            return
        load_model, _ = self._import_backend()
        self._model = load_model(
            self.model_id, device=_resolve_torch_device(self.device)
        )


class TimeH2OAdapter(_AdapterBase):
    """
    Adapter for H2O.ai TimeH2O foundation models.

    Parameters
    ----------
    model_id : str
        HuggingFace model ID, e.g. `"h2oai/timeh2o-v1"`. Must start with
        `"h2oai/timeh2o"`.
    model : object, default None
        Pre-loaded `h2ofm.TimeH2O` instance. If `None`, the model is loaded
        lazily on the first `predict` call.
    context_length : int, default 16384
        Maximum number of historical observations to use as context. At fit
        time only the last `context_length` observations are stored. At
        predict time, if `context` is longer than `context_length` it is
        trimmed to this length; if it is shorter, all available observations
        are used as-is. Must be a positive integer. 16384 is the maximum
        context of TimeH2O: with a larger value, the backend only uses the
        last 16384 observations.
    device : str, default 'auto'
        Device placement for the model. `"auto"` selects CUDA when it is
        available, otherwise CPU. Also accepts explicit values such as
        `"cuda"`, `"cuda:1"` or `"cpu"`, forwarded to
        `TimeH2O.from_pretrained`. MPS is not supported by h2ofm: `"mps"`
        (also with an index, or selected by `"auto"` on Apple Silicon
        without CUDA) falls back to CPU with a warning.
    batch_size : int, default 64
        Approximate number of rows (targets and covariates) that the backend
        runs at once, forwarded to `TimeH2O.from_pretrained`: whole series are
        added to a batch until it reaches `batch_size` rows, so a batch can
        exceed it by the rows of one series. It changes speed and memory use,
        not the forecasts. The default is lower than the one of h2ofm (256),
        which does not fit in 8 GB of GPU memory with series of thousands of
        observations. Must be a positive integer.
    predict_kwargs : dict, default None
        Additional keyword arguments forwarded verbatim to `forecast_many`
        (e.g. `patch_ensemble`, `clip_nonnegative`, `snap_integer`,
        `autoregressive`). Cannot include `contexts`, `horizon`,
        `past_covariates`, `future_covariates`, `quantile_levels` or
        `context_length`, which are managed internally.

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
    batch_size : int
        Approximate number of rows the backend runs at once.
    predict_kwargs : dict
        Additional keyword arguments forwarded to `forecast_many`.
    allow_exog : bool
        Whether this adapter accepts exogenous variables. Always `True`.
    supports_past_only_covariates : bool
        Whether historical exog columns without future values are used as
        past-only covariates. Always `False`: the TimeH2O checkpoints do not
        use past covariates, so `FoundationModel` warns and removes those
        columns before calling the adapter.
    supports_heterogeneous_covariates : bool
        Whether series with different covariate columns can be forecast in
        the same backend call. Always `True`: `forecast_many` takes the
        covariates of each series separately and only mixes the rows of the
        same series.
    requires_equal_length_context : bool
        Whether the backend needs every series of a call to have the same
        context length, so that `FoundationModel` left-pads them with NaN.
        Always `False`: `forecast_many` takes series of different lengths,
        and padding them would change the forecasts, because the patch sizes
        used for each series depend on the length of its context.
    max_series_per_call : int, None
        Maximum number of series sent to the backend in one call. `None`:
        `forecast_many` splits the series into batches of `batch_size` rows
        itself, so `FoundationModel` sends every series in one call.
    supports_nan_in_series : bool
        Whether the backend accepts NaN values in the series used as
        context. Always `True`.
    supports_categorical_covariates : bool
        Whether the backend supports non-numeric covariates natively, so
        they do not have to be encoded as numbers. `True`: h2ofm encodes
        string and categorical columns against the history of each series.
    supported_quantiles : list, None
        Quantile levels accepted by the backend. `None` means any level in
        `(0, 1)`.
    requires_hf_auth : bool
        Whether the checkpoints served by this adapter are gated on the
        Hugging Face Hub, so an authenticated account that has accepted the
        model license is needed. Declared per adapter, not per checkpoint.
        `True` for TimeH2O.
    requires_provider_auth : bool
        Whether the model provider requires its own account or license
        acceptance, outside the Hugging Face Hub, before the weights can be
        used.
    weights_repo_id : str, None
        Hugging Face repository the backend downloads the weights from when
        it is not `model_id`. `None` means the repository is `model_id`.
        `None` for TimeH2O: the weights are downloaded from `model_id`.
    weights_in_hf_cache : bool
        Whether the downloaded weights are stored in the Hugging Face Hub
        cache, under `weights_repo_id`.
    backend_package : str
        Package that provides the backend, as passed to `pip install`.
    default_model_id : str
        Model ID used by default for this adapter (e.g. by skforecast
        documentation and tools that need a concrete checkpoint).
    is_fitted : bool
        Whether the adapter has been fitted.

    Notes
    -----
    TimeH2O predicts 9 quantiles (0.1 to 0.9). Any level in `(0, 1)` can be
    requested: levels between 0.1 and 0.9 are interpolated from the trained
    ones, and levels outside that range are extrapolated with a Gaussian tail
    anchored on the median and on the 0.1 or 0.9 quantile. The point
    forecast is the median (quantile 0.5).

    For each series, every column present in its future `exog` becomes a
    future covariate spanning `context + horizon`, built by concatenating the
    matching historical column from `context_exog` with the future values.
    Columns present only in `context_exog` are ignored, because TimeH2O does
    not use past covariates. Each series is forwarded with its own columns
    and series of different lengths are forecast in the same call: the
    backend only mixes the rows of the same series. Numeric and boolean
    columns are passed as numbers (booleans as 0 and 1, as in the other
    adapters). String and categorical columns are passed as labels, which
    h2ofm encodes against the history of each series; a missing label is a
    category of its own. NaN values in the series and in numeric covariates
    are treated as missing values; infinite values raise a `ValueError` in
    the backend. A numeric covariate that is NaN over the whole context is
    dropped by the backend. With future covariates, the forecast of the
    first steps also depends on the later future values, so it changes with
    `steps`.

    A known covariate that is constant over the context and takes other
    values over the forecast horizon (for example a price that changes only
    over the horizon, or a 0/1 indicator that is 0 over the whole context)
    can make TimeH2O return very wide prediction intervals. The adapter
    raises a `FeatureOutOfRangeWarning` naming the affected series and
    columns (not with the tiny checkpoint, which ignores covariates). A
    context long enough to include earlier changes of the column avoids it.

    By default, h2ofm averages the forecasts of every patch size whose
    window holds the context of a series (`patch_ensemble=True`), one pass
    per size: series of up to 2048 observations use four passes, so on CPU
    they are several times slower than with
    `predict_kwargs={"patch_ensemble": False}`.

    The `"h2oai/timeh2o-v1-tiny"` checkpoint does not use covariates: h2ofm
    ignores them with a warning.

    The checkpoints are gated on the Hugging Face Hub: accept their
    conditions with a Hugging Face account and authenticate (`hf auth login`
    or the `HF_TOKEN` environment variable) before loading them. The
    pre-trained weights are released under a non-commercial license that
    also excludes production use, so loading them raises a `LicenseWarning`.
    h2ofm requires Python >= 3.12.

    References
    ----------
    .. [1] https://huggingface.co/h2oai/timeh2o-v1

    .. [2] https://pypi.org/project/h2ofm/

    """

    supported_quantiles: list[float] | None = None
    allow_exog: bool = True
    supports_past_only_covariates: bool = False
    supports_categorical_covariates: bool = True
    supports_heterogeneous_covariates: bool = True
    requires_equal_length_context: bool = False
    max_series_per_call: int | None = None
    supports_nan_in_series: bool = True
    requires_hf_auth: bool = True
    requires_provider_auth: bool = False
    weights_repo_id: str | None = None
    weights_in_hf_cache: bool = True
    backend_package: str = "h2ofm>=0.43"
    default_model_id: str = "h2oai/timeh2o-v1"

    _model_id_prefix: str = "h2oai/timeh2o"
    _reserved_predict_kwargs: frozenset[str] = frozenset({
        "contexts", "horizon", "past_covariates", "future_covariates",
        "quantile_levels", "context_length",
    })

    def __init__(
        self,
        model_id: str,
        *,
        model: Any | None = None,
        context_length: int = 16384,
        device: str = "auto",
        batch_size: int = 64,
        predict_kwargs: dict[str, Any] | None = None,
    ) -> None:
        """
        Initialise the adapter.

        Parameters
        ----------
        model_id : str
            HuggingFace model ID, e.g. `"h2oai/timeh2o-v1"`. Must start with
            `"h2oai/timeh2o"`.
        model : object, default None
            Pre-loaded `h2ofm.TimeH2O` instance. If `None`, the model is
            loaded lazily on the first `predict` call.
        context_length : int, default 16384
            Maximum number of historical observations to retain as context.
            At `fit` time only the last `context_length` observations of
            `series` are stored. At `predict` time, if `context` is
            longer than `context_length` it is trimmed to this length;
            if it is shorter, all available observations are passed as-is.
            Must be a positive integer.
        device : str, default 'auto'
            Device placement for the model. `"auto"` selects CUDA when it
            is available, otherwise CPU. MPS falls back to CPU with a
            warning.
        batch_size : int, default 64
            Approximate number of rows the backend runs at once. Must be a
            positive integer.
        predict_kwargs : dict, default None
            Additional keyword arguments forwarded verbatim to
            `forecast_many`.

        """

        _validate_model_id_prefix(model_id, self._model_id_prefix, type(self).__name__)
        _validate_positive_int("context_length", context_length)
        _validate_positive_int("batch_size", batch_size)
        predict_kwargs = predict_kwargs or {}
        self._validate_predict_kwargs(predict_kwargs)

        self.model_id       = model_id
        self._model         = model
        self.context_       = None
        self.context_exog_  = None
        self.context_length = context_length
        self.device         = device
        self.batch_size     = batch_size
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
        `_reserved_predict_kwargs` is present. They are built internally
        from `context`, `context_exog`, `exog`, `steps` and `quantiles`, so
        passing them explicitly would collide with the internal
        `forecast_many` call. `context_length` is reserved because the
        context is already trimmed to the adapter's `context_length`.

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
            Keys: `model_id`, `context_length`, `device`, `batch_size`,
            `predict_kwargs`.

        """

        return {
            "model_id":       self.model_id,
            "context_length": self.context_length,
            "device":         self.device,
            "batch_size":     self.batch_size,
            "predict_kwargs": self.predict_kwargs or None,
        }

    def set_params(self, **params) -> TimeH2OAdapter:
        """
        Set adapter parameters. Resets the model when parameters that affect
        loading change.

        Parameters
        ----------
        **params :
            Valid keys: `model_id`, `context_length`, `device`, `batch_size`,
            `predict_kwargs`.

        Returns
        -------
        self : TimeH2OAdapter

        Notes
        -----
        `model_id`, `device` and `batch_size` are arguments of
        `TimeH2O.from_pretrained`, so they discard the cached model.
        `context_length` and `predict_kwargs` are applied at predict time and
        never trigger a reload.

        """

        def validate(candidate_params: dict) -> dict:
            if "model_id" in candidate_params:
                _validate_model_id_prefix(
                    candidate_params["model_id"],
                    self._model_id_prefix,
                    type(self).__name__,
                )
            for key in ("context_length", "batch_size"):
                if key in candidate_params:
                    _validate_positive_int(key, candidate_params[key])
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
                (
                    {"model_id", "device", "batch_size"},
                    lambda: setattr(self, "_model", None),
                ),
            ),
        )

    def fit(
        self,
        context: dict[str, pd.Series],
        context_exog: dict[str, pd.DataFrame | pd.Series | None] | None,
    ) -> TimeH2OAdapter:
        """
        Store the training series and optional historical exogenous variables.
        No model training occurs since TimeH2O is a zero-shot inference model.

        All input normalization and validation is performed upstream by
        `FoundationModel`; this method receives canonical dicts only.

        Parameters
        ----------
        context : dict pandas Series
            Normalized training series, one entry per series.
        context_exog : dict pandas DataFrame, pandas Series, or None
            Per-series historical exogenous variables.

        Returns
        -------
        self : TimeH2OAdapter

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
        Generate predictions using the TimeH2O model.

        All input normalization, validation, and context trimming is
        performed upstream by `FoundationModel`; this method receives
        pre-processed dicts only.

        Parameters
        ----------
        steps : int
            Number of steps ahead to forecast.
        context : dict
            Per-series context windows (already trimmed to
            `context_length`). Series may have different lengths.
        context_exog : dict, None
            Per-series historical exogenous variables (already trimmed). It
            only holds columns that are also in the `exog` of the same
            series: `FoundationModel` removes the others, because
            `supports_past_only_covariates` is `False`.
        exog : dict, None
            Per-series future exogenous variables for the forecast
            horizon. Each column is forwarded as a future covariate of that
            series, concatenated with its historical values.
        quantiles : list of float or None
            Quantile levels to return, in the requested order. If `None`, a
            point forecast (median, quantile 0.5) is produced.

        Returns
        -------
        predictions : dict
            Keys are series names, in the same order as `context`. Each
            value is a 2-D array of shape `(steps, n_quantiles)` with columns
            ordered to match `quantiles`.

        Notes
        -----
        All series are forecast in one `forecast_many` call, each with its
        own context length and covariate columns. h2ofm only accepts
        distinct levels strictly between 0 and 1: the distinct levels are
        requested in ascending order and the columns are then reordered to
        match `quantiles`. A `ValueError` is raised by the backend for
        levels equal to 0 or 1.

        """

        # NOTE: the model is loaded lazily here so that the adapter can be
        # instantiated and fitted without requiring h2ofm to be installed.
        self._load_model()

        names = list(context.keys())
        requested = list(quantiles) if quantiles is not None else [0.5]
        # h2ofm rejects duplicated levels: query the distinct ones, then
        # reindex the columns back to the order the caller asked for.
        query_levels = sorted(set(requested))

        future_covariates = [
            self._build_future_covariates(
                context_exog = (
                    context_exog.get(series_name) if context_exog is not None else None
                ),
                exog         = exog.get(series_name) if exog is not None else None,
            )
            for series_name in names
        ]

        # Checkpoints without cross-variate attention (the tiny one) ignore
        # the covariates, so their values cannot affect the forecast.
        if self._model.config.variate_attention:
            self._warn_if_constant_known_covariates(
                context_exog = context_exog,
                exog         = exog,
            )

        forecasts = self._model.forecast_many(
            [
                context[series_name].to_numpy(dtype=np.float64, na_value=np.nan)
                for series_name in names
            ],
            horizon           = steps,
            future_covariates = (
                future_covariates
                if any(rows is not None for rows in future_covariates)
                else None
            ),
            quantile_levels   = query_levels,
            **self.predict_kwargs,
        )

        quantile_column_indices = [query_levels.index(q) for q in requested]

        return {
            series_name: np.asarray(forecast.quantiles)[:, quantile_column_indices]
            for series_name, forecast in zip(names, forecasts)
        }

    @staticmethod
    def _bool_to_float(col_data: pd.Series) -> pd.Series:
        """
        Cast a boolean covariate column to float, so that it is passed as a
        0/1 number.

        Parameters
        ----------
        col_data : pandas Series
            A single covariate column.

        Returns
        -------
        col_data : pandas Series
            `col_data` as float (NaN for missing values) if it is boolean
            (`bool`, nullable `boolean`, or `object` holding only booleans
            and missing values, as after `FoundationModel` fills a missing
            timestamp, or only missing values), otherwise `col_data`
            unchanged.

        """

        # An `object` column with only missing values is what is left of a
        # boolean column when none of its timestamps is in the context.
        if pd.api.types.is_bool_dtype(col_data) or (
            col_data.dtype == object
            and pd.api.types.infer_dtype(col_data, skipna=True)
            in ("boolean", "empty")
        ):
            return pd.Series(
                col_data.to_numpy(dtype=np.float64, na_value=np.nan),
                index=col_data.index,
                name=col_data.name,
            )

        return col_data

    @classmethod
    def _build_future_covariates(
        cls,
        context_exog: pd.DataFrame | pd.Series | None,
        exog: pd.DataFrame | pd.Series | None,
    ) -> list[pd.Series] | None:
        """
        Build the future covariate rows of one series from its own exogenous
        variables.

        Parameters
        ----------
        context_exog : pandas DataFrame, pandas Series, None
            Historical exogenous variables aligned to the context of this
            series. Must contain every column of `exog`.
        exog : pandas DataFrame, pandas Series, None
            Future-known exogenous variables covering the forecast horizon
            of this series.

        Returns
        -------
        future_covariates : list, None
            One pandas Series per column of `exog`, in the order returned by
            `get_exog_signature`, with the historical values followed by the
            future values (`context_len + steps` values). `None` if the series
            has no future exog.

        Notes
        -----
        The rows keep the dtype of the columns, so h2ofm decides how to
        encode them: numeric columns are numbers and string or categorical
        columns hold labels. Boolean columns (also the nullable `boolean`
        dtype, and `object` columns that only hold booleans and missing
        values) are cast to float, so they are 0/1 numbers, as in the other
        adapters, instead of labels. Columns present only in `context_exog`
        are not forwarded, because TimeH2O does not use past covariates.

        """

        if exog is None:
            return None

        _, fut_cols = get_exog_signature(context_exog=context_exog, exog=exog)
        if not fut_cols:
            return None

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

        # h2ofm encodes boolean rows as labels: pass them as 0/1 numbers, as
        # the other adapters do. Each part is cast before the concatenation,
        # so that a missing value in one of them does not turn the row into
        # labels.
        return [
            pd.concat(
                [cls._bool_to_float(ctx_df[col]), cls._bool_to_float(fut_df[col])],
                ignore_index=True,
            )
            for col in fut_cols
        ]

    @classmethod
    def _warn_if_constant_known_covariates(
        cls,
        context_exog: dict[str, pd.DataFrame | pd.Series | None] | None,
        exog: dict[str, pd.DataFrame | pd.Series | None] | None,
    ) -> None:
        """
        Warn when a numeric known covariate of a series is constant over its
        context and takes other values over the forecast horizon.

        Parameters
        ----------
        context_exog : dict, None
            Per-series historical exogenous variables.
        exog : dict, None
            Per-series future exogenous variables.

        Returns
        -------
        None

        Notes
        -----
        TimeH2O normalizes each covariate with statistics that grow from the
        start of the context. With a constant context their scale is zero,
        so any change over the horizon becomes a jump of many scales, far
        outside what the model saw in training, and the prediction intervals
        can get many times wider.

        The values are compared as float32, which is how the backend handles
        them. Only the columns passed to the backend as numbers are checked:
        numeric columns and the boolean ones cast by `_bool_to_float`.
        Missing and infinite values are ignored.

        """

        if context_exog is None or exog is None:
            return

        affected = []
        for series_name, series_exog in exog.items():
            series_context_exog = context_exog.get(series_name)
            if series_exog is None or series_context_exog is None:
                continue
            fut_df = (
                series_exog.to_frame()
                if isinstance(series_exog, pd.Series)
                else series_exog
            )
            ctx_df = (
                series_context_exog.to_frame()
                if isinstance(series_context_exog, pd.Series)
                else series_context_exog
            )
            for col in fut_df.columns:
                if col not in ctx_df.columns:
                    continue
                history = cls._bool_to_float(ctx_df[col])
                future = cls._bool_to_float(fut_df[col])
                if not (
                    pd.api.types.is_numeric_dtype(history)
                    and pd.api.types.is_numeric_dtype(future)
                ):
                    continue
                history = history.to_numpy(dtype=np.float32, na_value=np.nan)
                future = future.to_numpy(dtype=np.float32, na_value=np.nan)
                history = history[np.isfinite(history)]
                future = future[np.isfinite(future)]
                if (
                    history.size > 0
                    and (history == history[0]).all()
                    and (future != history[0]).any()
                ):
                    affected.append((series_name, col))

        if affected:
            warnings.warn(
                f"Known covariates that are constant over the context and "
                f"change over the forecast horizon, as (series, column): "
                f"{affected}. TimeH2O can return very wide prediction "
                f"intervals in this case. A `context_length` that includes "
                f"earlier changes of these columns avoids it; otherwise, "
                f"consider removing them.",
                FeatureOutOfRangeWarning,
                stacklevel=5,
            )

    def _load_model(self) -> None:
        """
        Load the TimeH2O model into `self._model` if not already set.

        Returns
        -------
        None

        Notes
        -----
        This method is a no-op when `self._model` is already populated
        (either by a prior call or by the `model` constructor argument).
        The model is imported lazily from `h2ofm` and loaded via
        `TimeH2O.from_pretrained`, resolving `self.device` to a concrete
        device name first. h2ofm only runs on CPU and CUDA (it rejects MPS
        and uses float64 operations internally), so MPS falls back to CPU
        with a warning. `h2ofm` must be installed (it requires
        Python >= 3.12); an `ImportError` is raised otherwise. A
        `LicenseWarning` is issued immediately before the weights are
        loaded. The checkpoints are gated on the Hugging Face Hub: without
        an authenticated account that has accepted their conditions, the
        Hub error raised by h2ofm is propagated.

        """

        if self._model is not None:
            return
        try:
            from h2ofm import TimeH2O
        except ImportError as exc:
            raise ImportError(
                f"h2ofm is required for TimeH2OAdapter. Install it with "
                f'`pip install "{self.backend_package}"` (h2ofm requires '
                f"Python >= 3.12)."
            ) from exc

        _warn_if_non_commercial(self.model_id)

        self._model = TimeH2O.from_pretrained(
            self.model_id,
            device     = _resolve_torch_device(
                             self.device,
                             mps_fallback_message=(
                                 "MPS device is not supported by TimeH2O because "
                                 "the h2ofm library only runs on CPU and CUDA. "
                                 "Falling back to CPU."
                             ),
                             stacklevel=6,
                         ),
            batch_size = self.batch_size,
        )


class ChakraTSAdapter(_AdapterBase):
    """
    Adapter for the YHat Labs ChakraTS open-weight forecasting models, run
    locally with the `yhatmodels` library.

    ChakraTS forecasts the quantiles of each series directly from its history,
    optionally conditioned on past-only and known-future covariates, numeric or
    categorical. Each series is passed to the backend with its own length and
    its own covariates, so `FoundationModel` sends every series in the same
    call, whatever its covariates; the backend batches them itself and keeps
    each series apart, so the forecast of a series does not depend on the other
    series of the call.

    Parameters
    ----------
    model_id : str
        HuggingFace model ID, e.g. `"yhatlabs/ChakraTS-OS-10M"`. Must start with
        `"yhatlabs/ChakraTS-OS"`. It is the Hugging Face repository the weights
        are downloaded from.
    model : object, default None
        Pre-loaded `yhatmodels.ChakraTS` instance. If `None`, the model is loaded
        lazily on the first call to `predict`.
    context_length : int, default 32768
        Maximum number of historical observations to use as context. At fit
        time only the last `context_length` observations are stored. At
        predict time, if `context` is longer than `context_length` it is
        trimmed to this length; if it is shorter, all available observations
        are used as-is. Must be a positive integer. The default is the longest
        history ChakraTS-OS-10M reads; lower values (e.g. 8192) make long
        series faster on CPU.
    device : str, default 'auto'
        Device placement for the model. `"auto"` lets `yhatmodels` choose (an
        NVIDIA GPU, then an Apple GPU when the installed torch can run the
        model on it, then the CPU). Also accepts explicit values such as
        `"cuda"`, `"mps"` or `"cpu"`, forwarded to `ChakraTS.from_pretrained`.
    predict_kwargs : dict, default None
        Additional keyword arguments forwarded verbatim to `ChakraTS.forecast`
        (e.g. `{"preset": "fast"}` or `{"max_context": 8192}`). Cannot include
        `data`, `h`, `quantiles`, `level`, `past`, `known`, `future`, `id_col`,
        `time_col`, `target_col` or `freq`, which are managed internally.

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
        Additional keyword arguments forwarded to `forecast`.
    allow_exog : bool
        Whether this adapter accepts exogenous variables. Always `True`.
    supports_past_only_covariates : bool
        Whether historical exog columns without future values are used as
        past-only covariates. Always `True`.
    supports_categorical_covariates : bool
        Whether the backend supports non-numeric covariates natively, so they
        do not have to be encoded as numbers. `True`: the adapter passes the
        labels of each non-numeric column as text and `yhatmodels` encodes
        them per series.
    supports_heterogeneous_covariates : bool
        Whether series with different covariate columns can be forecast in the
        same backend call. `True`: every series carries its own covariates.
    requires_equal_length_context : bool
        Whether the backend needs every series of a call to have the same
        context length, so that `FoundationModel` left-pads them with NaN.
        `False`: each series is passed with its own length.
    max_series_per_call : int, None
        Maximum number of series sent to the backend in one call. `None`:
        `yhatmodels` splits large calls into smaller passes itself.
    supports_nan_in_series : bool
        Whether the backend accepts NaN values in the series used as context.
        `True`: NaN values are treated as missing observations.
    supported_quantiles : list
        Quantile levels accepted by the backend. ChakraTS forecasts 21 native
        levels (`0.01`, `0.05`, every multiple of `0.05` up to `0.95`, and
        `0.99`), so requesting any other level raises a `ValueError`.
    requires_hf_auth : bool
        Whether the checkpoints served by this adapter are gated on the
        Hugging Face Hub. `False` for ChakraTS.
    requires_provider_auth : bool
        Whether the model provider requires its own account or license
        acceptance, outside the Hugging Face Hub, before the weights can be
        used. `True` for ChakraTS: before the first download, `yhatmodels`
        asks for a one-time acceptance of the license with a yhatlabs.com
        account (in a browser, or with a token in `YHAT_MODELS_TOKEN`).
    weights_repo_id : str, None
        Hugging Face repository the backend downloads the weights from when
        it is not `model_id`. `None` for ChakraTS: the weights are downloaded
        from `model_id`.
    weights_in_hf_cache : bool
        Whether the downloaded weights are stored in the Hugging Face Hub
        cache, under `weights_repo_id`.
    backend_package : str
        Package that provides the backend, as passed to `pip install`.
    default_model_id : str
        Model ID used by default for this adapter (e.g. by skforecast
        documentation and tools that need a concrete checkpoint).
    is_fitted : bool
        Whether the adapter has been fitted.

    Notes
    -----
    ChakraTS forecasts the 21 quantile levels in `supported_quantiles`. The
    point forecast is the median (quantile 0.5). There is no horizon ceiling:
    horizons longer than 768 steps are forecast in blocks, each continuing
    from the median of the previous one.

    For each series, columns present in its future `exog` become known
    covariates spanning `context + horizon`, built by concatenating the
    matching historical column from `context_exog` with the future values;
    columns present only in its `context_exog` become past covariates. Numeric
    and boolean columns are passed as numbers. Any other column is passed as a
    categorical covariate: its labels are passed as text, and `yhatmodels`
    encodes each category as the smoothed mean of the series over the steps
    of the context where it occurs. Whether a column is numeric is decided by
    its dtype. NaN values in the series and in the numeric covariates are
    treated as missing values; in a categorical covariate, a missing label is
    encoded as a category of its own (except before the first observed value
    of the series).

    `predict_kwargs={"cross_series": True}` forecasts the series without
    covariates in groups of 16, so the model can read related series
    together; the forecast of a series then depends on the other series of
    the call.

    **License.** The ChakraTS-OS weights are licensed under the Chakra
    Non-Commercial Model License v1.0 [3]_ for Non-Commercial Purposes only
    (such as research, evaluation and benchmarking); any commercial use needs
    a separate license from YHat Labs. Loading them raises a `LicenseWarning`.
    The `yhatmodels` library code is licensed separately under Apache 2.0.
    Built with ChakraTS-OS by YHat Labs.

    Before the first download, `yhatmodels` checks that the user has accepted
    the license with a yhatlabs.com account: it opens the license page in a
    browser once, or reads a token from the `YHAT_MODELS_TOKEN` environment
    variable (CI), or the user runs `yhatmodels accept-license` beforehand.
    The adapter never accepts the license on the user's behalf. When the
    license has not been accepted and `yhatmodels` cannot ask (no terminal or
    notebook, or `YHATMODELS_NONINTERACTIVE=1`), loading raises an error that
    explains how to accept it. Weights already in the Hugging Face cache are
    not checked again.

    References
    ----------
    .. [1] https://github.com/yhatlabs/yhatmodels

    .. [2] https://huggingface.co/yhatlabs/ChakraTS-OS-10M

    .. [3] https://huggingface.co/yhatlabs/ChakraTS-OS-10M/blob/main/LICENSE.md

    """

    supported_quantiles: list[float] = [
        0.01, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5,
        0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 0.99,
    ]
    allow_exog: bool = True
    supports_past_only_covariates: bool = True
    supports_categorical_covariates: bool = True
    supports_heterogeneous_covariates: bool = True
    requires_equal_length_context: bool = False
    max_series_per_call: int | None = None
    supports_nan_in_series: bool = True
    requires_hf_auth: bool = False
    requires_provider_auth: bool = True
    weights_repo_id: str | None = None
    weights_in_hf_cache: bool = True
    backend_package: str = "yhatmodels>=0.1.3"
    default_model_id: str = "yhatlabs/ChakraTS-OS-10M"

    _model_id_prefix: str = "yhatlabs/ChakraTS-OS"
    _reserved_predict_kwargs: frozenset[str] = frozenset({
        "data", "h", "quantiles", "level", "past", "known", "future",
        "id_col", "time_col", "target_col", "freq",
    })

    def __init__(
        self,
        model_id: str,
        *,
        model: Any | None = None,
        context_length: int = 32768,
        device: str = "auto",
        predict_kwargs: dict[str, Any] | None = None,
    ) -> None:
        """
        Initialise the adapter.

        Parameters
        ----------
        model_id : str
            HuggingFace model ID, e.g. `"yhatlabs/ChakraTS-OS-10M"`. Must
            start with `"yhatlabs/ChakraTS-OS"`.
        model : object, default None
            Pre-loaded `yhatmodels.ChakraTS` instance. If `None`, the model
            is loaded lazily on the first call to `predict`.
        context_length : int, default 32768
            Maximum number of historical observations to retain as context.
            At `fit` time only the last `context_length` observations of
            `series` are stored. At `predict` time, if `context` is longer
            than `context_length` it is trimmed to this length; if it is
            shorter, all available observations are passed as-is. Must be a
            positive integer.
        device : str, default 'auto'
            Device placement for the model. `"auto"` lets `yhatmodels`
            choose the device.
        predict_kwargs : dict, default None
            Additional keyword arguments forwarded verbatim to `forecast`.
            Adapter-managed arguments are rejected.

        """

        _validate_model_id_prefix(model_id, self._model_id_prefix, type(self).__name__)
        _validate_positive_int("context_length", context_length)
        predict_kwargs = predict_kwargs or {}
        self._validate_predict_kwargs(predict_kwargs)

        self.model_id       = model_id
        self._model         = model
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
        `_reserved_predict_kwargs` is present. They are built internally from
        `context`, `context_exog`, `exog`, `steps` and `quantiles`, or belong
        to the DataFrame input of `forecast`, which the adapter does not use.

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
            "model_id":       self.model_id,
            "context_length": self.context_length,
            "device":         self.device,
            "predict_kwargs": self.predict_kwargs or None,
        }

    def set_params(self, **params) -> ChakraTSAdapter:
        """
        Set adapter parameters. Resets the model when `model_id` or `device`
        changes, since those control which checkpoint is loaded and where it
        runs.

        Parameters
        ----------
        **params :
            Valid keys: `model_id`, `context_length`, `device`,
            `predict_kwargs`.

        Returns
        -------
        self : ChakraTSAdapter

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
            self,
            params,
            validate=validate,
            resets=(({"model_id", "device"}, lambda: setattr(self, "_model", None)),),
        )

    def fit(
        self,
        context: dict[str, pd.Series],
        context_exog: dict[str, pd.DataFrame | pd.Series | None] | None,
    ) -> ChakraTSAdapter:
        """
        Store the training series and optional historical exogenous variables.
        No model training occurs since ChakraTS is a zero-shot inference model.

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
        self : ChakraTSAdapter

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
        Generate predictions using the ChakraTS model.

        All input normalization, validation, and context trimming is performed
        upstream by `FoundationModel`; this method receives pre-processed dicts
        only.

        Parameters
        ----------
        steps : int
            Number of steps ahead to forecast.
        context : dict
            Per-series context windows (already trimmed to `context_length`).
        context_exog : dict, None
            Per-series historical exogenous variables (already trimmed). For
            each series, columns not also present in its `exog` are forwarded
            as past covariates.
        exog : dict, None
            Per-series future exogenous variables for the forecast horizon.
            Each column is forwarded as a known covariate of that series,
            concatenated with its historical values.
        quantiles : list of float, tuple of float, None
            Quantile levels to return, in the requested order. If `None`, a
            point forecast (median, quantile 0.5) is produced.

        Returns
        -------
        predictions : dict
            Keys are series names, in the same order as `context`. Each value
            is a 2-D array of shape `(steps, n_quantiles)` with columns ordered
            to match `quantiles`.

        Notes
        -----
        A `ValueError` is raised if a requested quantile level is not one of
        `supported_quantiles`. `forecast` returns the levels sorted and without
        duplicates, so the adapter queries the sorted unique levels and
        reorders the columns to the requested order.

        """

        quantile_list = _validate_supported_quantiles(
            quantiles, self.supported_quantiles, "ChakraTS"
        )
        requested = quantile_list if quantile_list is not None else [0.5]
        query_levels = sorted(set(requested))

        self._load_model()

        names = list(context)
        targets = []
        past = []
        known = []
        for name in names:
            series_context_exog = (context_exog or {}).get(name)
            series_exog = (exog or {}).get(name)
            past_cols, future_cols = get_exog_signature(
                context_exog = series_context_exog,
                exog         = series_exog,
            )
            series_past, series_known = self._build_covariates(
                context_exog = series_context_exog,
                exog         = series_exog,
                past_cols    = past_cols,
                future_cols  = future_cols,
            )
            targets.append(context[name].to_numpy(dtype=float, na_value=np.nan))
            past.append(series_past)
            known.append(series_known)

        forecasts = self._model.forecast(
            targets,
            h         = steps,
            quantiles = query_levels,
            past      = past if any(p is not None for p in past) else None,
            known     = known if any(k is not None for k in known) else None,
            **self.predict_kwargs,
        )
        if len(forecasts) != len(names):
            raise ValueError(
                "ChakraTS returned an unexpected number of forecasts: "
                f"{len(forecasts)}. Expected {len(names)}."
            )

        quantile_indices = _match_quantile_indices(query_levels, requested)
        expected_shape = (steps, len(query_levels))
        predictions = {}
        for name, forecast in zip(names, forecasts):
            values = np.asarray(forecast)
            if values.shape != expected_shape:
                raise ValueError(
                    f"ChakraTS returned an unexpected forecast shape for series "
                    f"{name!r}: {values.shape}. Expected {expected_shape}."
                )
            predictions[name] = values[:, quantile_indices]

        return predictions

    @staticmethod
    def _to_covariate_array(col_data: pd.Series) -> np.ndarray:
        """
        Convert one covariate column to the array passed to `forecast`.

        Parameters
        ----------
        col_data : pandas Series
            A single covariate column.

        Returns
        -------
        col_array : numpy ndarray
            1-D `float64` array, with NaN for missing values, for numeric and
            boolean columns. For any other column, a 1-D `object` array with
            the text of each label and `None` for missing labels, which
            `yhatmodels` reads as a categorical covariate.

        Notes
        -----
        The labels are converted to text so that a categorical column whose
        categories are numbers is still read as categorical.

        """

        if (
            pd.api.types.is_numeric_dtype(col_data)
            or pd.api.types.is_bool_dtype(col_data)
        ):
            return col_data.to_numpy(dtype=float, na_value=np.nan)

        # `astype(object)` keeps the labels of a categorical column as they are
        # (`to_numpy(dtype=object)` turns integer categories into floats).
        missing = col_data.isna().to_numpy()
        return np.array(
            [
                None if is_missing else str(label)
                for label, is_missing in zip(col_data.astype(object), missing)
            ],
            dtype=object,
        )

    @classmethod
    def _build_covariates(
        cls,
        context_exog: pd.DataFrame | pd.Series | None,
        exog: pd.DataFrame | pd.Series | None,
        past_cols: tuple,
        future_cols: tuple,
    ) -> tuple[dict[str, np.ndarray] | None, dict[str, np.ndarray] | None]:
        """
        Build the past and known covariates of one series, as the `past` and
        `known` dicts that `forecast` takes for that series.

        Parameters
        ----------
        context_exog : pandas DataFrame, pandas Series, None
            Historical exogenous variables of the series, aligned to its
            context. Must contain every column in `past_cols` and
            `future_cols`.
        exog : pandas DataFrame, pandas Series, None
            Future exogenous variables of the series, covering the forecast
            horizon. Must contain every column in `future_cols`.
        past_cols : tuple
            Columns known only over the context.
        future_cols : tuple
            Columns known over the context and the forecast horizon.

        Returns
        -------
        past : dict, None
            Column name mapped to its values over the context (length of the
            context), or `None` if `past_cols` is empty.
        known : dict, None
            Column name mapped to its historical values followed by its future
            values (length of the context plus `steps`), or `None` if
            `future_cols` is empty.

        """

        ctx = (
            context_exog.to_frame()
            if isinstance(context_exog, pd.Series) else context_exog
        )
        fut = exog.to_frame() if isinstance(exog, pd.Series) else exog
        past = (
            {col: cls._to_covariate_array(ctx[col]) for col in past_cols}
            if past_cols else None
        )
        # History and future are concatenated before the conversion, so that
        # a categorical label is the same text in both.
        known = (
            {
                col: cls._to_covariate_array(
                    pd.concat([ctx[col], fut[col]], ignore_index=True)
                )
                for col in future_cols
            }
            if future_cols else None
        )

        return past, known

    def _load_model(self) -> None:
        """
        Load the ChakraTS model into `self._model` if not already set.

        Returns
        -------
        None

        Notes
        -----
        This method is a no-op when `self._model` is already populated
        (either by a prior call or by the `model` constructor argument). The
        model is imported lazily from `yhatmodels` and loaded with
        `ChakraTS.from_pretrained`. An `ImportError` with the install
        instruction is raised if `yhatmodels` is not installed or is older
        than 0.1.3. A `LicenseWarning` is issued immediately before the
        weights are loaded.

        License acceptance is left entirely to `yhatmodels`: the adapter never
        accepts the license on the user's behalf. Before the first download
        `yhatmodels` checks for an acceptance (a token in `YHAT_MODELS_TOKEN`,
        or an earlier `yhatmodels accept-license`); in a notebook or terminal
        it opens the license page in the browser and waits for it. When it
        cannot ask the user (no terminal or notebook, or
        `YHATMODELS_NONINTERACTIVE=1`), it raises a `LicenseNotAcceptedError`
        with the steps to accept the license.

        """

        if self._model is not None:
            return

        try:
            from yhatmodels import ChakraTS
        except ImportError as exc:
            raise ImportError(
                f"yhatmodels is required for ChakraTSAdapter. "
                f'Install it with `pip install "{self.backend_package}"`.'
            ) from exc

        from importlib.metadata import PackageNotFoundError, version

        try:
            installed = version("yhatmodels")
        except PackageNotFoundError:
            installed = None

        # Only the numeric components are compared, so that pre-releases
        # (`0.1.3rc1`) are accepted. Without metadata the check is skipped.
        release = tuple(
            int(part) for part in re.findall(r"\d+", installed or "")[:3]
        )
        if release and release < (0, 1, 3):
            raise ImportError(
                f"ChakraTSAdapter requires `yhatmodels>=0.1.3`, but yhatmodels "
                f"{installed} is installed. Upgrade with "
                f'`pip install -U "{self.backend_package}"`.'
            )

        _warn_if_non_commercial(self.model_id)

        self._model = ChakraTS.from_pretrained(
            self.model_id,
            device = None if self.device == "auto" else self.device,
        )


class CIprotoAdapter(_AdapterBase):
    """
    Adapter for the Continuous Intelligence ci-proto forecasting model, run
    locally with the `continuousintelligence` library.

    ci-proto forecasts the nine deciles of each series directly from its
    history, optionally conditioned on past-only and known-future covariates,
    numeric or categorical, and on calendar features that the backend derives
    from the dates of the series. When a call to the backend holds several
    series, ci-proto forecasts them jointly, so the forecast of a series
    depends on the other series of the call. The adapter therefore declares
    `max_series_per_call = 1`: `FoundationModel` calls the backend once per
    series, each with its own length, dates and covariates, and the forecast
    of a series is the same whatever other series are predicted with it.

    Parameters
    ----------
    model_id : str
        HuggingFace model ID, e.g. `"ContinuousIntelligence/ci-proto"`. Must
        start with `"ContinuousIntelligence/ci-proto"`. It is the Hugging Face
        repository the weights are downloaded from.
    model : object, default None
        Pre-loaded `continuousintelligence.Forecaster` instance. If `None`,
        the model is loaded lazily on the first call to `predict`.
    context_length : int, default 16384
        Maximum number of historical observations to use as context. At fit
        time only the last `context_length` observations are stored. At
        predict time, if `context` is longer than `context_length` it is
        trimmed to this length; if it is shorter, all available observations
        are used as-is. Must be a positive integer. The default is the longest
        history read by the standard checkpoint of ci-proto. A larger value is
        accepted: series with more than 16384 observations are then forecast
        with the long-context checkpoint (see Notes). Lower values (e.g. 2048)
        make long series faster, mainly on CPU.
    device : str, default 'auto'
        Device placement for the model. `"auto"` selects CUDA when it is
        available, otherwise CPU. Also accepts `"cuda"` or `"cpu"`, forwarded
        to `load_model`, which takes no device index (`"cuda:1"` raises a
        `ValueError` when the model is loaded). MPS is not supported by
        continuousintelligence: `"mps"` (also with an index, or selected by
        `"auto"` on Apple Silicon without CUDA) falls back to CPU with a
        warning.
    revision : str, default None
        Revision of the Hugging Face repository (a branch, a tag or a commit
        hash) the weights and the inference settings are downloaded from. If
        `None`, the latest revision is used. Pass a full commit hash to always
        get the same weights.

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
    revision : str, None
        Revision of the Hugging Face repository.
    allow_exog : bool
        Whether this adapter accepts exogenous variables. Always `True`.
    supports_past_only_covariates : bool
        Whether historical exog columns without future values are used as
        past-only covariates. Always `True`.
    supports_categorical_covariates : bool
        Whether the backend supports non-numeric covariates natively, so they
        do not have to be encoded as numbers. `True`: the adapter passes each
        non-numeric column as category codes, which the backend encodes per
        series.
    supports_heterogeneous_covariates : bool
        Whether series with different covariate columns can be forecast
        without grouping them by their columns. `True`: every series is
        forecast in its own backend call, with its own covariates.
    requires_equal_length_context : bool
        Whether the backend needs every series of a call to have the same
        context length, so that `FoundationModel` left-pads them with NaN.
        `False`: each series is passed with its own length.
    max_series_per_call : int, None
        Maximum number of series sent to the backend in one call. `1`: a
        call with several series makes ci-proto forecast them jointly, so
        `FoundationModel` calls the backend once per series.
    supports_nan_in_series : bool
        Whether the backend accepts NaN values in the series used as context.
        `True`: NaN values are treated as missing observations.
    supported_quantiles : list
        Quantile levels accepted by the backend. ci-proto forecasts the nine
        deciles (`0.1`, `0.2`, ..., `0.9`), so requesting any other level
        raises a `ValueError`.
    requires_hf_auth : bool
        Whether the checkpoints served by this adapter are gated on the
        Hugging Face Hub. `False` for ci-proto.
    requires_provider_auth : bool
        Whether the model provider requires its own account or license
        acceptance, outside the Hugging Face Hub, before the weights can be
        used. `False` for ci-proto.
    weights_repo_id : str, None
        Hugging Face repository the backend downloads the weights from when
        it is not `model_id`. `None` for ci-proto: the weights are downloaded
        from `model_id`.
    weights_in_hf_cache : bool
        Whether the downloaded weights are stored in the Hugging Face Hub
        cache, under `weights_repo_id`.
    backend_package : str
        Package that provides the backend, as passed to `pip install`.
    default_model_id : str
        Model ID used by default for this adapter (e.g. by skforecast
        documentation and tools that need a concrete checkpoint).
    is_fitted : bool
        Whether the adapter has been fitted.

    Notes
    -----
    ci-proto forecasts the nine quantile levels in `supported_quantiles`. The
    point forecast is the median (quantile 0.5). There is no horizon ceiling.
    With the inference settings published with the weights, the backend
    adjusts the forecasts to the history of the series: if the history has no
    negative values the forecasts are not negative, and if every observed
    value is an integer the forecasts, quantiles included, are rounded to
    integers.

    **Context length.** The repository holds two checkpoints of the same
    size, and the backend chooses between them by the length of the history
    it receives: the standard one reads up to 16384 observations, and the
    long-context one, used only for longer histories, has no limit of its
    own. With the default `context_length` only the standard checkpoint is
    used. With a larger value, a series with more than 16384 observations is
    forecast with the long-context checkpoint, loaded on first use and kept
    in memory together with the standard one; in a backtesting whose series
    grow past 16384 observations, the first folds are then forecast with one
    checkpoint and the last ones with the other. Each history is padded to the
    next power of two, so time and memory grow in steps with its length.

    **Inference on CPU.** ci-proto is meant for a GPU. The inference settings
    published with the weights run the model in half precision (`bfloat16`),
    which on CPU makes a forecast about ten times slower than single
    precision. When the model is loaded on CPU, the adapter therefore turns
    that setting off (`tta_overrides={"bfloat16": False}` in `load_model`),
    so the forecasts on CPU differ slightly from those on CUDA, where the
    published settings are used. A model passed as `model` keeps the settings
    it was loaded with.

    For each series, columns present in its future `exog` become known
    covariates spanning `context + horizon`, built by concatenating the
    matching historical column from `context_exog` with the future values;
    columns present only in its `context_exog` become past covariates. Numeric
    and boolean columns are passed as numbers. Any other column is passed as
    a categorical covariate: its labels are replaced by integer codes, the
    same over the history and the horizon, and the backend encodes each
    category as the smoothed mean of the series over the steps of the context
    where it occurs. Whether a column is numeric is decided by its dtype. NaN
    values in the series and in the numeric covariates are treated as missing
    values; in a categorical covariate, a missing label is encoded as a
    category of its own. Infinite values, in the series or in a numeric
    covariate, raise a `ValueError` in the backend.

    When the index of a series is a pandas DatetimeIndex, the adapter passes
    its dates, followed by those of the forecast horizon, and the backend adds
    calendar features that depend on the frequency: day of the week, day of
    the year and a holiday indicator for daily and sub-daily series, and also
    the hour of the day for sub-daily ones; week of the year and the holiday
    indicator for weekly series; month or quarter and its number of business
    days for monthly and quarterly series; none for other frequencies. The
    holidays are fixed (1 January, 24, 25, 26 and 31 December, Good Friday,
    Easter Monday and the Thanksgiving of the United States) and cannot be
    changed from the adapter. The dates are passed as absolute instants, so
    for an index with a time zone the calendar features are those of UTC, not
    of the local time; use an index without a time zone to get the features
    of the local time. With a pandas RangeIndex no calendar features are
    used.

    **License.** The ci-proto weights and the `continuousintelligence` library
    are released under the ci-proto Code and Model Licence 1.0 [3]_, which is
    based on Apache 2.0 and allows research and commercial use, so loading the
    model raises no `LicenseWarning`. Its section 10 adds conditions for
    whoever distributes the code or the weights, or makes available outside
    their organisation a product or service that uses them (to include the
    licence, to display an attribution notice and to notify Continuous
    Intelligence once); internal use is exempt. The same conditions apply to
    an AI model that is distributed or made available after being trained,
    fine-tuned or distilled with the code, the weights or the forecasts of
    ci-proto. Read the licence before distributing a product that uses
    ci-proto.

    References
    ----------
    .. [1] https://github.com/continuousintelligence/ci

    .. [2] https://huggingface.co/ContinuousIntelligence/ci-proto

    .. [3] https://huggingface.co/ContinuousIntelligence/ci-proto/blob/main/LICENCE

    """

    supported_quantiles: list[float] = [
        0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9
    ]
    allow_exog: bool = True
    supports_past_only_covariates: bool = True
    supports_categorical_covariates: bool = True
    supports_heterogeneous_covariates: bool = True
    requires_equal_length_context: bool = False
    max_series_per_call: int | None = 1
    supports_nan_in_series: bool = True
    requires_hf_auth: bool = False
    requires_provider_auth: bool = False
    weights_repo_id: str | None = None
    weights_in_hf_cache: bool = True
    backend_package: str = "continuousintelligence>=0.3.0"
    default_model_id: str = "ContinuousIntelligence/ci-proto"

    _model_id_prefix: str = "ContinuousIntelligence/ci-proto"

    def __init__(
        self,
        model_id: str,
        *,
        model: Any | None = None,
        context_length: int = 16384,
        device: str = "auto",
        revision: str | None = None,
    ) -> None:
        """
        Initialise the adapter.

        Parameters
        ----------
        model_id : str
            HuggingFace model ID, e.g. `"ContinuousIntelligence/ci-proto"`.
            Must start with `"ContinuousIntelligence/ci-proto"`.
        model : object, default None
            Pre-loaded `continuousintelligence.Forecaster` instance. If
            `None`, the model is loaded lazily on the first call to `predict`.
        context_length : int, default 16384
            Maximum number of historical observations to retain as context.
            At `fit` time only the last `context_length` observations of
            `series` are stored. At `predict` time, if `context` is longer
            than `context_length` it is trimmed to this length; if it is
            shorter, all available observations are passed as-is. Must be a
            positive integer.
        device : str, default 'auto'
            Device placement for the model: `"auto"`, `"cuda"` or `"cpu"`.
            MPS falls back to CPU with a warning.
        revision : str, default None
            Revision of the Hugging Face repository the weights are
            downloaded from. If `None`, the latest revision is used.

        """

        _validate_model_id_prefix(model_id, self._model_id_prefix, type(self).__name__)
        _validate_positive_int("context_length", context_length)

        self.model_id       = model_id
        self._model         = model
        self.context_       = None
        self.context_exog_  = None
        self.context_length = context_length
        self.device         = device
        self.revision       = revision
        self.is_fitted      = False

    def get_params(self) -> dict:
        """
        Return the adapter's constructor parameters.

        Returns
        -------
        params : dict
            Keys: `model_id`, `context_length`, `device`, `revision`.

        """

        return {
            "model_id":       self.model_id,
            "context_length": self.context_length,
            "device":         self.device,
            "revision":       self.revision,
        }

    def set_params(self, **params) -> CIprotoAdapter:
        """
        Set adapter parameters. Resets the model when `model_id`, `device` or
        `revision` changes, since those control which weights are loaded and
        where they run.

        Parameters
        ----------
        **params :
            Valid keys: `model_id`, `context_length`, `device`, `revision`.

        Returns
        -------
        self : CIprotoAdapter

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
            return candidate_params

        return _apply_set_params(
            self,
            params,
            validate=validate,
            resets=(
                (
                    {"model_id", "device", "revision"},
                    lambda: setattr(self, "_model", None),
                ),
            ),
        )

    def fit(
        self,
        context: dict[str, pd.Series],
        context_exog: dict[str, pd.DataFrame | pd.Series | None] | None,
    ) -> CIprotoAdapter:
        """
        Store the training series and optional historical exogenous variables.
        No model training occurs since ci-proto is a zero-shot inference model.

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
        self : CIprotoAdapter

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
        Generate predictions using the ci-proto model.

        All input normalization, validation, and context trimming is performed
        upstream by `FoundationModel`; this method receives pre-processed dicts
        only, with a single series (`max_series_per_call = 1`).

        Parameters
        ----------
        steps : int
            Number of steps ahead to forecast.
        context : dict
            Context window of the series (already trimmed to
            `context_length`), keyed by its name.
        context_exog : dict, None
            Historical exogenous variables of the series (already trimmed).
            Columns not also present in its `exog` are forwarded as past
            covariates.
        exog : dict, None
            Future exogenous variables of the series for the forecast horizon.
            Each column is forwarded as a known covariate, concatenated with
            its historical values.
        quantiles : list of float, tuple of float, None
            Quantile levels to return, in the requested order. If `None`, a
            point forecast (median, quantile 0.5) is produced.

        Returns
        -------
        predictions : dict
            The name of the series mapped to a 2-D array of shape
            `(steps, n_quantiles)` with columns ordered to match `quantiles`.

        Notes
        -----
        A `ValueError` is raised if a requested quantile level is not one of
        `supported_quantiles`, or if `context` holds more than one series: a
        backend call with several series makes ci-proto forecast them
        jointly, so `FoundationModel` sends them one by one.

        """

        quantile_list = _validate_supported_quantiles(
            quantiles, self.supported_quantiles, "ci-proto"
        )
        if len(context) != 1:
            raise ValueError(
                f"{type(self).__name__} forecasts one series per call "
                f"(`max_series_per_call = 1`). Got {len(context)} series. "
                f"Use `FoundationModel` or `ForecasterFoundation`, which call "
                f"the adapter once per series."
            )

        self._load_model()
        import torch

        (name, series), = context.items()
        series_context_exog = (context_exog or {}).get(name)
        series_exog = (exog or {}).get(name)
        past_cols, future_cols = get_exog_signature(
            context_exog = series_context_exog,
            exog         = series_exog,
        )
        past, known, categorical_past, categorical_known = self._build_covariates(
            context_exog = series_context_exog,
            exog         = series_exog,
            past_cols    = past_cols,
            future_cols  = future_cols,
        )

        # The dates of the context and of the horizon, as epoch nanoseconds,
        # from which the backend derives its calendar features.
        timestamps = None
        freq = None
        if isinstance(series.index, pd.DatetimeIndex):
            dates = series.index.append(expand_index(series.index, steps))
            timestamps = torch.as_tensor(dates.as_unit("ns").asi8)
            freq = series.index.freqstr

        # `copy=True`: a view of the series is read-only with pandas 3, and
        # torch warns when it wraps a read-only array.
        history = series.to_numpy(dtype=np.float32, na_value=np.nan, copy=True)
        # `int(steps)`: the backend rejects a horizon that is not a Python
        # int, and `FoundationModel` also accepts NumPy integers.
        forecast = self._model.forecast(
            history            = torch.as_tensor(history[None, :]),
            horizon            = int(steps),
            past_covariates    = None if past is None else torch.as_tensor(past),
            future_covariates  = None if known is None else torch.as_tensor(known),
            categorical_past   = categorical_past,
            categorical_future = categorical_known,
            timestamps         = timestamps,
            freq               = freq,
        )

        # The forecast has shape (1, n_quantiles, steps), with the quantile
        # levels of the loaded checkpoint. A point forecast is the median.
        quantile_grid = [
            round(float(q), 6) for q in _tensor_to_numpy(self._model.quantiles)
        ]
        quantile_indices = _match_quantile_indices(
            quantile_grid, quantile_list if quantile_list is not None else [0.5]
        )
        expected_shape = (1, len(quantile_grid), steps)
        values = _tensor_to_numpy(forecast)
        if values.shape != expected_shape:
            raise ValueError(
                f"ci-proto returned an unexpected forecast shape for series "
                f"{name!r}: {values.shape}. Expected {expected_shape}."
            )

        return {name: values[0, quantile_indices, :].T}

    @staticmethod
    def _is_categorical(col_data: pd.Series) -> bool:
        """
        Whether a covariate column is passed to ci-proto as categorical.

        Parameters
        ----------
        col_data : pandas Series
            A single covariate column.

        Returns
        -------
        is_categorical : bool
            `False` for numeric and boolean columns, `True` otherwise.

        """

        return not (
            pd.api.types.is_numeric_dtype(col_data)
            or pd.api.types.is_bool_dtype(col_data)
        )

    @staticmethod
    def _to_float_array(col_data: pd.Series) -> np.ndarray:
        """
        Convert a numeric or boolean covariate column to a `float32` array.

        Parameters
        ----------
        col_data : pandas Series
            A single covariate column.

        Returns
        -------
        col_array : numpy ndarray
            1-D `float32` array, with NaN for missing values.

        """

        return col_data.to_numpy(dtype=np.float32, na_value=np.nan)

    @staticmethod
    def _to_codes(col_data: pd.Series) -> np.ndarray:
        """
        Map the labels of a categorical covariate column to integer codes.

        Parameters
        ----------
        col_data : pandas Series
            A single categorical covariate column, with the history followed
            by the future values for known covariates, so that a label gets
            the same code in both.

        Returns
        -------
        col_array : numpy ndarray
            1-D `float32` array with the code of each label
            (`pandas.factorize`), and NaN for missing labels.

        """

        codes, _ = pd.factorize(col_data, use_na_sentinel=True)

        return np.where(codes < 0, np.nan, codes).astype(np.float32)

    @classmethod
    def _build_covariates(
        cls,
        context_exog: pd.DataFrame | pd.Series | None,
        exog: pd.DataFrame | pd.Series | None,
        past_cols: tuple,
        future_cols: tuple,
    ) -> tuple[np.ndarray | None, np.ndarray | None, tuple[int, ...], tuple[int, ...]]:
        """
        Build the past and known covariate arrays of one series, and the rows
        of each that hold the codes of a categorical covariate.

        Parameters
        ----------
        context_exog : pandas DataFrame, pandas Series, None
            Historical exogenous variables of the series, aligned to its
            context. Must contain every column in `past_cols` and
            `future_cols`.
        exog : pandas DataFrame, pandas Series, None
            Future exogenous variables of the series, covering the forecast
            horizon. Must contain every column in `future_cols`.
        past_cols : tuple
            Columns known only over the context.
        future_cols : tuple
            Columns known over the context and the forecast horizon.

        Returns
        -------
        past : numpy ndarray, None
            Array of shape `(n_past_covariates, context_length)`, or `None`
            if `past_cols` is empty.
        known : numpy ndarray, None
            Array of shape `(n_known_covariates, context_length + steps)`,
            the historical values of each column followed by its future
            values, or `None` if `future_cols` is empty.
        categorical_past : tuple
            Positions of the rows of `past` that hold category codes: the
            columns that are not numeric in `context_exog`.
        categorical_known : tuple
            Positions of the rows of `known` that hold category codes: the
            columns that are not numeric in `exog`.

        """

        ctx = (
            context_exog.to_frame()
            if isinstance(context_exog, pd.Series) else context_exog
        )
        fut = exog.to_frame() if isinstance(exog, pd.Series) else exog

        past = []
        categorical_past = []
        for i, col in enumerate(past_cols):
            if cls._is_categorical(ctx[col]):
                past.append(cls._to_codes(ctx[col]))
                categorical_past.append(i)
            else:
                past.append(cls._to_float_array(ctx[col]))

        known = []
        categorical_known = []
        for i, col in enumerate(future_cols):
            if cls._is_categorical(fut[col]):
                known.append(
                    cls._to_codes(pd.concat([ctx[col], fut[col]], ignore_index=True))
                )
                categorical_known.append(i)
            else:
                known.append(
                    np.concatenate([
                        cls._to_float_array(ctx[col]),
                        cls._to_float_array(fut[col]),
                    ])
                )

        return (
            np.stack(past) if past else None,
            np.stack(known) if known else None,
            tuple(categorical_past),
            tuple(categorical_known),
        )

    def _load_model(self) -> None:
        """
        Load the ci-proto model into `self._model` if not already set.

        Returns
        -------
        None

        Notes
        -----
        This method is a no-op when `self._model` is already populated
        (either by a prior call or by the `model` constructor argument). The
        model is imported lazily from `continuousintelligence` and loaded with
        `load_model(self.model_id, device=..., revision=..., tta_overrides=...)`,
        which downloads (or loads from the Hugging Face cache) the two
        checkpoints and the inference settings of the repository given by
        `model_id`, resolving `self.device` to a concrete device name first.
        continuousintelligence only runs on CPU and CUDA, so MPS falls back to
        CPU with a warning. On CPU, `tta_overrides` turns off the `bfloat16`
        setting published with the weights (see the Notes of the class); on
        CUDA the published settings are used as they are. An `ImportError`
        with the install instruction is raised if `continuousintelligence` is
        not installed or is older than 0.3.0.

        """

        if self._model is not None:
            return

        try:
            from continuousintelligence import load_model
        except ImportError as exc:
            raise ImportError(
                f"continuousintelligence is required for CIprotoAdapter. "
                f'Install it with `pip install "{self.backend_package}"`.'
            ) from exc

        from importlib.metadata import PackageNotFoundError, version

        try:
            installed = version("continuousintelligence")
        except PackageNotFoundError:
            installed = None

        # Only the numeric components are compared, so that pre-releases
        # (`0.3.0rc1`) are accepted. Without metadata the check is skipped.
        release = tuple(
            int(part) for part in re.findall(r"\d+", installed or "")[:3]
        )
        if release and release < (0, 3, 0):
            raise ImportError(
                f"CIprotoAdapter requires `continuousintelligence>=0.3.0`, but "
                f"continuousintelligence {installed} is installed. Upgrade "
                f'with `pip install -U "{self.backend_package}"`.'
            )

        device = _resolve_torch_device(
            self.device,
            mps_fallback_message=(
                "MPS device is not supported by ci-proto because the "
                "continuousintelligence library only runs on CPU and CUDA. "
                "Falling back to CPU."
            ),
            stacklevel=6,
        )
        # The inference settings published with the weights run the model in
        # `bfloat16`, which on CPU is about ten times slower than single
        # precision, so on CPU that setting is turned off.
        self._model = load_model(
            self.model_id,
            device        = device,
            revision      = self.revision,
            tta_overrides = {"bfloat16": False} if device == "cpu" else None,
        )


_ADAPTER_REGISTRY: dict[str, type] = {
    # Only Chronos-2 checkpoints: Chronos and Chronos-Bolt pipelines take a
    # different input format and do not accept `cross_learning`.
    "amazon/chronos-2":    ChronosAdapter,
    "autogluon/chronos-2": ChronosAdapter,
    "google/timesfm-2.5": TimesFM25Adapter,
    "google/timesfm-3.0": TimesFM3Adapter,
    "NX-AI/TiRex-2":      TiRex2Adapter,
    # Only Moirai-2 checkpoints: the configs of Moirai 1.x and Moirai-MoE lack
    # arguments required by `Moirai2Module` (`patch_size`, `d_ff`).
    "Salesforce/moirai-2": MoiraiAdapter,
    "soda-inria/tabicl":  TabICLAdapter,
    "priorlabs/tabpfn":   TabPFNAdapter,
    "theforecastingcompany/t0": T0Adapter,
    "Synthefy/Nori":      NoriAdapter,
    "taharnbl/TS-ICL":    TSICLAdapter,
    "mistralai/Timestral": TimestralAdapter,
    "h2oai/timeh2o":      TimeH2OAdapter,
    "yhatlabs/ChakraTS-OS": ChakraTSAdapter,
    "ContinuousIntelligence/ci-proto": CIprotoAdapter,
}


def _resolve_adapter(model_id: str) -> type:
    """
    Return the adapter class for *model_id* based on prefix matching.

    Parameters
    ----------
    model_id : str
        The model ID for which to find the adapter class.

    Returns
    -------
    adapter_cls : type
        The adapter class corresponding to the given model ID.

    """

    for prefix, cls in _ADAPTER_REGISTRY.items():
        if model_id.startswith(prefix):
            return cls
    
    raise ValueError(
        f"No adapter found for model '{model_id}'. "
        f"Registered prefixes: {list(_ADAPTER_REGISTRY)}."
    )
