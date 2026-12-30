################################################################################
#                    skforecast.foundation._adapters._tsicl                    #
#                                                                              #
# This work by skforecast team is licensed under the BSD 3-Clause License.     #
################################################################################

from __future__ import annotations
from typing import Any
import numpy as np
import pandas as pd

from .._adapter_base import _AdapterBase
from .._utils import (
    _is_local_path,
    _validate_positive_int,
    _tensor_to_numpy,
    _resolve_torch_device,
    _apply_set_params,
    _warn_if_non_commercial,
    _check_backend_version,
)


class TSICLAdapter(_AdapterBase):
    """
    Adapter for EDF Lab TS-ICL foundation model.

    Parameters
    ----------
    model_id : str
        Model ID, e.g. `"taharnbl/TS-ICL"`. Used only to resolve this
        adapter; the underlying checkpoint is downloaded from the
        `taharnbl/TS-ICL` Hugging Face repository, controlled by
        `checkpoint_version`, unless `model` passes another location.
    model : object, str, pathlib.Path, default None
        Pre-instantiated `TSICL` model instance (the adapter does not set its
        precision, see Notes), or the location of the weights to use instead
        of those of `taharnbl/TS-ICL`: the path of a local checkpoint file,
        forwarded to `TSICL` as `model_path` (`checkpoint_version` is then
        not used), or a Hugging Face repository, forwarded as `hf_repo_id`
        (`checkpoint_version` is the name of the file in it). Load only
        checkpoint files you trust: tsicl unpickles them. If `None` or a
        location, a new instance is created lazily on the first call to
        `predict`.
        **Changed in version 0.28.0:** accepts the location of the weights.
    checkpoint_version : str, default 'tsicl-v2.ckpt'
        Checkpoint filename to download from the `taharnbl/TS-ICL`
        Hugging Face repository, or from the repository passed in `model`.
        Not used when `model` is a local checkpoint file. `'tsicl-v2.ckpt'`
        reads up to 8192 observations of context and forecasts up to 720
        steps in one pass. `'tsicl-v1.ckpt'` reads up to 4096 observations,
        forecasts up to 672 steps in one pass and ignores the covariates
        without future values (see Notes). Longer horizons are forecast by
        chaining several passes.
    context_length : int, default 4096
        Maximum number of historical observations to use as context. At fit
        time only the last `context_length` observations are stored. At
        predict time, if `context` is longer than `context_length` it is
        trimmed to this length; if it is shorter, all available observations
        are used as-is. Must be a positive integer. The backend reads at
        most the maximum context of the checkpoint (see
        `checkpoint_version`): a larger value is trimmed to it without a
        warning.
    device : str, default 'auto'
        Device placement for inference. `"auto"` selects CUDA when it is
        available and CPU otherwise. Also accepts explicit values such as
        `"cuda"`, `"mps"`, or `"cpu"`. MPS is experimental in tsicl, so it
        is used only when requested explicitly. The device also decides the
        precision the model is loaded with (see Notes).
    allow_auto_download : bool, default True
        Whether to allow automatic download of the checkpoint from Hugging
        Face Hub if it is not already cached locally. If `False` and the
        checkpoint is not cached, loading the model raises a `ValueError`.

    Attributes
    ----------
    model_id : str
        Model ID.
    context_ : dict
        Stored training series after fitting.
    context_exog_ : dict
        Stored historical exogenous variables after fitting.
    checkpoint_version : str
        Checkpoint filename downloaded from Hugging Face Hub (not used when
        `model` is a local checkpoint file).
    context_length : int
        Maximum number of historical observations used as context.
    device : str
        Device placement for inference.
    allow_auto_download : bool
        Whether automatic checkpoint download is allowed.
    allow_exog : bool
        Whether this adapter accepts exogenous variables. Always `True`.
    supports_past_only_covariates : bool
        Whether historical exog columns without future values are used as
        past-only covariates. `True`, which holds for the default
        checkpoint: `'tsicl-v1.ckpt'` ignores them (see Notes).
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
    point_forecast_source : str
        How `FoundationModel` obtains the point forecast of `predict` in a
        call that also asks for quantiles.
        `"median_quantile"` for TS-ICL: the point forecast is the 0.5 quantile.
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
    representative_model_id : str
        Model ID that represents this adapter in `list_adapters` and in the
        tools that need a concrete checkpoint. It is not a default value:
        `FoundationModel` always requires `model_id`.
    model_path_sources : tuple
        Where the backend can load the weights passed in `model` from:
        `"directory"` (a local folder), `"file"` (a local checkpoint file)
        and `"hub"` (a Hugging Face repository).
        `("file", "hub")` for TS-ICL.
    is_fitted : bool
        Whether the adapter has been fitted.

    Notes
    -----
    TS-ICL conditions on covariates that are known over the context, the
    forecast horizon, or both. skforecast exogenous variables map directly
    onto this channel: historical values (`context_exog`) are forwarded as
    `past_covariates` and future values (`exog`) as `future_covariates`.
    Covariates must be numeric; encode categoricals as numbers before
    passing them. Historical columns without future values are used as
    past-only covariates by `'tsicl-v2.ckpt'`, the default checkpoint.
    `'tsicl-v1.ckpt'` ignores them without a warning: with it, the forecast
    is the same as without those columns.

    TS-ICL only supports quantile levels on a 0.01 grid in `[0.01, 0.99]`
    (i.e. a subset of `[0.01, 0.02, ..., 0.99]`); requesting any other level
    raises a `ValueError` from the underlying library.

    The adapter requires `tsicl>=0.3.0`; with an older version, loading the
    model raises an `ImportError` with the upgrade command.

    The model is loaded in bfloat16 when the resolved device is CUDA (the
    choice of tsicl) and in float32 on any other device, where bfloat16 is
    several times slower. Forecasts on CUDA and on CPU therefore differ
    slightly with `'tsicl-v2.ckpt'`. With `'tsicl-v1.ckpt'` the difference
    is larger: use `device="cpu"` to run that checkpoint in float32.

    tsicl post-processes the forecasts with its default test-time
    adjustments (`tta="lite"`): quantiles are sorted, the forecasts of a
    series whose context has no negative values are clipped at 0, and those
    of a series whose context has only integer values are rounded. Both
    conditions are evaluated on the context the model reads, so they can
    change with `context_length`.

    With `allow_auto_download=True`, tsicl requests a small file of the
    Hugging Face repository on every load, so that the load is counted as a
    download. A failed request is ignored.

    References
    ----------
    .. [1] https://github.com/EDF-Lab/ts-icl

    .. [2] https://huggingface.co/taharnbl/TS-ICL

    """

    # Validation of this grid is delegated to the tsicl library.
    supported_quantiles: list[float] = [round(0.01 * i, 2) for i in range(1, 100)]
    point_forecast_source: str = "median_quantile"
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
    backend_package: str = "tsicl>=0.3.0"
    representative_model_id: str = "taharnbl/TS-ICL"
    model_path_sources: tuple[str, ...] = ("file", "hub")

    def __init__(
        self,
        model_id: str,
        *,
        model: Any | None = None,
        checkpoint_version: str = "tsicl-v2.ckpt",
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
        model : object, str, pathlib.Path, default None
            Pre-instantiated `TSICL` model instance (the adapter does not
            set its precision). If `None`, a new instance is created lazily
            on the first call to `predict`. A `str` or `pathlib.Path` is the
            location of the weights to load (see the class docstring).
        checkpoint_version : str, default 'tsicl-v2.ckpt'
            Checkpoint filename to download from the `taharnbl/TS-ICL`
            Hugging Face repository, or from the repository passed in
            `model`. Not used when `model` is a local checkpoint file.
            `'tsicl-v1.ckpt'` reads less context and ignores the covariates
            without future values (see the class docstring).
        context_length : int, default 4096
            Maximum number of historical observations to retain as context.
            At `fit` time only the last `context_length` observations of
            `series` (and `exog`) are stored. At `predict` time, if
            `context` is longer than `context_length` it is trimmed to
            this length before inference; if it is shorter, all available
            observations are passed as-is. Must be a positive integer. The
            backend reads at most the maximum context of the checkpoint
            (8192 observations for `'tsicl-v2.ckpt'`, 4096 for
            `'tsicl-v1.ckpt'`).
        device : str, default 'auto'
            Device placement for inference. `"auto"` selects CUDA when it
            is available and CPU otherwise. MPS is used only when requested
            explicitly.
        allow_auto_download : bool, default True
            Whether to allow automatic download of the checkpoint from
            Hugging Face Hub if it is not already cached locally. If
            `False` and the checkpoint is not cached, loading the model
            raises a `ValueError`.

        """

        _validate_positive_int("context_length", context_length)

        self.model_id             = model_id
        self._set_model(model)
        self._resolved_device     = None
        self.context_             = None
        self.context_exog_        = None
        self.checkpoint_version   = checkpoint_version
        self.context_length       = context_length
        self.device               = device
        self.allow_auto_download  = allow_auto_download
        self.is_fitted            = False

    def __getstate__(self) -> dict:
        """
        Return the state to pickle, without the resolved device.

        Returns
        -------
        state : dict
            Attributes of the adapter, with `_resolved_device` set to `None`,
            so that `device` is resolved again on the machine where the
            adapter is loaded.

        """

        state = self.__dict__.copy()
        state["_resolved_device"] = None

        return state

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
        Set adapter parameters. Resets the model when `checkpoint_version`,
        `allow_auto_download` or `device` changes: the first two control
        which checkpoint is loaded, and the device decides the precision the
        model is loaded with. A model passed with the `model` argument is
        discarded too.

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
                    {"checkpoint_version", "allow_auto_download", "device"},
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

        device = torch.device(self._resolve_device())

        # NOTE: `tta` is not passed, so tsicl applies its default test-time
        # adjustments (see the Notes of the class).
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
        `taharnbl/TS-ICL` Hugging Face repository, or from the location
        passed in `model` (as `model_path` or `hf_repo_id`). This method is a
        no-op when `self._model` is already populated. A `LicenseWarning` is
        issued after the import and the version check succeed, immediately
        before the checkpoint is loaded. An `ImportError` with the install
        instruction is raised if `tsicl` is not installed or is older than
        0.3.0. `precision="fp32"` is passed when the resolved device is not
        CUDA; on CUDA the precision is left to tsicl (see the Notes of the
        class).

        """

        if self._model is not None:
            return
        try:
            from tsicl import TSICL
        except ImportError as exc:
            raise ImportError(
                f"tsicl is required for TSICLAdapter. "
                f'Install it with `pip install "{self.backend_package}"`.'
            ) from exc

        _check_backend_version(type(self))

        _warn_if_non_commercial(self.model_id)

        # tsicl fixes the precision when the model is created and chooses
        # bfloat16 whenever CUDA is available, also if the model then runs
        # on another device, where bfloat16 is several times slower. The
        # default of tsicl is kept only for CUDA.
        model_kwargs = {}
        if not self._resolve_device().startswith("cuda"):
            model_kwargs["precision"] = "fp32"

        # A local checkpoint file passed in `model` goes to `model_path`, with
        # `allow_auto_download=False`: when the file is missing, tsicl would
        # otherwise download the default checkpoint to that path. A
        # repository passed in `model` replaces `taharnbl/TS-ICL`, and
        # `checkpoint_version` is the name of the file in it.
        allow_auto_download = self.allow_auto_download
        if self._model_path is not None:
            source = self._weights_source()
            if _is_local_path(source):
                model_kwargs["model_path"] = source
                allow_auto_download = False
            else:
                model_kwargs["hf_repo_id"] = source

        self._model = TSICL(
            checkpoint_version   = self.checkpoint_version,
            allow_auto_download  = allow_auto_download,
            **model_kwargs,
        )

    def _resolve_device(self) -> str:
        """
        Resolve `self.device` to a concrete device name, cached in
        `self._resolved_device` until `device` changes.

        Returns
        -------
        device : str
            Resolved device name.

        Notes
        -----
        `"auto"` resolves to CUDA when it is available and to CPU otherwise:
        MPS is experimental in tsicl, whose own default device never selects
        it. An explicit device is returned as it is.

        """

        if self._resolved_device is None:
            device = _resolve_torch_device(self.device)
            if self.device == "auto" and device.startswith("mps"):
                device = "cpu"
            self._resolved_device = device

        return self._resolved_device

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
