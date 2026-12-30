################################################################################
#                     skforecast.foundation._adapters._t0                      #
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
    _check_backend_version,
)


class T0Adapter(_AdapterBase):
    """
    Adapter for The Forecasting Company T0 foundation models.

    Parameters
    ----------
    model_id : str
        HuggingFace model ID, e.g. "theforecastingcompany/t0-alpha".
    model : T0Forecaster, str, pathlib.Path, default None
        Pre-loaded model instance. If `None`, the model is loaded lazily
        on the first call to `predict`.
        A `str` or `pathlib.Path` is the location of the weights to load
        lazily instead of those of `model_id`: a local folder or a Hugging
        Face repository (`'owner/name'`).
        **Changed in version 0.28.0:** accepts the location of the weights.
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
    point_forecast_source : str
        How `FoundationModel` obtains the point forecast of `predict` in a
        call that also asks for quantiles.
        `"median_quantile"` for T0: the point forecast is the 0.5 quantile.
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
    representative_model_id : str
        Model ID that represents this adapter in `list_adapters` and in the
        tools that need a concrete checkpoint. It is not a default value:
        `FoundationModel` always requires `model_id`.
    model_path_sources : tuple
        Where the backend can load the weights passed in `model` from:
        `"directory"` (a local folder), `"file"` (a local checkpoint file)
        and `"hub"` (a Hugging Face repository).
        `("directory", "hub")` for T0.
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
    point_forecast_source: str = "median_quantile"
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
    representative_model_id: str = "theforecastingcompany/t0-alpha"
    model_path_sources: tuple[str, ...] = ("directory", "hub")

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
        model : T0Forecaster, str, pathlib.Path, default None
            Pre-loaded model instance. If `None`, the model is loaded
            lazily on the first call to `predict`.
            A `str` or `pathlib.Path` is the location of the weights to
            load (see the class docstring).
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
        self._set_model(model)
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
        clearer `OSError` pointing to the likely cause. The same happens with
        a local folder passed in `model` that has no `config.json`.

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

        _check_backend_version(type(self))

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

        source = self._weights_source()
        model_kwargs = {} if self.torch_dtype is None else {"dtype": self.torch_dtype}
        try:
            model = T0Forecaster.from_pretrained(source, **model_kwargs)
        except TypeError as exc:
            if _is_local_path(source):
                raise OSError(
                    f"Could not load model from '{source}': the folder passed "
                    f"in `model` has no valid configuration (`config.json`)."
                ) from exc
            raise OSError(
                f"Could not load model '{source}' from the Hugging "
                f"Face Hub. Its configuration could not be downloaded: "
                f"check the model ID and the network connection. If the "
                f"repository is gated, visit "
                f"https://huggingface.co/{source} while logged in "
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
