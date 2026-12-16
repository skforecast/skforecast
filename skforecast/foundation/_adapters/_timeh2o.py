################################################################################
#                   skforecast.foundation._adapters._timeh2o                   #
#                                                                              #
# This work by skforecast team is licensed under the BSD 3-Clause License.     #
################################################################################

from __future__ import annotations
from typing import Any
import numpy as np
import pandas as pd
import warnings

from ...exceptions import FeatureOutOfRangeWarning
from .._adapter_base import _AdapterBase
from .._utils import (
    _validate_positive_int,
    _validate_model_id_prefix,
    _resolve_torch_device,
    _apply_set_params,
    _warn_if_non_commercial,
    _check_backend_version,
    get_exog_signature,
)


class TimeH2OAdapter(_AdapterBase):
    """
    Adapter for H2O.ai TimeH2O foundation models.

    Parameters
    ----------
    model_id : str
        HuggingFace model ID, e.g. `"h2oai/timeh2o-v1"`. Must start with
        `"h2oai/timeh2o"`.
    model : object, str, pathlib.Path, default None
        Pre-loaded `h2ofm.TimeH2O` instance. If `None`, the model is loaded
        lazily on the first `predict` call.
        A `str` or `pathlib.Path` is the location of the weights to load
        lazily instead of those of `model_id`: a local folder or a Hugging
        Face repository (`'owner/name'`).
        **Changed in version 0.28.0:** accepts the location of the weights.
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
    point_forecast_source : str
        How `FoundationModel` obtains the point forecast of `predict` in a
        call that also asks for quantiles.
        `"median_quantile"` for TimeH2O: the point forecast is the 0.5 quantile.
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
        Model ID that represents this adapter in `list_adapters` and in the
        tools that need a concrete checkpoint. It is not a default value:
        `FoundationModel` always requires `model_id`.
    model_path_sources : tuple
        Where the backend can load the weights passed in `model` from:
        `"directory"` (a local folder), `"file"` (a local checkpoint file)
        and `"hub"` (a Hugging Face repository).
        `("directory", "hub")` for TimeH2O.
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
    point_forecast_source: str = "median_quantile"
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
    model_path_sources: tuple[str, ...] = ("directory", "hub")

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
        model : object, str, pathlib.Path, default None
            Pre-loaded `h2ofm.TimeH2O` instance. If `None`, the model is
            loaded lazily on the first `predict` call.
            A `str` or `pathlib.Path` is the location of the weights to
            load (see the class docstring).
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
        self._set_model(model)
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
        with a warning. `h2ofm` 0.43 or later must be installed (it
        requires Python >= 3.12); an `ImportError` is raised otherwise. A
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

        _check_backend_version(type(self))

        _warn_if_non_commercial(self.model_id)

        self._model = TimeH2O.from_pretrained(
            self._weights_source(),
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
