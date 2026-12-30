################################################################################
#                   skforecast.foundation._adapters._tabicl                    #
#                                                                              #
# This work by skforecast team is licensed under the BSD 3-Clause License.     #
################################################################################

from __future__ import annotations
from typing import Any
import contextlib
import io
import numpy as np
import pandas as pd
import warnings

from ...utils import expand_index
from .._adapter_base import _AdapterBase
from .._utils import (
    _validate_positive_int,
    _apply_set_params,
)


class TabICLAdapter(_AdapterBase):
    """
    Adapter for TabICL zero-shot time-series foundation models.

    Parameters
    ----------
    model_id : str
        HuggingFace model ID, e.g. `"soda-inria/tabicl"`.
    model : object, str, pathlib.Path, default None
        Pre-instantiated `TabICLForecaster` instance (intended for testing
        only), or the path of a local checkpoint file (`.ckpt`), forwarded to
        `TabICLRegressor` as `model_path` instead of the default checkpoint.
        If `None` or a path, a new instance is created lazily on the first
        call to `predict`.
        **Changed in version 0.28.0:** accepts the path of a checkpoint file.
    context_length : int, default 4096
        Maximum number of historical observations to use as context. At fit
        time only the last `context_length` observations are stored. At
        predict time, if `context` is longer than `context_length` it is
        trimmed to this length; if it is shorter, all available observations
        are used as-is. Must be a positive integer.
    point_estimate : str, default 'mean'
        Method used to derive the point forecast from the TabICL output.
        Accepted values: `'mean'`, `'median'`. It is the point forecast of
        every method of the forecaster, including the `pred` column of
        `predict_interval` and of `backtesting_foundation`.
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
    point_forecast_source : str
        How `FoundationModel` obtains the point forecast of `predict` in a
        call that also asks for quantiles.
        `"same_call"` for TabICL: the backend returns the point forecast
        selected by `point_estimate` together with the quantiles.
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
    representative_model_id : str
        Model ID that represents this adapter in `list_adapters` and in the
        tools that need a concrete checkpoint. It is not a default value:
        `FoundationModel` always requires `model_id`.
    model_path_sources : tuple
        Where the backend can load the weights passed in `model` from:
        `"directory"` (a local folder), `"file"` (a local checkpoint file)
        and `"hub"` (a Hugging Face repository).
        `("file",)` for TabICL.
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
    point_forecast_source: str = "same_call"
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
    representative_model_id: str = "soda-inria/tabicl"
    model_path_sources: tuple[str, ...] = ("file",)
    _model_path_config_keys = ("tabicl_config", ("model_path",))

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
        model : object, str, pathlib.Path, default None
            Pre-instantiated `TabICLForecaster` instance. If `None`, a new
            instance is created lazily on the first call to `predict`.
            Intended for testing only.
            A `str` or `pathlib.Path` is the location of the weights to
            load (see the class docstring).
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
        self._set_model(model)
        self.context_          = None
        self.context_exog_     = None
        self.context_length    = context_length
        self.point_estimate    = point_estimate
        self.tabicl_config     = tabicl_config or {}
        self.temporal_features = temporal_features
        self.show_progress     = show_progress
        self.is_fitted         = False

        self._check_model_path_config()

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
            shape `(steps, 1)` when `quantiles` is `None` and
            `(steps, 1 + n_quantiles)` otherwise, with the point forecast
            first.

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
                # The point forecast comes first (point_forecast_source="same_call")
                predictions[series_name] = group[["target"] + quantile_list].to_numpy()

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

        The checkpoint file passed in `model` is forwarded to
        `TabICLRegressor` as `model_path`, with `allow_auto_download=False`:
        when the file is missing, TabICL would otherwise download the default
        checkpoint to that path.
        """

        if self._model is not None:
            return
        try:
            from tabicl.forecast import TabICLForecaster
        except ImportError as exc:
            raise ImportError(
                f"{self.backend_package} is required for TabICLAdapter. "
                f'Install it with `pip install "{self.backend_package}"`.'
            ) from exc
        
        tabicl_config = dict(self.tabicl_config or {})
        if self._model_path is not None:
            tabicl_config["model_path"] = self._weights_source()
            tabicl_config["allow_auto_download"] = False

        self._model = TabICLForecaster(
                          max_context_length = self.context_length,
                          temporal_features  = self.temporal_features,
                          point_estimate     = self.point_estimate,
                          tabicl_config      = tabicl_config,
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
