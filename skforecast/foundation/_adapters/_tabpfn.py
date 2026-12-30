################################################################################
#                   skforecast.foundation._adapters._tabpfn                    #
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
    _warn_if_non_commercial,
)


def _check_model_path_tabpfn(model_path: str | None, mode: str) -> None:
    """
    Raise an error if the checkpoint file passed in `model` is used with
    `mode='client'`, where the weights are on the Prior Labs servers.

    Parameters
    ----------
    model_path : str, None
        Location of the weights passed in `model`, or `None`.
    mode : str
        Inference mode of the adapter.

    Returns
    -------
    None

    """

    if model_path is not None and mode == "client":
        raise ValueError(
            f"The checkpoint file passed in `model` ('{model_path}') can only "
            f"be used with `mode='local'`: in `mode='client'` the model runs "
            f"on the Prior Labs servers."
        )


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
        adapter; the underlying checkpoint is controlled by `model` or by
        `tabpfn_model_config` (key `model_path`).
    model : object, str, pathlib.Path, default None
        Pre-instantiated `TabPFNTSPipeline` instance (intended for testing
        only), or the path of a local checkpoint file, forwarded to the TabPFN
        regressor as `model_path` instead of the default checkpoint (only
        with `mode='local'`). If `None` or a path, a new instance is created
        lazily on the first call to `predict`.
        **Changed in version 0.28.0:** accepts the path of a checkpoint file.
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
        forecast. Accepted values: `'mean'`, `'median'`, `'mode'`. It is the
        point forecast of every method of the forecaster, including the
        `pred` column of `predict_interval` and of `backtesting_foundation`.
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
    point_forecast_source : str
        How `FoundationModel` obtains the point forecast of `predict` in a
        call that also asks for quantiles.
        `"same_call"` for TabPFN-TS: the backend returns the point
        forecast selected by `point_estimate` together with the quantiles.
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
    representative_model_id : str
        Model ID that represents this adapter in `list_adapters` and in the
        tools that need a concrete checkpoint. It is not a default value:
        `FoundationModel` always requires `model_id`.
    model_path_sources : tuple
        Where the backend can load the weights passed in `model` from:
        `"directory"` (a local folder), `"file"` (a local checkpoint file)
        and `"hub"` (a Hugging Face repository).
        `("file",)` for TabPFN-TS.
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
    point_forecast_source: str = "same_call"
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
    representative_model_id: str = "priorlabs/tabpfn-ts"
    model_path_sources: tuple[str, ...] = ("file",)
    _model_path_config_keys = ("tabpfn_model_config", ("model_path",))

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
        model : object, str, pathlib.Path, default None
            Pre-instantiated `TabPFNTSPipeline` instance. If `None`, a new
            instance is created lazily on the first call to `predict`.
            Intended for testing only.
            A `str` or `pathlib.Path` is the location of the weights to
            load (see the class docstring).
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
        self._set_model(model)
        self.context_            = None
        self.context_exog_       = None
        self.context_length      = context_length
        self.mode                = mode
        self.point_estimate      = point_estimate
        self.tabpfn_model_config = tabpfn_model_config or {}
        self.temporal_features   = temporal_features
        self.show_progress       = show_progress
        self.is_fitted           = False

        _check_model_path_tabpfn(self._model_path, mode)
        self._check_model_path_config()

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
            _check_model_path_tabpfn(
                self._model_path, candidate_params.get("mode", self.mode)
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
            shape `(steps, 1)` when `quantiles` is `None` and
            `(steps, 1 + n_quantiles)` otherwise, with the point forecast
            first.

        """

        # TabPFN reads the checkpoint file again in every call, and downloads
        # the default checkpoint to that path when it is missing: check that
        # the file passed in `model` still exists before every call.
        self._weights_source()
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
                # The point forecast comes first (point_forecast_source="same_call")
                predictions[series_name] = group[["target"] + quantile_list].to_numpy()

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
        tabpfn_model_config = dict(self.tabpfn_model_config or {})
        if self._model_path is not None:
            tabpfn_model_config["model_path"] = self._weights_source()
        if tabpfn_model_config:
            kwargs["tabpfn_model_config"] = tabpfn_model_config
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
