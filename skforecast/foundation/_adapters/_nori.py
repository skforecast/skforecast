################################################################################
#                    skforecast.foundation._adapters._nori                     #
#                                                                              #
# This work by skforecast team is licensed under the BSD 3-Clause License.     #
################################################################################

from __future__ import annotations
from typing import Any
import numpy as np
import pandas as pd
import warnings

from ...utils import expand_index
from .._adapter_base import _AdapterBase
from .._utils import (
    _is_local_path,
    _validate_positive_int,
    _apply_set_params,
)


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
        overridden by `model` or in `nori_config`, to select the checkpoint
        downloaded from HuggingFace.
    model : object, str, pathlib.Path, default None
        Pre-instantiated `NoriRegressor` instance (intended for testing only),
        or the location of the weights to use instead of those of `model_id`:
        the path of a local checkpoint file (`.pt`), forwarded to
        `NoriRegressor` as `model_path`, or a Hugging Face repository that
        holds a `nori.pt` file, forwarded as `model`. If `None` or a
        location, a new instance is created lazily on the first call to
        `predict`.
        **Changed in version 0.28.0:** accepts the location of the weights.
    context_length : int, default 4096
        Maximum number of historical observations to use as context rows. At fit
        time only the last `context_length` observations are stored. At predict
        time, if `context` is longer than `context_length` it is trimmed to this
        length; if it is shorter, all available observations are used as-is. Must
        be a positive integer.
    point_estimate : str, default 'mean'
        Method used to derive the point forecast from Nori's predictive
        distribution. Accepted values: `'mean'`, `'median'`, `'mode'`. It is
        the point forecast of every method of the forecaster, including the
        `pred` column of `predict_interval` and of `backtesting_foundation`;
        since the backend returns either the point forecast or the quantiles
        in one call, those two methods call it twice. With `'median'` the
        point forecast may differ slightly from the 0.5 quantile, which the
        backend computes in a different pass.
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
    point_forecast_source : str
        How `FoundationModel` obtains the point forecast of `predict` in a
        call that also asks for quantiles.
        `"extra_call"` for Nori: the backend returns either the point
        forecast or the quantiles in one call, so the point forecast
        needs a second call.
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
    representative_model_id : str
        Model ID that represents this adapter in `list_adapters` and in the
        tools that need a concrete checkpoint. It is not a default value:
        `FoundationModel` always requires `model_id`.
    model_path_sources : tuple
        Where the backend can load the weights passed in `model` from:
        `"directory"` (a local folder), `"file"` (a local checkpoint file)
        and `"hub"` (a Hugging Face repository).
        `("file", "hub")` for Nori.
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
    point_forecast_source: str = "extra_call"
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
    representative_model_id: str = "Synthefy/Nori"
    model_path_sources: tuple[str, ...] = ("file", "hub")
    _model_path_config_keys = ("nori_config", ("model", "model_path"))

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
        model : object, str, pathlib.Path, default None
            Pre-instantiated `NoriRegressor` instance. If `None`, a new
            instance is created lazily on the first call to `predict`.
            Intended for testing only.
            A `str` or `pathlib.Path` is the location of the weights to
            load (see the class docstring).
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
        self._set_model(model)
        self.context_              = None
        self.context_exog_         = None
        self.context_length        = context_length
        self.point_estimate        = point_estimate
        self.add_calendar_features = add_calendar_features
        self.n_fourier_terms       = n_fourier_terms
        self.nori_config           = nori_config or {}
        self.is_fitted             = False

        self._check_model_path_config()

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
        # `model_id` (or the repository passed in `model`) is passed through.
        # A local checkpoint file passed in `model` goes to `model_path`, and
        # `model` is then `model_id`, which selects the default inference
        # config of the base model.
        config = dict(self.nori_config)
        source = self._weights_source()
        if _is_local_path(source):
            config["model_path"] = source
            source = self.model_id
        config.setdefault("model", source)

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
