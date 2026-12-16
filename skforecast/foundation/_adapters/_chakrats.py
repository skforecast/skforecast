################################################################################
#                  skforecast.foundation._adapters._chakrats                   #
#                                                                              #
# This work by skforecast team is licensed under the BSD 3-Clause License.     #
################################################################################

from __future__ import annotations
from typing import Any
import numpy as np
import pandas as pd

from .._adapter_base import _AdapterBase
from .._utils import (
    _validate_positive_int,
    _validate_model_id_prefix,
    _validate_supported_quantiles,
    _apply_set_params,
    _warn_if_non_commercial,
    _check_backend_version,
    _match_quantile_indices,
    get_exog_signature,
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
    each series apart, so a series is never forecast with the data of the
    other series of the call. Its forecast can still change slightly with the
    batch because of numerical precision (around 1e-07 in relative terms on a
    CPU, up to about 1e-03 on a GPU).

    Parameters
    ----------
    model_id : str
        HuggingFace model ID, e.g. `"yhatlabs/ChakraTS-OS-10M"`. Must start with
        `"yhatlabs/ChakraTS-OS"`. It is the Hugging Face repository the weights
        are downloaded from.
    model : object, str, pathlib.Path, default None
        Pre-loaded `yhatmodels.ChakraTS` instance. If `None`, the model is loaded
        lazily on the first call to `predict`.
        A `str` or `pathlib.Path` is the location of the weights to load
        lazily instead of those of `model_id`: a local folder or a Hugging
        Face repository (`'owner/name'`).
        **Changed in version 0.28.0:** accepts the location of the weights.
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
    point_forecast_source : str
        How `FoundationModel` obtains the point forecast of `predict` in a
        call that also asks for quantiles.
        `"median_quantile"` for ChakraTS: the point forecast is the 0.5 quantile.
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
        Model ID that represents this adapter in `list_adapters` and in the
        tools that need a concrete checkpoint. It is not a default value:
        `FoundationModel` always requires `model_id`.
    model_path_sources : tuple
        Where the backend can load the weights passed in `model` from:
        `"directory"` (a local folder), `"file"` (a local checkpoint file)
        and `"hub"` (a Hugging Face repository).
        `("directory", "hub")` for ChakraTS.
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
    point_forecast_source: str = "median_quantile"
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
    model_path_sources: tuple[str, ...] = ("directory", "hub")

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
        model : object, str, pathlib.Path, default None
            Pre-loaded `yhatmodels.ChakraTS` instance. If `None`, the model
            is loaded lazily on the first call to `predict`.
            A `str` or `pathlib.Path` is the location of the weights to
            load (see the class docstring).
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

        _check_backend_version(type(self))

        _warn_if_non_commercial(self.model_id)

        self._model = ChakraTS.from_pretrained(
            self._weights_source(),
            device = None if self.device == "auto" else self.device,
        )
