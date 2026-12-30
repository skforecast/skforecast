################################################################################
#                   skforecast.foundation._adapters._ciproto                   #
#                                                                              #
# This work by skforecast team is licensed under the BSD 3-Clause License.     #
################################################################################

from __future__ import annotations
from typing import Any
import numpy as np
import pandas as pd

from ...utils import expand_index
from .._adapter_base import _AdapterBase
from .._utils import (
    _validate_positive_int,
    _validate_model_id_prefix,
    _validate_supported_quantiles,
    _tensor_to_numpy,
    _resolve_torch_device,
    _apply_set_params,
    _check_backend_version,
    _match_quantile_indices,
    get_exog_signature,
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
    model : object, str, pathlib.Path, default None
        Pre-loaded `continuousintelligence.Forecaster` instance. If `None`,
        the model is loaded lazily on the first call to `predict`.
        A `str` or `pathlib.Path` is the location of the weights to load
        lazily instead of those of `model_id`: a local folder (a bundle
        with `model.ckpt` and `tta.json`) or a Hugging Face repository
        (`'owner/name'`). `revision` must be `None` with a local folder.
        **Changed in version 0.28.0:** accepts the location of the weights.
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
    point_forecast_source : str
        How `FoundationModel` obtains the point forecast of `predict` in a
        call that also asks for quantiles.
        `"median_quantile"` for ci-proto: the point forecast is the 0.5 quantile.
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
    representative_model_id : str
        Model ID that represents this adapter in `list_adapters` and in the
        tools that need a concrete checkpoint. It is not a default value:
        `FoundationModel` always requires `model_id`.
    model_path_sources : tuple
        Where the backend can load the weights passed in `model` from:
        `"directory"` (a local folder), `"file"` (a local checkpoint file)
        and `"hub"` (a Hugging Face repository).
        `("directory", "hub")` for ci-proto.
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
    point_forecast_source: str = "median_quantile"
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
    representative_model_id: str = "ContinuousIntelligence/ci-proto"
    model_path_sources: tuple[str, ...] = ("directory", "hub")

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
        model : object, str, pathlib.Path, default None
            Pre-loaded `continuousintelligence.Forecaster` instance. If
            `None`, the model is loaded lazily on the first call to `predict`.
            A `str` or `pathlib.Path` is the location of the weights to
            load (see the class docstring).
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
        self._set_model(model)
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
        `load_model(source, device=..., revision=..., tta_overrides=...)`,
        where `source` is the location passed in `model` or, if there is
        none, `model_id`. It downloads (or loads from the Hugging Face cache
        or the local folder) the two checkpoints and the inference settings,
        resolving `self.device` to a concrete device name first.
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

        _check_backend_version(type(self))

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
            self._weights_source(),
            device        = device,
            revision      = self.revision,
            tta_overrides = {"bfloat16": False} if device == "cpu" else None,
        )
