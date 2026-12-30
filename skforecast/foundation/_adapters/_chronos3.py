################################################################################
#                  skforecast.foundation._adapters._chronos3                   #
#                                                                              #
# This work by skforecast team is licensed under the BSD 3-Clause License.     #
################################################################################

from __future__ import annotations
from typing import Any
from packaging.version import Version

from .._utils import _get_backend_version, _resolve_torch_device
from ._chronos import ChronosAdapter


class Chronos3Adapter(ChronosAdapter):
    """
    Adapter for Amazon Chronos-3 foundation models.

    Chronos-3 is loaded and called through `chronos-forecasting` in the same
    way as Chronos-2, so this adapter inherits `fit`, `predict`, `get_params`
    and `set_params` from `ChronosAdapter`. It declares what differs: the
    minimum version of the backend, the checkpoint that represents it in
    `list_adapters` and the default context length.

    Parameters
    ----------
    model_id : str
        HuggingFace model ID, e.g. "amazon/chronos-3-small".
    model : Chronos3Pipeline, str, pathlib.Path, default None
        Pipeline already loaded by the user: the whole object returned by
        `BaseChronosPipeline.from_pretrained`, not its `model` attribute. If
        `None`, the pipeline is loaded lazily on the first call to `predict`.
        A `str` or `pathlib.Path` is the location of the weights to load
        lazily instead of those of `model_id`: a local folder or a Hugging
        Face repository (`'owner/name'`).
    context_length : int, default 32768
        Maximum number of historical observations to use as context. At fit
        time only the last `context_length` observations are stored. At
        predict time, if `context` is longer than `context_length` it is
        trimmed to this length; if it is shorter, all available observations
        are used as-is. Defaults to 32768, which matches the maximum context
        window of Chronos-3. Must be a positive integer.
    predict_kwargs : dict, default None
        Additional keyword arguments forwarded to the pipeline's
        `predict_quantiles` method, which passes them on to its `predict`
        method: for example `batch_size`, or the post-processing options
        described in Notes.
    device_map : str, default 'auto'
        Device placement for the model, forwarded to
        `BaseChronosPipeline.from_pretrained`. Accepts `"auto"` and explicit
        values such as `"cuda"`, `"mps"`, or `"cpu"`. `"auto"` selects MPS
        (Apple Silicon) from `chronos-forecasting` 3.0.1 (see Notes).
    torch_dtype : object, default None
        Torch dtype forwarded to `BaseChronosPipeline.from_pretrained`. If
        `None`, the backend chooses it (see Notes).
    cross_learning : bool, default False
        If `True`, Chronos shares information across the series that are
        forecast in the same batch when predicting in multi-series mode.
        Forwarded directly to `predict_quantiles`, so the default of the
        Chronos-3 pipeline (`True`) is not used. Ignored in single-series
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
        the same backend call. `False` for Chronos-3: `FoundationModel` groups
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
        context. `True` for Chronos-3, which treats them as missing values.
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
        `"median_quantile"` for Chronos-3: the point forecast is the 0.5
        quantile.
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
        `None` for Chronos-3: the weights are downloaded from `model_id`.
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
        `("directory", "hub")` for Chronos-3.
    is_fitted : bool
        Whether the adapter has been fitted.

    Notes
    -----
    `chronos-forecasting` 3.0 or later is required. Chronos-2 checkpoints are
    served by `ChronosAdapter`, which also works with earlier versions.

    NaN values in covariates are treated by Chronos-3 as missing values.

    The Chronos-3 pipeline applies by default several steps that Chronos-2
    does not have. The adapter does not change them; each one can be disabled
    in `predict_kwargs`, e.g. `predict_kwargs={"snap_integers": False}`:

    - `snap_integers`: the forecasts are rounded to integers when every
    value of the context is an integer, also in a continuous series stored
    with no decimals. Quantile levels that the backend interpolates are not
    rounded.
    - `clip_nonnegative`: the forecasts are clipped at zero when the context
    has no negative values.
    - `symmetric_averaging`: the forecast is the average of the forecasts of
    the series and of the negated series, which takes up to twice as long.
    It is skipped when the minimum of the context is exactly zero.
    - `context_upsampling`: more forward passes, which take longer. In
    `chronos-forecasting` 3.0 it only applies to contexts of up to 1024
    observations (with `cross_learning=True`, the longest series of the
    batch decides) and horizons of up to 256 steps.

    These steps are decided for each context window, so they may apply to
    some folds of a backtesting and not to others.

    The forecast of a given step can change with `steps`, because the model
    forecasts in patches of 16 steps, or of 4 with `context_upsampling`: with
    it, `steps=4` and `steps=5` give different first steps; without it,
    `steps=16` and `steps=17`.

    The model is trained on quantile levels from 0.001 to 0.999. Levels
    outside that range are returned as the nearest of those two, and horizons
    longer than 1024 steps are forecast autoregressively by the backend,
    which warns about it.

    The checkpoints are stored in float16. If `torch_dtype` is `None`, the
    backend loads them in float32, except on a CUDA device, where it keeps
    float16.

    The Chronos-3 pipeline of `chronos-forecasting` 3.0.0 cannot predict on
    MPS, so with that version `device_map='auto'` loads the model on CPU on
    Apple Silicon.

    Conditioning the forecast on text (the `text` argument of `predict_df`
    in the backend), several targets per series and the `aggregation`
    argument of the pipeline are not supported by this adapter.

    References
    ----------
    .. [1] https://github.com/amazon-science/chronos-forecasting

    .. [2] https://huggingface.co/amazon/chronos-3-small

    """

    supported_quantiles: list[float] | None = None
    point_forecast_source: str = "median_quantile"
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
    backend_package: str = "chronos-forecasting>=3.0"
    representative_model_id: str = "amazon/chronos-3-small"
    model_path_sources: tuple[str, ...] = ("directory", "hub")

    def __init__(
        self,
        model_id: str,
        *,
        model: Any | None = None,
        context_length: int = 32768,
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
            HuggingFace model ID, e.g. "amazon/chronos-3-small".
        model : Chronos3Pipeline, str, pathlib.Path, default None
            Pipeline already loaded by the user (the whole object, not its
            `model` attribute). If `None`, the pipeline is loaded lazily on
            the first call to `predict`.
            A `str` or `pathlib.Path` is the location of the weights to
            load (see the class docstring).
        context_length : int, default 32768
            Maximum number of historical observations to retain as context
            (see the class docstring). Must be a positive integer.
        predict_kwargs : dict, default None
            Additional keyword arguments forwarded verbatim to the
            pipeline's `predict_quantiles` method.
        device_map : str, default 'auto'
            Device placement for the model, forwarded to
            `BaseChronosPipeline.from_pretrained`.
        torch_dtype : object, default None
            Torch dtype forwarded to `BaseChronosPipeline.from_pretrained`
            (e.g. `torch.bfloat16`).
        cross_learning : bool, default False
            If `True`, Chronos shares information across all series in
            the batch when predicting in multi-series mode. Forwarded
            directly to `predict_quantiles`. Ignored in single-series mode.

        """

        super().__init__(
            model_id,
            model          = model,
            context_length = context_length,
            predict_kwargs = predict_kwargs,
            device_map     = device_map,
            torch_dtype    = torch_dtype,
            cross_learning = cross_learning,
        )

    def _resolve_device_map(self) -> str:
        """
        Return the `device_map` with which the pipeline is loaded.

        Returns
        -------
        device_map : str
            `"cpu"` when `self.device_map` is `"auto"`, the best device is MPS
            and the installed `chronos-forecasting` is older than 3.0.1;
            `self.device_map`, unchanged, otherwise.

        Notes
        -----
        `predict_quantiles` of `chronos-forecasting` 3.0.0 converts a tensor to
        float64, which MPS does not support, and raises a `TypeError`:
        https://github.com/amazon-science/chronos-forecasting/issues/564. An
        explicit device is respected.

        """

        # TODO: Remove when `backend_package` requires chronos-forecasting>=3.0.1.
        if self.device_map == "auto":
            installed = _get_backend_version("chronos-forecasting")
            if (
                installed is not None
                and Version(installed.base_version) < Version("3.0.1")
                and _resolve_torch_device("auto") == "mps"
            ):
                return "cpu"

        return self.device_map
