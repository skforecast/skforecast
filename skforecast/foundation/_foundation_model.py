################################################################################
#                               FoundationModel                                #
#                                                                              #
# This work by skforecast team is licensed under the BSD 3-Clause License.     #
################################################################################

from __future__ import annotations
from typing import Any
import copy
import sys
import warnings
import numpy as np
import pandas as pd
from sklearn.base import clone

from .. import __version__
from ._adapters import _resolve_adapter, _check_model_repo
from ..exceptions import (
    IgnoredArgumentWarning,
    InputTypeWarning,
    MissingExogWarning,
    MissingValuesWarning,
    SaveLoadSkforecastWarning,
)
from ._utils import (
    _is_local_path,
    check_preprocess_series_foundation,
    group_series_by_exog_signature,
    align_context_exog,
    align_exog_dtypes,
    drop_past_only_exog,
    check_past_only_exog_names,
    _check_past_only_exog_type,
    _get_past_only_exog_names,
    _extract_exog_columns,
    _left_pad_context,
    _get_adapter_columns,
    _set_eval_mode,
)
from ..utils import (
    check_preprocess_exog_multiseries,
    align_series_and_exog_multiseries,
    expand_index,
    _find_stack_level,
    _escape_control_chars,
    _escape_html,
    get_style_repr_html,
)


class FoundationModel:
    """
    Scikit-learn compatible interface for foundation time-series models.

    Currently supports Amazon Chronos-2 and Chronos-3, Google TimesFM 2.5 and
    3.0, Salesforce Moirai 2.0, TabICLv2, TabPFN-TS, T0, Synthefy Nori, EDF
    Lab TS-ICL, Mistral AI Timestral, NX-AI TiRex-2, H2O.ai TimeH2O, YHat Labs
    ChakraTS and Continuous Intelligence ci-proto.
    For full skforecast ecosystem integration (backtesting, model selection, etc.)
    use `ForecasterFoundation` instead.

    Parameters
    ----------
    model_id : str
        HuggingFace model ID. The adapter is resolved automatically from
        the `model_id` prefix. Repositories that share a prefix but whose
        weights the adapter cannot load (such as ONNX or Flax exports) raise
        a `ValueError` that gives the reason. Available model IDs:

        Amazon Chronos-2 (supports `exog`):

        - `'amazon/chronos-2'`
        - `'autogluon/chronos-2-small'`
        - `'autogluon/chronos-2-synth'`

        Amazon Chronos-3 (supports `exog`):

        - `'amazon/chronos-3-tiny'`
        - `'amazon/chronos-3-mini'`
        - `'amazon/chronos-3-small'`
        - `'amazon/chronos-3-base'`
        - `'amazon/chronos-3-large'`

        Google TimesFM 2.5 (does not support `exog`):

        - `'google/timesfm-2.5-200m-pytorch'`

        Google TimesFM 3.0 (supports `exog`):

        - `'google/timesfm-3.0-pytorch'`

        Salesforce Moirai 2.0 (does not support `exog`):

        - `'Salesforce/moirai-2.0-R-small'`

        TabICLv2 (supports `exog`):

        - `'soda-inria/tabicl'`
        
        Prior Labs TabPFN-TS (supports `exog`):

        - `'priorlabs/tabpfn-ts'`

        The Forecasting Company T0 (supports `exog`):

        - `'theforecastingcompany/t0-alpha'`

        Synthefy Nori (supports `exog`):

        - `'Synthefy/Nori'`
        - `'Synthefy/Nori-1-5'`
        - `'Synthefy/Nori-30M'`
        - `'Synthefy/Nori-100M'`

        EDF Lab TS-ICL (supports `exog`):

        - `'taharnbl/TS-ICL'`

        Mistral AI Timestral (supports `exog`):

        - `'mistralai/Timestral-5M'`
        - `'mistralai/Timestral-28M'`
        - `'mistralai/Timestral-123M'`
        - `'mistralai/Timestral-209M'`

        NX-AI TiRex-2 (supports `exog`):

        - `'NX-AI/TiRex-2'`

        H2O.ai TimeH2O (supports `exog`; the tiny checkpoint ignores it):

        - `'h2oai/timeh2o-v1'`
        - `'h2oai/timeh2o-v1-tiny'`

        YHat Labs ChakraTS (supports `exog`):

        - `'yhatlabs/ChakraTS-OS-10M'`

        Continuous Intelligence ci-proto (supports `exog`):

        - `'ContinuousIntelligence/ci-proto'`

        See References for links to model documentation and model cards.
    model : object, str, pathlib.Path, default None
        Backend object already loaded by the user (for example a fine-tuned
        model), used instead of loading the weights of `model_id`. Its type
        depends on the adapter (for example `BaseChronosPipeline` for
        Chronos-2): see the documentation of the adapter class. If `None`,
        the adapter loads its weights on the first `predict`; these weights
        are not saved with the forecaster (`save_forecaster`, pickle) nor
        copied by `copy.deepcopy`, and are loaded again on the first
        `predict` after loading or copying. `model` is not a
        parameter of `get_params`: copies made with `sklearn.base.clone`
        (such as the estimator of `ForecasterFoundation` and the copies of
        the hyperparameter search) share the same object, without copying
        the weights, and its PyTorch module (the object itself or its
        `model` attribute) is set to evaluation mode before predicting.
        `copy.deepcopy` also shares the object with the copy. A
        `set_params` call that resets the backend discards it with a
        warning. The object is not saved with the forecaster
        (`save_forecaster`, pickle), which issues a
        `SaveLoadSkforecastWarning` when it is saved and when it is loaded:
        after loading, `predict` raises an error until the model is passed
        again with `set_model`. Keyword-only argument.

        A `str` or `pathlib.Path` is the location of the weights to load
        instead of those of `model_id`: a local folder or checkpoint file,
        or a Hugging Face repository (`'owner/name'`). The adapter loads them
        on the first `predict`, and the locations it accepts are listed in
        the documentation of the adapter class. `model_id` still selects the
        adapter and the license, so the weights must have its architecture
        (for example, a fine-tuned copy of `model_id`). A local path must
        exist and is stored as an absolute path; remote URLs (`s3://`,
        `hf://`) are not supported. The location, not the weights, is saved
        with the forecaster and passed to its copies; `set_params` discards
        it, with a warning, only when `model_id` changes.
        **Changed in version 0.28.0:** the copies share the backend object
        passed in `model` (before, they loaded the weights of `model_id`),
        and Chronos-2 and Moirai 2.0 take that object in `model` instead of
        `pipeline` and `module`, which are deprecated. The weights loaded by
        the adapter are no longer saved with the forecaster, and neither is
        the object passed in `model`, which `copy.deepcopy` shares instead of
        copying. `model` also accepts the location of the weights.
    past_only_exog : str, list, default None
        Names of the exogenous variables whose future values are not known
        in advance (past-only covariates), for example a sensor reading or
        the sales of a competitor. Only their historical values are used:
        `predict` removes these columns from the future `exog`, so the
        same `exog` can hold every column, as it does in backtesting. If
        `None`, every exogenous variable is expected to have future values.
        Keyword-only argument.

        Each name must be a column of the historical exog of at least one
        series: otherwise `fit`, and `predict` when `context` is passed
        (with `check_inputs=True`), raise a `ValueError`. If the adapter
        cannot use past-only covariates
        (`supports_past_only_covariates=False`), the declared columns are
        not used and an `IgnoredArgumentWarning` is issued.
        **New in version 0.28.0**
    **kwargs :
        Additional keyword arguments forwarded to the underlying adapter.
        Valid keys depend on the model selected by `model_id`. See the
        corresponding adapter class documentation or the model card linked
        in the References section below for the full parameter list.

        Commonly used kwargs by model:

        - **Amazon Chronos-2** (`ChronosAdapter`): `context_length` (int,
          default 8192), `device_map` (str, default `'auto'`),
          `torch_dtype` (object, default None), `predict_kwargs` (dict,
          default None), `cross_learning` (bool, default False).
        - **Amazon Chronos-3** (`Chronos3Adapter`): `context_length` (int,
          default 32768), `device_map` (str, default `'auto'`),
          `torch_dtype` (object, default None), `predict_kwargs` (dict,
          default None), `cross_learning` (bool, default False).
        - **Google TimesFM 2.5** (`TimesFM25Adapter`): `context_length` (int,
          default 512), `max_horizon` (int, default 512),
          `forecast_config_kwargs` (dict, default None).
        - **Google TimesFM 3.0** (`TimesFM3Adapter`): `context_length` (int,
          default 2048), `device` (str, default `'auto'`), `predict_kwargs`
          (dict, default None).
        - **Salesforce Moirai 2.0** (`MoiraiAdapter`): `context_length` (int,
          default 2048), `device` (str, default `'auto'`).
        - **TabICLv2** (`TabICLAdapter`): `context_length` (int, default
          4096), `point_estimate` (str, default `'mean'`), `tabicl_config`
          (dict, default None), `temporal_features` (list, default None),
          `show_progress` (bool, default False; set to True to show the
          tqdm bar emitted during inference).
        - **Prior Labs TabPFN-TS** (`TabPFNAdapter`): `context_length`
          (int, default 32768), `mode` (str, default `'local'`),
          `point_estimate` (str, default `'median'`), `tabpfn_model_config`
          (dict, default None), `temporal_features` (list, default None),
          `show_progress` (bool, default False; set to True to show the
          tqdm bar emitted during inference).
        - **The Forecasting Company T0** (`T0Adapter`): `context_length`
          (int, default 8192), `device_map` (str, default `'auto'`),
          `torch_dtype` (object, default None).
        - **Synthefy Nori** (`NoriAdapter`): `context_length` (int, default
          4096), `point_estimate` (str, default `'mean'`),
          `add_calendar_features` (bool, default True), `n_fourier_terms`
          (int, default 2), `nori_config` (dict, default None).
        - **EDF Lab TS-ICL** (`TSICLAdapter`): `checkpoint_version` (str,
          default `'tsicl-v2.ckpt'`), `context_length` (int, default 4096),
          `device` (str, default `'auto'`), `allow_auto_download` (bool,
          default True).
        - **Mistral AI Timestral** (`TimestralAdapter`): `context_length`
          (int, default 4096), `device` (str, default `'auto'`),
          `predict_kwargs` (dict, default None).
        - **NX-AI TiRex-2** (`TiRex2Adapter`): `context_length` (int, default
          2048), `device` (str, default `'auto'`), `predict_kwargs` (dict,
          default None).
        - **H2O.ai TimeH2O** (`TimeH2OAdapter`): `context_length` (int,
          default 16384), `device` (str, default `'auto'`), `batch_size`
          (int, default 64), `predict_kwargs` (dict, default None).
        - **YHat Labs ChakraTS** (`ChakraTSAdapter`): `context_length` (int,
          default 32768), `device` (str, default `'auto'`), `predict_kwargs`
          (dict, default None).
        - **Continuous Intelligence ci-proto** (`CIprotoAdapter`):
          `context_length` (int, default 16384), `device` (str, default
          `'auto'`), `revision` (str, default None).

    Attributes
    ----------
    adapter : object
        The underlying adapter instance, instantiated automatically based on
        the `model_id` prefix. The concrete type depends on the model, e.g.
        `ChronosAdapter` for `autogluon/chronos-*` models.
    model_id : str
        HuggingFace model ID. Mirrors `adapter.model_id`.
    past_only_exog : str, list, None
        Names of the exogenous variables declared as past-only
        covariates, as passed by the user.
    context_ : dict[str, pandas Series]
        Per-series dict of pandas Series containing the last `context_length`
        observations from the training data, stored during `fit`. Mirrors
        `adapter.context_`.
    context_exog_ : dict
        Per-series dict of pandas DataFrame containing the last `context_length`
        exog variables from the training data, stored during `fit`. `None` if
        the adapter does not support exogenous variables or no exog was
        provided. Mirrors `adapter.context_exog_`.
    context_length : int
        Maximum number of historical observations used as context. Mirrors
        `adapter.context_length`.
    allow_exog : bool
        Whether the underlying adapter supports exogenous variables.
    supports_past_only_covariates : bool
        Whether the underlying adapter uses historical exog columns that
        have no future values as past-only covariates. If `False`, such
        columns are ignored at predict time. The columns that are not
        known in advance are declared in `past_only_exog`.
    supports_heterogeneous_covariates : bool
        Whether the underlying adapter can forecast series with different
        exog columns in the same backend call. If `False`, series are
        grouped by their exog columns at predict time and the adapter is
        called once per group.
    supports_nan_in_series : bool
        Whether the underlying adapter accepts NaN values in the series used
        as context. If `False`, a context with NaN raises a `ValueError` at
        predict time.
    index_type_ : type
        Type of index of the input used in training.
    index_freq_ : pandas DateOffset, int
        Frequency of the index of the input used in training. A pandas
        DateOffset for DatetimeIndex or an int step for RangeIndex.
    context_range_ : dict[str, pandas Index]
        First and last values of the index of the data used during training
        for each series.
    series_names_in_ : list
        Names of the series (levels) provided by the user during training.
    is_multiple_series_ : bool
        Whether the model was fitted with multiple series.
    exog_in_ : bool
        If the model has been trained using exogenous variable/s.
    exog_names_in_ : list
        Names of the exogenous variables used during training. `None` if no
        exog was provided.
    exog_names_in_per_series_ : dict
        Names of the exogenous variables used during training for each series.
        `None` if no exog was provided.
    exog_type_in_ : type
        Type of exogenous variable/s used in training. `None` if no exog
        was provided.
    creation_date : str
        Date of creation.
    is_fitted : bool
        Tag to identify if the model has been fitted (trained).
    fit_date : str
        Date of last fit.
    skforecast_version : str
        Version of skforecast library used to create the model.
    python_version : str
        Version of python used to create the model.

    Notes
    -----
    Each adapter imports its own backend library lazily (i.e. inside the
    method that first needs it) rather than at module level. This means
    that only the library required by the adapter you actually use needs to
    be installed, other foundation-model backends remain optional.

    Device handling is not uniform across adapters; each mirrors the
    convention of its own backend, so the kwarg used to select the device
    differs by model:

    - `device_map` (plus `torch_dtype`), HuggingFace `from_pretrained`
      style: Chronos, T0.
    - `device` string, resolved internally to a concrete accelerator:
      Moirai, TS-ICL, TimesFM 3.0, Timestral, TiRex-2, TimeH2O, ChakraTS
      (whose `'auto'` lets `yhatmodels` choose the device), ci-proto.
    - Through the backend configuration dict: TabICL (`tabicl_config`),
      TabPFN (`tabpfn_model_config`), Nori (`nori_config`).
    - No device parameter: TimesFM 2.5, which relies on its backend's own
      default device selection.

    References
    ----------
    .. [1] Amazon Chronos - GitHub repository.
           https://github.com/amazon-science/chronos-forecasting

    .. [2] Amazon Chronos - HuggingFace collection.
           https://huggingface.co/collections/amazon/chronos-models-65f1791d630a8d57cb718444

    .. [3] Google TimesFM - GitHub repository.
           https://github.com/google-research/timesfm

    .. [4] Google TimesFM - HuggingFace collection.
           https://huggingface.co/collections/google/timesfm-release-66e4be5fdb56e960c1e482a6

    .. [5] Salesforce Moirai (uni2ts) - GitHub repository.
           https://github.com/SalesforceAIResearch/uni2ts

    .. [6] Salesforce Moirai-R - HuggingFace collection.
           https://huggingface.co/collections/Salesforce/moirai-r-models-65c8d3a94c51428c300e0742

    .. [7] TabICL - GitHub repository.
           https://github.com/soda-inria/tabicl

    .. [8] TabICL - Documentation.
           https://tabicl.readthedocs.io/en/latest/
           
    .. [9] TabPFN-TS - GitHub repository.
           https://github.com/PriorLabs/tabpfn-time-series

    .. [10] Prior Labs TabPFN - Documentation.
            https://docs.priorlabs.ai/

    .. [11] The Forecasting Company T0 - GitHub repository.
            https://github.com/theforecastingcompany/tfc-t0

    .. [12] The Forecasting Company T0 - HuggingFace model card.
            https://huggingface.co/theforecastingcompany/t0-alpha
            
    .. [13] Synthefy Nori - GitHub repository.
            https://github.com/Synthefy/synthefy-nori

    .. [14] Synthefy Nori - HuggingFace model card.
            https://huggingface.co/Synthefy/Nori

    .. [15] EDF Lab TS-ICL - GitHub repository.
            https://github.com/EDF-Lab/ts-icl

    .. [16] EDF Lab TS-ICL - HuggingFace model card.
            https://huggingface.co/taharnbl/TS-ICL

    .. [17] Mistral AI Timestral - GitHub repository.
            https://github.com/mistralai/timestral

    .. [18] Mistral AI Timestral - HuggingFace collection.
            https://huggingface.co/collections/mistralai/timestral

    .. [19] NX-AI TiRex-2 - GitHub repository.
            https://github.com/NX-AI/tirex-2

    .. [20] NX-AI TiRex-2 - HuggingFace model card.
            https://huggingface.co/NX-AI/TiRex-2

    .. [21] H2O.ai TimeH2O - HuggingFace model card.
            https://huggingface.co/h2oai/timeh2o-v1

    .. [22] H2O.ai h2ofm - PyPI project.
            https://pypi.org/project/h2ofm/

    .. [23] YHat Labs yhatmodels - GitHub repository.
            https://github.com/yhatlabs/yhatmodels

    .. [24] YHat Labs ChakraTS-OS-10M - HuggingFace model card.
            https://huggingface.co/yhatlabs/ChakraTS-OS-10M

    .. [25] Continuous Intelligence ci - GitHub repository.
            https://github.com/continuousintelligence/ci

    .. [26] Continuous Intelligence ci-proto - HuggingFace model card.
            https://huggingface.co/ContinuousIntelligence/ci-proto

    """

    # NOTE: Class-level defaults, so that models saved with a version without
    # `past_only_exog`, `_user_model` or `_user_model_type` still have the
    # attributes when they are loaded.
    past_only_exog = None
    _user_model = None
    _user_model_type = None

    def __init__(
        self,
        model_id: str,
        *,
        model: object | None = None,
        past_only_exog: str | list[str] | None = None,
        **kwargs: Any,
    ) -> None:

        _check_past_only_exog_type(past_only_exog)

        adapter_cls                    = _resolve_adapter(model_id)
        self.adapter                   = adapter_cls(model_id=model_id, model=model, **kwargs)
        if self._model_path is not None and not _is_local_path(self._model_path):
            _check_model_repo(self._model_path, adapter_cls)

        self._user_model               = self.adapter._model
        self._user_model_type          = None
        self.past_only_exog            = past_only_exog
        self.index_type_               = None
        self.index_freq_               = None
        self.context_range_            = None
        self.series_names_in_          = None
        self.is_multiple_series_       = False
        self.exog_in_                  = False
        self.exog_names_in_            = None
        self.exog_names_in_per_series_ = None
        self.exog_type_in_             = None
        self.creation_date             = pd.Timestamp.today().strftime('%Y-%m-%d %H:%M:%S')
        self.fit_date                  = None
        self.skforecast_version        = __version__
        self.python_version            = sys.version.split(" ")[0]

        self._warn_past_only_exog_not_supported(stacklevel=3)

    def _warn_past_only_exog_not_supported(self, stacklevel: int) -> None:
        """
        Warn if `past_only_exog` declares columns and the adapter cannot use
        past-only covariates.

        Parameters
        ----------
        stacklevel : int
            Stack level of the warning.

        Returns
        -------
        None

        """

        past_only_exog_names = _get_past_only_exog_names(self.past_only_exog)
        if past_only_exog_names and not self.adapter.supports_past_only_covariates:
            warnings.warn(
                f"{type(self.adapter).__name__} does not use past-only "
                f"covariates. The columns declared in `past_only_exog`, "
                f"{past_only_exog_names}, are not used.",
                IgnoredArgumentWarning,
                stacklevel=stacklevel,
            )

    def _get_user_model(self) -> Any:
        """
        Backend object passed by the user in `model`, if the adapter still
        uses it.

        Returns
        -------
        user_model : object, None
            The object passed in `model`, or `None` if no object was passed
            or the adapter has discarded it (for example, `set_params`
            changed a parameter that resets the backend). Once discarded, the
            reference is dropped so the object is not kept in memory.

        """

        if self._user_model is not None and self.adapter._model is not self._user_model:
            self._user_model = None

        return self._user_model

    def _get_model_arg(self) -> Any:
        """
        Value of `model` that reproduces the backend of this object: the
        object passed by the user, if the adapter still uses it, or the
        location of the weights passed in `model`.

        Returns
        -------
        model : object, str, None
            The object passed in `model`, the location of the weights (an
            absolute local path or a Hugging Face repository id), or `None`
            if nothing was passed or `set_params` discarded it.

        """

        user_model = self._get_user_model()
        if user_model is not None:
            return user_model

        return self._model_path

    def _check_model_restored(self) -> None:
        """
        Raise an error if this object was loaded without the backend object
        that the user had passed in `model` and it has not been passed again
        with `set_model`.

        Returns
        -------
        None

        """

        if self._user_model_type is not None:
            raise ValueError(
                f"The model passed in `model` ({self._user_model_type}) was "
                f"not saved, so this FoundationModel cannot predict. Pass it "
                f"again with `set_model(model)` (`forecaster.set_model(model)` "
                f"in a ForecasterFoundation), or call `set_model(None)` to use "
                f"the weights of `model_id`."
            )

    @property
    def _model_path(self) -> str | None:
        """
        Location of the weights passed in `model`.

        Returns
        -------
        model_path : str, None
            Absolute local path or Hugging Face repository id passed in
            `model`, or `None` if `model` was not a location or `set_params`
            discarded it. Mirrors `adapter._model_path`.
        """
        return self.adapter._model_path

    @property
    def model_id(self) -> str:
        """
        HuggingFace model ID.

        Returns
        -------
        model_id : str
            HuggingFace model ID. Mirrors `adapter.model_id`.
        """
        return self.adapter.model_id

    @property
    def context_(self) -> dict[str, pd.Series]:
        """
        Context stored during `fit`, used as default context for `predict` if no
        override is provided.

        Returns
        -------
        context_ : dict[str, pd.Series]
            Per-series dict of pandas Series containing the last `context_length`
            observations from the training data, stored during `fit`. Mirrors
            `adapter.context_`.
        """
        return self.adapter.context_

    @property
    def context_exog_(self) -> dict[str, pd.DataFrame] | None:
        """
        Context stored during `fit`, used as default context for `predict` if no
        override is provided.

        Returns
        -------
        context_exog_ : dict[str, pd.DataFrame], None
            Per-series dict of pandas DataFrame containing the last
            `context_length` exog variables from the training data, stored
            during `fit`. `None` if the adapter does not support exogenous
            variables or no exog was provided. Mirrors `adapter.context_exog_`.
        """
        return self.adapter.context_exog_

    @property
    def context_length(self) -> int:
        """
        Maximum number of historical observations used as context.

        Returns
        -------
        context_length : int
            Maximum context length. Mirrors `adapter.context_length`.
        """
        return self.adapter.context_length

    @property
    def allow_exog(self) -> bool:
        """
        Whether the underlying adapter supports exogenous variables.

        Returns
        -------
        allow_exog : bool
            `True` if the adapter accepts and uses `exog`; `False` if it
            ignores covariates (e.g. TimesFM 2.5, Moirai 2.0).
        """
        return self.adapter.allow_exog

    @property
    def supports_past_only_covariates(self) -> bool:
        """
        Whether the underlying adapter uses historical exog columns without
        future values as past-only covariates.

        Returns
        -------
        supports_past_only_covariates : bool
            `True` if a column present in the historical exog but absent
            from the future `exog` is used as a past-only covariate
            (Chronos-2, Chronos-3, TS-ICL, TimesFM 3.0, Timestral, TiRex-2,
            ChakraTS, ci-proto). `False` if the adapter only uses covariates
            that also have future values, in which case such columns are
            ignored (TabICL, TabPFN-TS, T0, Nori, TimeH2O). In both cases, a
            historical column that is neither in the future `exog` nor
            declared in `past_only_exog` issues a `MissingExogWarning` at
            predict time.
        """
        return self.adapter.supports_past_only_covariates

    @property
    def supports_heterogeneous_covariates(self) -> bool:
        """
        Whether the underlying adapter can forecast series with different
        exog columns in the same backend call.

        Returns
        -------
        supports_heterogeneous_covariates : bool
            `True` if the backend accepts, in one call, series whose exog
            columns differ (TabPFN-TS, Nori, TiRex-2, TimeH2O, ChakraTS,
            ci-proto, and the adapters that ignore exog). `False` if every
            series in a call must have the same columns (Chronos-2,
            Chronos-3, TS-ICL, TabICL, TimesFM 3.0, T0, Timestral); in
            that case `predict` groups the series by their exog columns and
            calls the adapter once per group.
        """
        return self.adapter.supports_heterogeneous_covariates

    @property
    def supports_nan_in_series(self) -> bool:
        """
        Whether the underlying adapter accepts NaN values in the series used
        as context.

        Returns
        -------
        supports_nan_in_series : bool
            `True` if a context with NaN values can be forwarded to the
            backend. `False` if `predict` must raise a `ValueError` when any
            series of the context contains NaN.
        """
        return self.adapter.supports_nan_in_series

    @property
    def is_fitted(self) -> bool:
        """
        Whether the model has been fitted.

        Returns
        -------
        is_fitted : bool
            `True` after `fit` has been called at least once,
            `False` otherwise.
        """
        return self.adapter.is_fitted

    def __repr__(self) -> str:
        """
        Information displayed when a FoundationModel object is printed.
        """

        params = {
            param_name: param_value
            for param_name, param_value in self.get_params().items()
            if param_name != "model_id"
        }
        model_path = self._model_path
        weights_info = (
            f"Model weights: {model_path} \n" if model_path is not None else ""
        )

        info = (
            f"{'=' * len(type(self).__name__)} \n"
            f"{type(self).__name__} \n"
            f"{'=' * len(type(self).__name__)} \n"
            f"Model ID: {self.model_id} \n"
            f"{weights_info}"
            f"Context length: {self.context_length} \n"
            f"Model parameters: {params} \n"
            f"Creation date: {self.creation_date} \n"
            f"Last fit date: {self.fit_date} \n"
            f"Skforecast version: {self.skforecast_version} \n"
            f"Python version: {self.python_version} \n"
        )

        return _escape_control_chars(info)

    def _repr_html_(self) -> str:
        """
        HTML representation of the object.
        The "General Information" section is expanded by default.
        """

        style, unique_id = get_style_repr_html(self.is_fitted)

        params_html = "".join(
            f"<li><strong>{_escape_html(param_name)}:</strong> "
            f"{_escape_html(param_value)}</li>"
            for param_name, param_value in self.get_params().items()
            if param_name != "model_id"
        )
        model_path = self._model_path
        weights_html = (
            f"<li><strong>Model weights:</strong> {_escape_html(model_path)}</li>"
            if model_path is not None else ""
        )

        content = f"""
        <div class="container-{unique_id}">
            <p style="font-size: 1.5em; font-weight: bold; margin-block-start: 0.83em; margin-block-end: 0.83em;">{type(self).__name__}</p>
            <details open>
                <summary>General Information</summary>
                <ul>
                    <li><strong>Model ID:</strong> {_escape_html(self.model_id)}</li>
                    {weights_html}
                    <li><strong>Context length:</strong> {_escape_html(self.context_length)}</li>
                    <li><strong>Creation date:</strong> {_escape_html(self.creation_date)}</li>
                    <li><strong>Last fit date:</strong> {_escape_html(self.fit_date)}</li>
                    <li><strong>Skforecast version:</strong> {_escape_html(self.skforecast_version)}</li>
                    <li><strong>Python version:</strong> {_escape_html(self.python_version)}</li>
                </ul>
            </details>
            <details>
                <summary>Model Parameters</summary>
                <ul>
                    {params_html}
                </ul>
            </details>
            <p>
                <a href="https://skforecast.org/{__version__}/api/foundationmodel.html">&#128214; <strong>API Reference</strong></a>
                &nbsp;&nbsp;
                <a href="https://skforecast.org/{__version__}/user_guides/foundation-forecasting-models.html">&#128221; <strong>User Guide</strong></a>
            </p>
        </div>
        """

        return style + content

    def _check_preprocess_context(
        self,
        series: pd.Series | pd.DataFrame | dict[str, pd.Series],
        exog: (
            pd.Series
            | pd.DataFrame
            | dict[str, pd.DataFrame | pd.Series | None]
            | None
        ) = None,
    ) -> tuple[dict[str, pd.Series], dict[str, pd.Index], list[str], dict[str, pd.DataFrame | None] | None, list[str] | None]:
        """
        Normalize and validate context input to a per-series dict.

        Parameters
        ----------
        series : pandas Series, pandas DataFrame, dict
            Time series to normalize and validate.

            - If `pandas Series`: single-series mode.
            - If wide `pandas DataFrame` or `dict[str, pandas Series]`:
            multi-series mode.
        exog : pandas Series, pandas DataFrame, dict, default None
            Exogenous variables aligned to `series`.

            - If `pandas Series` or `pandas DataFrame`: broadcast to all
            series.
            - If `dict`: per-series exogenous variables.

        Returns
        -------
        context : dict
            Per-series dict of pandas Series, trimmed to the last
            `context_length` observations.
        series_indexes : dict
            Index of each series before trimming.
        series_names_in_ : list
            Names of the series.
        context_exog : dict or None
            Per-series dict of exogenous DataFrames trimmed to the last
            `context_length` observations. `None` if `exog` is `None`.
        exog_names_in_ : list or None
            Names of the exogenous variables. `None` if `exog` is `None`.

        """

        if len(series) == 0:
            raise ValueError("`series` cannot be an empty dictionary or an empty DataFrame.")

        series_dict, series_indexes = check_preprocess_series_foundation(series)
        series_names_in_ = list(series_dict.keys())

        if exog is not None:
            exog_dict, exog_names_in_ = check_preprocess_exog_multiseries(
                series_names_in_  = series_names_in_,
                series_index_type = type(series_indexes[series_names_in_[0]]),
                exog              = exog,
                exog_dict         = {
                    series_name: None for series_name in series_names_in_
                },
            )

            # NOTE: As no trim is applied to the series, it is only needed to
            # align exog.
            series_dict, exog_dict = align_series_and_exog_multiseries(
                                         series_dict      = series_dict,
                                         exog_dict        = exog_dict,
                                         trim_series_nan  = False,
                                     )

        context = {
            series_name: series_values.iloc[-self.context_length :]
            for series_name, series_values in series_dict.items()
        }
        if exog is not None:
            context_exog = {
                series_name: (
                    series_exog.iloc[-self.context_length :]
                    if series_exog is not None
                    else None
                )
                for series_name, series_exog in exog_dict.items()
            }
        else:
            context_exog = None
            exog_names_in_ = None
                                 
        return context, series_indexes, series_names_in_, context_exog, exog_names_in_

    def fit(
        self,
        series: pd.Series | pd.DataFrame | dict[str, pd.Series],
        exog: (
            pd.Series
            | pd.DataFrame
            | dict[str, pd.DataFrame | pd.Series | None]
            | None
        ) = None,
    ) -> FoundationModel:
        """
        Fit the model by storing the training series and optional exog.

        Parameters
        ----------
        series : pandas Series, pandas DataFrame, dict
            Training time series.

            - If `pandas Series`: single-series mode.
            - If wide `pandas DataFrame` (each column = one series):
            multi-series mode.
            - If `dict[str, pandas Series]`: multi-series mode; keys are
            series names.
        exog : pandas Series, pandas DataFrame, dict, default None
            Historical exogenous variables aligned to `series`. If the adapter
            does not support exogenous variables (`allow_exog=False`), `exog`
            is ignored and an `IgnoredArgumentWarning` is issued. It must
            include the columns declared in `past_only_exog`: a declared
            name that is not a column of the exog of any series raises a
            `ValueError`.

            - If `pandas Series` or `pandas DataFrame`: broadcast to all
            series.
            - If `dict`: per-series exogenous variables.

        Returns
        -------
        self : FoundationModel

        """

        if exog is not None and not self.allow_exog:
            warnings.warn(
                f"The model '{self.model_id}' does not support exogenous "
                f"variables. `exog` will be ignored.",
                IgnoredArgumentWarning,
                stacklevel=2,
            )
            exog = None

        self.index_type_                = None
        self.index_freq_                = None
        self.context_range_             = None
        self.series_names_in_           = None
        self.is_multiple_series_        = False
        self.exog_in_                   = False
        self.exog_names_in_             = None
        self.exog_names_in_per_series_  = None
        self.exog_type_in_              = None
        self.fit_date                   = None
        self.adapter.context_           = None
        self.adapter.context_exog_      = None
        self.adapter.is_fitted          = False
        
        context, series_indexes, series_names_in_, context_exog, exog_names_in_ = (
            self._check_preprocess_context(
                series = series,
                exog   = exog,
            )
        )

        if self.allow_exog:
            check_past_only_exog_names(self.past_only_exog, context_exog)

        self.adapter.fit(
            context      = context,
            context_exog = context_exog,
        )

        self.series_names_in_    = series_names_in_
        self.is_multiple_series_ = len(series_names_in_) > 1

        if context_exog is not None and len(exog_names_in_) > 0:
            self.exog_in_ = True
            self.exog_names_in_ = exog_names_in_
            self.exog_names_in_per_series_ = {
                k: list(v.columns) if v is not None else None
                for k, v in context_exog.items()
            }
            self.exog_type_in_ = type(exog)

        self.fit_date = pd.Timestamp.today().strftime('%Y-%m-%d %H:%M:%S')
        self.context_range_ = {
            series_name: series_index[[0, -1]]
            for series_name, series_index in series_indexes.items()
        }
        self.index_type_ = type(series_indexes[series_names_in_[0]])
        if isinstance(series_indexes[series_names_in_[0]], pd.DatetimeIndex):
            self.index_freq_ = series_indexes[series_names_in_[0]].freq
        else:
            self.index_freq_ = series_indexes[series_names_in_[0]].step

        return self

    @staticmethod
    def _exog_to_dict(
        exog: pd.Series | pd.DataFrame | dict[str, pd.DataFrame | pd.Series | None],
        series_names_in: list[str],
    ) -> dict[str, pd.DataFrame | pd.Series | None]:
        """
        Normalize any supported exog format into a per-series dict.

        Parameters
        ----------
        exog : pandas Series, pandas DataFrame, dict
            Future exogenous variables in any supported format.

            - If `pandas Series` (flat index): broadcast to all series.
            - If `pandas Series` (MultiIndex): converted to dict, then
              keyed per series.
            - If `pandas DataFrame` (flat index): broadcast to all series.
            - If `pandas DataFrame` (MultiIndex / long-format): converted
              to dict per series ID.
            - If `dict`: used directly, missing series keys filled as
              `None`.
        series_names_in : list[str]
            Series names that define the output dict keys.

        Returns
        -------
        exog_dict : dict
            Per-series dict with exactly the keys in `series_names_in`.

        """

        if isinstance(exog, dict):
            return {
                series_name: exog.get(series_name, None)
                for series_name in series_names_in
            }

        if isinstance(exog, pd.Series):
            if isinstance(exog.index, pd.MultiIndex):
                exog = exog.to_frame()
            else:
                return {series_name: exog for series_name in series_names_in}

        # At this point exog is always a DataFrame (original or coerced)
        if isinstance(exog.index, pd.MultiIndex):
            if not isinstance(exog.index.levels[1], pd.DatetimeIndex):
                raise TypeError(
                    "The second level of the MultiIndex in `exog` must be a "
                    "pandas DatetimeIndex. "
                    f"Found {type(exog.index.levels[1])}."
                )
            per_series = {
                sid: group.droplevel(0)
                for sid, group in exog.groupby(level=0, sort=False, observed=True)
            }
            warnings.warn(
                "Passing a long-format DataFrame as `exog` requires "
                "additional internal transformations, which can increase "
                "computational time. It is recommended to use a dictionary "
                "of pandas Series or DataFrames instead.",
                InputTypeWarning,
                stacklevel=5,
            )
            return {
                series_name: per_series.get(series_name, None)
                for series_name in series_names_in
            }

        return {series_name: exog for series_name in series_names_in}

    def _prepare_future_exog(
        self,
        steps: int,
        context: dict[str, pd.Series],
        exog: (
            pd.Series
            | pd.DataFrame
            | dict[str, pd.DataFrame | pd.Series | None]
            | None
        ),
        series_names_in: list[str],
    ) -> dict[str, pd.DataFrame | None]:
        """
        Normalize, broadcast, and align future exogenous variables to the
        forecast horizon in a single pass.

        Performs the full pipeline for future exog:

        1. **Type coercion**: long-format MultiIndex Series/DataFrame is
        converted to a dict keyed by series ID.
        2. **Broadcast / dict normalisation**: flat Series or DataFrame is
        broadcast to every series; a dict is filled with `None` for
        missing keys; `None` input produces an all-None dict.
        3. **Past-only columns**: the columns declared in `past_only_exog`
        are removed, since they have no future values for the model. A
        series whose columns are all declared gets `None`.
        4. **Temporal alignment**: each per-series exog is aligned to the
        forecast horizon using the resolved context. For `DatetimeIndex`
        data, exog is reindexed to the exact expected range (NaN-filling
        gaps). For other index types a length check and optional
        `RangeIndex` start verification are applied.

        This function is self-contained: it does not depend on any
        metadata stored at `fit` time. Alignment is driven entirely by the
        context that will be used for prediction.

        Parameters
        ----------
        steps : int
            Number of steps ahead to forecast.
        context : dict[str, pandas Series]
            Per-series resolved context. Each value is a pandas Series whose
            index provides the reference end-point and frequency for
            alignment.
        exog : pandas Series, pandas DataFrame, dict, default None
            Future exogenous variables in any supported format.

            - If `None`: returns `{name: None ...}` for every series.
            - If `pandas Series` (flat index): broadcast to all series.
            - If `pandas Series` (MultiIndex): converted to dict, then
            keyed per series.
            - If `pandas DataFrame` (flat index): broadcast to all series.
            - If `pandas DataFrame` (MultiIndex / long-format): converted
            to dict per series ID.
            - If `dict`: used directly, missing series keys filled as
            `None`.
        series_names_in : list[str]
            Series names that define the output dict keys.

        Returns
        -------
        exog_aligned : dict
            Per-series dict with exactly the keys in `series_names_in`. Each
            non-None value is a pandas DataFrame with exactly `steps` rows
            aligned to the forecast horizon, without the columns declared in
            `past_only_exog`. Series inputs are coerced to single-column
            DataFrames. The objects passed by the user are not modified.

        Notes
        -----
        A `TypeError` is raised if `exog` is a long-format DataFrame whose
        second MultiIndex level is not a `DatetimeIndex`, or if `exog` is an
        unsupported type. A `ValueError` is raised if a non-DatetimeIndex
        exog has fewer than `steps` rows, or if a `RangeIndex` exog does not
        start at the expected position.

        """

        # Early return: no exog provided
        if exog is None:
            return {series_name: None for series_name in series_names_in}

        # Type guard
        if not isinstance(exog, (pd.Series, pd.DataFrame, dict)):
            raise TypeError(
                f"`exog` must be a pandas Series, DataFrame, dict, or None. "
                f"Got {type(exog)}."
            )

        # Normalize any input format (Series, DataFrame, dict) into a
        # per-series dict keyed by series name.
        exog_dict = self._exog_to_dict(exog, series_names_in)

        # Determine index type and freq once from the first context series.
        # All series share the same type and freq, and are non-empty with a
        # valid freq/step (guaranteed by check_preprocess_series upstream).
        first_ctx = next(iter(context.values()))
        is_datetime_ctx = isinstance(first_ctx.index, pd.DatetimeIndex)
        freq = first_ctx.index.freq if is_datetime_ctx else first_ctx.index.step

        past_only_exog_names = set(_get_past_only_exog_names(self.past_only_exog))

        # Align each series' exog to its forecast horizon
        exog_aligned = {}
        nan_filled_series = []
        for series_name in series_names_in:
            series_exog = exog_dict.get(series_name)
            if series_exog is None:
                exog_aligned[series_name] = None
                continue

            if isinstance(series_exog, pd.Series):
                series_exog = series_exog.to_frame()

            # Columns declared as past-only covariates have no future values
            # for the model: they are removed before anything else, so that
            # a single exog with every column can be passed.
            if past_only_exog_names:
                cols_to_keep = [
                    i for i, col in enumerate(series_exog.columns)
                    if col not in past_only_exog_names
                ]
                if not cols_to_keep:
                    exog_aligned[series_name] = None
                    continue
                if len(cols_to_keep) < series_exog.shape[1]:
                    # NOTE: `take` is about 4 times faster than `drop` or
                    # a selection by name, and this runs once per series
                    # in every fold of a backtesting.
                    series_exog = series_exog.take(cols_to_keep, axis=1)

            ctx = context[series_name]
            ref_end = ctx.index[-1]
            label = f"`exog` for series '{series_name}'"

            # DatetimeIndex: reindex to the exact expected date range,
            # filling gaps with NaN. Only timestamps missing from the user's
            # exog trigger the warning, not missing values it already holds.
            if is_datetime_ctx and isinstance(series_exog.index, pd.DatetimeIndex):
                expected_idx = expand_index(ctx.index, steps=steps)
                if series_exog.index.equals(expected_idx):
                    # Fast path: exog already aligned, no reindex needed.
                    exog_aligned[series_name] = series_exog
                    continue
                if not expected_idx.isin(series_exog.index).all():
                    nan_filled_series.append(series_name)
                exog_aligned[series_name] = series_exog.reindex(expected_idx)
            else:
                # RangeIndex / other: length check + optional start validation,
                # then truncate to the forecast horizon.
                if len(series_exog) < steps:
                    raise ValueError(
                        f"{label} must have at least {steps} values. "
                        f"Got {len(series_exog)}."
                    )
                if isinstance(series_exog.index, pd.RangeIndex):
                    expected_start = ref_end + freq
                    if series_exog.index[0] != expected_start:
                        raise ValueError(
                            f"To make predictions {label} must start one step "
                            f"ahead of `context`.\n"
                            f"    `context` ends at: {ref_end}.\n"
                            f"    {label} starts at: {series_exog.index[0]}.\n"
                            f"    Expected index: {expected_start}."
                        )
                exog_aligned[series_name] = series_exog.iloc[:steps]

        # Batch warning for all series whose exog had missing timestamps
        if nan_filled_series:
            warnings.warn(
                f"`exog` for series {nan_filled_series} has been reindexed "
                f"to match the expected forecast horizon. Missing timestamps "
                f"were filled with NaN.",
                MissingValuesWarning,
                stacklevel=4,
            )

        return exog_aligned

    def _check_exog_columns(
        self,
        context_exog: dict[str, pd.DataFrame | None] | None,
        exog: dict[str, pd.DataFrame | None] | None,
        series_names_in: list[str],
    ) -> None:
        """
        Validate, per series, the future `exog` columns against the historical
        `context_exog` columns.

        Parameters
        ----------
        context_exog : dict, None
            Per-series historical exogenous variables resolved for this
            prediction (the stored `context_exog_` or the preprocessed
            `context_exog` argument), already filtered by `levels`.
        exog : dict, None
            Per-series future exogenous variables as returned by
            `_prepare_future_exog`.
        series_names_in : list
            Series to validate.

        Returns
        -------
        None

        Notes
        -----
        A `ValueError` is raised if any series has a future `exog` column
        with no historical values in its `context_exog`: no adapter can use a
        covariate without history. A column present in the history, absent
        from the future `exog` and not declared in `past_only_exog` may be
        a forgotten column, so a `MissingExogWarning` is issued for every
        adapter. Its text says what happens to the column: it is treated
        as a past-only covariate, or ignored by the adapters with
        `supports_past_only_covariates=False`. It lists the columns of the
        first 5 series and the number of remaining series. This method only
        validates and warns: `predict` removes the ignored columns
        afterwards.
        Column names are compared as sets, so order does not matter.

        Only predict-time inputs are compared (never `fit` metadata), so the
        check also applies in zero-shot mode. It runs only on the user-facing
        path (`check_inputs=True`).

        """

        past_only_exog_names = set(_get_past_only_exog_names(self.past_only_exog))
        missing_history_by_series: dict[str, list] = {}
        missing_future_by_series: dict[str, list] = {}
        for series_name in series_names_in:
            historical_cols = (
                _extract_exog_columns(context_exog.get(series_name))
                if context_exog is not None else set()
            )
            future_cols = (
                _extract_exog_columns(exog.get(series_name))
                if exog is not None else set()
            )
            # Future columns that do not exist in the historical context
            future_without_history = future_cols - historical_cols
            if future_without_history:
                missing_history_by_series[series_name] = sorted(
                    future_without_history
                )

            # Historical columns that are not declared as past-only and
            # have no future values
            past_without_future = historical_cols - future_cols - past_only_exog_names
            if past_without_future:
                missing_future_by_series[series_name] = sorted(past_without_future)

        if missing_history_by_series:
            raise ValueError(
                f"`exog` contains columns with no historical values in the "
                f"context for series {missing_history_by_series}. Every future `exog` column "
                f"must also be present in the historical exog of the same "
                f"series (pass matching `exog` to `fit`, or `context_exog` "
                f"when using `context`)."
            )

        if missing_future_by_series:
            if self.adapter.supports_past_only_covariates:
                effect = "They are treated as past-only covariates."
            else:
                effect = (
                    f"They are ignored: {type(self.adapter).__name__} only "
                    f"uses covariates that also have future values."
                )
            # NOTE: Only the first series are listed, so that the message
            # stays readable when many series lack the same columns.
            max_series = 5
            n_more = len(missing_future_by_series) - max_series
            series_repr = str(
                dict(list(missing_future_by_series.items())[:max_series])
            )
            if n_more > 0:
                series_repr += f" and {n_more} more"
            warnings.warn(
                f"`exog` has no future values for historical exog columns "
                f"of series {series_repr}. {effect} Pass their "
                f"future values in `exog` or, if they are not known in "
                f"advance, declare the columns in `past_only_exog`.",
                MissingExogWarning,
                stacklevel=3,
            )

    def _check_adapter_output(
        self,
        predictions: dict[str, np.ndarray],
        series_names: list[str],
        steps: int,
        n_columns: int,
    ) -> None:
        """
        Check that the adapter returns, for every series of the call, a 2-D
        array of shape `(steps, n_columns)`. The columns are read by position,
        so without this check an array with an extra column (an adapter that
        returns the point forecast with the quantiles and does not declare
        `point_forecast_source = "same_call"`) would give wrong values
        without an error.

        Parameters
        ----------
        predictions : dict
            Output of the adapter's `predict`, one array per series.
        series_names : list
            Series sent to the adapter in the call.
        steps : int
            Number of steps ahead to forecast.
        n_columns : int
            Number of columns expected from the adapter.

        Returns
        -------
        None

        """

        for series_name in series_names:
            array = predictions.get(series_name)
            shape = getattr(array, "shape", None)
            if shape != (steps, n_columns):
                raise ValueError(
                    f"{type(self.adapter).__name__}.predict must return a 2-D "
                    f"array of shape ({steps}, {n_columns}) for series "
                    f"'{series_name}'. Got shape {shape}."
                )

    def predict(
        self,
        steps: int,
        levels: str | list[str] | None = None,
        context: pd.Series | pd.DataFrame | dict[str, pd.Series] | None = None,
        context_exog: (
            pd.Series
            | pd.DataFrame
            | dict[str, pd.DataFrame | pd.Series | None]
            | None
        ) = None,
        exog: (
            pd.Series
            | pd.DataFrame
            | dict[str, pd.DataFrame | pd.Series | None]
            | None
        ) = None,
        quantiles: list[float] | tuple[float, ...] | None = None,
        check_inputs: bool = True,
        *,
        include_point: bool = False,
    ) -> pd.DataFrame:
        """
        Predict n steps ahead.

        Parameters
        ----------
        steps : int
            Number of steps ahead to forecast.
        levels : str, list, default None
            Subset of series to predict. If `None`, all series in `context` are 
            predicted. 
        context : pandas Series, pandas DataFrame, dict, default None
            Override the stored context with this window.

            - If `pandas Series`: single-series override.
            - If wide `pandas DataFrame` or `dict[str, pandas Series]`:
            multi-series override.
        context_exog : pandas Series, pandas DataFrame, dict, default None
            Historical exog corresponding to `context`.
        exog : pandas Series, pandas DataFrame, dict, default None
            Future known exogenous variables for the forecast horizon. The
            columns declared in `past_only_exog` are not needed: if
            present, they are removed.

            - If `pandas Series` or `pandas DataFrame`: broadcast to all
            series.
            - If `dict`: per-series exogenous variables.
        quantiles : list, tuple, default None
            Quantile levels to return, e.g. `[0.1, 0.5, 0.9]`. If `None`,
            returns the point forecast of the adapter: the median, except in
            the adapters with a `point_estimate` parameter (TabICL, TabPFN-TS
            and Nori), where it is the estimate selected there. The levels
            are passed to the adapter as Python `float` (a numpy scalar
            through its decimal value, so `numpy.float32(0.1)` is sent as
            `0.1`); the output columns are named after the levels as given.
        check_inputs : bool, default True
            If `True`, the `context` and `context_exog` inputs are validated
            and normalized via `_check_preprocess_context` and the columns
            of `exog` (names and dtypes) are validated against `context_exog`.
            If `False`, `context` must already be a `dict[str, pandas Series]`
            and `context_exog` must be a `dict[str, pandas DataFrame | None]` or
            `None`; `context_exog` and `exog` are still aligned to the context
            and to the forecast horizon. This argument is created for internal
            use and is not recommended to be changed.
        include_point : bool, default False
            If `True` and `quantiles` is not `None`, the `pred` column, the
            same point forecast returned with `quantiles=None`, is returned
            before the quantile columns. It is obtained as the adapter
            declares in `point_forecast_source`. Ignored when `quantiles` is
            `None`. This argument is created for internal use and is not
            recommended to be changed.

        Returns
        -------
        predictions : pandas DataFrame
            Value of predictions. The DataFrame includes the following columns:

            - level: Name of the series.
            - pred: Predicted values (point forecast of the adapter).

            If `quantiles` is not `None`, the `pred` column is replaced by
            one column per quantile level (e.g., `q_0.1`, `q_0.5`, `q_0.9`),
            preceded by `pred` when `include_point=True`.

        Notes
        -----
        Foundation models are pre-trained and do not learn from the data passed 
        to `fit`. The `fit` method only stores context (the last `context_length` 
        observations) and metadata. This leads to four distinct behaviors 
        depending on the combination of `is_fitted` and `context`:

        - **Not fitted, `context=None`**: raises `ValueError`. There is no context 
        available for prediction.
        - **Fitted, `context=None`**: uses the context and `context_exog_` stored 
        during `fit`. If the user supplies `context_exog`, it is ignored with a 
        warning.
        - **Not fitted, `context` provided (zero-shot mode)**: The model uses 
        `context` and `context_exog` (if provided) as context for prediction.
        - **Fitted, `context` provided**: Stored context is ignored, the 
        provided `context` and `context_exog` (if provided) are used for
        prediction.

        When the adapter supports exogenous variables, the columns declared
        in `past_only_exog` are removed from the future `exog` (the object
        passed is not modified) and the remaining ones are validated per
        series against the historical exog used as context. A future column
        with no historical values raises a `ValueError`. A historical
        column with no future values is a past-only covariate: it is passed
        to the adapter as such when `supports_past_only_covariates` is
        `True`. Otherwise it is removed from the historical exog before
        calling the adapter, so the prediction is the same as without that
        column. If the column is not declared in `past_only_exog`, a
        `MissingExogWarning` is issued, since its future values may have
        been forgotten (the warning, like the rest of the column
        validation, only with `check_inputs=True`). When `context` is
        passed, a name declared in `past_only_exog` that is not a column of
        the `context_exog` of any series raises a `ValueError`, also only
        with `check_inputs=True`.

        Before calling the adapter, the historical exog of each series is
        aligned to the index of its context and the future `exog` to its
        forecast horizon (missing timestamps are filled with NaN and reported
        with a `MissingValuesWarning`). Each series keeps its own exog
        columns. When `supports_heterogeneous_covariates` is `False`, the
        series are grouped by their exog columns (past-only and future) and
        the adapter is called once per group, so a series is never forecast
        with the exog columns of another series. This does not make its
        forecast identical to the one obtained when it is predicted alone:
        the numerical result of a backend can change slightly with the series
        that share the call (floating point rounding, larger with reduced
        precision, for example on a GPU), and some backends share information
        between the series of a call by design (for example, Chronos-2 with
        `cross_learning=True`), in which case the exog columns of the other
        series decide which ones share the call. When the
        adapter declares `max_series_per_call` (backends whose cost per
        series, or memory, grows with the size of the batch), each group is
        split into consecutive chunks of at most that many series, and the
        adapter is called once per chunk. When
        `requires_equal_length_context` is `True` (backends that take the
        context of a call as a single array), the context and historical exog
        of each call are left-padded with NaN to the length of its longest
        series. The index of the predictions is built from the unpadded
        context.

        A series whose context has no observed value (the observations used
        as context, the last `context_length` at most, are all NaN) is not
        sent to the adapter: its rows are returned with NaN in every
        prediction column and a `MissingValuesWarning` names it (the first
        5 series and the number of the remaining ones). Its future `exog` is
        neither aligned nor validated. If none of the series to predict has
        observed values in its context, a `ValueError` is raised. This
        applies after the `levels` filter and on every path, also with
        `check_inputs=False`.

        An exog column of `True` and `False` values is passed to the adapter
        as float (1.0, 0.0 and NaN) when it has missing values. This happens
        when a timestamp is missing from the exog of a series: the row is
        filled with NaN and, since a `bool` column cannot hold NaN, pandas
        turns it into an `object` column, which adapters do not read as
        numeric. The cast applies to any `object` column that holds only
        booleans and missing values, in the history and in the future of
        that series, also with `check_inputs=False`. `object` columns with
        any other content (text, numbers, mixed values) are not modified.

        Each exog column must be of the same kind in the historical exog and
        in the future `exog` of a series: numeric (or boolean) in both, or
        non-numeric (text, categories) in both. Otherwise a `ValueError` is
        raised, since adapters use the history and the future of a covariate
        as a single variable. A `category` column counts as numeric if its
        categories are. This is only checked with `check_inputs=True`.

        """

        self._check_model_restored()

        if not self.is_fitted and context is None:
            raise ValueError(
                "Call `fit` before `predict`, or pass `context`."
            )

        if (
            isinstance(steps, bool)
            or not isinstance(steps, (int, np.integer))
            or steps < 1
        ):
            raise ValueError("`steps` must be a positive integer.")

        if quantiles is not None:
            if not isinstance(quantiles, (list, tuple)):
                raise TypeError(
                    "`quantiles` must be a `list` or `tuple`. For example, quantiles "
                    "0.1, 0.5, and 0.9 should be as `quantiles = [0.1, 0.5, 0.9]`."
                )
            if len(quantiles) == 0:
                raise ValueError(
                    "`quantiles` must contain at least one quantile level."
                )
            for q in quantiles:
                if not 0.0 <= q <= 1.0:
                    raise ValueError(
                        f"All quantiles must be between 0 and 1. Got {q}."
                    )
        
        # Context (past data)
        if context is None:
            if context_exog is not None:
                warnings.warn(
                    "`context_exog` is ignored when `context` is not provided. "
                    "The stored `context_exog_` from `fit` is used instead.",
                    IgnoredArgumentWarning,
                    stacklevel=3,
                )
            context = self.adapter.context_
            series_names_in = self.series_names_in_
            context_exog = self.adapter.context_exog_
        elif check_inputs:
            context, _, series_names_in, context_exog, _ = self._check_preprocess_context(
                series = context,
                exog   = context_exog,
            )
            if self.allow_exog:
                check_past_only_exog_names(self.past_only_exog, context_exog)
        else:
            if not context:
                raise ValueError("`context` cannot be an empty dictionary.")
            series_names_in = list(context.keys())
        
        if levels is not None:
            if len(levels) == 0:
                raise ValueError("`levels` must be a single string or a list-like of strings, but cannot be empty.")
            requested_levels = [levels] if isinstance(levels, str) else list(levels)
            unknown = [lv for lv in requested_levels if lv not in series_names_in]
            if unknown:
                raise ValueError(
                    f"`levels` {unknown} not found in available series "
                    f"{list(series_names_in)}."
                )
            series_names_in = requested_levels
            context = {
                series_name: context[series_name] for series_name in requested_levels
            }
            if context_exog is not None:
                context_exog = {
                    series_name: context_exog.get(series_name)
                    for series_name in requested_levels
                }

        # Series without observed values in their context are not sent to the
        # adapter: a model has nothing to forecast from, and what a backend
        # returns for an all-NaN input is arbitrary. Their rows are returned
        # with NaN. The check comes after the `levels` filter, so a series
        # that is not requested does not warn, and before the exog block, so
        # their future exog is neither aligned nor validated.
        series_names_out = series_names_in
        series_without_obs = [
            series_name
            for series_name in series_names_in
            if context[series_name].count() == 0
        ]
        if series_without_obs:
            if len(series_without_obs) == len(series_names_in):
                raise ValueError(
                    f"None of the series to predict has observed values in its "
                    f"context: the observations used as context (the last "
                    f"`context_length`={self.context_length} at most) are all "
                    f"NaN. Use a larger `context_length` or impute the series."
                )
            # NOTE: Only the first series are listed, so that the message
            # stays readable with many series. The NaN rows of the output
            # identify all of them.
            max_series = 5
            n_more = len(series_without_obs) - max_series
            series_repr = str(series_without_obs[:max_series])
            if n_more > 0:
                series_repr += f" and {n_more} more"
            warnings.warn(
                f"Series {series_repr} have no observed values in their "
                f"context: the observations used as context (the last "
                f"`context_length`={self.context_length} at most) are all NaN. "
                f"They are not sent to the model and their predictions are NaN. "
                f"Use a larger `context_length`, impute them or exclude them "
                f"with `levels`.",
                MissingValuesWarning,
                stacklevel=_find_stack_level(),
            )
            series_without_obs = set(series_without_obs)
            series_names_in = [
                series_name
                for series_name in series_names_in
                if series_name not in series_without_obs
            ]

        # Future exog
        if not self.allow_exog:
            has_exog = (exog is not None) or (context_exog is not None)
            if has_exog:
                warnings.warn(
                    f"{type(self.adapter).__name__} does not currently "
                    "support covariates. `exog` and `context_exog` "
                    "are ignored.",
                    IgnoredArgumentWarning,
                    stacklevel=3,
                )
                exog = None
                context_exog = None
        else:
            # Alignment runs on every path: adapters rely on `context_exog`
            # sharing the index of `context` and on `exog` covering exactly
            # `steps` rows. With `check_inputs=False` (internal backtesting
            # path) only the column check, and its warning, is skipped:
            # `_extract_data_folds_multiseries` slices `context_exog` and
            # `exog` from the same per-series DataFrame, so their columns
            # always match by construction.
            if context_exog is not None:
                context_exog = align_context_exog(
                                   context         = context,
                                   context_exog    = context_exog,
                                   series_names_in = series_names_in,
                               )
            exog = self._prepare_future_exog(
                       steps           = steps,
                       context         = context,
                       exog            = exog,
                       series_names_in = series_names_in,
                   )
            # A boolean column that a reindex has turned into `object`, here
            # or before reaching `predict` (`fit`, backtesting), is cast to
            # float on every path: adapters tell the numeric covariates from
            # the categorical ones by their dtype. On the user-facing path,
            # a column that is numeric only in the history or only in the
            # future of a series is an error.
            context_exog, exog = align_exog_dtypes(
                                     context_exog    = context_exog,
                                     exog            = exog,
                                     series_names_in = series_names_in,
                                     check_dtypes    = check_inputs,
                                 )
            if check_inputs:
                self._check_exog_columns(
                    context_exog    = context_exog,
                    exog            = exog,
                    series_names_in = series_names_in,
                )
            # Adapters that cannot use past-only covariates never receive
            # them. The historical columns without future values are removed
            # on every path, since the adapter would otherwise forward them
            # to the backend, and before grouping the series, since they are
            # part of the covariate signature.
            if (
                context_exog is not None
                and not self.adapter.supports_past_only_covariates
            ):
                context_exog = drop_past_only_exog(
                                   context_exog    = context_exog,
                                   exog            = exog,
                                   series_names_in = series_names_in,
                               )

        if not self.adapter.supports_nan_in_series:
            series_with_nan = [
                series_name
                for series_name in series_names_in
                if context[series_name].isna().any()
            ]
            if series_with_nan:
                raise ValueError(
                    f"{type(self.adapter).__name__} does not accept NaN values "
                    f"in the series used as context. Series with NaN: "
                    f"{series_with_nan}. Impute or drop them before predicting."
                )

        # Adapters whose backend requires identical covariate columns in a
        # batch are called once per group of series sharing the same columns.
        if self.adapter.supports_heterogeneous_covariates:
            series_groups = [series_names_in]
        else:
            series_groups = group_series_by_exog_signature(
                                series_names_in = series_names_in,
                                context_exog    = context_exog,
                                exog            = exog,
                            )

        # Backends whose cost per series, or memory, grows with the size of
        # the batch are called with chunks of at most `max_series_per_call`
        # series of each group.
        series_calls = []
        for series_names_group in series_groups:
            chunk_size = self.adapter.max_series_per_call or len(series_names_group)
            series_calls.extend(
                series_names_group[start:start + chunk_size]
                for start in range(0, len(series_names_group), chunk_size)
            )

        # With `include_point`, the point forecast is the one returned with
        # `quantiles=None`, obtained as the adapter declares in
        # `point_forecast_source`.
        point_forecast_source = self.adapter.point_forecast_source
        include_point = include_point and quantiles is not None
        adapter_quantiles, n_expected, output_idx = _get_adapter_columns(
                                                        quantiles             = quantiles,
                                                        point_forecast_source = point_forecast_source,
                                                        include_point         = include_point,
                                                    )
        extra_point_call = include_point and point_forecast_source == "extra_call"

        # A model loaded by the user (e.g. after fine-tuning) may be in
        # training mode. A backend loaded by the adapter is already in
        # evaluation mode.
        user_model = self._get_user_model()
        if user_model is not None:
            _set_eval_mode(user_model)

        # Adapter returns dict[str, np.ndarray] with shape (steps, n_expected)
        raw_predictions: dict[str, np.ndarray] = {}
        for series_names_call in series_calls:
            call_context = {
                series_name: context[series_name]
                for series_name in series_names_call
            }
            call_context_exog = (
                {
                    series_name: context_exog[series_name]
                    for series_name in series_names_call
                }
                if context_exog is not None else None
            )
            # Backends that take the context of a call as one array need the
            # same length for every series: left-pad the call with NaN.
            if self.adapter.requires_equal_length_context:
                call_context, call_context_exog = _left_pad_context(
                                                      context      = call_context,
                                                      context_exog = call_context_exog,
                                                  )
            call_exog = (
                {
                    series_name: exog[series_name]
                    for series_name in series_names_call
                }
                if exog is not None else None
            )
            call_predictions = self.adapter.predict(
                                   steps        = steps,
                                   context      = call_context,
                                   context_exog = call_context_exog,
                                   exog         = call_exog,
                                   quantiles    = adapter_quantiles,
                               )
            self._check_adapter_output(
                predictions  = call_predictions,
                series_names = series_names_call,
                steps        = steps,
                n_columns    = n_expected,
            )
            call_predictions = {
                series_name: call_predictions[series_name][:, output_idx]
                for series_name in series_names_call
            }
            if extra_point_call:
                # The backend returns either the point forecast or the
                # quantiles in one call. The warnings of the second call are
                # recorded and discarded, since the adapter issues the same
                # ones in both calls, but the filters are not changed, so a
                # filter set to "error" still raises.
                with warnings.catch_warnings(record=True):
                    point_predictions = self.adapter.predict(
                                            steps        = steps,
                                            context      = call_context,
                                            context_exog = call_context_exog,
                                            exog         = call_exog,
                                            quantiles    = None,
                                        )
                self._check_adapter_output(
                    predictions  = point_predictions,
                    series_names = series_names_call,
                    steps        = steps,
                    n_columns    = 1,
                )
                call_predictions = {
                    series_name: np.column_stack(
                        [point_predictions[series_name], call_predictions[series_name]]
                    )
                    for series_name in series_names_call
                }
            raw_predictions.update(call_predictions)

        # Build long-format DataFrame from raw predictions, with every
        # requested series: those not sent to the adapter keep their rows.
        n_series = len(series_names_out)
        per_series_indices = [
            expand_index(context[series_name].index, steps=steps)
            for series_name in series_names_out
        ]

        if n_series == 1:
            long_index = per_series_indices[0]
        else:
            idx_arr = np.column_stack(
                [idx.to_numpy() for idx in per_series_indices]
            ).ravel()
            long_index = (
                pd.DatetimeIndex(idx_arr)
                if isinstance(per_series_indices[0], pd.DatetimeIndex)
                else pd.Index(idx_arr)
            )
        level_col = np.tile(series_names_out, steps)

        col_names = ["pred"] if quantiles is None else [f"q_{q}" for q in quantiles]
        if include_point:
            col_names = ["pred"] + col_names
        n_cols = len(col_names)
        # Pre-allocate (steps, n_series, n_cols), fill per series, then reshape
        # to step-major (steps*n_series, n_cols), one allocation instead of one
        # per quantile, and the ravel order matches level_col / long_index.
        pred_matrix = np.empty((steps, n_series, n_cols), dtype=np.float64)
        for i, series_name in enumerate(series_names_out):
            if series_name in series_without_obs:
                pred_matrix[:, i, :] = np.nan
            else:
                pred_matrix[:, i, :] = raw_predictions[series_name]
        pred_matrix = pred_matrix.reshape(steps * n_series, n_cols)
        predictions: dict[str, np.ndarray] = {"level": level_col}
        for j, col in enumerate(col_names):
            predictions[col] = pred_matrix[:, j]

        predictions = pd.DataFrame(predictions, index=long_index)

        return predictions

    def get_params(self, deep: bool = True) -> dict:
        """
        Get parameters for this estimator (sklearn-compatible).

        Parameters
        ----------
        deep : bool, default True
            Not used, present here for API consistency by convention.

        Returns
        -------
        params : dict
            Parameter names mapped to their current values: the parameters
            of the underlying adapter and `past_only_exog`.

        Notes
        -----
        Required so that `sklearn.base.clone` can create an unfitted copy of
        this object. `clone` is invoked when a `ForecasterFoundation` is
        constructed (in its `__init__`) and by `deepcopy_forecaster` during
        model selection and hyperparameter search. The backend object passed
        in `model` is not a parameter: `clone` passes the same object to the
        copy (see `__sklearn_clone__`), so the weights are not copied. The
        same applies to the location of the weights passed in `model`.

        """

        return {**self.adapter.get_params(), "past_only_exog": self.past_only_exog}

    def __sklearn_clone__(self) -> FoundationModel:
        """
        Create an unfitted copy with the same parameters (used by
        `sklearn.base.clone`).

        Returns
        -------
        model : FoundationModel
            Unfitted copy of the model.

        Notes
        -----
        `past_only_exog` is assigned after the copy is created, so that the
        warning of the constructor for adapters that cannot use past-only
        covariates is not issued again for every copy.

        The backend object passed by the user in `model` (for example, a
        fine-tuned model) is shared with the copy, not copied, as long as the
        adapter still uses it. A backend loaded lazily by the adapter is not
        passed: the copy loads its own weights on its first `predict`, from
        the location passed in `model` if there is one.

        The copy of an object loaded without the backend object that the
        user had passed in `model` cannot predict either, until that object
        is passed again with `set_model`.

        """

        adapter_params = {
            param_name: clone(param_value, safe=False)
            for param_name, param_value in self.adapter.get_params().items()
        }
        model = type(self)(**adapter_params, model=self._get_model_arg())
        model.past_only_exog = clone(self.past_only_exog, safe=False)
        model._user_model_type = self._user_model_type

        return model

    def _state_without_backend(self) -> dict:
        """
        Attributes of the object without its backend: neither the one loaded
        by the adapter nor the object passed by the user in `model`.

        Returns
        -------
        state : dict
            Copy of the attributes of the object with `_user_model` set to
            `None`. If the adapter holds a backend, the adapter is replaced
            by a shallow copy with `_model` set to `None`.

        """

        state = self.__dict__.copy()
        state["_user_model"] = None
        if self.adapter._model is not None:
            adapter = copy.copy(self.adapter)
            adapter._model = None
            state["adapter"] = adapter

        return state

    def __getstate__(self) -> dict:
        """
        Return the state to pickle, without the backend.

        Returns
        -------
        state : dict
            Attributes of the object without the backend (see
            `_state_without_backend`). If the backend is the object passed by
            the user in `model`, its type is stored in `_user_model_type`.

        Notes
        -----
        The object keeps its backend and predicts without loading the weights
        again. The weights loaded by the adapter are loaded again on the
        first `predict` after loading; if `model` is the location of the
        weights, the location is kept and they are loaded from it. The
        backend object passed by the user in `model` cannot be loaded again:
        a `SaveLoadSkforecastWarning` is issued, and the object loaded from
        this state raises an error in `predict` until the model is passed
        again with `set_model`.
        `copy.copy` and `copy.deepcopy` do not use this state (see
        `__copy__` and `__deepcopy__`).

        """

        user_model = self._get_user_model()
        state = self._state_without_backend()
        if user_model is not None:
            state["_user_model_type"] = (
                f"{type(user_model).__module__}.{type(user_model).__qualname__}"
            )

        if state.get("_user_model_type") is not None:
            warnings.warn(
                f"The model passed in `model` of FoundationModel "
                f"({state['_user_model_type']}) is not saved with it. After "
                f"loading, pass the model again with `set_model` before "
                f"predicting. To save it, write the model to disk (for "
                f"example with its `save_pretrained` method) and pass that "
                f"location in `model`: the location is saved and the weights "
                f"are loaded from it.",
                SaveLoadSkforecastWarning
            )

        return state

    def __setstate__(self, state: dict) -> None:
        """
        Restore the state of a pickled object.

        Parameters
        ----------
        state : dict
            Attributes of the object, as returned by `__getstate__`.

        Returns
        -------
        None

        Notes
        -----
        If the object was saved without the backend object that the user had
        passed in `model`, a `SaveLoadSkforecastWarning` is issued.

        """

        # NOTE: A backend saved with skforecast 0.27 (`_pipeline` of Chronos-2
        # and `_module` of Moirai 2.0, which their adapters move to `_model`)
        # comes without `_user_model`, so it cannot be told apart from one
        # loaded by the adapter and is treated as such: it is used after
        # loading, and it is not saved again.
        self.__dict__.update(state)

        if self._user_model_type is not None:
            warnings.warn(
                f"This FoundationModel was saved without the model passed in "
                f"`model` ({self._user_model_type}). Before predicting, pass "
                f"the model again with `set_model`, or the location of its "
                f"weights if they were written to disk: `predict` raises an "
                f"error until then.",
                SaveLoadSkforecastWarning
            )

    def __deepcopy__(self, memo: dict) -> FoundationModel:
        """
        Create a deep copy that shares the backend object passed by the user
        in `model`, as `sklearn.base.clone` does.

        Parameters
        ----------
        memo : dict
            Objects already copied by `copy.deepcopy`.

        Returns
        -------
        model : FoundationModel
            Copy of the object, with the same parameters and context.

        Notes
        -----
        The weights are never copied. The backend object passed by the user
        in `model` is assigned to the copy once the rest of the state is
        copied, so any other reference to it in the object being copied
        follows the usual rules of `copy.deepcopy`. A backend loaded by the
        adapter is left out: the copy loads its own weights on its first
        `predict`.

        """

        user_model = self._get_user_model()
        model = type(self).__new__(type(self))
        memo[id(self)] = model
        model.__dict__.update(copy.deepcopy(self._state_without_backend(), memo))
        if user_model is not None:
            model._user_model = user_model
            model.adapter._model = user_model

        return model

    def __copy__(self) -> FoundationModel:
        """
        Create a shallow copy, which shares the adapter and its backend.

        Returns
        -------
        model : FoundationModel
            New object with the same attributes.

        """

        model = type(self).__new__(type(self))
        model.__dict__.update(self.__dict__)

        return model

    def set_params(self, **params) -> FoundationModel:
        """
        Set parameters for this estimator (sklearn-compatible).

        After calling this method, the FoundationModel is reset to an unfitted state.

        Parameters
        ----------
        **params :
            Estimator parameters. `past_only_exog` is set in the
            FoundationModel; the rest are forwarded to the underlying
            adapter's `set_params`. Use `model_id` to change the model ID;
            the adapter class is fixed at construction, so a `model_id`
            served by a different adapter (or by none) raises a
            `ValueError`. All other keys are adapter-specific.

        Returns
        -------
        self : FoundationModel
            The same object with updated parameters.

        Notes
        -----
        A parameter that is part of the loaded backend (for example
        `model_id`, the device or the dtype, depending on the adapter) resets
        it. If the backend is the object passed by the user in `model`, it
        is discarded with an `IgnoredArgumentWarning`, and the adapter loads
        the weights of `model_id` on the next call to `predict`. If `model`
        is the location of the weights, the adapter loads them again from
        it, except when `model_id` changes: the location is then discarded
        with the same warning.

        """

        if "model_id" in params:
            new_adapter_cls = _resolve_adapter(params["model_id"])
            if new_adapter_cls is not type(self.adapter):
                raise ValueError(
                    f"`model_id` {params['model_id']!r} is served by "
                    f"{new_adapter_cls.__name__}, but this FoundationModel uses "
                    f"{type(self.adapter).__name__}. The adapter is fixed at "
                    f"construction: create a new FoundationModel to switch "
                    f"model family."
                )

        invalid_params = set(params) - set(self.get_params())
        if invalid_params:
            raise ValueError(
                f"Invalid parameter(s) for FoundationModel: "
                f"{sorted(invalid_params)}. Valid parameters are: "
                f"{sorted(self.get_params())}."
            )

        adapter_params = {
            param_name: param_value
            for param_name, param_value in params.items()
            if param_name != "past_only_exog"
        }
        if "past_only_exog" in params:
            _check_past_only_exog_type(params["past_only_exog"])

        model_arg = self._get_model_arg()
        self.adapter.set_params(**adapter_params)
        if model_arg is not None and self._get_model_arg() is None:
            warnings.warn(
                f"Setting {sorted(adapter_params)} resets the backend of "
                f"{type(self.adapter).__name__}: the model passed in `model` "
                f"has been discarded, and the adapter will load its own "
                f"weights on the next call to `predict`. To keep using that "
                f"model, create a new FoundationModel with `model` and the "
                f"new parameters.",
                IgnoredArgumentWarning,
                stacklevel=_find_stack_level(),
            )

        if "past_only_exog" in params:
            past_only_exog_changes = _get_past_only_exog_names(
                params["past_only_exog"]
            ) != _get_past_only_exog_names(self.past_only_exog)
            self.past_only_exog = params["past_only_exog"]
            if past_only_exog_changes:
                self._warn_past_only_exog_not_supported(stacklevel=3)

        self.index_type_               = None
        self.index_freq_               = None
        self.context_range_            = None
        self.series_names_in_          = None
        self.is_multiple_series_       = False
        self.exog_in_                  = False
        self.exog_names_in_            = None
        self.exog_names_in_per_series_ = None
        self.exog_type_in_             = None
        self.fit_date                  = None
        self.adapter.context_          = None
        self.adapter.context_exog_     = None
        self.adapter.is_fitted         = False

        return self

    def set_model(self, model: object | None) -> FoundationModel:
        """
        Set the backend object, or the location of the weights, that the
        adapter uses, as the `model` argument of the constructor does. The
        parameters and the context stored by `fit` are kept, so a fitted
        FoundationModel stays fitted.

        Use it to pass again the model of a FoundationModel that was saved
        with a backend object in `model`: that object is not saved, and
        `predict` raises an error until it is passed again.

        Parameters
        ----------
        model : object, str, pathlib.Path, None
            Backend object already loaded by the user, location of the
            weights (a local folder or checkpoint file, or a Hugging Face
            repository), or `None` to let the adapter load the weights of
            `model_id`. See the `model` argument of the constructor.

        Returns
        -------
        self : FoundationModel
            The same object with the new model.

        Notes
        -----
        The adapter is created again with its current parameters and the new
        `model`, so the backend in use, and what the adapter derived from it,
        is discarded. A location is validated as in the constructor: a local
        path that does not exist raises a `FileNotFoundError`, and a
        repository of another adapter, or a location together with a
        parameter that also selects the weights, raises a `ValueError`. In
        that case the object is left unchanged.

        Copies made before (`sklearn.base.clone`, `copy.deepcopy`) keep the
        model they had.

        **New in version 0.28.0**

        """

        adapter = type(self)(**self.adapter.get_params(), model=model).adapter
        adapter.context_      = self.adapter.context_
        adapter.context_exog_ = self.adapter.context_exog_
        adapter.is_fitted     = self.adapter.is_fitted

        self.adapter          = adapter
        self._user_model      = adapter._model
        self._user_model_type = None

        return self
