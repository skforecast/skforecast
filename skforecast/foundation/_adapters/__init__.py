################################################################################
#                       skforecast.foundation._adapters                        #
#                                                                              #
# This work by skforecast team is licensed under the BSD 3-Clause License.     #
################################################################################
# Each adapter imports its own backend library lazily (i.e. inside the method
# that first needs it) rather than at module level. This means that only the
# library required by the adapter you actually use needs to be installed, other
# foundation-model backends remain optional.
#
# There is one module per adapter. The adapter classes are imported here to
# build `_ADAPTER_REGISTRY`, and because forecasters saved when the adapters
# lived in a single `_adapters.py` module reference them as
# `skforecast.foundation._adapters.<AdapterClass>`.

from __future__ import annotations

import re

from ._chronos import ChronosAdapter
from ._chronos3 import Chronos3Adapter
from ._timesfm import TimesFM25Adapter, TimesFM3Adapter
from ._moirai import MoiraiAdapter
from ._tabicl import TabICLAdapter
from ._tabpfn import TabPFNAdapter
from ._t0 import T0Adapter
from ._tsicl import TSICLAdapter
from ._nori import NoriAdapter
from ._timestral import TimestralAdapter
from ._tirex2 import TiRex2Adapter
from ._timeh2o import TimeH2OAdapter
from ._chakrats import ChakraTSAdapter
from ._ciproto import CIprotoAdapter


_ADAPTER_REGISTRY: dict[str, type] = {
    # Only Chronos-2 and Chronos-3 checkpoints: Chronos and Chronos-Bolt
    # pipelines take a different input format and do not accept
    # `cross_learning`. Chronos-3 has its own adapter because it needs
    # `chronos-forecasting` 3.0 or later.
    "amazon/chronos-2":    ChronosAdapter,
    "autogluon/chronos-2": ChronosAdapter,
    "amazon/chronos-3":    Chronos3Adapter,
    "google/timesfm-2.5": TimesFM25Adapter,
    "google/timesfm-3.0": TimesFM3Adapter,
    "NX-AI/TiRex-2":      TiRex2Adapter,
    # Only Moirai 2.0 checkpoints: the configs of Moirai 1.x and Moirai-MoE lack
    # arguments required by `Moirai2Module` (`patch_size`, `d_ff`).
    "Salesforce/moirai-2": MoiraiAdapter,
    "soda-inria/tabicl":  TabICLAdapter,
    "priorlabs/tabpfn":   TabPFNAdapter,
    "theforecastingcompany/t0": T0Adapter,
    "Synthefy/Nori":      NoriAdapter,
    "taharnbl/TS-ICL":    TSICLAdapter,
    "mistralai/Timestral": TimestralAdapter,
    "h2oai/timeh2o":      TimeH2OAdapter,
    "yhatlabs/ChakraTS-OS": ChakraTSAdapter,
    "ContinuousIntelligence/ci-proto": CIprotoAdapter,
}

# Hugging Face repositories whose id starts with a registered prefix but whose
# weights the adapter cannot load. Without this table they would be accepted
# when the model is created and fail later, when the weights are downloaded.
# Keys are regular expressions matched at the start of the id, ignoring case
# (the Hub resolves repository ids ignoring case); values give the reason.
_UNSUPPORTED_MODEL_IDS: dict[str, str] = {
    r"Synthefy/Nori-Causal": (
        "it is a causal discovery model, not a forecasting model"
    ),
    r"theforecastingcompany/t0-[^/]*-onnx": (
        "ONNX exports are run with onnxruntime and cannot be loaded by "
        "T0Adapter; use the PyTorch checkpoint of the same model instead "
        "(for example, 'theforecastingcompany/t0-alpha')"
    ),
    r"google/timesfm-2\.5-200m-(flax|transformers)": (
        "only the PyTorch checkpoint, 'google/timesfm-2.5-200m-pytorch', can "
        "be loaded by TimesFM25Adapter"
    ),
}


def _check_model_id_supported(model_id: str) -> None:
    """
    Raise an error if *model_id* is a known repository that cannot be loaded.

    Parameters
    ----------
    model_id : str
        The model ID to check.

    Returns
    -------
    None

    Raises
    ------
    ValueError
        If `model_id` matches an entry of `_UNSUPPORTED_MODEL_IDS`.

    """

    for pattern, reason in _UNSUPPORTED_MODEL_IDS.items():
        if re.match(pattern, model_id, flags=re.IGNORECASE):
            raise ValueError(f"Model '{model_id}' is not supported: {reason}.")


def _find_adapter(model_id: str) -> type | None:
    """
    Return the adapter class whose registered prefix matches *model_id*.

    Parameters
    ----------
    model_id : str
        The model ID (or Hugging Face repository id) to match.

    Returns
    -------
    adapter_cls : type, None
        The adapter class of the first registered prefix that matches the
        start of `model_id`, or `None` if none matches. No prefix is the
        prefix of another, so at most one matches.

    """

    for prefix, cls in _ADAPTER_REGISTRY.items():
        if model_id.startswith(prefix):
            return cls

    return None


def _check_model_repo(repo_id: str, adapter_cls: type) -> None:
    """
    Raise an error if the Hugging Face repository passed in `model` cannot be
    loaded by the adapter selected by `model_id`.

    A repository that matches no registered prefix (for example, a
    fine-tuned model in the user's own account) is accepted: its existence
    is checked by the backend when it loads the weights.

    Parameters
    ----------
    repo_id : str
        Hugging Face repository id passed in `model`.
    adapter_cls : type
        Adapter class selected by `model_id`.

    Returns
    -------
    None

    Raises
    ------
    ValueError
        If `repo_id` is a known repository that cannot be loaded, or if it
        is served by another adapter.

    """

    _check_model_id_supported(repo_id)

    cls = _find_adapter(repo_id)
    if cls is not None and cls is not adapter_cls:
        raise ValueError(
            f"The repository passed in `model`, '{repo_id}', is served by "
            f"{cls.__name__}, but `model_id` selects {adapter_cls.__name__}. "
            f"Pass the weights of a model of the same family as `model_id`."
        )


def _resolve_adapter(model_id: str) -> type:
    """
    Return the adapter class for *model_id* based on prefix matching.

    Repositories that match a registered prefix but cannot be loaded (listed
    in `_UNSUPPORTED_MODEL_IDS`) are rejected first.

    Parameters
    ----------
    model_id : str
        The model ID for which to find the adapter class.

    Returns
    -------
    adapter_cls : type
        The adapter class corresponding to the given model ID.

    Raises
    ------
    ValueError
        If `model_id` is a known repository that cannot be loaded, or if no
        registered prefix matches it.

    """

    _check_model_id_supported(model_id)

    adapter_cls = _find_adapter(model_id)
    if adapter_cls is not None:
        return adapter_cls

    raise ValueError(
        f"No adapter found for model '{model_id}'. "
        f"Registered prefixes: {list(_ADAPTER_REGISTRY)}."
    )
