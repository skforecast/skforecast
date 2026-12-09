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

from ._chronos import ChronosAdapter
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
    # Only Chronos-2 checkpoints: Chronos and Chronos-Bolt pipelines take a
    # different input format and do not accept `cross_learning`.
    "amazon/chronos-2":    ChronosAdapter,
    "autogluon/chronos-2": ChronosAdapter,
    "google/timesfm-2.5": TimesFM25Adapter,
    "google/timesfm-3.0": TimesFM3Adapter,
    "NX-AI/TiRex-2":      TiRex2Adapter,
    # Only Moirai-2 checkpoints: the configs of Moirai 1.x and Moirai-MoE lack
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


def _resolve_adapter(model_id: str) -> type:
    """
    Return the adapter class for *model_id* based on prefix matching.

    Parameters
    ----------
    model_id : str
        The model ID for which to find the adapter class.

    Returns
    -------
    adapter_cls : type
        The adapter class corresponding to the given model ID.

    """

    for prefix, cls in _ADAPTER_REGISTRY.items():
        if model_id.startswith(prefix):
            return cls
    
    raise ValueError(
        f"No adapter found for model '{model_id}'. "
        f"Registered prefixes: {list(_ADAPTER_REGISTRY)}."
    )
