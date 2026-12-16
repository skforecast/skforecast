# Unit test _resolve_adapter FoundationModel
# ==============================================================================
import re
import pickle
import pytest
from skforecast.foundation._adapters import (
    ChronosAdapter,
    Chronos3Adapter,
    TimesFM25Adapter,
    TimesFM3Adapter,
    MoiraiAdapter,
    TabICLAdapter,
    TabPFNAdapter,
    T0Adapter,
    NoriAdapter,
    TSICLAdapter,
    TimestralAdapter,
    TiRex2Adapter,
    TimeH2OAdapter,
    ChakraTSAdapter,
    CIprotoAdapter,
    _resolve_adapter,
    _find_adapter,
    _ADAPTER_REGISTRY,
)


# Tests _resolve_adapter
# ==============================================================================
@pytest.mark.parametrize(
    "model_id, expected_cls",
    [
        ("amazon/chronos-2", ChronosAdapter),
        ("autogluon/chronos-2-small", ChronosAdapter),
        ("autogluon/chronos-2-large", ChronosAdapter),
        ("amazon/chronos-3-tiny", Chronos3Adapter),
        ("amazon/chronos-3-large", Chronos3Adapter),
        ("amazon/chronos-3", Chronos3Adapter),
        ("google/timesfm-2.5-200m-pytorch", TimesFM25Adapter),
        ("google/timesfm-3.0-pytorch", TimesFM3Adapter),
        ("Salesforce/moirai-2.0-R-small", MoiraiAdapter),
        ("Salesforce/moirai-2-base", MoiraiAdapter),
        ("soda-inria/tabicl", TabICLAdapter),
        ("priorlabs/tabpfn-ts", TabPFNAdapter),
        ("theforecastingcompany/t0-alpha", T0Adapter),
        ("theforecastingcompany/t0-beta", T0Adapter),
        ("theforecastingcompany/t0-gamma", T0Adapter),
        ("Synthefy/Nori", NoriAdapter),
        ("Synthefy/Nori-1-5", NoriAdapter),
        ("taharnbl/TS-ICL", TSICLAdapter),
        ("mistralai/Timestral-5M", TimestralAdapter),
        ("mistralai/Timestral-28M", TimestralAdapter),
        ("mistralai/Timestral-123M", TimestralAdapter),
        ("mistralai/Timestral-209M", TimestralAdapter),
        ("NX-AI/TiRex-2", TiRex2Adapter),
        ("NX-AI/TiRex-2-fevbench", TiRex2Adapter),
        ("NX-AI/TiRex-2-gifteval-zs", TiRex2Adapter),
        ("h2oai/timeh2o-v1", TimeH2OAdapter),
        ("h2oai/timeh2o-v1-tiny", TimeH2OAdapter),
        ("yhatlabs/ChakraTS-OS-10M", ChakraTSAdapter),
        ("ContinuousIntelligence/ci-proto", CIprotoAdapter),
    ],
    ids=lambda x: str(x),
)
def test_resolve_adapter_returns_correct_class(model_id, expected_cls):
    """
    Test that _resolve_adapter returns the correct adapter class for each
    registered model prefix.
    """
    assert _resolve_adapter(model_id) is expected_cls


@pytest.mark.parametrize(
    "model_id",
    [
        "unknown/my-model",
        "google/timesfm-1.0-200m-pytorch",
        "google/timesfm-2.0-500m-pytorch",
        "google/timesfm",
        "mistralai/Mistral-7B-v0.1",
        "h2oai/h2ogpt-4096-llama2-7b",
    ],
    ids=lambda x: str(x),
)
def test_resolve_adapter_ValueError_when_unknown_prefix(model_id):
    """
    Test that _resolve_adapter raises ValueError with a clear message
    including the registered prefixes when no prefix matches. TimesFM ids
    that are not 2.5 or 3.0, Mistral AI models other than Timestral, and
    H2O.ai models other than TimeH2O, are not served by any adapter.
    """
    err_msg = re.escape(f"No adapter found for model '{model_id}'.")
    with pytest.raises(ValueError, match=err_msg) as exc_info:
        _resolve_adapter(model_id)
    assert "Registered prefixes" in str(exc_info.value)
    assert "'google/timesfm-2.5'" in str(exc_info.value)
    assert "'google/timesfm-3.0'" in str(exc_info.value)


@pytest.mark.parametrize(
    "model_id",
    [
        "amazon/chronos-t5-small",
        "amazon/chronos-bolt-small",
        "autogluon/chronos-bolt-base",
    ],
    ids=lambda x: str(x),
)
def test_resolve_adapter_ValueError_when_chronos_model_is_not_chronos_2_or_3(
    model_id
):
    """
    Test that _resolve_adapter raises ValueError for Chronos and Chronos-Bolt
    checkpoints, which neither ChronosAdapter nor Chronos3Adapter support
    (their pipelines take a different input format and do not accept
    `cross_learning`).
    """
    err_msg = re.escape(f"No adapter found for model '{model_id}'.")
    with pytest.raises(ValueError, match=err_msg):
        _resolve_adapter(model_id)


@pytest.mark.parametrize(
    "model_id",
    [
        "Salesforce/moirai-1.0-R-small",
        "Salesforce/moirai-1.1-R-base",
        "Salesforce/moirai-moe-1.0-R-small",
    ],
    ids=lambda x: str(x),
)
def test_resolve_adapter_ValueError_when_moirai_model_is_not_moirai_2(model_id):
    """
    Test that _resolve_adapter raises ValueError for Moirai 1.x and
    Moirai-MoE checkpoints, which MoiraiAdapter cannot load (their configs
    lack arguments required by `Moirai2Module`).
    """
    err_msg = re.escape(f"No adapter found for model '{model_id}'.")
    with pytest.raises(ValueError, match=err_msg):
        _resolve_adapter(model_id)


@pytest.mark.parametrize(
    "model_id, reason",
    [
        ("Synthefy/Nori-Causal", "causal discovery model"),
        ("synthefy/nori-causal", "causal discovery model"),
        ("theforecastingcompany/t0-alpha-onnx-fp16", "ONNX exports"),
        ("theforecastingcompany/t0-alpha-onnx-int8", "ONNX exports"),
        ("theforecastingcompany/t0-beta-onnx-fp16", "ONNX exports"),
        ("theforecastingcompany/t0-beta-onnx-int8", "ONNX exports"),
        ("theforecastingcompany/t0-gamma-onnx-fp16", "ONNX exports"),
        ("theforecastingcompany/t0-alpha-ONNX-fp16", "ONNX exports"),
        ("google/timesfm-2.5-200m-flax", "only the PyTorch checkpoint"),
        ("google/timesfm-2.5-200m-transformers", "only the PyTorch checkpoint"),
        ("google/timesfm-2.5-200M-flax", "only the PyTorch checkpoint"),
    ],
    ids=lambda x: str(x),
)
def test_resolve_adapter_ValueError_when_model_id_is_not_supported(model_id, reason):
    """
    Test that _resolve_adapter raises a ValueError with the reason for the
    Hugging Face repositories that match a registered prefix but whose weights
    the adapter cannot load, ignoring case as the Hub does, instead of
    resolving them and failing later when the weights are downloaded.
    """
    assert any(
        model_id.lower().startswith(prefix.lower()) for prefix in _ADAPTER_REGISTRY
    )

    err_msg = re.escape(f"Model '{model_id}' is not supported: ")
    with pytest.raises(ValueError, match=err_msg) as exc_info:
        _resolve_adapter(model_id)
    assert reason in str(exc_info.value)


# Tests _ADAPTER_REGISTRY
# ==============================================================================
def test_ADAPTER_REGISTRY_contains_all_expected_entries():
    """
    Test that _ADAPTER_REGISTRY maps each expected prefix to its adapter.
    """
    expected = {
        "amazon/chronos-2": ChronosAdapter,
        "autogluon/chronos-2": ChronosAdapter,
        "amazon/chronos-3": Chronos3Adapter,
        "google/timesfm-2.5": TimesFM25Adapter,
        "google/timesfm-3.0": TimesFM3Adapter,
        "Salesforce/moirai-2": MoiraiAdapter,
        "soda-inria/tabicl": TabICLAdapter,
        "priorlabs/tabpfn": TabPFNAdapter,
        "theforecastingcompany/t0": T0Adapter,
        "Synthefy/Nori": NoriAdapter,
        "taharnbl/TS-ICL": TSICLAdapter,
        "mistralai/Timestral": TimestralAdapter,
        "NX-AI/TiRex-2": TiRex2Adapter,
        "h2oai/timeh2o": TimeH2OAdapter,
        "yhatlabs/ChakraTS-OS": ChakraTSAdapter,
        "ContinuousIntelligence/ci-proto": CIprotoAdapter,
    }
    for prefix, cls in expected.items():
        assert prefix in _ADAPTER_REGISTRY
        assert _ADAPTER_REGISTRY[prefix] is cls

    # The prefix each TimesFM adapter validates must be its registry key.
    assert _ADAPTER_REGISTRY[TimesFM25Adapter._model_id_prefix] is TimesFM25Adapter
    assert _ADAPTER_REGISTRY[TimesFM3Adapter._model_id_prefix] is TimesFM3Adapter
    assert _ADAPTER_REGISTRY[TimeH2OAdapter._model_id_prefix] is TimeH2OAdapter


@pytest.mark.parametrize(
    "adapter_cls",
    list(dict.fromkeys(_ADAPTER_REGISTRY.values())),
    ids=lambda cls: cls.__name__,
)
def test_ADAPTER_REGISTRY_classes_are_unpickled_from_the_adapters_package(adapter_cls):
    """
    Test that every registered adapter class is unpickled from the reference
    `skforecast.foundation._adapters.<AdapterClass>`. Forecasters saved when
    all the adapters lived in a single `_adapters.py` module store that
    reference, so the package must keep exposing the classes under it.
    """
    # A pickle that only holds the reference to the class (protocol 0), which
    # is resolved in the same way as the one stored in a saved forecaster.
    old_reference = (
        b"cskforecast.foundation._adapters\n" + adapter_cls.__name__.encode() + b"\n."
    )

    assert pickle.loads(old_reference) is adapter_cls


# Tests TimesFM adapters parameter surfaces
# ==============================================================================
def test_TimesFM_adapters_get_params_share_only_common_keys():
    """
    Test that the two TimesFM adapters only share the parameters common to
    every adapter (model_id and context_length), so a search space built for
    one version cannot silently tune a no-op parameter on the other.
    """
    keys_25 = set(TimesFM25Adapter("google/timesfm-2.5-200m-pytorch").get_params())
    keys_3 = set(TimesFM3Adapter("google/timesfm-3.0-pytorch").get_params())
    assert keys_25 & keys_3 == {"model_id", "context_length"}


# Tests _find_adapter
# ==============================================================================
def test_find_adapter_returns_the_class_or_None():
    """
    Test that _find_adapter returns the adapter class of the registered
    prefix that matches the id, and None for an id that matches no prefix
    (for example, a fine-tuned model in the user's own account).
    """
    assert _find_adapter("autogluon/chronos-2-small") is ChronosAdapter
    assert _find_adapter("amazon/chronos-3-tiny") is Chronos3Adapter
    assert _find_adapter("google/timesfm-3.0-pytorch") is TimesFM3Adapter
    assert _find_adapter("my-user/my-chronos") is None


def test_find_adapter_registered_prefixes_do_not_overlap():
    """
    Test that no registered prefix is the prefix of another, so that at most
    one adapter matches an id and the order of `_ADAPTER_REGISTRY` does not
    decide which one is returned.
    """
    prefixes = list(_ADAPTER_REGISTRY)
    overlapping = [
        (prefix, other)
        for prefix in prefixes
        for other in prefixes
        if prefix != other and other.startswith(prefix)
    ]
    assert overlapping == []
