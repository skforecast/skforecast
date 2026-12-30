# Unit test ChakraTSAdapter
# ==============================================================================
import re
import sys
import warnings
import pytest
import numpy as np
import pandas as pd
from skforecast.exceptions import LicenseWarning
from skforecast.foundation import ForecasterFoundation, FoundationModel
from skforecast.foundation._adapters import ChakraTSAdapter
from .fixtures_chakrats import FakeChakraTS, fake_yhatmodels_module


# Fixtures
# ==============================================================================
index = pd.date_range("2024-01-01", periods=4, freq="D")
context = {"series": pd.Series([1, 2, 3, 4], index=index, dtype=float)}
context_exog = {
    "series": pd.DataFrame(
        {"past": [10, 11, 12, 13], "future": [0, 1, 2, 3]}, index=index
    )
}
exog = {
    "series": pd.DataFrame(
        {"future": [4, 5]},
        index=pd.date_range("2024-01-05", periods=2, freq="D"),
    )
}


# Tests ChakraTSAdapter.__init__
# ==============================================================================
def test_ChakraTSAdapter_init_default_params():
    """
    Test that the constructor stores the default parameters and starts
    unfitted, and that the capability class attributes have the values the
    yhatmodels backend supports.
    """
    adapter = ChakraTSAdapter(model_id="yhatlabs/ChakraTS-OS-10M")

    assert adapter.model_id == "yhatlabs/ChakraTS-OS-10M"
    assert adapter.context_length == 32768
    assert adapter.device == "auto"
    assert adapter.predict_kwargs == {}
    assert adapter._model is None
    assert adapter.context_ is None
    assert adapter.context_exog_ is None
    assert adapter.is_fitted is False
    assert ChakraTSAdapter.supported_quantiles == [
        0.01, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5,
        0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 0.99,
    ]
    assert ChakraTSAdapter.allow_exog is True
    assert ChakraTSAdapter.supports_past_only_covariates is True
    assert ChakraTSAdapter.supports_categorical_covariates is True
    assert ChakraTSAdapter.supports_heterogeneous_covariates is True
    assert ChakraTSAdapter.requires_equal_length_context is False
    assert ChakraTSAdapter.max_series_per_call is None
    assert ChakraTSAdapter.supports_nan_in_series is True
    assert ChakraTSAdapter.requires_hf_auth is False
    assert ChakraTSAdapter.requires_provider_auth is False
    assert ChakraTSAdapter.weights_repo_id is None
    assert ChakraTSAdapter.weights_in_hf_cache is True
    assert ChakraTSAdapter.backend_package == "yhatmodels>=0.1.4"
    assert ChakraTSAdapter.representative_model_id == "yhatlabs/ChakraTS-OS-10M"


@pytest.mark.parametrize(
    "model_id",
    ["ChakraTS-OS-10M", "yhatlabs/ChakraTS", "yhatlabs/ChakraTab", "NX-AI/TiRex-2"],
    ids=lambda m: f"model_id={m}",
)
def test_ChakraTSAdapter_init_ValueError_when_model_id_prefix_not_supported(model_id):
    """
    Test that __init__ raises ValueError when `model_id` is not served by this
    adapter: the short name of yhatmodels, the hosted models of YHat Labs and
    other providers.
    """
    err_msg = re.escape(
        "`model_id` must start with 'yhatlabs/ChakraTS-OS' for ChakraTSAdapter."
    )
    with pytest.raises(ValueError, match=err_msg):
        ChakraTSAdapter(model_id=model_id)


@pytest.mark.parametrize(
    "context_length",
    [0, -1, None, 1.5, "not_int"],
    ids=lambda cl: f"context_length={cl}",
)
def test_ChakraTSAdapter_init_ValueError_when_context_length_invalid(context_length):
    """
    Test that __init__ raises ValueError for non-positive-integer
    context_length values.
    """
    err_msg = re.escape("`context_length` must be a positive integer")
    with pytest.raises(ValueError, match=err_msg):
        ChakraTSAdapter(
            model_id="yhatlabs/ChakraTS-OS-10M", context_length=context_length
        )


@pytest.mark.parametrize(
    "reserved",
    ["data", "h", "quantiles", "level", "past", "known", "future", "id_col",
     "time_col", "target_col", "freq"],
    ids=lambda k: f"predict_kwargs={k}",
)
def test_ChakraTSAdapter_init_ValueError_when_predict_kwargs_managed(reserved):
    """
    Test that predict_kwargs owned by the adapter are rejected at construction
    time, since forwarding them would collide with the arguments built from
    `steps`, `quantiles` and the pre-processed inputs.
    """
    err_msg = re.escape(
        f"`predict_kwargs` cannot include ['{reserved}']. These arguments are "
        f"managed internally by ChakraTSAdapter."
    )
    with pytest.raises(ValueError, match=err_msg):
        ChakraTSAdapter(
            model_id="yhatlabs/ChakraTS-OS-10M", predict_kwargs={reserved: 1}
        )


# Tests ChakraTSAdapter.get_params / set_params
# ==============================================================================
def test_ChakraTSAdapter_get_params_returns_expected_keys_and_values():
    """
    Test that get_params returns all expected keys with the values set at
    construction, and `None` (not an empty dict) when predict_kwargs is empty.
    """
    adapter = ChakraTSAdapter(
        model_id="yhatlabs/ChakraTS-OS-10M", context_length=512, device="cpu"
    )
    params = adapter.get_params()

    assert params == {
        "model_id": "yhatlabs/ChakraTS-OS-10M",
        "context_length": 512,
        "device": "cpu",
        "predict_kwargs": None,
    }


@pytest.mark.parametrize(
    "params, match",
    [
        ({"context_length": 0}, "`context_length` must be a positive integer"),
        ({"model_id": "unknown/model"},
         "`model_id` must start with 'yhatlabs/ChakraTS-OS'"),
        ({"predict_kwargs": {"h": 3}}, "`predict_kwargs` cannot include ['h']"),
        ({"unknown_param": 42}, "Invalid parameter"),
    ],
    ids=["context_length", "model_id", "predict_kwargs", "unknown_param"],
)
def test_ChakraTSAdapter_set_params_ValueError_when_invalid(params, match):
    """
    Test that set_params raises ValueError for invalid values, for a model_id
    served by another adapter, for adapter-managed predict_kwargs and for
    unknown parameter names.
    """
    adapter = ChakraTSAdapter(model_id="yhatlabs/ChakraTS-OS-10M")
    with pytest.raises(ValueError, match=re.escape(match)):
        adapter.set_params(**params)


@pytest.mark.parametrize(
    "param, value, resets_model",
    [
        ("model_id", "yhatlabs/ChakraTS-OS-other", True),
        ("device", "cpu", True),
        ("context_length", 1024, False),
        ("predict_kwargs", {"preset": "fast"}, False),
    ],
    ids=["model_id", "device", "context_length", "predict_kwargs"],
)
def test_ChakraTSAdapter_set_params_updates_and_resets_model(
    param, value, resets_model
):
    """
    Test that set_params updates the given parameter and resets `_model` only
    when `model_id` or `device` changes, since those control which checkpoint
    is loaded and where it runs. Returns self.
    """
    adapter = ChakraTSAdapter("yhatlabs/ChakraTS-OS-10M", model=FakeChakraTS())

    result = adapter.set_params(**{param: value})

    assert result is adapter
    assert getattr(adapter, param) == value
    assert (adapter._model is None) is resets_model


# Tests ChakraTSAdapter.fit
# ==============================================================================
def test_ChakraTSAdapter_fit_stores_context_and_exog():
    """
    Test that fit stores the series and the historical exog, marks the adapter
    as fitted, and returns self. No training occurs.
    """
    adapter = ChakraTSAdapter(model_id="yhatlabs/ChakraTS-OS-10M")

    result = adapter.fit(context=context, context_exog=context_exog)

    assert result is adapter
    assert adapter.is_fitted is True
    assert adapter.context_ is context
    assert adapter.context_exog_ is context_exog


# Tests ChakraTSAdapter.predict
# ==============================================================================
def test_ChakraTSAdapter_predict_maps_target_and_covariates():
    """
    Test that the adapter passes the target as a float array and builds the
    `past` dict (historical values of the past-only columns) and the `known`
    dict (historical values followed by the future values) of the series.
    """
    model = FakeChakraTS()
    adapter = ChakraTSAdapter("yhatlabs/ChakraTS-OS-10M", model=model)

    adapter.predict(2, context, context_exog, exog, [0.1, 0.9])

    call = model.calls[0]
    assert call["h"] == 2
    assert len(call["data"]) == 1
    np.testing.assert_array_equal(call["data"][0], [1.0, 2.0, 3.0, 4.0])
    assert call["data"][0].dtype == np.float64
    assert list(call["past"][0]) == ["past"]
    np.testing.assert_array_equal(call["past"][0]["past"], [10, 11, 12, 13])
    assert list(call["known"][0]) == ["future"]
    np.testing.assert_array_equal(call["known"][0]["future"], [0, 1, 2, 3, 4, 5])


@pytest.mark.parametrize(
    "quantiles, expected_query, expected_levels",
    [
        (None, [0.5], [0.5]),
        ([0.1, 0.5, 0.9], [0.1, 0.5, 0.9], [0.1, 0.5, 0.9]),
        ([0.9, 0.1, 0.5], [0.1, 0.5, 0.9], [0.9, 0.1, 0.5]),
        ([0.5, 0.1, 0.5], [0.1, 0.5], [0.5, 0.1, 0.5]),
        ((0.05, 0.95), [0.05, 0.95], [0.05, 0.95]),
        ([0.99, 0.01], [0.01, 0.99], [0.99, 0.01]),
    ],
    ids=["point", "sorted", "unsorted", "duplicated", "tuple", "grid_ends"],
)
def test_ChakraTSAdapter_predict_returns_quantiles_in_requested_order(
    quantiles, expected_query, expected_levels
):
    """
    Test that the backend is asked for the sorted unique levels, as it returns
    them, and that the columns are reordered to the requested order, with
    duplicates repeated. A point forecast is the median. The fake returns each
    level plus the last value (4).
    """
    model = FakeChakraTS()
    adapter = ChakraTSAdapter("yhatlabs/ChakraTS-OS-10M", model=model)

    result = adapter.predict(2, context, None, None, quantiles)

    assert model.calls[0]["quantiles"] == expected_query
    np.testing.assert_array_almost_equal(
        result["series"], np.tile(np.array(expected_levels) + 4.0, (2, 1))
    )


@pytest.mark.parametrize(
    "quantiles, bad",
    [([0.0], 0.0), ([1.0], 1.0), ([0.5, 0.025], 0.025), ([0.37], 0.37)],
    ids=lambda q: f"quantiles={q}",
)
def test_ChakraTSAdapter_predict_ValueError_when_quantile_not_supported(
    quantiles, bad
):
    """
    Test that a level outside the 21 native levels of ChakraTS (including 0
    and 1, which FoundationModel accepts) raises a ValueError before the
    backend is called.
    """
    model = FakeChakraTS()
    adapter = ChakraTSAdapter("yhatlabs/ChakraTS-OS-10M", model=model)

    err_msg = re.escape(
        f"ChakraTS only supports quantile levels "
        f"{ChakraTSAdapter.supported_quantiles}. Got {bad!r}. "
        f"Quantile interpolation is not supported."
    )
    with pytest.raises(ValueError, match=err_msg):
        adapter.predict(2, context, None, None, quantiles)

    assert model.calls == []


def test_ChakraTSAdapter_predict_forwards_predict_kwargs():
    """
    Test that predict_kwargs are forwarded to `forecast` alongside the
    arguments the adapter owns, and that an argument `forecast` does not take
    raises the TypeError of the backend.
    """
    model = FakeChakraTS()
    adapter = ChakraTSAdapter(
        "yhatlabs/ChakraTS-OS-10M",
        model=model,
        predict_kwargs={"preset": "fast", "max_context": 8192},
    )

    adapter.predict(3, context, None, None, None)

    assert model.calls[0]["h"] == 3
    assert model.calls[0]["kwargs"] == {
        "preset": "fast", "cross_series": False, "max_context": 8192
    }

    adapter.set_params(predict_kwargs={"unknown": True})
    with pytest.raises(TypeError, match="unknown"):
        adapter.predict(3, context, None, None, None)


def test_ChakraTSAdapter_predict_heterogeneous_series_in_single_call():
    """
    Test that series of different lengths, with different covariate columns
    or none, go to the backend in a single call, each with its own target and
    covariates (`None` for a series without them), and that each forecast is
    assigned to its series. Without covariates in any series, `past` and
    `known` are `None`.
    """
    model = FakeChakraTS()
    context = {
        "s1": pd.Series([1.0, 2.0, 3.0], index=pd.RangeIndex(3)),
        "s2": pd.Series([4.0, 5.0, 6.0, 7.0, 8.0], index=pd.RangeIndex(5)),
        "s3": pd.Series([9.0, 10.0], index=pd.RangeIndex(2)),
    }
    context_exog = {
        "s1": pd.DataFrame({"a": [0.0, 1.0, 2.0]}),
        "s2": pd.DataFrame({"a": np.arange(5.0), "b": np.arange(5.0) + 10}),
        "s3": None,
    }
    exog = {
        "s1": None,
        "s2": pd.DataFrame({"b": [15.0, 16.0]}, index=pd.RangeIndex(5, 7)),
        "s3": None,
    }
    adapter = ChakraTSAdapter("yhatlabs/ChakraTS-OS-10M", model=model)

    result = adapter.predict(2, context, context_exog, exog, [0.5])

    assert len(model.calls) == 1
    call = model.calls[0]
    assert [len(series) for series in call["data"]] == [3, 5, 2]
    np.testing.assert_array_equal(call["past"][0]["a"], [0.0, 1.0, 2.0])
    np.testing.assert_array_equal(call["past"][1]["a"], np.arange(5.0))
    assert call["past"][2] is None
    assert call["known"][0] is None
    np.testing.assert_array_equal(
        call["known"][1]["b"], [10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0]
    )
    assert call["known"][2] is None
    assert list(result) == ["s1", "s2", "s3"]
    np.testing.assert_array_equal(result["s1"], [[3.5], [3.5]])
    np.testing.assert_array_equal(result["s2"], [[8.5], [8.5]])
    np.testing.assert_array_equal(result["s3"], [[10.5], [10.5]])

    adapter.predict(2, context, None, None, None)

    assert model.calls[1]["past"] is None
    assert model.calls[1]["known"] is None


def test_ChakraTSAdapter_predict_accepts_nan_in_series():
    """
    Test that a series with NaN, also with a nullable dtype holding `pd.NA`,
    is forwarded to the backend with NaN, matching
    `supports_nan_in_series = True`.
    """
    model = FakeChakraTS()
    context = {
        "float": pd.Series([1.0, np.nan, 3.0], index=index[:3]),
        "nullable": pd.Series([1.0, None, 3.0], index=index[:3], dtype="Float64"),
    }
    adapter = ChakraTSAdapter("yhatlabs/ChakraTS-OS-10M", model=model)

    adapter.predict(2, context, None, None, None)

    for target in model.calls[0]["data"]:
        assert target.dtype == np.float64
        np.testing.assert_array_equal(target, [1.0, np.nan, 3.0])


def test_ChakraTSAdapter_predict_categorical_covariates_passed_as_text():
    """
    Test that non-numeric covariates are passed as text labels with `None`
    for missing labels, including a categorical column whose categories are
    numbers, so the backend reads them as categories, that boolean columns are
    passed as numbers, and that the history and the future of a known
    categorical covariate share the same labels.
    """
    model = FakeChakraTS()
    context_exog = {
        "series": pd.DataFrame(
            {
                "store": ["a", "b", None, "a"],
                "day": pd.Categorical([1, 2, 1, 2]),
                "promo": [True, False, False, True],
            },
            index=index,
        )
    }
    exog = {
        "series": pd.DataFrame(
            {"day": pd.Categorical([1, 2]), "promo": [False, True]},
            index=pd.date_range("2024-01-05", periods=2, freq="D"),
        )
    }
    adapter = ChakraTSAdapter("yhatlabs/ChakraTS-OS-10M", model=model)

    adapter.predict(2, context, context_exog, exog, None)

    call = model.calls[0]
    store = call["past"][0]["store"]
    assert store.dtype == object
    assert store.tolist() == ["a", "b", None, "a"]
    assert call["known"][0]["day"].tolist() == ["1", "2", "1", "2", "1", "2"]
    promo = call["known"][0]["promo"]
    assert promo.dtype == np.float64
    np.testing.assert_array_equal(promo, [1.0, 0.0, 0.0, 1.0, 0.0, 1.0])


def test_ChakraTSAdapter_predict_ValueError_when_backend_returns_wrong_shape():
    """
    Test that a forecast whose shape is not `(steps, n_levels)` raises a clear
    ValueError naming the series, the received and the expected shape.
    """
    class _WrongShapeModel(FakeChakraTS):
        def forecast(self, data, h, **kwargs):
            return [f[:-1] for f in super().forecast(data, h, **kwargs)]

    adapter = ChakraTSAdapter("yhatlabs/ChakraTS-OS-10M", model=_WrongShapeModel())

    err_msg = re.escape(
        "ChakraTS returned an unexpected forecast shape for series 'series': "
        "(1, 2). Expected (2, 2)."
    )
    with pytest.raises(ValueError, match=err_msg):
        adapter.predict(2, context, None, None, [0.1, 0.9])


def test_ChakraTSAdapter_predict_ValueError_when_backend_returns_wrong_count():
    """
    Test that a backend returning fewer forecasts than series raises a clear
    ValueError instead of silently leaving series without predictions.
    """
    class _ShortModel(FakeChakraTS):
        def forecast(self, data, h, **kwargs):
            return super().forecast(data, h, **kwargs)[:-1]

    context = {
        "s1": pd.Series([1.0, 2.0], index=index[:2]),
        "s2": pd.Series([3.0, 4.0], index=index[:2]),
    }
    adapter = ChakraTSAdapter("yhatlabs/ChakraTS-OS-10M", model=_ShortModel())

    err_msg = re.escape(
        "ChakraTS returned an unexpected number of forecasts: 1. Expected 2."
    )
    with pytest.raises(ValueError, match=err_msg):
        adapter.predict(2, context, None, None, None)


# Tests ChakraTSAdapter._to_covariate_array
# ==============================================================================
@pytest.mark.parametrize(
    "values, expected",
    [
        (pd.Series([1, 2, 3]), [1.0, 2.0, 3.0]),
        (pd.Series([True, False]), [1.0, 0.0]),
        (pd.Series([1, None, 3], dtype="Int64"), [1.0, np.nan, 3.0]),
        (pd.Series([1.5, np.inf]), [1.5, np.inf]),
    ],
    ids=["int", "bool", "Int64_with_NA", "inf"],
)
def test_ChakraTSAdapter_to_covariate_array_numeric_columns(values, expected):
    """
    Test that numeric and boolean columns are converted to float64 arrays
    with NaN for missing values. Infinite values are kept: the backend treats
    every non-finite value as missing.
    """
    result = ChakraTSAdapter._to_covariate_array(values)

    assert result.dtype == np.float64
    np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize(
    "values, expected",
    [
        (pd.Series(["a", None, "b"]), ["a", None, "b"]),
        (pd.Series(["a", pd.NA, "b"], dtype="string"), ["a", None, "b"]),
        (pd.Series(pd.Categorical([3, None, 1])), ["3", None, "1"]),
        (pd.Series([1, "b", np.nan], dtype=object), ["1", "b", None]),
    ],
    ids=["object", "string_with_NA", "categorical_numbers", "mixed_object"],
)
def test_ChakraTSAdapter_to_covariate_array_categorical_columns(values, expected):
    """
    Test that any other column is converted to an object array of text labels
    with `None` for missing labels (never the text of `pd.NA` or NaN, which
    the backend would read as one more category).
    """
    result = ChakraTSAdapter._to_covariate_array(values)

    assert result.dtype == object
    assert result.tolist() == expected


# Tests ChakraTSAdapter._load_model
# ==============================================================================
def test_ChakraTSAdapter_load_model_ImportError_when_backend_missing_no_LicenseWarning(
    monkeypatch
):
    """
    Test that _load_model raises an ImportError with the install instruction
    when yhatmodels is not installed, and that no LicenseWarning is issued
    since the weights are never loaded.
    """
    monkeypatch.setitem(sys.modules, "yhatmodels", None)
    adapter = ChakraTSAdapter(model_id="yhatlabs/ChakraTS-OS-10M")

    err_msg = re.escape(
        'yhatmodels is required for ChakraTSAdapter. Install it with '
        '`pip install "yhatmodels>=0.1.4"`.'
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pytest.raises(ImportError, match=err_msg):
            adapter._load_model()
    assert not any(issubclass(w.category, LicenseWarning) for w in caught)


@pytest.mark.parametrize(
    "installed", ["0.1.3", "0.0.9", "0.1rc3"], ids=lambda v: f"yhatmodels={v}"
)
def test_ChakraTSAdapter_load_model_ImportError_when_yhatmodels_older_than_0_1_4(
    monkeypatch, installed
):
    """
    Test that _load_model raises an ImportError with the upgrade instruction
    when the installed yhatmodels is older than 0.1.4, before loading the
    weights. `0.1rc3` is a pre-release of 0.1 (the `3` of the pre-release
    suffix is not part of the release number).
    """
    fake_yhatmodels_module(monkeypatch, version=installed)
    adapter = ChakraTSAdapter(model_id="yhatlabs/ChakraTS-OS-10M")

    err_msg = re.escape(
        f"ChakraTSAdapter requires `yhatmodels>=0.1.4`, but yhatmodels "
        f"{installed} is installed. Upgrade with "
        f'`pip install -U "yhatmodels>=0.1.4"`.'
    )
    with pytest.raises(ImportError, match=err_msg):
        adapter._load_model()
    assert FakeChakraTS.loaded_with is None


@pytest.mark.parametrize(
    "installed",
    ["0.1.4rc1", "0.1.4.dev1", "0.2", None],
    ids=lambda v: f"yhatmodels={v}",
)
def test_ChakraTSAdapter_load_model_accepts_pre_release_of_0_1_4_and_missing_metadata(
    monkeypatch, installed
):
    """
    Test that _load_model loads the model with a pre-release or a development
    release of 0.1.4, with a later version, and without package metadata
    (`None`), where the check is skipped.
    """
    fake_yhatmodels_module(monkeypatch, version=installed)
    adapter = ChakraTSAdapter(model_id="yhatlabs/ChakraTS-OS-10M")

    with pytest.warns(LicenseWarning):
        adapter._load_model()

    assert isinstance(adapter._model, FakeChakraTS)
    assert FakeChakraTS.loaded_with["model"] == "yhatlabs/ChakraTS-OS-10M"


@pytest.mark.parametrize(
    "device, expected_device",
    [("auto", None), ("cpu", "cpu"), ("cuda:1", "cuda:1")],
    ids=lambda d: f"device={d}",
)
def test_ChakraTSAdapter_load_model_LicenseWarning_and_forwards_arguments(
    monkeypatch, device, expected_device
):
    """
    Test that _load_model issues a LicenseWarning, forwards the model_id and
    the device to `ChakraTS.from_pretrained` (`None` for "auto", so
    yhatmodels chooses it), leaves the license acceptance to yhatmodels
    (`accept_license` keeps its default, `False`), and is a no-op once the
    model is loaded.
    """
    fake_yhatmodels_module(monkeypatch)
    adapter = ChakraTSAdapter(model_id="yhatlabs/ChakraTS-OS-10M", device=device)

    warn_msg = re.escape(
        "The weights for 'yhatlabs/ChakraTS-OS-10M' are released under Chakra "
        "Non-Commercial Model License v1.0. Review the license terms before "
        "commercial or production use. See "
        "https://huggingface.co/yhatlabs/ChakraTS-OS-10M/blob/main/LICENSE.md."
    )
    with pytest.warns(LicenseWarning, match=warn_msg):
        adapter._load_model()

    assert isinstance(adapter._model, FakeChakraTS)
    assert FakeChakraTS.loaded_with == {
        "model": "yhatlabs/ChakraTS-OS-10M",
        "device": expected_device,
        "accept_license": False,
    }

    loaded = adapter._model
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        adapter._load_model()
    assert adapter._model is loaded
    assert caught == []


@pytest.mark.parametrize(
    "provider_auth",
    [True, False],
    ids=lambda v: f"requires_provider_auth={v}",
)
def test_ChakraTSAdapter_load_model_never_accepts_license_for_the_user(
    monkeypatch, provider_auth
):
    """
    Test that the adapter never accepts the license on the user's behalf:
    `accept_license` stays `False` whatever `requires_provider_auth` says,
    since that attribute is metadata only.
    """
    fake_yhatmodels_module(monkeypatch)
    monkeypatch.setattr(ChakraTSAdapter, "requires_provider_auth", provider_auth)
    adapter = ChakraTSAdapter(model_id="yhatlabs/ChakraTS-OS-10M")

    with pytest.warns(LicenseWarning):
        adapter._load_model()

    assert FakeChakraTS.loaded_with["accept_license"] is False


def test_ChakraTSAdapter_load_model_is_noop_when_model_injected():
    """
    Test that an injected model is used as-is and the backend is never
    imported, which is what makes the adapter testable without yhatmodels.
    """
    model = FakeChakraTS()
    adapter = ChakraTSAdapter("yhatlabs/ChakraTS-OS-10M", model=model)

    adapter._load_model()

    assert adapter._model is model


# Tests FoundationModel and ForecasterFoundation with ChakraTSAdapter
# ==============================================================================
def test_FoundationModel_ChakraTS_predict_one_backend_call_when_heterogeneous_series():
    """
    Test that FoundationModel sends series of different lengths, with
    different exog columns or none, to ChakraTS in a single backend call,
    without padding them, and that each forecast is assigned to its series.
    The fake adds the last value of each series to each level.
    """
    model = FakeChakraTS()
    idx = pd.date_range("2024-01-01", periods=5, freq="D")
    idx_future = pd.date_range("2024-01-06", periods=2, freq="D")
    series = {
        "s1": pd.Series([1.0, 2.0, 3.0, 4.0, 5.0], index=idx),
        "s2": pd.Series([8.0, 9.0, 10.0], index=idx[2:]),
        "s3": pd.Series([11.0, 12.0, 13.0, 14.0, 15.0], index=idx),
    }
    exog_all = pd.DataFrame(
        {"a": np.arange(7.0), "b": np.arange(10.0, 17.0)},
        index=idx.append(idx_future),
    )
    columns = {"s1": ["a"], "s2": ["a", "b"]}

    forecaster = FoundationModel("yhatlabs/ChakraTS-OS-10M", model=model)
    forecaster.fit(
        series = series,
        exog   = {**{k: exog_all.loc[idx, v] for k, v in columns.items()}, "s3": None},
    )
    predictions = forecaster.predict(
        steps     = 2,
        exog      = {
            **{k: exog_all.loc[idx_future, v] for k, v in columns.items()},
            "s3": None,
        },
        quantiles = [0.9, 0.1],
    )

    assert len(model.calls) == 1
    call = model.calls[0]
    assert [len(target) for target in call["data"]] == [5, 3, 5]
    np.testing.assert_array_equal(call["known"][0]["a"], [0, 1, 2, 3, 4, 5, 6])
    np.testing.assert_array_equal(call["known"][1]["a"], [2, 3, 4, 5, 6])
    np.testing.assert_array_equal(call["known"][1]["b"], [12, 13, 14, 15, 16])
    assert call["known"][2] is None
    expected = pd.DataFrame(
        {
            "level": ["s1", "s2", "s3", "s1", "s2", "s3"],
            "q_0.9": [5.9, 10.9, 15.9, 5.9, 10.9, 15.9],
            "q_0.1": [5.1, 10.1, 15.1, 5.1, 10.1, 15.1],
        },
        index=pd.DatetimeIndex(
            ["2024-01-06", "2024-01-06", "2024-01-06",
             "2024-01-07", "2024-01-07", "2024-01-07"]
        ),
    )
    pd.testing.assert_frame_equal(predictions, expected)


@pytest.mark.parametrize(
    "interval",
    [[0.05, 0.95], 0.9],
    ids=lambda x: f"interval={x}",
)
def test_ForecasterFoundation_ChakraTS_predict_interval_and_quantiles_output(
    interval
):
    """
    Test that ForecasterFoundation maps the median and the bounds of an
    interval (also from a float coverage) to the right quantiles of ChakraTS,
    and keeps the requested order in predict_quantiles. The model passed in
    `model` is shared with the clone of the estimator made by the forecaster.
    """
    y = pd.Series(
        [1.0, 2.0, 3.0, 4.0],
        index=pd.date_range("2024-01-01", periods=4, freq="D"),
        name="y",
    )
    forecaster = ForecasterFoundation(
        estimator=FoundationModel("yhatlabs/ChakraTS-OS-10M", model=FakeChakraTS())
    )
    forecaster.fit(series=y)

    intervals = forecaster.predict_interval(steps=2, interval=interval)
    quantiles = forecaster.predict_quantiles(steps=2, quantiles=[0.9, 0.5, 0.1])

    np.testing.assert_array_almost_equal(
        intervals[["pred", "lower_bound", "upper_bound"]].to_numpy(),
        [[4.5, 4.05, 4.95], [4.5, 4.05, 4.95]],
    )
    assert list(quantiles.columns) == ["level", "q_0.9", "q_0.5", "q_0.1"]
    np.testing.assert_array_almost_equal(
        quantiles[["q_0.9", "q_0.5", "q_0.1"]].to_numpy(),
        [[4.9, 4.5, 4.1], [4.9, 4.5, 4.1]],
    )


# Tests ChakraTSAdapter with the yhatmodels backend
# ==============================================================================
def test_ChakraTSAdapter_predict_same_forecast_alone_and_with_other_series():
    """
    Test, with the real yhatmodels backend, that the forecast of a series does
    not depend on the other series of the call: predicted alone and together
    with series of other lengths, with other covariates (numeric) or none, and
    with NaN values, it is the same up to float32 rounding. Its own covariates
    are numeric and categorical. The model is a small one with random weights
    (`ChakraTS.from_config`), so nothing is downloaded.
    """
    yhatmodels = pytest.importorskip("yhatmodels")
    model = yhatmodels.ChakraTS.from_config(seed=0, device="cpu")
    adapter = ChakraTSAdapter("yhatlabs/ChakraTS-OS-10M", model=model)
    rng = np.random.default_rng(123)
    steps = 12

    def make_series(n):
        idx = pd.date_range("2024-01-01", periods=n, freq="h")
        values = 10 + 3 * np.sin(np.arange(n) * 2 * np.pi / 24) + rng.normal(0, 0.3, n)
        return pd.Series(values, index=idx)

    def future_index(series):
        return pd.date_range(
            series.index[-1] + pd.Timedelta(hours=1), periods=steps, freq="h"
        )

    target = make_series(200)
    target_exog = pd.DataFrame(
        {
            "temp": rng.normal(size=200),
            "day": pd.Categorical(
                np.where((np.arange(200) // 24) % 7 >= 5, "we", "wd")
            ),
        },
        index=target.index,
    )
    target_future = pd.DataFrame(
        {"temp": rng.normal(size=steps), "day": pd.Categorical(["wd"] * steps)},
        index=future_index(target),
    )
    short = make_series(80)
    short.iloc[10:20] = np.nan
    long = make_series(500)
    long_exog = pd.DataFrame({"x": rng.normal(size=500)}, index=long.index)
    long_future = pd.DataFrame(
        {"x": rng.normal(size=steps)}, index=future_index(long)
    )
    levels = [0.1, 0.5, 0.9]

    alone = adapter.predict(
        steps, {"t": target}, {"t": target_exog}, {"t": target_future}, levels
    )
    together = adapter.predict(
        steps,
        {"short": short, "t": target, "long": long},
        {"short": None, "t": target_exog, "long": long_exog},
        {"short": None, "t": target_future, "long": long_future},
        levels,
    )
    short_alone = adapter.predict(steps, {"short": short}, None, None, levels)

    np.testing.assert_allclose(together["t"], alone["t"], rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(
        together["short"], short_alone["short"], rtol=1e-5, atol=1e-5
    )


# Tests ChakraTSAdapter._load_model with the location of the weights in `model`
# ==============================================================================
@pytest.mark.parametrize("location", ["folder", "repository"], ids=lambda x: x)
def test_ChakraTSAdapter_load_model_loads_the_weights_from_the_location_passed_in_model(
    monkeypatch, tmp_path, location
):
    """
    Test that _load_model loads the weights from the local folder or the
    Hugging Face repository passed in `model` instead of `model_id`.
    """
    if location == "folder":
        weights = tmp_path / "weights"
        weights.mkdir()
        model = str(weights)
    else:
        model = "my-user/my-finetuned-model"

    fake_yhatmodels_module(monkeypatch)

    adapter = ChakraTSAdapter("yhatlabs/ChakraTS-OS-10M", model=model)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=LicenseWarning)
        adapter._load_model()

    assert FakeChakraTS.loaded_with["model"] == model
    assert isinstance(adapter._model, FakeChakraTS)
