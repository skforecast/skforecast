# Unit test skforecast.foundation._utils
# ==============================================================================
import re
import types
import pathlib
import importlib.metadata
import pytest
import warnings
import numpy as np
import pandas as pd

from skforecast.foundation._utils import (
    check_preprocess_series_foundation,
    get_exog_signature,
    group_series_by_exog_signature,
    align_context_exog,
    align_exog_dtypes,
    drop_past_only_exog,
    check_past_only_exog_names,
    _check_past_only_exog_type,
    _get_past_only_exog_names,
    _warn_if_non_commercial,
    _get_model_license,
    _MODEL_LICENSES,
    _validate_model_id_prefix,
    _validate_reserved_kwargs,
    _validate_supported_quantiles,
    _match_quantile_indices,
    _left_pad_context,
    _get_adapter_columns,
    _check_backend_version,
    _set_eval_mode,
    _looks_like_local_path,
    _is_local_path,
)
from skforecast.foundation._adapters import _ADAPTER_REGISTRY, TSICLAdapter
from skforecast.exceptions import (
    IgnoredArgumentWarning,
    InputTypeWarning,
    LicenseWarning,
    MissingValuesWarning,
)
from .fixtures_adapters import FakeTrainableModule


# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------

_index = pd.date_range("2020-01-01", periods=4, freq="ME")


def _make_long_df_datetime(cols=("value",)):
    """Build a long-format MultiIndex DataFrame with a DatetimeIndex second level."""
    dates = pd.date_range("2020-01-31", periods=3, freq="ME")
    idx = pd.MultiIndex.from_product([["s1", "s2"], dates])
    data = {col: np.arange(1, 7, dtype=float) for col in cols}
    return pd.DataFrame(data, index=idx)


def _make_long_df_non_datetime():
    """Build a long-format MultiIndex DataFrame with a non-DatetimeIndex second level."""
    idx = pd.MultiIndex.from_arrays([["s1", "s1", "s2", "s2"], [1, 2, 1, 2]])
    return pd.DataFrame({"value": [1.0, 2.0, 3.0, 4.0]}, index=idx)


# ===========================================================================
# check_preprocess_series_foundation
# ===========================================================================

def test_check_preprocess_series_foundation_named_series():
    """
    pd.Series with a name → dict with one entry keyed by the name.
    """
    s = pd.Series([1.0, 2.0, 3.0], index=_index[:3], name="sales")
    result, indexes = check_preprocess_series_foundation(s)
    assert list(result.keys()) == ["sales"]
    assert list(indexes.keys()) == ["sales"]
    pd.testing.assert_index_equal(indexes["sales"], s.index)


def test_check_preprocess_series_foundation_unnamed_series_returns_y():
    """
    pd.Series without a name → key defaults to 'y'.
    """
    s = pd.Series([1.0, 2.0], index=_index[:2], name=None)
    result, indexes = check_preprocess_series_foundation(s)
    assert list(result.keys()) == ["y"]
    assert list(indexes.keys()) == ["y"]


def test_check_preprocess_series_foundation_wide_dataframe():
    """
    Wide (flat-index) DataFrame → dict with one entry per column.
    """
    df = pd.DataFrame({"s1": [1.0, 2.0], "s2": [3.0, 4.0]}, index=_index[:2])
    result, indexes = check_preprocess_series_foundation(df)
    assert list(result.keys()) == ["s1", "s2"]
    assert list(indexes.keys()) == ["s1", "s2"]


def test_check_preprocess_series_foundation_dict():
    """
    dict[str, pd.Series] → validated and returned.
    """
    d = {
        "s1": pd.Series([1.0, 2.0], index=_index[:2], name="s1"),
        "s2": pd.Series([3.0, 4.0], index=_index[:2], name="s2"),
    }
    result, indexes = check_preprocess_series_foundation(d)
    assert list(result.keys()) == ["s1", "s2"]
    assert list(indexes.keys()) == ["s1", "s2"]


def test_check_preprocess_series_foundation_long_format_converts_to_dict():
    """
    A long-format MultiIndex DataFrame with a DatetimeIndex second level should
    be converted to a dict[str, pd.Series] and an InputTypeWarning should be
    issued.
    """
    df_long = _make_long_df_datetime()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        result, indexes = check_preprocess_series_foundation(df_long)
    assert isinstance(result, dict)
    assert set(result.keys()) == {"s1", "s2"}
    assert any(issubclass(warning.category, InputTypeWarning) for warning in w)


def test_check_preprocess_series_foundation_long_format_multicol_warns_IgnoredArgumentWarning():
    """
    A long-format MultiIndex DataFrame with multiple columns should warn that
    extra columns are ignored in addition to the InputTypeWarning.
    """
    df_long = _make_long_df_datetime(cols=("value", "extra"))
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        check_preprocess_series_foundation(df_long)
    warning_categories = [warning.category for warning in w]
    assert IgnoredArgumentWarning in warning_categories


def test_check_preprocess_series_foundation_long_format_non_datetime_second_level_raises_TypeError():
    """
    A long-format MultiIndex DataFrame where the second level is NOT a DatetimeIndex
    should raise TypeError.
    """
    df_bad = _make_long_df_non_datetime()
    err_msg = re.escape(
        "The second level of the MultiIndex in `series` must be a "
        "pandas DatetimeIndex with the same frequency for each series."
    )
    with pytest.raises(TypeError, match=err_msg):
        check_preprocess_series_foundation(df_bad)


@pytest.mark.parametrize(
    "series, error, match",
    [
        ([1.0, 2.0, 3.0], TypeError, "must be a pandas DataFrame or a dict"),
        (np.array([1.0, 2.0, 3.0]), TypeError, "must be a pandas DataFrame or a dict"),
        ({}, ValueError, "all series must have a Pandas RangeIndex or DatetimeIndex"),
        ({"s1": np.array([1.0, 2.0, 3.0])}, TypeError, "all series must be a named pandas Series"),
    ],
    ids=["list", "ndarray", "empty_dict", "dict_of_ndarray"],
)
def test_check_preprocess_series_foundation_invalid_input_raises(series, error, match):
    """
    Test that check_preprocess_series_foundation propagates the errors of
    check_preprocess_series for every non-Series input it forwards: TypeError
    for unsupported types (list, ndarray) and for dict values that are not
    named pandas Series, ValueError for an empty dict.
    """
    with pytest.raises(error, match=re.escape(match)):
        check_preprocess_series_foundation(series)


# ===========================================================================
# _get_model_license
# ===========================================================================

@pytest.mark.parametrize("prefix", list(_ADAPTER_REGISTRY), ids=str)
def test_get_model_license_every_registered_prefix_has_a_license(prefix):
    """
    Contract test: every model ID prefix in the adapter registry is covered
    by an entry of the license registry, with a license identifier without
    spaces, a link (or None, to use the model card of the weights
    repository), a flag that states whether it restricts commercial use and,
    only in that case, the name shown by LicenseWarning. A new adapter
    registered without its license fails here.
    """
    license_info = _get_model_license(prefix)

    assert license_info is not None
    license_name, license_url, restricted, warning_name = license_info
    assert isinstance(license_name, str) and license_name
    assert " " not in license_name
    assert license_url is None or license_url.startswith("https://")
    assert isinstance(restricted, bool)
    if restricted:
        assert isinstance(warning_name, str) and warning_name
    else:
        assert warning_name is None


def test_get_model_license_output_when_model_id_is_not_registered():
    """
    _get_model_license should return None for a model id that does not match
    any registered prefix.
    """
    assert _get_model_license("unknown/some-model") is None


# ===========================================================================
# _warn_if_non_commercial
# ===========================================================================

@pytest.mark.parametrize(
    "model_id",
    [
        "google/timesfm-3.0-pytorch",
        "Salesforce/moirai-2.0-R-small",
        "priorlabs/tabpfn-ts",
        "taharnbl/TS-ICL",
        "mistralai/Timestral-28M",
        "h2oai/timeh2o-v1",
        "yhatlabs/ChakraTS-OS-10M",
    ],
    ids=[
        "timesfm-3.0", "moirai", "tabpfn-ts", "tsicl", "timestral", "timeh2o",
        "chakrats",
    ],
)
def test_warn_if_non_commercial_warns_for_registered_prefixes(model_id):
    """
    _warn_if_non_commercial should raise a LicenseWarning naming the
    model_id and its license for every registered non-commercial prefix.
    """
    _, license_url, _, license_name = next(
        info for prefix, info in _MODEL_LICENSES.items()
        if model_id.startswith(prefix)
    )
    if license_url is None:
        license_url = f"https://huggingface.co/{model_id}"
    warn_msg = re.escape(
        f"The weights for '{model_id}' are released under {license_name}"
    )
    with pytest.warns(LicenseWarning, match=warn_msg) as record:
        _warn_if_non_commercial(model_id)
    assert license_url in str(record[0].message)


@pytest.mark.parametrize(
    "model_id",
    [
        "autogluon/chronos-2-small",
        "amazon/chronos-2",
        "amazon/chronos-3-tiny",
        "google/timesfm-2.5-200m-pytorch",
        "soda-inria/tabicl",
        "theforecastingcompany/t0-alpha",
        "Synthefy/Nori",
        "NX-AI/TiRex-2",
        "ContinuousIntelligence/ci-proto",
        "unknown/some-model",
    ],
    ids=["chronos-autogluon", "chronos-amazon", "chronos3", "timesfm-2.5", "tabicl", "t0", "nori", "tirex2", "ciproto", "unknown"],
)
def test_warn_if_non_commercial_no_warning_for_unmatched_prefixes(model_id):
    """
    _warn_if_non_commercial should be a no-op (no warning) for model ids
    whose registered license does not restrict commercial use, and for
    model ids that are not registered.
    """
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _warn_if_non_commercial(model_id)
    assert not any(issubclass(w.category, LicenseWarning) for w in caught)


def test_warn_if_non_commercial_uses_longest_prefix_match(monkeypatch):
    """
    _warn_if_non_commercial should resolve the most specific (longest)
    matching prefix when several registered prefixes share a root, so a more
    specific prefix is not shadowed by a shorter one. Two overlapping
    prefixes are injected into the registry to actually exercise the
    tie-break (the shipped registry has none that overlap).
    """
    monkeypatch.setitem(
        _MODEL_LICENSES, "vendor/model",
        ("short-license", "https://example.com/short", True, "Short License"),
    )
    monkeypatch.setitem(
        _MODEL_LICENSES, "vendor/model-pro",
        ("long-license", "https://example.com/long", True, "Long License"),
    )

    # A model_id matching both prefixes must resolve to the longer one.
    with pytest.warns(LicenseWarning, match=re.escape("Long License")):
        _warn_if_non_commercial("vendor/model-pro-v1")

    # A model_id matching only the shorter prefix resolves to it.
    with pytest.warns(LicenseWarning, match=re.escape("Short License")):
        _warn_if_non_commercial("vendor/model-basic")


def test_warn_if_non_commercial_matches_registered_and_skips_unregistered():
    """
    A registered non-commercial prefix (TimesFM 3.0) warns, while a prefix
    registered with a license without restrictions (TimesFM 2.5) does not.
    """
    with pytest.warns(LicenseWarning, match=re.escape("google/timesfm-3.0-pytorch")):
        _warn_if_non_commercial("google/timesfm-3.0-pytorch")

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _warn_if_non_commercial("google/timesfm-2.5-200m-pytorch")
    assert not any(issubclass(w.category, LicenseWarning) for w in caught)


def test_warn_if_non_commercial_suppressible_via_simplefilter():
    """
    The LicenseWarning issued by _warn_if_non_commercial should be
    suppressible through the standard warnings.simplefilter mechanism, the
    same one used by the `suppress_warnings` argument across skforecast.
    """
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("ignore", category=LicenseWarning)
        _warn_if_non_commercial("google/timesfm-3.0-pytorch")
    assert len(caught) == 0


# ===========================================================================
# _validate_model_id_prefix
# ===========================================================================

def test_validate_model_id_prefix_no_error_when_prefix_matches():
    """
    Test that _validate_model_id_prefix returns None for a model_id that
    starts with the expected prefix.
    """
    assert _validate_model_id_prefix(
        "google/timesfm-2.5-200m-pytorch", "google/timesfm-2.5", "TimesFM25Adapter"
    ) is None


@pytest.mark.parametrize(
    "model_id",
    ["google/timesfm-3.0-pytorch", "autogluon/chronos-2-small", None, 5],
    ids=["other_version", "other_family", "None", "int"],
)
def test_validate_model_id_prefix_ValueError_when_prefix_does_not_match(model_id):
    """
    Test that _validate_model_id_prefix raises ValueError naming the expected
    prefix and the adapter when model_id does not start with the prefix or is
    not a string.
    """
    err_msg = re.escape(
        f"`model_id` must start with 'google/timesfm-2.5' for TimesFM25Adapter. "
        f"Got {model_id!r}."
    )
    with pytest.raises(ValueError, match=err_msg):
        _validate_model_id_prefix(model_id, "google/timesfm-2.5", "TimesFM25Adapter")


# ===========================================================================
# _validate_reserved_kwargs
# ===========================================================================

@pytest.mark.parametrize(
    "kwargs",
    [{}, {"batch_size": 8, "Horizon": 5}],
    ids=["empty", "not_reserved"],
)
def test_validate_reserved_kwargs_no_error_when_no_reserved_keys(kwargs):
    """
    Test that _validate_reserved_kwargs returns None when the kwargs are empty
    or none of their keys is reserved.
    """
    assert _validate_reserved_kwargs(
        "predict_kwargs", kwargs, frozenset({"horizon", "contexts"}), "FakeAdapter"
    ) is None


@pytest.mark.parametrize(
    "name",
    ["predict_kwargs", "model_kwargs"],
    ids=lambda name: f"name: {name}",
)
def test_validate_reserved_kwargs_ValueError_when_reserved_keys(name):
    """
    Test that _validate_reserved_kwargs raises ValueError naming the parameter,
    the adapter and only the reserved keys, sorted alphabetically.
    """
    kwargs = {"horizon": 5, "batch_size": 8, "contexts": None}
    err_msg = re.escape(
        f"`{name}` cannot include ['contexts', 'horizon']. These arguments are "
        f"managed internally by FakeAdapter."
    )
    with pytest.raises(ValueError, match=err_msg):
        _validate_reserved_kwargs(
            name, kwargs, frozenset({"horizon", "contexts", "ts_ids"}), "FakeAdapter"
        )


# ===========================================================================
# _check_backend_version
# ===========================================================================

def _make_adapter_cls(backend_package):
    """Build a minimal adapter class that only declares `backend_package`."""
    return type("FakeAdapter", (), {"backend_package": backend_package})


@pytest.mark.parametrize(
    "backend_package, installed, required",
    [
        ("fakepkg[extra]>=2.0", "1.9.0", "fakepkg>=2.0"),
        ("fakepkg[extra]>=2.0", "1.9.0rc1", "fakepkg>=2.0"),
        ("fakepkg[extra]>=2.0", "1.9.0.post3", "fakepkg>=2.0"),
        ("fakepkg[extra]>=2.0", "1.9.0+cpu", "fakepkg>=2.0"),
        ("fakepkg>=0.6,<0.7", "0.7.0", "fakepkg<0.7,>=0.6"),
        ("fakepkg>=0.6,<0.7", "0.7.0rc1", "fakepkg<0.7,>=0.6"),
        ("fakepkg>=0.6,<0.7", "0.5", "fakepkg<0.7,>=0.6"),
    ],
    ids=lambda value: f"{value}",
)
def test_check_backend_version_ImportError_when_installed_version_does_not_satisfy_specifier(
    monkeypatch, backend_package, installed, required
):
    """
    Test that _check_backend_version raises an ImportError with the required
    specifier, the installed version and the quoted upgrade command when the
    installed version is below the minimum or above an upper bound. The
    version is read for the distribution name, without the extras.
    """
    requested = []

    def fake_version(name):
        requested.append(name)
        return installed

    monkeypatch.setattr(importlib.metadata, "version", fake_version)

    err_msg = re.escape(
        f"FakeAdapter requires `{required}`, but fakepkg {installed} is "
        f'installed. Upgrade with `pip install -U "{backend_package}"`.'
    )
    with pytest.raises(ImportError, match=err_msg):
        _check_backend_version(_make_adapter_cls(backend_package))
    assert requested == ["fakepkg"]


@pytest.mark.parametrize(
    "backend_package, installed",
    [
        ("fakepkg[extra]>=2.0", "2"),
        ("fakepkg[extra]>=2.0", "2.0.0"),
        ("fakepkg[extra]>=2.0", "2.1"),
        ("fakepkg[extra]>=2.0", "10.0"),
        ("fakepkg[extra]>=2.0", "2.0.0rc1"),
        ("fakepkg[extra]>=2.0", "2.0.0.dev1"),
        ("fakepkg[extra]>=2.0", "2.0.0.post1"),
        ("fakepkg[extra]>=2.0", "2.0.0+cpu"),
        ("fakepkg>=0.6,<0.7", "0.6.5"),
        ("fakepkg>=0.6,<0.7", "0.6.0rc1"),
    ],
    ids=lambda value: f"{value}",
)
def test_check_backend_version_no_error_when_installed_version_satisfies_specifier(
    monkeypatch, backend_package, installed
):
    """
    Test that _check_backend_version accepts every version that satisfies the
    specifier, and also the pre-releases, development releases, post-releases
    and local versions of an accepted release (they are compared by their
    release number), so a pre-release of the minimum is accepted.
    """
    monkeypatch.setattr(importlib.metadata, "version", lambda name: installed)

    assert _check_backend_version(_make_adapter_cls(backend_package)) is None


@pytest.mark.parametrize(
    "installed",
    [importlib.metadata.PackageNotFoundError("fakepkg"), None, KeyError("Version"),
     "not-a-version", "1.0.0-3-gabc123"],
    ids=["no metadata", "no version field", "no version field (KeyError)",
         "invalid", "not PEP 440"],
)
def test_check_backend_version_no_error_when_installed_version_cannot_be_read(
    monkeypatch, installed
):
    """
    Test that _check_backend_version skips the check, instead of rejecting a
    backend that was imported, when the installed version cannot be read (no
    package metadata, or metadata without a version, read as `None` or as a
    `KeyError`) or is not a valid PEP 440 version.
    """

    def fake_version(name):
        if isinstance(installed, Exception):
            raise installed
        return installed

    monkeypatch.setattr(importlib.metadata, "version", fake_version)

    assert _check_backend_version(_make_adapter_cls("fakepkg>=2.0")) is None


@pytest.mark.parametrize(
    "backend_package",
    ["chronos-forecasting", "tabicl[forecast]",
     "timestral @ git+https://github.com/mistralai/timestral.git"],
    ids=["no specifier", "extra without specifier", "URL"],
)
def test_check_backend_version_skipped_when_backend_package_has_no_specifier(
    monkeypatch, backend_package
):
    """
    Test that _check_backend_version does not read the installed version when
    `backend_package` declares no version specifier.
    """

    def fake_version(name):
        raise AssertionError("The installed version must not be read.")

    monkeypatch.setattr(importlib.metadata, "version", fake_version)

    assert _check_backend_version(_make_adapter_cls(backend_package)) is None


# ===========================================================================
# _validate_supported_quantiles
# ===========================================================================

@pytest.mark.parametrize(
    "quantiles, expected",
    [
        (None, None),
        ([0.1, 0.5], [0.1, 0.5]),
        ((0.9, 0.1), [0.9, 0.1]),
        ([0.1 + 1e-12], [0.1 + 1e-12]),
    ],
    ids=["None", "list", "tuple_to_list", "within_tolerance"],
)
def test_validate_supported_quantiles_output(quantiles, expected):
    """
    Test that _validate_supported_quantiles returns None for None, a list for
    any sequence, and accepts levels within the tolerance.
    """
    supported = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    result = _validate_supported_quantiles(quantiles, supported, "Moirai")
    assert result == expected
    assert result is None or isinstance(result, list)


@pytest.mark.parametrize(
    "bad_quantile",
    [0.15, 0.05, 1.1, -0.1],
    ids=lambda x: f"q={x}"
)
def test_validate_supported_quantiles_ValueError_when_level_not_supported(bad_quantile):
    """
    Test that _validate_supported_quantiles raises ValueError naming the
    backend, the supported levels and the offending level.
    """
    supported = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    err_msg = re.escape(
        f"Moirai only supports quantile levels {supported}. Got {bad_quantile!r}. "
        f"Quantile interpolation is not supported."
    )
    with pytest.raises(ValueError, match=err_msg):
        _validate_supported_quantiles([0.5, bad_quantile], supported, "Moirai")


# ===========================================================================
# _match_quantile_indices
# ===========================================================================

@pytest.mark.parametrize(
    "quantiles, expected",
    [
        ([0.5], [2]),
        ([0.9, 0.1, 0.5], [4, 0, 2]),
        ([0.1 + 1e-9, 0.9 - 1e-9], [0, 4]),
    ],
    ids=["single", "requested_order", "within_tolerance"],
)
def test_match_quantile_indices_output(quantiles, expected):
    """
    Test that _match_quantile_indices returns the column of each requested
    level in the quantile grid, in the requested order, also for levels that
    differ from the grid by less than the tolerance.
    """
    quantile_grid = [0.1, 0.25, 0.5, 0.75, 0.9]
    assert _match_quantile_indices(quantile_grid, quantiles) == expected


def test_match_quantile_indices_ValueError_when_quantile_missing():
    """
    Test that _match_quantile_indices raises ValueError naming the level, the
    grid and the tolerance when a requested level is not in the grid.
    """
    quantile_grid = [0.1, 0.5, 0.9]
    err_msg = re.escape(
        "Quantile 0.2 not found in the model's quantile grid [0.1, 0.5, 0.9] "
        "(tolerance 1e-06)."
    )
    with pytest.raises(ValueError, match=err_msg):
        _match_quantile_indices(quantile_grid, [0.5, 0.2])


# ===========================================================================
# get_exog_signature
# ===========================================================================

@pytest.mark.parametrize(
    "context_exog, exog, expected",
    [
        (None, None, ((), ())),
        (pd.DataFrame({"b": [0.0], "a": [0.0]}), None, (("a", "b"), ())),
        (pd.DataFrame({"b": [0.0], "a": [0.0]}), pd.DataFrame({"b": [1.0]}), (("a",), ("b",))),
        (pd.Series([0.0], name="f"), pd.Series([1.0], name="f"), ((), ("f",))),
        (None, pd.DataFrame({"b": [1.0]}), ((), ("b",))),
    ],
    ids=["no_exog", "past_only", "mixed", "series_blocks", "future_without_history"],
)
def test_get_exog_signature_output(context_exog, exog, expected):
    """
    Test that get_exog_signature returns sorted (past_only_cols, fut_cols)
    tuples for one series, treating pandas Series blocks by name and never
    raising for a future column without history.
    """
    assert get_exog_signature(context_exog, exog) == expected


# ===========================================================================
# group_series_by_exog_signature
# ===========================================================================

def test_group_series_by_exog_signature_output():
    """
    Test that series are grouped by their (past-only, future) exog columns,
    that groups keep the first-seen order and input order within a group,
    and that missing keys, None values and None dicts mean no exog.
    """
    p = np.arange(3, dtype=float)
    context_exog = {
        "full":  pd.DataFrame({"p": p, "k": p}),
        "none":  None,
        "past":  pd.DataFrame({"p": p}),
        "full2": pd.DataFrame({"k": p, "p": p}),
    }
    exog = {
        "full":  pd.DataFrame({"k": p}),
        "past":  None,
        "full2": pd.DataFrame({"k": p}),
    }
    series_names_in = ["full", "none", "past", "full2", "missing"]

    results = group_series_by_exog_signature(series_names_in, context_exog, exog)
    assert results == [["full", "full2"], ["none", "missing"], ["past"]]

    results = group_series_by_exog_signature(series_names_in, None, None)
    assert results == [series_names_in]


# ===========================================================================
# align_context_exog
# ===========================================================================

def test_align_context_exog_output():
    """
    Test that align_context_exog reindexes each series' historical exog to
    the index of its context: aligned exog is returned unchanged, extra rows
    are dropped, a Series is coerced to a DataFrame, missing keys or None
    values stay None, and only the requested series are returned.
    """
    ctx_idx = pd.date_range("2020-01-31", periods=4, freq="ME")
    long_idx = pd.date_range("2019-11-30", periods=8, freq="ME")
    context = {
        "s1": pd.Series(np.arange(4, dtype=float), index=ctx_idx),
        "s2": pd.Series(np.arange(4, dtype=float), index=ctx_idx),
        "s3": pd.Series(np.arange(4, dtype=float), index=ctx_idx),
        "s4": pd.Series(np.arange(4, dtype=float), index=ctx_idx),
        "s5": pd.Series(np.arange(4, dtype=float), index=ctx_idx),
    }
    context_exog = {
        "s1": pd.DataFrame({"a": np.arange(4, dtype=float)}, index=ctx_idx),
        "s2": pd.DataFrame({"a": np.arange(8, dtype=float)}, index=long_idx),
        "s3": pd.Series(np.arange(4, dtype=float), index=ctx_idx, name="a"),
        "s4": None,
    }

    results = align_context_exog(context, context_exog, ["s1", "s2", "s3", "s4", "s5"])

    expected_s2 = pd.DataFrame({"a": np.arange(2, 6, dtype=float)}, index=ctx_idx)
    assert list(results.keys()) == ["s1", "s2", "s3", "s4", "s5"]
    pd.testing.assert_frame_equal(results["s1"], context_exog["s1"])
    pd.testing.assert_frame_equal(results["s2"], expected_s2)
    pd.testing.assert_frame_equal(results["s3"], context_exog["s3"].to_frame())
    assert results["s4"] is None
    assert results["s5"] is None


def test_align_context_exog_MissingValuesWarning_when_exog_shorter_than_context():
    """
    Test that context timestamps missing from the historical exog are added
    as NaN rows and reported once with a MissingValuesWarning naming the
    affected series.
    """
    ctx_idx = pd.date_range("2020-01-31", periods=4, freq="ME")
    context = {
        "s1": pd.Series(np.arange(4, dtype=float), index=ctx_idx),
        "s2": pd.Series(np.arange(4, dtype=float), index=ctx_idx),
    }
    context_exog = {
        "s1": pd.DataFrame({"a": np.arange(2, dtype=float)}, index=ctx_idx[:2]),
        "s2": pd.DataFrame({"a": np.arange(3, dtype=float)}, index=ctx_idx[1:]),
    }

    warn_msg = re.escape(
        "`context_exog` for series ['s1', 's2'] has been reindexed to match "
        "the index of `context`. Missing timestamps were filled with NaN."
    )
    with pytest.warns(MissingValuesWarning, match=warn_msg):
        results = align_context_exog(context, context_exog, ["s1", "s2"])

    expected_s1 = pd.DataFrame({"a": [0.0, 1.0, np.nan, np.nan]}, index=ctx_idx)
    expected_s2 = pd.DataFrame({"a": [np.nan, 0.0, 1.0, 2.0]}, index=ctx_idx)
    pd.testing.assert_frame_equal(results["s1"], expected_s1)
    pd.testing.assert_frame_equal(results["s2"], expected_s2)


# ===========================================================================
# drop_past_only_exog
# ===========================================================================

def test_drop_past_only_exog_output():
    """
    Test that drop_past_only_exog keeps, per series, only the historical
    columns that are also in the future exog (in their original order,
    whatever the order in the future exog and also when it is a pandas
    Series), returns None when no column is left (no future exog, a None
    value, a missing key or `exog=None`), returns the same object when
    nothing is removed, and does not modify its inputs.
    """
    p = np.arange(3, dtype=float)
    context_exog = {
        "mixed":   pd.DataFrame({"p": p, "k": p * 2, "j": p * 3}),
        "all":     pd.DataFrame({"k": p, "j": p}),
        "series":  pd.DataFrame({"p": p, "k": p}),
        "past":    pd.DataFrame({"p": p}),
        "missing": pd.DataFrame({"p": p}),
        "none":    None,
    }
    exog = {
        "mixed":  pd.DataFrame({"j": p, "k": p}),
        "all":    pd.DataFrame({"j": p, "k": p}),
        "series": pd.Series(p, name="k"),
        "past":   None,
        "none":   None,
    }
    series_names_in = ["mixed", "all", "series", "past", "missing", "none"]
    columns_before = {
        k: list(v.columns) for k, v in context_exog.items() if v is not None
    }

    results = drop_past_only_exog(context_exog, exog, series_names_in)

    assert list(results.keys()) == series_names_in
    pd.testing.assert_frame_equal(
        results["mixed"], context_exog["mixed"][["k", "j"]]
    )
    assert results["all"] is context_exog["all"]
    pd.testing.assert_frame_equal(results["series"], context_exog["series"][["k"]])
    assert results["past"] is None
    assert results["missing"] is None
    assert results["none"] is None
    assert columns_before == {
        k: list(v.columns) for k, v in context_exog.items() if v is not None
    }

    results = drop_past_only_exog(context_exog, None, ["mixed", "none"])
    assert results == {"mixed": None, "none": None}


# ===========================================================================
# align_exog_dtypes
# ===========================================================================

def test_align_exog_dtypes_output_when_object_columns_hold_booleans():
    """
    Test that align_exog_dtypes casts to float64 the object columns that
    hold only booleans and missing values (NaN, None or pd.NA), in the
    historical and in the future exog, and the same column of the other
    part of the series when it is boolean. It keeps the other columns and
    the frames without such columns (the same objects are returned), and
    does not modify its inputs.
    """
    k = np.arange(3, dtype=float)
    context_exog = {
        "history": pd.DataFrame(
            {"k": k, "flag": pd.Series([True, np.nan, False], dtype=object)}
        ),
        "future": pd.DataFrame({"flag": [True, False, True], "k": k}),
        "both": pd.DataFrame({"flag": pd.Series([None, True, pd.NA], dtype=object)}),
        "numeric": pd.DataFrame({"flag": [True, False, True], "k": k}),
        "none": None,
    }
    exog = {
        "history": pd.DataFrame({"k": k[:2], "flag": [True, False]}),
        "future": pd.DataFrame(
            {"flag": pd.Series([np.nan, False], dtype=object), "k": k[:2]}
        ),
        "both": pd.DataFrame({"flag": pd.Series([False, None], dtype=object)}),
        "numeric": pd.DataFrame({"flag": [True, False], "k": k[:2]}),
        "none": None,
    }
    series_names_in = ["history", "future", "both", "numeric", "none"]
    dtypes_before = {
        name: [frame.dtypes.tolist() for frame in (context_exog[name], exog[name])]
        for name in series_names_in[:-1]
    }

    results_context_exog, results_exog = align_exog_dtypes(
        context_exog, exog, series_names_in
    )

    assert list(results_context_exog.keys()) == series_names_in
    assert list(results_exog.keys()) == series_names_in
    pd.testing.assert_frame_equal(
        results_context_exog["history"],
        pd.DataFrame({"k": k, "flag": [1.0, np.nan, 0.0]}),
    )
    pd.testing.assert_frame_equal(
        results_exog["history"], pd.DataFrame({"k": k[:2], "flag": [1.0, 0.0]})
    )
    pd.testing.assert_frame_equal(
        results_context_exog["future"], pd.DataFrame({"flag": [1.0, 0.0, 1.0], "k": k})
    )
    pd.testing.assert_frame_equal(
        results_exog["future"], pd.DataFrame({"flag": [np.nan, 0.0], "k": k[:2]})
    )
    pd.testing.assert_frame_equal(
        results_context_exog["both"], pd.DataFrame({"flag": [np.nan, 1.0, np.nan]})
    )
    pd.testing.assert_frame_equal(
        results_exog["both"], pd.DataFrame({"flag": [0.0, np.nan]})
    )
    assert results_context_exog["numeric"] is context_exog["numeric"]
    assert results_exog["numeric"] is exog["numeric"]
    assert results_context_exog["none"] is None
    assert results_exog["none"] is None
    assert dtypes_before == {
        name: [frame.dtypes.tolist() for frame in (context_exog[name], exog[name])]
        for name in series_names_in[:-1]
    }


def test_align_exog_dtypes_output_when_object_columns_are_not_cast():
    """
    Test that align_exog_dtypes returns its inputs, the same objects, when
    the object columns hold text, booleans mixed with text or numbers, when
    there is no object column, and when a part is None.
    """
    context_exog = {
        "text": pd.DataFrame({"t": pd.Series(["a", np.nan, "b"], dtype=object)}),
        "mixed": pd.DataFrame({"t": pd.Series([True, "a", False], dtype=object)}),
        "numbers": pd.DataFrame({"t": pd.Series([1, 2.5, np.nan], dtype=object)}),
        "category": pd.DataFrame({"t": pd.Categorical(["a", "b", "a"])}),
        "past": pd.DataFrame({"k": [1.0, 2.0, 3.0]}),
    }
    exog = {
        "text": pd.DataFrame({"t": pd.Series(["a", "b"], dtype=object)}),
        "mixed": pd.DataFrame({"t": pd.Series([True, False], dtype=bool)}),
        "numbers": pd.DataFrame({"t": [1.0, 2.0]}),
        "category": pd.DataFrame({"t": pd.Categorical(["a", "b"])}),
        "past": None,
    }
    series_names_in = list(context_exog.keys())

    results_context_exog, results_exog = align_exog_dtypes(
        context_exog, exog, series_names_in
    )

    assert results_context_exog is context_exog
    assert results_exog is exog

    results_context_exog, results_exog = align_exog_dtypes(
        None, {"past": None}, ["past"]
    )

    assert results_context_exog is None
    assert results_exog == {"past": None}


@pytest.mark.parametrize(
    "other_column, expected_dtype",
    [
        (None, object),
        (pd.Series([True, False], dtype=bool), np.float64),
        (pd.Series([1.0, 2.0]), np.float64),
        (pd.Series([np.nan, True], dtype=object), np.float64),
        (pd.Series([np.nan, np.nan], dtype=object), object),
        (pd.Series(["a", "b"], dtype=object), object),
        (pd.Series(["a", "b"], dtype="string"), object),
        (pd.Series(["a", "b"], dtype="category"), object),
    ],
    ids=[
        "absent", "bool", "float", "object_bool", "object_empty", "object_text",
        "string", "category",
    ],
)
@pytest.mark.parametrize("empty_part", ["history", "future"])
def test_align_exog_dtypes_output_when_object_column_has_only_missing_values(
    empty_part, other_column, expected_dtype
):
    """
    Test that an object column with only missing values is cast to float64
    only if the same column in the other part of the series (history or
    future) is numeric or boolean. Otherwise it is left as it is, since it
    may be a text column without values in that series.
    """
    empty = pd.DataFrame(
        {"k": [1.0, 2.0], "flag": pd.Series([np.nan, None], dtype=object)}
    )
    other = pd.DataFrame({"k": [3.0, 4.0]})
    if other_column is not None:
        other["flag"] = other_column
    if empty_part == "history":
        context_exog, exog = {"s1": empty}, {"s1": other}
    else:
        context_exog, exog = {"s1": other}, {"s1": empty}

    results = align_exog_dtypes(context_exog, exog, ["s1"])

    result = results[0 if empty_part == "history" else 1]["s1"]
    assert result["flag"].dtype == expected_dtype
    assert result["flag"].isna().all()
    assert empty["flag"].dtype == object


@pytest.mark.parametrize("past_only", [True, False], ids=["past_only", "known"])
def test_align_exog_dtypes_text_column_without_values_in_one_series(past_only):
    """
    Test that a text column with only missing values in one series is not
    cast, so that it keeps the dtype it has in the other series (adapters
    decide whether a column is categorical from a single series).
    """
    context_exog = {
        "s1": pd.DataFrame({"t": pd.Series([np.nan, np.nan, np.nan], dtype=object)}),
        "s2": pd.DataFrame({"t": pd.Series(["a", "b", "a"], dtype=object)}),
    }
    exog = {
        "s1": pd.DataFrame({"t": pd.Series([np.nan, np.nan], dtype=object)}),
        "s2": pd.DataFrame({"t": pd.Series(["a", "b"], dtype=object)}),
    }
    if past_only:
        exog = {"s1": None, "s2": None}

    results_context_exog, results_exog = align_exog_dtypes(
        context_exog, exog, ["s1", "s2"], check_dtypes=True
    )

    assert results_context_exog is context_exog
    assert results_exog is exog


@pytest.mark.parametrize(
    "historical, future, dtypes",
    [
        (
            pd.Series(["a", "b", "a"], dtype=object),
            pd.Series([1.0, 2.0]),
            "('object', 'float64')",
        ),
        (
            pd.Series([1, 2, 3]),
            pd.Series(["a", "b"], dtype=object),
            "('int64', 'object')",
        ),
        (
            pd.Series([True, False, True]),
            pd.Series(["a", "b"], dtype="category"),
            "('bool', 'category')",
        ),
        (
            pd.Series([1.0, 2.0, 3.0]),
            pd.Series(["a", "b"], dtype="string"),
            "('float64', 'string')",
        ),
        (
            pd.Series([1, 2, 1], dtype="category"),
            pd.Series(["a", "b"], dtype=object),
            "('category', 'object')",
        ),
        (
            pd.Series([True, "a", False], dtype=object),
            pd.Series([np.nan, True], dtype=object),
            "('object', 'float64')",
        ),
    ],
    ids=[
        "text_numeric", "numeric_text", "bool_category", "numeric_string",
        "numeric_category_text", "mixed_object_bool",
    ],
)
def test_align_exog_dtypes_ValueError_when_column_numeric_in_only_one_part(
    historical, future, dtypes
):
    """
    Test that align_exog_dtypes with check_dtypes=True raises a ValueError
    when a column is numeric (or boolean) in only one of the historical and
    the future exog of a series, after the cast of the object columns with
    booleans, and that nothing is raised with check_dtypes=False.
    """
    context_exog = {
        "s1": pd.DataFrame({"k": [1.0, 2.0, 3.0], "t": historical}),
        "s2": pd.DataFrame({"k": [1.0, 2.0, 3.0]}),
    }
    exog = {
        "s1": pd.DataFrame({"t": future, "k": [4.0, 5.0]}),
        "s2": pd.DataFrame({"k": [4.0, 5.0]}),
    }

    err_msg = re.escape(
        f"`exog` columns must be numeric (or boolean) both in the historical "
        f"exog and in the future `exog` of a series, or in neither. Columns "
        f"with (historical dtype, future dtype) per series: "
        f"{{'s1': {{'t': {dtypes}}}}}."
    )
    with pytest.raises(ValueError, match=err_msg):
        align_exog_dtypes(context_exog, exog, ["s1", "s2"], check_dtypes=True)

    align_exog_dtypes(context_exog, exog, ["s1", "s2"])


def test_align_exog_dtypes_ValueError_lists_first_series_with_dtype_mismatch():
    """
    Test that the ValueError of align_exog_dtypes lists the columns of the
    first 5 series, sorted by name, and the number of the remaining series.
    """
    series_names_in = [f"s{i}" for i in range(7)]
    context_exog = {
        name: pd.DataFrame({"b": ["x", "y"], "a": [1.0, 2.0], "k": [1.0, 2.0]})
        for name in series_names_in
    }
    exog = {
        name: pd.DataFrame({"b": [1.0], "a": ["x"], "k": [3.0]}).astype({"a": object})
        for name in series_names_in
    }
    for frame in context_exog.values():
        frame["b"] = frame["b"].astype(object)

    mismatch = "{'a': ('float64', 'object'), 'b': ('object', 'float64')}"
    err_msg = re.escape(
        "Columns with (historical dtype, future dtype) per series: {"
        + ", ".join(f"'s{i}': {mismatch}" for i in range(5))
        + "} and 2 more."
    )
    with pytest.raises(ValueError, match=err_msg):
        align_exog_dtypes(context_exog, exog, series_names_in, check_dtypes=True)


def test_align_exog_dtypes_no_error_when_columns_have_compatible_dtypes():
    """
    Test that align_exog_dtypes with check_dtypes=True does not raise when
    the columns of the historical and the future exog of a series are both
    numeric (bool, integer, float, nullable dtypes, a category with numeric
    categories, or an object column with booleans, which is cast) or both
    non-numeric (text, category), nor for the columns that are in only one
    of the two parts.
    """
    context_exog = {
        "numeric": pd.DataFrame(
            {
                "bool_int": [True, False, True],
                "nullable_float": pd.array([1, pd.NA, 3], dtype="Int64"),
                "nullable_bool": pd.array([True, pd.NA, False], dtype="boolean"),
                "category_int": pd.Categorical([1, 2, 1]),
                "object_bool": pd.Series([True, np.nan, False], dtype=object),
                "empty": pd.Series([np.nan, np.nan, np.nan], dtype=object),
            }
        ),
        "text": pd.DataFrame(
            {
                "object_category": pd.Series(["a", "b", "a"], dtype=object),
                "string_object": pd.array(["a", "b", "a"], dtype="string"),
                "empty": pd.Series([np.nan, np.nan, np.nan], dtype=object),
                "past_only": pd.Series(["a", "b", "a"], dtype=object),
            }
        ),
        "past": pd.DataFrame({"t": pd.Series(["a", "b", "a"], dtype=object)}),
        "future": None,
    }
    exog = {
        "numeric": pd.DataFrame(
            {
                "bool_int": [1, 0],
                "nullable_float": [1.5, 2.5],
                "nullable_bool": [True, False],
                "category_int": [1, 2],
                "object_bool": [True, False],
                "empty": [1.0, 2.0],
            }
        ),
        "text": pd.DataFrame(
            {
                "object_category": pd.Categorical(["a", "b"]),
                "string_object": pd.Series(["a", "b"], dtype=object),
                "empty": pd.Series(["a", "b"], dtype=object),
            }
        ),
        "past": None,
        "future": pd.DataFrame({"t": [1.0, 2.0]}),
    }
    series_names_in = ["numeric", "text", "past", "future"]

    results_context_exog, results_exog = align_exog_dtypes(
        context_exog, exog, series_names_in, check_dtypes=True
    )

    assert results_context_exog["numeric"].dtypes.astype(str).to_dict() == {
        "bool_int": "bool",
        "nullable_float": "Int64",
        "nullable_bool": "boolean",
        "category_int": "category",
        "object_bool": "float64",
        "empty": "float64",
    }
    assert results_exog["numeric"].dtypes.astype(str).to_dict() == {
        "bool_int": "int64",
        "nullable_float": "float64",
        "nullable_bool": "bool",
        "category_int": "int64",
        "object_bool": "float64",
        "empty": "float64",
    }
    assert results_context_exog["text"] is context_exog["text"]
    assert results_exog["text"] is exog["text"]
    assert results_exog["future"] is exog["future"]


# ===========================================================================
# _left_pad_context
# ===========================================================================

def test_left_pad_context_output():
    """
    Test that _left_pad_context left-pads every series and its historical
    exog with NaN to the length of the longest series, on a common positional
    RangeIndex, whatever the end date, frequency or time zone of each series:
    two daily series in America/Santiago on both sides of the daylight saving
    change at midnight of 2024-09-08 and a DatetimeIndex without `freq`. A
    padded int64 series becomes float64, a float32 one and a nullable Float64
    one keep their dtype, and every series keeps its name. Boolean columns
    become float in every series, NumPy integer columns only in the padded
    series, the nullable Int64 and the other columns keep their dtype, a
    series without exog (None or missing key) stays None, and the inputs are
    not modified.
    """
    idx_a = pd.date_range("2024-09-02", periods=6, freq="D", tz="America/Santiago")
    idx_b = pd.date_range("2024-09-09", periods=3, freq="D", tz="America/Santiago")
    idx_c = pd.DatetimeIndex(["2024-01-01", "2024-01-03", "2024-01-04", "2024-01-08"])
    idx_d = pd.date_range("2024-03-01", periods=2, freq="h")
    context = {
        "a": pd.Series(np.arange(1.0, 7.0), index=idx_a, name="a"),
        "b": pd.Series([10, 11, 12], index=idx_b, name="b", dtype="int64"),
        "c": pd.Series(
            [20.0, 21.0, 22.0, 23.0], index=idx_c, name="series_c", dtype="float32"
        ),
        "d": pd.Series([30.0, None], index=idx_d, name="d", dtype="Float64"),
    }

    def make_exog(index, offset):
        n = len(index)
        return pd.DataFrame(
            {
                "flag": [True, False] * (n // 2) + [True] * (n % 2),
                "int": np.arange(offset, offset + n, dtype="int64"),
                "nullable_int": pd.array(np.arange(n), dtype="Int64"),
                "cat": pd.Categorical(["x", "y", "x", "y", "x", "y"][:n], categories=["x", "y"]),
                "text": np.array(["p", "q", "r", "s", "t", "u"][:n], dtype=object),
            },
            index=index,
        )

    context_exog = {"a": make_exog(idx_a, 0), "b": make_exog(idx_b, 100), "c": None}
    context_copy = {k: v.copy() for k, v in context.items()}
    context_exog_copy = {k: (v.copy() if v is not None else None) for k, v in context_exog.items()}

    padded_context, padded_exog = _left_pad_context(context, context_exog)

    index = pd.RangeIndex(6)
    expected_context = {
        "a": pd.Series(np.arange(1.0, 7.0), index=index, name="a"),
        "b": pd.Series([np.nan, np.nan, np.nan, 10.0, 11.0, 12.0], index=index, name="b"),
        "c": pd.Series(
            [np.nan, np.nan, 20.0, 21.0, 22.0, 23.0],
            index=index, name="series_c", dtype="float32",
        ),
        "d": pd.Series(
            pd.array([None, None, None, None, 30.0, None], dtype="Float64"),
            index=index, name="d",
        ),
    }
    expected_exog_a = pd.DataFrame(
        {
            "flag": [1.0, 0.0, 1.0, 0.0, 1.0, 0.0],
            "int": np.arange(6, dtype="int64"),
            "nullable_int": pd.array(np.arange(6), dtype="Int64"),
            "cat": pd.Categorical(["x", "y", "x", "y", "x", "y"], categories=["x", "y"]),
            "text": np.array(["p", "q", "r", "s", "t", "u"], dtype=object),
        },
        index=index,
    )
    expected_exog_b = pd.DataFrame(
        {
            "flag": [np.nan, np.nan, np.nan, 1.0, 0.0, 1.0],
            "int": [np.nan, np.nan, np.nan, 100.0, 101.0, 102.0],
            "nullable_int": pd.array([None, None, None, 0, 1, 2], dtype="Int64"),
            "cat": pd.Categorical([np.nan, np.nan, np.nan, "x", "y", "x"], categories=["x", "y"]),
            "text": np.array([np.nan, np.nan, np.nan, "p", "q", "r"], dtype=object),
        },
        index=index,
    )

    assert list(padded_context.keys()) == ["a", "b", "c", "d"]
    for series_name, expected in expected_context.items():
        pd.testing.assert_series_equal(padded_context[series_name], expected)
    assert list(padded_exog.keys()) == ["a", "b", "c", "d"]
    pd.testing.assert_frame_equal(padded_exog["a"], expected_exog_a)
    pd.testing.assert_frame_equal(padded_exog["b"], expected_exog_b)
    assert padded_exog["c"] is None
    assert padded_exog["d"] is None
    for series_name in context:
        pd.testing.assert_series_equal(context[series_name], context_copy[series_name])
    pd.testing.assert_frame_equal(context_exog["a"], context_exog_copy["a"])
    pd.testing.assert_frame_equal(context_exog["b"], context_exog_copy["b"])


def test_left_pad_context_output_when_equal_lengths_and_no_exog():
    """
    Test that, when every series already has the same length, _left_pad_context
    keeps the values unchanged, only replaces the index by a positional
    RangeIndex, and returns None as exog when `context_exog` is None.
    """
    idx_a = pd.date_range("2020-01-01", periods=3, freq="D")
    idx_b = pd.date_range("2021-06-01", periods=3, freq="h")
    context = {
        "a": pd.Series([1.0, 2.0, 3.0], index=idx_a, name="a"),
        "b": pd.Series([4.0, np.nan, 6.0], index=idx_b, name="b"),
    }

    padded_context, padded_exog = _left_pad_context(context, None)

    index = pd.RangeIndex(3)
    pd.testing.assert_series_equal(
        padded_context["a"], pd.Series([1.0, 2.0, 3.0], index=index, name="a")
    )
    pd.testing.assert_series_equal(
        padded_context["b"], pd.Series([4.0, np.nan, 6.0], index=index, name="b")
    )
    assert padded_exog is None


# ===========================================================================
# _get_adapter_columns
# ===========================================================================

@pytest.mark.parametrize(
    "quantiles, point_forecast_source, include_point, expected",
    [
        (None, "median_quantile", True, (None, 1, [0])),
        (None, "same_call", True, (None, 1, [0])),
        (None, "extra_call", True, (None, 1, [0])),
        ([0.9, 0.1], "median_quantile", False, ([0.9, 0.1], 2, [0, 1])),
        ([0.1, 0.9], "median_quantile", True, ([0.1, 0.5, 0.9], 3, [1, 0, 2])),
        ([0.9, 0.1], "median_quantile", True, ([0.9, 0.5, 0.1], 3, [1, 0, 2])),
        ([0.6, 0.9], "median_quantile", True, ([0.5, 0.6, 0.9], 3, [0, 1, 2])),
        ([0.1, 0.2], "median_quantile", True, ([0.1, 0.2, 0.5], 3, [2, 0, 1])),
        ([0.9, 0.5, 0.1], "median_quantile", True, ([0.9, 0.5, 0.1], 3, [1, 0, 1, 2])),
        ([0.5, 0.5], "median_quantile", True, ([0.5, 0.5], 2, [0, 0, 1])),
        ([0.1, 0.1, 0.9], "median_quantile", True, ([0.1, 0.1, 0.5, 0.9], 4, [2, 0, 1, 3])),
        ((0.1, 0.9), "median_quantile", True, ([0.1, 0.5, 0.9], 3, [1, 0, 2])),
        ([0.9, 0.1], "same_call", False, ([0.9, 0.1], 3, [1, 2])),
        ([0.9, 0.1], "same_call", True, ([0.9, 0.1], 3, [0, 1, 2])),
        ([0.9, 0.1], "extra_call", False, ([0.9, 0.1], 2, [0, 1])),
        ([0.9, 0.1], "extra_call", True, ([0.9, 0.1], 2, [0, 1])),
    ],
    ids=[
        "None_median_quantile",
        "None_same_call",
        "None_extra_call",
        "median_quantile_without_point",
        "median_quantile_0.5_inserted_between",
        "median_quantile_0.5_inserted_unsorted",
        "median_quantile_0.5_inserted_first",
        "median_quantile_0.5_inserted_last",
        "median_quantile_0.5_requested",
        "median_quantile_0.5_duplicated",
        "median_quantile_duplicated_level",
        "median_quantile_tuple",
        "same_call_without_point",
        "same_call_with_point",
        "extra_call_without_point",
        "extra_call_with_point",
    ],
)
def test_get_adapter_columns_output(
    quantiles, point_forecast_source, include_point, expected
):
    """
    Test that _get_adapter_columns returns the levels sent to the adapter,
    the number of columns it must return and the positions of the output
    columns: the point forecast first (the column of 0.5, added in its sorted
    position when missing, or the first column of a "same_call" adapter),
    then one per requested level, in the requested order, also with
    duplicated levels and a tuple. With "extra_call" the point forecast is
    not taken from this call.
    """
    results = _get_adapter_columns(
                  quantiles             = quantiles,
                  point_forecast_source = point_forecast_source,
                  include_point         = include_point,
              )

    assert results == expected


def test_get_adapter_columns_does_not_modify_quantiles():
    """
    Test that _get_adapter_columns returns a new list of levels and does not
    modify the requested ones when it adds 0.5.
    """
    quantiles = [0.1, 0.9]

    adapter_quantiles, _, _ = _get_adapter_columns(
                                  quantiles             = quantiles,
                                  point_forecast_source = "median_quantile",
                                  include_point         = True,
                              )

    assert quantiles == [0.1, 0.9]
    assert adapter_quantiles == [0.1, 0.5, 0.9]
    assert adapter_quantiles is not quantiles


@pytest.mark.parametrize(
    "quantiles, expected_quantiles",
    [
        ([0, 0.5, 1], [0.0, 0.5, 1.0]),
        ([np.int64(0), np.int64(1)], [0.0, 1.0]),
        ([np.float64(0.1), np.float64(0.9)], [0.1, 0.9]),
        ([np.float32(0.1), np.float32(0.9)], [0.1, 0.9]),
        ([np.float16(0.1), np.float16(0.9)], [0.1, 0.9]),
    ],
    ids=["int", "numpy_int64", "numpy_float64", "numpy_float32",
         "numpy_float16"],
)
@pytest.mark.parametrize(
    "point_forecast_source, include_point",
    [
        ("median_quantile", False),
        ("median_quantile", True),
        ("same_call", True),
        ("extra_call", True),
    ],
    ids=lambda x: str(x),
)
def test_get_adapter_columns_returns_levels_as_python_float(
    quantiles, expected_quantiles, point_forecast_source, include_point
):
    """
    Test that _get_adapter_columns sends the levels to the adapter as Python
    `float` (some backends reject any other type), a numpy scalar through its
    decimal value so that `numpy.float32(0.1)` is sent as `0.1` (adapters with
    a fixed set of levels reject `0.10000000149011612`), also when 0.5 is
    inserted.
    """
    adapter_quantiles, _, _ = _get_adapter_columns(
        quantiles             = quantiles,
        point_forecast_source = point_forecast_source,
        include_point         = include_point,
    )

    if (
        point_forecast_source == "median_quantile"
        and include_point
        and 0.5 not in expected_quantiles
    ):
        expected_quantiles = sorted(expected_quantiles + [0.5])

    assert adapter_quantiles == expected_quantiles
    assert all(type(q) is float for q in adapter_quantiles)


# Tests _check_past_only_exog_type, _get_past_only_exog_names
# ==============================================================================
@pytest.mark.parametrize(
    "past_only_exog, expected",
    [
        (None, []),
        ("comp", ["comp"]),
        ([], []),
        (["comp", "price", "comp"], ["comp", "price"]),
    ],
    ids=lambda value: f"{value}",
)
def test_get_past_only_exog_names_output(past_only_exog, expected):
    """
    Test that the valid forms of `past_only_exog` (None, a string, a list)
    pass the type check and are returned as a list of names, without
    duplicates and in their original order.
    """
    _check_past_only_exog_type(past_only_exog)

    assert _get_past_only_exog_names(past_only_exog) == expected


@pytest.mark.parametrize(
    "past_only_exog",
    [3, ["comp", None], ("comp",), {"comp": 1}, pd.Index(["comp"])],
    ids=lambda value: f"past_only_exog: {value}",
)
def test_check_past_only_exog_type_TypeError_when_not_str_list_or_None(past_only_exog):
    """
    Test that a value that is not a string, a list of strings or None raises
    TypeError.
    """
    err_msg = re.escape(
        f"`past_only_exog` must be a string, a list of strings or None. "
        f"Got {past_only_exog!r}."
    )
    with pytest.raises(TypeError, match=err_msg):
        _check_past_only_exog_type(past_only_exog)


# Tests check_past_only_exog_names
# ==============================================================================
_exog_names_df = pd.DataFrame({"feat_a": [1.0], "feat_b": [2.0]})
_exog_names_series = pd.Series([1.0], name="feat_c")


@pytest.mark.parametrize(
    "past_only_exog, exog",
    [
        (None, None),
        ([], None),
        ("feat_a", _exog_names_df),
        (["feat_b", "feat_a"], _exog_names_df),
        ("feat_c", _exog_names_series),
        (
            ["feat_a", "feat_c"],
            {"s1": _exog_names_df, "s2": _exog_names_series, "s3": None},
        ),
    ],
    ids=[
        "nothing_declared", "empty_list", "DataFrame", "DataFrame_any_order",
        "Series", "dict_one_name_per_series",
    ],
)
def test_check_past_only_exog_names_no_error_when_names_in_exog(past_only_exog, exog):
    """
    Test that no error is raised when nothing is declared, or when every
    declared name is a column of the exog of at least one series, for an exog
    shared by all series (DataFrame or Series) and for a dict per series.
    """
    check_past_only_exog_names(past_only_exog, exog)


@pytest.mark.parametrize(
    "past_only_exog, exog, unknown_names, available_names",
    [
        ("typo", _exog_names_df, ["typo"], ["feat_a", "feat_b"]),
        (
            ["feat_a", "typo", "other"],
            _exog_names_df,
            ["typo", "other"],
            ["feat_a", "feat_b"],
        ),
        ("feat_a", _exog_names_series, ["feat_a"], ["feat_c"]),
        ("feat_a", None, ["feat_a"], []),
        ("feat_a", {"s1": None, "s2": _exog_names_series}, ["feat_a"], ["feat_c"]),
    ],
    ids=["DataFrame", "several_names", "Series", "no_exog", "dict"],
)
def test_check_past_only_exog_names_ValueError_when_name_not_in_exog(
    past_only_exog, exog, unknown_names, available_names
):
    """
    Test that ValueError is raised, naming the unknown names in the order
    they were declared and the columns available, when a declared name is
    not a column of the exog of any series, also when there is no exog.
    """
    err_msg = re.escape(
        f"`past_only_exog` contains names that are not in the historical "
        f"exog of any series: {unknown_names}. Available exog columns: "
        f"{available_names}."
    )
    with pytest.raises(ValueError, match=err_msg):
        check_past_only_exog_names(past_only_exog, exog)


# Tests _set_eval_mode
# ==============================================================================
def test_set_eval_mode_calls_eval_on_the_object_and_its_model_in_training_mode():
    """
    Test that _set_eval_mode calls `eval` once on an object in training mode
    and on its `model` attribute (wrappers such as Chronos2Pipeline), and not
    on those already in evaluation mode.
    """
    module = FakeTrainableModule()
    _set_eval_mode(module)
    assert (module.training, module.eval_calls) == (False, 1)

    _set_eval_mode(module)
    assert module.eval_calls == 1

    wrapper = types.SimpleNamespace(model=FakeTrainableModule())
    _set_eval_mode(wrapper)
    assert (wrapper.model.training, wrapper.model.eval_calls) == (False, 1)


@pytest.mark.parametrize(
    "backend",
    [
        object(),
        types.SimpleNamespace(training=True),
        types.SimpleNamespace(training=1, eval=lambda: pytest.fail("eval called")),
        types.SimpleNamespace(model=None),
    ],
    ids=["no_mode", "training_without_eval", "training_not_bool", "model_None"],
)
def test_set_eval_mode_leaves_other_objects_unchanged(backend):
    """
    Test that _set_eval_mode does nothing, without error, on objects that
    are not in training mode or have no `eval` method (for example sklearn
    style estimators such as TabICL or Nori).
    """
    _set_eval_mode(backend)


# Tests _apply_set_params with the location of the weights in `model`
# ==============================================================================
def test_apply_set_params_discards_the_location_of_the_weights_if_model_id_changes():
    """
    Test that _apply_set_params keeps the location of the weights passed in
    `model` when a parameter other than `model_id` changes (the backend is
    loaded again from it) or `model_id` is set to the same value, and
    discards it, together with the backend loaded from it, when `model_id`
    changes. TS-ICL is used because `model_id` is not a reset key of its
    own: the rule applies to every adapter. A backend object passed in
    `model` is kept, as before.
    """
    adapter = TSICLAdapter("taharnbl/TS-ICL", model="my-user/my-tsicl")
    backend = object()
    adapter._model = backend

    adapter.set_params(device="cpu", model_id="taharnbl/TS-ICL")
    assert adapter._model_path == "my-user/my-tsicl"
    assert adapter._model is None

    adapter._model = backend
    adapter.set_params(model_id="taharnbl/TS-ICL-2")
    assert adapter._model_path is None
    assert adapter._model is None

    adapter = TSICLAdapter("taharnbl/TS-ICL", model=backend)
    adapter.set_params(model_id="taharnbl/TS-ICL-2")
    assert adapter._model is backend


# Tests _looks_like_local_path and _is_local_path
# ==============================================================================
@pytest.mark.parametrize(
    "model",
    [
        "./weights", "../weights", ".hidden/weights", "/weights", "/owner/name",
        "C:/weights", "C:\\weights", "\\\\server\\share\\weights", "owner\\name",
        "~/weights", "~owner/name", "weights", "owner/name/weights",
        "owner/", "/name", "owner/na me", "s3://bucket/weights",
        "owner/model.pt", "owner/model.CKPT", "owner/model.safetensors",
        pathlib.Path("owner/name"), pathlib.PureWindowsPath("owner/name"),
    ],
    ids=lambda model: f"model: {model!r}",
)
def test_looks_like_local_path_True_when_model_is_not_a_repository_id(model):
    """
    Test that _looks_like_local_path returns True for path objects and for
    strings that do not have the form of a Hugging Face repository id
    ('owner/name'), start with `.` or end with the extension of a checkpoint
    file.
    """
    assert _looks_like_local_path(model) is True


@pytest.mark.parametrize(
    "model",
    ["owner/name", "my-user/my_model.v2", "Synthefy/Nori-v2", "owner/.name"],
    ids=lambda model: f"model: {model!r}",
)
def test_looks_like_local_path_False_when_model_is_a_repository_id(model):
    """
    Test that _looks_like_local_path returns False for strings with the form
    of a Hugging Face repository id ('owner/name').
    """
    assert _looks_like_local_path(model) is False


@pytest.mark.parametrize(
    "model_path, expected",
    [
        ("/home/user/weights", True),
        ("C:\\Users\\user\\weights", True),
        ("C:/Users/user/weights", True),
        ("\\\\server\\share\\weights", True),
        ("owner/name", False),
        ("./weights", False),
    ],
    ids=lambda value: f"{value!r}",
)
def test_is_local_path_recognizes_absolute_paths_of_every_os(model_path, expected):
    """
    Test that _is_local_path recognizes POSIX and Windows absolute paths on
    every operating system, and returns False for a Hugging Face repository
    id and for a relative path (which `_set_model` never stores).
    """
    assert _is_local_path(model_path) is expected
