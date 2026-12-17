# Unit test _check_exog_columns FoundationModel
# ==============================================================================
import re
import warnings
import pytest
import pandas as pd
from skforecast.exceptions import IgnoredArgumentWarning, MissingExogWarning
from skforecast.foundation._foundation_model import FoundationModel
from skforecast.foundation._adapters import (
    ChronosAdapter,
    Chronos3Adapter,
    TimesFM25Adapter,
    TimesFM3Adapter,
    MoiraiAdapter,
    TabICLAdapter,
    TabPFNAdapter,
    T0Adapter,
    TSICLAdapter,
    NoriAdapter,
    TimestralAdapter,
    TiRex2Adapter,
    TimeH2OAdapter,
    ChakraTSAdapter,
    CIprotoAdapter,
)
from .fixtures_adapters import y, y_wide, exog_shared
from .fixtures_chronos import FakePipeline


# Fixtures
# ==============================================================================
# The check only inspects covariate column names, never the values or index,
# so tiny frames are enough. `model_id` selects the adapter; no backend is
# loaded (adapters load lazily).
_EXOG_ADAPTERS = [
    "autogluon/chronos-2-small",
    "amazon/chronos-3-tiny",
    "soda-inria/tabicl",
    "priorlabs/tabpfn-ts",
    "theforecastingcompany/t0-alpha",
    "Synthefy/Nori",
    "taharnbl/TS-ICL",
    "google/timesfm-3.0-pytorch",
    "mistralai/Timestral-28M",
    "NX-AI/TiRex-2",
    "h2oai/timeh2o-v1",
    "yhatlabs/ChakraTS-OS-10M",
    "ContinuousIntelligence/ci-proto",
]

# s1 has 'B' in context but not in future (past-only column); s2 has 'Z' in
# future but not in context (no history).
_ce_div = {
    "s1": pd.DataFrame({"A": [0.0, 1.0], "B": [0.0, 1.0]}),
    "s2": pd.DataFrame({"A": [0.0, 1.0]}),
}
_ex_div = {
    "s1": pd.DataFrame({"A": [9.0]}),
    "s2": pd.DataFrame({"A": [9.0], "Z": [0.0]}),
}
_ce_past_only = {"s1": pd.DataFrame({"A": [0.0], "C": [0.0], "B": [0.0]})}
_ex_past_only = {"s1": pd.DataFrame({"A": [9.0]})}


def _make_model(model_id="autogluon/chronos-2-small", past_only_exog=None):
    # The warning of the constructor for adapters without past-only support
    # is tested in test_init.py.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=IgnoredArgumentWarning)
        return FoundationModel(model_id, past_only_exog=past_only_exog)


# Tests adapters declare supports_past_only_covariates
# ==============================================================================
@pytest.mark.parametrize(
    "adapter_cls, expected",
    [
        (ChronosAdapter, True),
        (Chronos3Adapter, True),
        (TSICLAdapter, True),
        (TabICLAdapter, False),
        (TabPFNAdapter, False),
        (T0Adapter, False),
        (NoriAdapter, False),
        (MoiraiAdapter, False),
        (TimesFM25Adapter, False),
        (TimesFM3Adapter, True),
        (TimestralAdapter, True),
        (TiRex2Adapter, True),
        (TimeH2OAdapter, False),
        (ChakraTSAdapter, True),
        (CIprotoAdapter, True),
    ],
    ids=lambda x: f"{getattr(x, '__name__', x)}",
)
def test_adapters_declare_supports_past_only_covariates(adapter_cls, expected):
    """
    Test that every adapter class declares supports_past_only_covariates:
    True for adapters that use historical columns without future values as
    past-only covariates, False for those that drop them.
    """
    assert adapter_cls.supports_past_only_covariates is expected


def test_FoundationModel_supports_past_only_covariates_mirrors_adapter():
    """
    Test that FoundationModel.supports_past_only_covariates delegates to the
    adapter.
    """
    assert _make_model("autogluon/chronos-2-small").supports_past_only_covariates is True
    assert _make_model("soda-inria/tabicl").supports_past_only_covariates is False
    assert _make_model("google/timesfm-3.0-pytorch").supports_past_only_covariates is True
    assert _make_model("google/timesfm-2.5-200m-pytorch").supports_past_only_covariates is False


# Tests _check_exog_columns ValueError (future column without history)
# ==============================================================================
@pytest.mark.parametrize("model_id", _EXOG_ADAPTERS, ids=lambda m: f"model_id: {m}")
def test_check_exog_columns_ValueError_when_future_column_has_no_history(model_id):
    """
    Test that a future exog column with no historical values in the same
    series raises ValueError for every exog-supporting adapter, naming the
    series and columns.
    """
    m = _make_model(model_id)
    err_msg = re.escape(
        "`exog` contains columns with no historical values in the context "
        "for series {'s2': ['Z']}."
    )
    with pytest.raises(ValueError, match=err_msg):
        m._check_exog_columns(
            context_exog=_ce_div, exog=_ex_div, series_names_in=["s1", "s2"]
        )


@pytest.mark.parametrize(
    "context_exog",
    [None, {"s1": None}],
    ids=["context_exog_None", "context_exog_dict_of_None"],
)
def test_check_exog_columns_ValueError_when_no_context_exog(context_exog):
    """
    Test that future exog with no historical exog at all (None or an all-None
    dict) raises ValueError, since every future column lacks history.
    """
    m = _make_model()
    err_msg = re.escape("for series {'s1': ['feat']}")
    with pytest.raises(ValueError, match=err_msg):
        m._check_exog_columns(
            context_exog=context_exog,
            exog={"s1": pd.DataFrame({"feat": [9.0]})},
            series_names_in=["s1"],
        )


# Tests _check_exog_columns MissingExogWarning (historical column without future)
# ==============================================================================
def _missing_exog_message(model, columns_by_series):
    """
    Expected message of the warning for historical columns without future
    values that are not declared in `past_only_exog`.
    """
    if model.supports_past_only_covariates:
        effect = "They are treated as past-only covariates."
    else:
        effect = (
            f"They are ignored: {type(model.adapter).__name__} only uses "
            f"covariates that also have future values."
        )
    return re.escape(
        f"`exog` has no future values for historical exog columns of series "
        f"{columns_by_series}. {effect} Pass their future values in `exog` "
        f"or, if they are not known in advance, declare the columns in "
        f"`past_only_exog`."
    )


@pytest.mark.parametrize("model_id", _EXOG_ADAPTERS, ids=lambda m: f"model_id: {m}")
@pytest.mark.parametrize(
    "exog, expected_columns",
    [
        (_ex_past_only, ["B", "C"]),
        ({"s1": None}, ["A", "B", "C"]),
        (None, ["A", "B", "C"]),
    ],
    ids=["subset_of_columns", "dict_of_None", "None"],
)
def test_check_exog_columns_MissingExogWarning_when_historical_column_has_no_future(
    model_id, exog, expected_columns
):
    """
    Test that every exog-supporting adapter issues a MissingExogWarning
    listing, per series and sorted by name, the historical columns that have
    no future values and are not declared in `past_only_exog`, also when no
    future exog is passed. The message says what the adapter does with them.
    """
    m = _make_model(model_id)
    warn_msg = _missing_exog_message(m, {"s1": expected_columns})
    with pytest.warns(MissingExogWarning, match=warn_msg):
        m._check_exog_columns(
            context_exog=_ce_past_only, exog=exog, series_names_in=["s1"]
        )


@pytest.mark.parametrize(
    "n_series, more_series",
    [(5, ""), (7, " and 2 more")],
    ids=["5_series", "7_series"],
)
def test_check_exog_columns_MissingExogWarning_lists_only_the_first_5_series(
    n_series, more_series
):
    """
    Test that the MissingExogWarning lists the columns of the first 5 series
    and the number of remaining series, so that the message stays readable
    with many series.
    """
    m = _make_model("autogluon/chronos-2-small")
    series_names = [f"s{i}" for i in range(n_series)]
    context_exog = {name: pd.DataFrame({"A": [0.0]}) for name in series_names}
    listed_series = {name: ["A"] for name in series_names[:5]}
    warn_msg = re.escape(
        f"`exog` has no future values for historical exog columns of series "
        f"{listed_series}{more_series}. They are treated as past-only "
        f"covariates."
    )
    with pytest.warns(MissingExogWarning, match=warn_msg):
        m._check_exog_columns(
            context_exog=context_exog, exog=None, series_names_in=series_names
        )


@pytest.mark.parametrize("model_id", _EXOG_ADAPTERS, ids=lambda m: f"model_id: {m}")
@pytest.mark.parametrize(
    "past_only_exog, exog",
    [
        (["B", "C"], _ex_past_only),
        (["C", "B", "not_in_this_series"], _ex_past_only),
        (["A", "B", "C"], {"s1": None}),
        (["A", "B", "C"], None),
    ],
    ids=["subset_of_columns", "extra_declared_name", "dict_of_None", "None"],
)
def test_check_exog_columns_no_warning_when_columns_declared_in_past_only_exog(
    model_id, past_only_exog, exog
):
    """
    Test that no warning is issued when every historical column without
    future values is declared in `past_only_exog`, for adapters with and
    without support for past-only covariates.
    """
    m = _make_model(model_id, past_only_exog=past_only_exog)
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        m._check_exog_columns(
            context_exog=_ce_past_only, exog=exog, series_names_in=["s1"]
        )
    assert len(record) == 0


@pytest.mark.parametrize(
    "model_id",
    ["autogluon/chronos-2-small", "soda-inria/tabicl"],
    ids=lambda m: f"model_id: {m}",
)
def test_check_exog_columns_MissingExogWarning_only_for_undeclared_columns(model_id):
    """
    Test that, when only some of the historical columns without future values
    are declared in `past_only_exog` (as a single string), the warning lists
    only the undeclared ones.
    """
    m = _make_model(model_id, past_only_exog="B")
    warn_msg = _missing_exog_message(m, {"s1": ["C"]})
    with pytest.warns(MissingExogWarning, match=warn_msg):
        m._check_exog_columns(
            context_exog=_ce_past_only, exog=_ex_past_only, series_names_in=["s1"]
        )


# Tests _check_exog_columns no error nor warning
# ==============================================================================
@pytest.mark.parametrize(
    "context_exog, exog",
    [
        (
            {"s1": pd.DataFrame({"A": [0.0], "B": [0.0]}), "s2": pd.DataFrame({"A": [0.0]})},
            {"s1": pd.DataFrame({"B": [9.0], "A": [9.0]}), "s2": pd.DataFrame({"A": [9.0]})},
        ),
        ({"s1": pd.Series([0.0], name="feat"), "s2": None}, {"s1": pd.Series([9.0], name="feat"), "s2": None}),
        (None, {"s1": None, "s2": None}),
        ({"s1": None, "s2": None}, None),
        (None, None),
    ],
    ids=["matching_columns_any_order", "series_blocks_by_name", "both_none_dicts", "context_none_dict", "both_none"],
)
@pytest.mark.parametrize("model_id", ["soda-inria/tabicl", "autogluon/chronos-2-small"], ids=lambda m: f"model_id: {m}")
def test_check_exog_columns_passes_when_columns_match(context_exog, exog, model_id):
    """
    Test that no error or warning is raised when the columns of the future
    exog match those of the historical exog per series (order-insensitive,
    pandas Series compared by name), or when there are no covariates at all.
    """
    m = _make_model(model_id)
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        m._check_exog_columns(
            context_exog=context_exog, exog=exog, series_names_in=["s1", "s2"]
        )
    assert len(record) == 0


# Tests _check_exog_columns through FoundationModel.predict
# ==============================================================================
def test_predict_ValueError_zero_shot_when_exog_without_context_exog():
    """
    Test that in zero-shot mode (context given, no fit) passing `exog`
    without `context_exog` raises ValueError from the column check, before
    reaching the adapter.
    """
    m = FoundationModel("autogluon/chronos-2-small", model=FakePipeline())
    future = pd.DataFrame(
        {"feat": [1.0, 2.0, 3.0]},
        index=pd.date_range(y.index[-1] + y.index.freq, periods=3, freq=y.index.freq),
    )
    err_msg = re.escape("for series {'sales': ['feat']}")
    with pytest.raises(ValueError, match=err_msg):
        m.predict(steps=3, context=y, exog=future)


def test_predict_check_exog_columns_only_for_requested_levels():
    """
    Test that the column check runs only on the series selected with
    `levels`: a series whose future exog column has no history does not raise
    when it is not among the requested levels.
    """
    m = FoundationModel("autogluon/chronos-2-small", model=FakePipeline())
    m.fit(series=y_wide, exog={"s1": exog_shared})
    future_idx = pd.date_range(
        y_wide.index[-1] + y_wide.index.freq, periods=3, freq=y_wide.index.freq
    )
    future = {
        "s1": pd.DataFrame({"feat": [1.0, 2.0, 3.0]}, index=future_idx),
        "s2": pd.DataFrame({"feat": [1.0, 2.0, 3.0]}, index=future_idx),
    }

    with pytest.raises(ValueError, match=re.escape("{'s2': ['feat']}")):
        m.predict(steps=3, exog=future)

    predictions = m.predict(steps=3, levels=["s1"], exog=future)
    assert list(predictions["level"].unique()) == ["s1"]
