# Unit test fit FoundationModel
# ==============================================================================
import re
import warnings
import pytest
import numpy as np
import pandas as pd
from skforecast.exceptions import IgnoredArgumentWarning
from skforecast.foundation._foundation_model import FoundationModel
from .fixtures_adapters import y, exog, y_wide, y_dict, exog_shared
from .fixtures_chronos import FakePipeline
from .fixtures_timesfm import FakeTimesFM25Model
from .fixtures_moirai import FakeMoirai2Forecast


# Tests fit — errors
# ==============================================================================
def test_fit_TypeError_when_series_is_invalid_type():
    """
    Test that fit raises TypeError when series is not a pd.Series,
    pd.DataFrame, or dict.
    """
    m = FoundationModel("autogluon/chronos-2-small")
    err_msg = re.escape(
        "`series` must be a pandas DataFrame or a dict of DataFrames or Series. "
        f"Got {type([1, 2, 3])}."
    )
    with pytest.raises(TypeError, match=err_msg):
        m.fit(series=[1, 2, 3])


@pytest.mark.parametrize(
    "model_id, backend_attr, fake_backend",
    [
        ("google/timesfm-2.5-200m-pytorch", "_model", FakeTimesFM25Model),
        ("Salesforce/moirai-2.0-R-small", "_forecast_obj", FakeMoirai2Forecast),
    ],
    ids=["TimesFM25Adapter", "MoiraiAdapter"],
)
def test_fit_IgnoredArgumentWarning_when_adapter_does_not_support_exog(
    model_id, backend_attr, fake_backend
):
    """
    Test that fit warns that `exog` is ignored when the adapter does not
    support exogenous variables, stores no exog (exog_in_, exog_names_in_
    and context_exog_), and that a later predict without exog does not warn
    again about covariates.
    """
    m = FoundationModel(model_id)
    setattr(m.adapter, backend_attr, fake_backend())

    warn_msg = re.escape(
        f"The model '{model_id}' does not support exogenous variables. "
        f"`exog` will be ignored."
    )
    with pytest.warns(IgnoredArgumentWarning, match=warn_msg):
        m.fit(series=y, exog=exog)

    assert m.exog_in_ is False
    assert m.exog_names_in_ is None
    assert m.exog_names_in_per_series_ is None
    assert m.context_exog_ is None

    with warnings.catch_warnings():
        warnings.simplefilter("error", category=IgnoredArgumentWarning)
        m.predict(steps=3)


# Tests fit — single series
# ==============================================================================
def test_fit_output_when_single_series():
    """
    Test fit on a single series: returns self, is_fitted=True,
    adapter.context_ populated, and all metadata attributes are
    correctly stored.
    """
    m = FoundationModel("autogluon/chronos-2-small")
    result = m.fit(series=y)

    assert result is m
    assert m.is_fitted is True
    assert m.is_multiple_series_ is False
    assert m.series_names_in_ == ["sales"]

    # Adapter history
    assert isinstance(m.adapter.context_, dict)
    assert len(next(iter(m.adapter.context_.values()))) == len(y)

    # Index metadata
    assert m.index_type_ is pd.DatetimeIndex
    assert m.index_freq_ == y.index.freq
    assert "sales" in m.context_range_
    pd.testing.assert_index_equal(
        m.context_range_["sales"],
        y.index[[0, -1]],
    )

    # Exog metadata
    assert m.exog_in_ is False
    assert m.exog_names_in_ is None
    assert m.exog_names_in_per_series_ is None

    # Fit date
    assert m.fit_date is not None


def test_fit_output_when_single_series_with_exog():
    """
    Test fit on a single series with exogenous variables: exog_in_,
    exog_names_in_, and exog_names_in_per_series_ are set correctly.
    """
    m = FoundationModel("autogluon/chronos-2-small")
    m.fit(series=y, exog=exog)

    assert m.exog_in_ is True
    assert set(m.exog_names_in_) == {"feat_a", "feat_b"}
    assert m.exog_names_in_per_series_["sales"] == ["feat_a", "feat_b"]


# Tests fit — multi-series
# ==============================================================================
@pytest.mark.parametrize(
    "series_input",
    [y_wide, y_dict],
    ids=["wide_dataframe", "dict"],
)
def test_fit_output_when_multi_series(series_input):
    """
    Test that fit on a wide DataFrame or dict of Series sets
    is_multiple_series_=True, returns self, stores adapter history with
    correct keys, and sets series_names_in_ correctly.
    """
    m = FoundationModel("autogluon/chronos-2-small")
    result = m.fit(series=series_input)

    assert result is m
    assert m.is_fitted is True
    assert m.is_multiple_series_ is True
    assert m.series_names_in_ == ["s1", "s2"]
    assert isinstance(m.adapter.context_, dict)
    assert list(m.adapter.context_.keys()) == ["s1", "s2"]


def test_fit_output_when_single_series_range_index():
    """
    Test fit on a single series with RangeIndex: index_type_ is
    pd.RangeIndex, index_freq_ stores the step, and context_range_ uses
    the RangeIndex values.
    """
    y_range = pd.Series(
        np.arange(30, dtype=float),
        index=pd.RangeIndex(start=0, stop=30, step=1),
        name="y",
    )
    m = FoundationModel("autogluon/chronos-2-small")
    m.fit(series=y_range)

    assert m.index_type_ is pd.RangeIndex
    assert m.index_freq_ == 1
    assert m.is_fitted is True
    pd.testing.assert_index_equal(
        m.context_range_["y"],
        y_range.index[[0, -1]],
    )


# Tests fit — does not modify input
# ==============================================================================
@pytest.mark.parametrize(
    "use_exog",
    [False, True],
    ids=["no_exog", "with_exog"],
)
def test_fit_does_not_modify_input(use_exog):
    """
    Test that fit does not modify the input series or exog.
    """
    y_local = y.copy()
    y_copy = y_local.copy()

    if use_exog:
        exog_local = exog.copy()
        exog_copy = exog_local.copy()
    else:
        exog_local = None
        exog_copy = None

    m = FoundationModel("autogluon/chronos-2-small")
    m.fit(series=y_local, exog=exog_local)

    pd.testing.assert_series_equal(y_local, y_copy)
    if use_exog:
        pd.testing.assert_frame_equal(exog_local, exog_copy)


# Tests fit past_only_exog
# ==============================================================================
@pytest.mark.parametrize(
    "fit_exog, unknown_names, available_names",
    [
        (exog, ["typo"], ["feat_a", "feat_b"]),
        (None, ["feat_a", "typo"], []),
    ],
    ids=["exog_without_the_name", "no_exog"],
)
def test_fit_ValueError_when_past_only_exog_not_in_exog(
    fit_exog, unknown_names, available_names
):
    """
    Test that fit raises ValueError when a name declared in `past_only_exog`
    is not a column of the exog, also when no exog is passed, and that the
    model is left unfitted.
    """
    m = FoundationModel(
        "autogluon/chronos-2-small",
        pipeline=FakePipeline(),
        past_only_exog=["feat_a", "typo"],
    )
    err_msg = re.escape(
        f"`past_only_exog` contains names that are not in the historical "
        f"exog of any series: {unknown_names}. Available exog columns: "
        f"{available_names}."
    )
    with pytest.raises(ValueError, match=err_msg):
        m.fit(series=y, exog=fit_exog)

    assert m.is_fitted is False


def test_fit_leaves_fitted_model_unfitted_when_refit_raises():
    """
    Test that a fitted model is left unfitted, and not with the context of
    the previous fit, when a new fit raises an error.
    """
    m = FoundationModel(
        "autogluon/chronos-2-small", pipeline=FakePipeline(), past_only_exog="feat_b"
    )
    m.fit(series=y, exog=exog)
    assert m.is_fitted is True

    with pytest.raises(ValueError, match="`past_only_exog` contains names"):
        m.fit(series=y, exog=exog[["feat_a"]])

    assert m.is_fitted is False
    assert m.adapter.context_ is None
    assert m.adapter.context_exog_ is None
    assert m.series_names_in_ is None


def test_fit_no_error_when_past_only_exog_in_exog_of_only_one_series():
    """
    Test that a name declared in `past_only_exog` only has to be a column of
    the exog of one series.
    """
    m = FoundationModel(
        "autogluon/chronos-2-small", pipeline=FakePipeline(), past_only_exog="feat"
    )
    m.fit(series=y_dict, exog={"s1": exog_shared, "s2": None})

    assert m.is_fitted is True
    assert m.exog_names_in_per_series_ == {"s1": ["feat"], "s2": None}


def test_fit_past_only_exog_not_checked_when_adapter_does_not_support_exog():
    """
    Test that the names declared in `past_only_exog` are not checked for an
    adapter with allow_exog=False (TimesFM 2.5), which ignores every exog
    with its own warning.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=IgnoredArgumentWarning)
        m = FoundationModel(
            "google/timesfm-2.5-200m-pytorch",
            model=FakeTimesFM25Model(),
            past_only_exog="typo",
        )

    with pytest.warns(IgnoredArgumentWarning, match="does not support exogenous"):
        m.fit(series=y, exog=exog)

    assert m.is_fitted is True
