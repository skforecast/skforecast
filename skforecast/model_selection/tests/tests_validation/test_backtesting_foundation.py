# Unit test backtesting_foundation
# ==============================================================================
import re
import warnings
import pytest
import numpy as np
import pandas as pd
from copy import deepcopy
from unittest.mock import patch
from sklearn.linear_model import Ridge

from skforecast.recursive import ForecasterRecursive
from skforecast.foundation import ForecasterFoundation, FoundationModel
from skforecast.foundation._adapters import ChronosAdapter
from skforecast.foundation._adapters._timesfm import TimesFM3Adapter
from skforecast.model_selection._split import TimeSeriesFold
from skforecast.model_selection import backtesting_foundation
from skforecast.exceptions import IgnoredArgumentWarning, MissingValuesWarning

# Fixtures — reuse the FakePipeline-backed forecaster and series fixtures
# from foundation tests
from ....foundation.tests.tests_forecaster_foundation.fixtures_forecaster_foundation import (
    FakePipeline,
    record_pipeline_inputs,
    make_forecaster,
    y,
    series_wide,
    exog,
)
from ....foundation.tests.tests_foundation_models.fixtures_nori import (
    FakeNoriRegressor,
)
from ....foundation.tests.tests_foundation_models.fixtures_timesfm import (
    FakeTimesFM3Forecaster,
)
from ..fixtures_model_selection import predict_shifted

# ---------------------------------------------------------------------------
# Additional local fixtures
# ---------------------------------------------------------------------------

# Wide-format series (identical to series_wide but explicitly named)
_index = pd.date_range("2020-01-01", periods=50, freq="ME")

series_dict = {
    "series_1": pd.Series(np.arange(50, dtype=float), index=_index, name="series_1"),
    "series_2": pd.Series(np.arange(50, 100, dtype=float), index=_index, name="series_2"),
}

exog_dict = {
    "series_1": pd.DataFrame({"feat_a": np.arange(50, dtype=float)}, index=_index),
    "series_2": pd.DataFrame({"feat_a": np.arange(50, dtype=float) * 2}, index=_index),
}

# Expected test-split index (initial_train_size=38, steps=3, no gap)
_test_index = pd.date_range("2023-03-31", periods=12, freq="ME")


# ===========================================================================
# Input validation
# ===========================================================================

def test_backtesting_foundation_TypeError_when_wrong_forecaster_type():
    """
    Test that TypeError is raised when forecaster is not ForecasterFoundation.
    """
    forecaster = ForecasterRecursive(
        estimator=Ridge(random_state=123),
        lags=2,
    )
    cv = TimeSeriesFold(
        steps=3,
        initial_train_size=38,
        refit=False,
        fixed_train_size=False,
        gap=0,
        allow_incomplete_fold=True,
    )
    err_msg = re.escape(
        "`backtesting_foundation` does not accept a `ForecasterRecursive`. "
        "Use `backtesting_forecaster` instead."
    )
    with pytest.raises(TypeError, match=err_msg):
        backtesting_foundation(
            forecaster=forecaster,
            series=y,
            cv=cv,
            metric="mean_absolute_error",
        )


@pytest.mark.parametrize(
    "quantiles",
    [[], ()],
    ids=["list", "tuple"],
)
def test_backtesting_foundation_ValueError_when_quantiles_is_empty(quantiles):
    """
    Test that ValueError is raised, before any fold is predicted, when
    `quantiles` holds no level.
    """
    forecaster = make_forecaster()
    cv = TimeSeriesFold(
        steps=3,
        initial_train_size=38,
        verbose=False,
    )
    err_msg = re.escape("`quantiles` must contain at least one quantile level.")
    with pytest.raises(ValueError, match=err_msg):
        backtesting_foundation(
            forecaster=forecaster,
            series=y,
            cv=cv,
            metric="mean_absolute_error",
            quantiles=quantiles,
            show_progress=False,
        )


def test_backtesting_foundation_ValueError_when_quantiles_invalid():
    """
    Test that ValueError is raised when quantiles contains a value outside [0, 1].
    """
    forecaster = make_forecaster()
    cv = TimeSeriesFold(
        steps=3,
        initial_train_size=38,
        refit=False,
        verbose=False,
    )
    err_msg = re.escape(
        "All elements in `quantiles` must be >= 0 and <= 1."
    )
    with pytest.raises(ValueError, match=err_msg):
        backtesting_foundation(
            forecaster=forecaster,
            series=y,
            cv=cv,
            metric="mean_absolute_error",
            quantiles=[0.1, 1.5],
        )


@pytest.mark.parametrize(
    "levels",
    ["does_not_exist", ["series_1", "does_not_exist"]],
    ids=lambda levels: f"levels: {levels}",
)
def test_backtesting_foundation_ValueError_when_levels_not_in_series(levels):
    """
    Test that ValueError is raised when `levels` contains a name that is not
    a series, mirroring `backtesting_forecaster_multiseries`.
    """
    forecaster = make_forecaster()
    cv = TimeSeriesFold(
        steps=3,
        initial_train_size=38,
        refit=False,
        verbose=False,
    )
    levels_list = [levels] if isinstance(levels, str) else levels
    err_msg = re.escape(
        f"Levels {levels_list} not found in `series`, available levels are "
        f"['series_1', 'series_2']. Review `levels` argument."
    )
    with pytest.raises(ValueError, match=err_msg):
        backtesting_foundation(
            forecaster=forecaster,
            series=series_wide,
            cv=cv,
            metric="mean_absolute_error",
            levels=levels,
            show_progress=False,
        )


# ===========================================================================
# Single-series, point forecast
# ===========================================================================

@pytest.mark.parametrize(
    "initial_train_size",
    [38, "2023-02-28"],
    ids=lambda v: f'initial_train_size: {v}',
)
def test_output_backtesting_foundation_single_no_refit_no_exog_no_remainder(initial_train_size):
    """
    Test output of backtesting_foundation for single series, no refit, no exog,
    steps=3 (no remainder). FakePipeline returns 0.5 for every step, so
    MAE = mean(|38 - 0.5|, ..., |49 - 0.5|) = 43.0.
    Also covers initial_train_size passed as a string date.
    """
    forecaster = make_forecaster()
    cv = TimeSeriesFold(
        steps=3,
        initial_train_size=initial_train_size,
        refit=False,
        fixed_train_size=False,
        gap=0,
        allow_incomplete_fold=True,
        verbose=False,
    )
    with patch(
        "skforecast.model_selection._validation.deepcopy_forecaster",
        side_effect=deepcopy,
    ):
        metric, backtest_predictions = backtesting_foundation(
            forecaster=forecaster,
            series=y,
            cv=cv,
            metric="mean_absolute_error",
            verbose=True,
            show_progress=False,
        )

    expected_metric = pd.DataFrame({"mean_absolute_error": [43.0]})
    expected_preds = pd.DataFrame(
        data=np.full(12, 0.5),
        columns=["pred"],
        index=_test_index,
    )
    expected_preds.insert(0, "level", "y")
    expected_preds.insert(1, "fold", [0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3])

    expected_metric.insert(1, 'n_evaluated', [12])
    pd.testing.assert_frame_equal(expected_metric, metric)
    expected_preds.insert(2, 'step', [1, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2, 3])
    expected_preds.insert(3, 'y_true', [
        38.0, 39.0, 40.0, 41.0, 42.0, 43.0, 44.0, 45.0, 46.0, 47.0, 48.0, 49.0
    ])
    pd.testing.assert_frame_equal(expected_preds, backtest_predictions)


@pytest.mark.parametrize(
    "initial_train_size",
    [38, "2023-02-28"],
    ids=lambda v: f'initial_train_size: {v}',
)
def test_output_backtesting_foundation_single_no_refit_no_exog_remainder(initial_train_size):
    """
    Test output of backtesting_foundation for single series, no refit, no exog,
    steps=5 (remainder — 12 obs: 2 full folds of 5 and 1 partial fold of 2).
    Also covers initial_train_size passed as a string date.
    """
    forecaster = make_forecaster()
    cv = TimeSeriesFold(
        steps=5,
        initial_train_size=initial_train_size,
        refit=False,
        fixed_train_size=False,
        gap=0,
        allow_incomplete_fold=True,
        verbose=False,
    )
    with patch(
        "skforecast.model_selection._validation.deepcopy_forecaster",
        side_effect=deepcopy,
    ):
        metric, backtest_predictions = backtesting_foundation(
            forecaster=forecaster,
            series=y,
            cv=cv,
            metric="mean_absolute_error",
            verbose=False,
            show_progress=False,
        )

    expected_metric = pd.DataFrame({"mean_absolute_error": [43.0]})
    assert backtest_predictions.shape == (12, 5)
    assert backtest_predictions["fold"].tolist() == [0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 2, 2]
    assert backtest_predictions.columns.tolist() == ["level", "fold", "step", "y_true", "pred"]
    expected_metric.insert(1, 'n_evaluated', [12])
    pd.testing.assert_frame_equal(expected_metric, metric)


def test_output_backtesting_foundation_single_no_refit_yes_exog():
    """
    Test output of backtesting_foundation for single series, no refit, with exog.
    FakePipeline ignores input data and always returns 0.5, so MAE is the same.
    """
    forecaster = make_forecaster()
    cv = TimeSeriesFold(
        steps=3,
        initial_train_size=38,
        refit=False,
        fixed_train_size=False,
        gap=0,
        allow_incomplete_fold=True,
        verbose=False,
    )
    with patch(
        "skforecast.model_selection._validation.deepcopy_forecaster",
        side_effect=deepcopy,
    ):
        metric, backtest_predictions = backtesting_foundation(
            forecaster=forecaster,
            series=y,
            exog=exog,
            cv=cv,
            metric="mean_absolute_error",
            verbose=False,
            show_progress=False,
        )

    expected_metric = pd.DataFrame({"mean_absolute_error": [43.0]})
    expected_metric.insert(1, 'n_evaluated', [12])
    pd.testing.assert_frame_equal(expected_metric, metric)
    assert backtest_predictions.shape == (12, 5)
    assert (backtest_predictions["pred"] == 0.5).all()


def test_output_backtesting_foundation_single_refit_no_exog_no_remainder():
    """
    Test output of backtesting_foundation for single series, with refit, no exog,
    steps=3 (no remainder). FakePipeline predictions are constant regardless
    of training data, so metric value matches the no-refit case.
    """
    forecaster = make_forecaster()
    cv = TimeSeriesFold(
        steps=3,
        initial_train_size=38,
        refit=True,
        fixed_train_size=False,
        gap=0,
        allow_incomplete_fold=True,
        verbose=False,
    )
    with patch(
        "skforecast.model_selection._validation.deepcopy_forecaster",
        side_effect=deepcopy,
    ):
        metric, backtest_predictions = backtesting_foundation(
            forecaster=forecaster,
            series=y,
            cv=cv,
            metric="mean_absolute_error",
            verbose=False,
            show_progress=False,
        )

    expected_metric = pd.DataFrame({"mean_absolute_error": [43.0]})
    expected_metric.insert(1, 'n_evaluated', [12])
    pd.testing.assert_frame_equal(expected_metric, metric)
    assert backtest_predictions.shape == (12, 5)
    assert (backtest_predictions["pred"] == 0.5).all()
    assert backtest_predictions["fold"].tolist() == [0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3]


def test_output_backtesting_foundation_single_refit_fixed_train_size_no_exog():
    """
    Test output of backtesting_foundation for single series, refit with fixed
    training window, no exog, steps=3.
    """
    forecaster = make_forecaster()
    cv = TimeSeriesFold(
        steps=3,
        initial_train_size=38,
        refit=True,
        fixed_train_size=True,
        gap=0,
        allow_incomplete_fold=True,
        verbose=False,
    )
    with patch(
        "skforecast.model_selection._validation.deepcopy_forecaster",
        side_effect=deepcopy,
    ):
        metric, backtest_predictions = backtesting_foundation(
            forecaster=forecaster,
            series=y,
            cv=cv,
            metric="mean_absolute_error",
            verbose=False,
            show_progress=False,
        )

    expected_metric = pd.DataFrame({"mean_absolute_error": [43.0]})
    expected_metric.insert(1, 'n_evaluated', [12])
    pd.testing.assert_frame_equal(expected_metric, metric)
    assert backtest_predictions.shape == (12, 5)


def test_output_backtesting_foundation_single_refit_yes_exog():
    """
    Test output of backtesting_foundation for single series, refit, with exog.
    """
    forecaster = make_forecaster()
    cv = TimeSeriesFold(
        steps=3,
        initial_train_size=38,
        refit=True,
        fixed_train_size=False,
        gap=0,
        allow_incomplete_fold=True,
        verbose=False,
    )
    with patch(
        "skforecast.model_selection._validation.deepcopy_forecaster",
        side_effect=deepcopy,
    ):
        metric, backtest_predictions = backtesting_foundation(
            forecaster=forecaster,
            series=y,
            exog=exog,
            cv=cv,
            metric="mean_absolute_error",
            verbose=False,
            show_progress=False,
        )

    expected_metric = pd.DataFrame({"mean_absolute_error": [43.0]})
    expected_metric.insert(1, 'n_evaluated', [12])
    pd.testing.assert_frame_equal(expected_metric, metric)
    assert backtest_predictions.shape == (12, 5)


# ===========================================================================
# Single-series, metrics
# ===========================================================================

def test_output_backtesting_foundation_single_callable_metric():
    """
    Test output of backtesting_foundation with a custom callable metric.
    """

    def my_mae(y_true, y_pred, y_train=None):
        return float(np.abs(y_true.values - y_pred.values).mean())

    my_mae.__name__ = "my_mae"

    forecaster = make_forecaster()
    cv = TimeSeriesFold(
        steps=3,
        initial_train_size=38,
        refit=False,
        verbose=False,
    )
    with patch(
        "skforecast.model_selection._validation.deepcopy_forecaster",
        side_effect=deepcopy,
    ):
        metric, _ = backtesting_foundation(
            forecaster=forecaster,
            series=y,
            cv=cv,
            metric=my_mae,
            verbose=False,
            show_progress=False,
        )

    expected_metric = pd.DataFrame({"my_mae": [43.0]})
    expected_metric.insert(1, 'n_evaluated', [12])
    pd.testing.assert_frame_equal(expected_metric, metric)


def test_output_backtesting_foundation_single_list_of_metrics():
    """
    Test output of backtesting_foundation with a list of metrics. The returned
    DataFrame must have one column per metric.
    """
    forecaster = make_forecaster()
    cv = TimeSeriesFold(
        steps=3,
        initial_train_size=38,
        refit=False,
        verbose=False,
    )
    with patch(
        "skforecast.model_selection._validation.deepcopy_forecaster",
        side_effect=deepcopy,
    ):
        metric, _ = backtesting_foundation(
            forecaster=forecaster,
            series=y,
            cv=cv,
            metric=["mean_absolute_error", "mean_squared_error"],
            verbose=False,
            show_progress=False,
        )

    assert list(metric.columns) == [
        "mean_absolute_error", "mean_squared_error", "n_evaluated"
    ]
    assert metric["mean_absolute_error"].iloc[0] == pytest.approx(43.0)
    assert metric["mean_squared_error"].iloc[0] == pytest.approx(1860.9166666666667)


# ===========================================================================
# Single-series, prediction intervals and quantiles
# ===========================================================================

def test_output_backtesting_foundation_single_quantiles_without_median_no_refit():
    """
    Test output columns and values for backtesting with quantiles=[0.1, 0.9].
    The median (0.5) is not added as a column: `pred` is the point forecast
    of `predict` (the median for Chronos) and the metric is computed with it.
    FakePipeline returns quantile level as value, so pred=0.5, q_0.1=0.1,
    q_0.9=0.9.
    """
    forecaster = make_forecaster()
    cv = TimeSeriesFold(
        steps=3,
        initial_train_size=38,
        refit=False,
        verbose=False,
    )
    with patch(
        "skforecast.model_selection._validation.deepcopy_forecaster",
        side_effect=deepcopy,
    ):
        metric, backtest_predictions = backtesting_foundation(
            forecaster=forecaster,
            series=y,
            cv=cv,
            metric="mean_absolute_error",
            quantiles=[0.1, 0.9],
            verbose=False,
            show_progress=False,
        )

    assert backtest_predictions.columns.tolist() == [
        "level", "fold", "step", "y_true", "pred", "q_0.1", "q_0.9"
    ]
    assert backtest_predictions.shape == (12, 7)
    np.testing.assert_array_almost_equal(
        backtest_predictions["pred"].values, np.full(12, 0.5)
    )
    np.testing.assert_array_almost_equal(
        backtest_predictions["q_0.1"].values, np.full(12, 0.1)
    )
    np.testing.assert_array_almost_equal(
        backtest_predictions["q_0.9"].values, np.full(12, 0.9)
    )
    expected_metric = pd.DataFrame({"mean_absolute_error": [43.0]})
    expected_metric["coverage"] = [0.0]
    expected_metric["interval_width"] = [0.8000000000000002]
    expected_metric.insert(3, 'n_evaluated', [12])
    pd.testing.assert_frame_equal(expected_metric, metric)


def test_output_backtesting_foundation_single_quantiles_without_median_refit():
    """
    Test output columns and values for backtesting with quantiles=[0.1, 0.9]
    and refit=True. The median (0.5) is not added as a column.
    """
    forecaster = make_forecaster()
    cv = TimeSeriesFold(
        steps=3,
        initial_train_size=38,
        refit=True,
        verbose=False,
    )
    with patch(
        "skforecast.model_selection._validation.deepcopy_forecaster",
        side_effect=deepcopy,
    ):
        metric, backtest_predictions = backtesting_foundation(
            forecaster=forecaster,
            series=y,
            cv=cv,
            metric="mean_absolute_error",
            quantiles=[0.1, 0.9],
            verbose=False,
            show_progress=False,
        )

    assert backtest_predictions.columns.tolist() == [
        "level", "fold", "step", "y_true", "pred", "q_0.1", "q_0.9"
    ]
    assert backtest_predictions.shape == (12, 7)
    np.testing.assert_array_almost_equal(
        backtest_predictions["pred"].values, np.full(12, 0.5)
    )
    np.testing.assert_array_almost_equal(
        backtest_predictions["q_0.1"].values, np.full(12, 0.1)
    )
    np.testing.assert_array_almost_equal(
        backtest_predictions["q_0.9"].values, np.full(12, 0.9)
    )


def test_output_backtesting_foundation_single_quantiles_no_refit():
    """
    Test output columns and values for backtesting with quantiles=[0.1, 0.5, 0.9].
    FakePipeline returns quantile level as value, so pred=0.5, q_0.1=0.1,
    q_0.5=0.5, q_0.9=0.9.
    """
    forecaster = make_forecaster()
    cv = TimeSeriesFold(
        steps=3,
        initial_train_size=38,
        refit=False,
        verbose=False,
    )
    with patch(
        "skforecast.model_selection._validation.deepcopy_forecaster",
        side_effect=deepcopy,
    ):
        metric, backtest_predictions = backtesting_foundation(
            forecaster=forecaster,
            series=y,
            cv=cv,
            metric="mean_absolute_error",
            quantiles=[0.1, 0.5, 0.9],
            verbose=False,
            show_progress=False,
        )

    assert backtest_predictions.columns.tolist() == [
        "level", "fold", "step", "y_true", "pred", "q_0.1", "q_0.5", "q_0.9"
    ]
    assert backtest_predictions.shape == (12, 8)
    np.testing.assert_array_almost_equal(
        backtest_predictions["pred"].values, np.full(12, 0.5)
    )
    np.testing.assert_array_almost_equal(
        backtest_predictions["q_0.1"].values, np.full(12, 0.1)
    )
    np.testing.assert_array_almost_equal(
        backtest_predictions["q_0.5"].values, np.full(12, 0.5)
    )
    np.testing.assert_array_almost_equal(
        backtest_predictions["q_0.9"].values, np.full(12, 0.9)
    )
    expected_metric = pd.DataFrame({"mean_absolute_error": [43.0]})
    expected_metric["coverage"] = [0.0]
    expected_metric["interval_width"] = [0.8000000000000002]
    expected_metric.insert(3, 'n_evaluated', [12])
    pd.testing.assert_frame_equal(expected_metric, metric)


def test_output_backtesting_foundation_single_quantiles_refit():
    """
    Test backtesting with quantiles=[0.1, 0.5, 0.9] and refit=True.
    """
    forecaster = make_forecaster()
    cv = TimeSeriesFold(
        steps=3,
        initial_train_size=38,
        refit=True,
        verbose=False,
    )
    with patch(
        "skforecast.model_selection._validation.deepcopy_forecaster",
        side_effect=deepcopy,
    ):
        metric, backtest_predictions = backtesting_foundation(
            forecaster=forecaster,
            series=y,
            cv=cv,
            metric="mean_absolute_error",
            quantiles=[0.1, 0.5, 0.9],
            verbose=False,
            show_progress=False,
        )

    assert backtest_predictions.columns.tolist() == [
        "level", "fold", "step", "y_true", "pred", "q_0.1", "q_0.5", "q_0.9"
    ]
    np.testing.assert_array_almost_equal(
        backtest_predictions["pred"].values, np.full(12, 0.5)
    )
    np.testing.assert_array_almost_equal(
        backtest_predictions["q_0.1"].values, np.full(12, 0.1)
    )
    np.testing.assert_array_almost_equal(
        backtest_predictions["q_0.5"].values, np.full(12, 0.5)
    )
    np.testing.assert_array_almost_equal(
        backtest_predictions["q_0.9"].values, np.full(12, 0.9)
    )


# ===========================================================================
# Single-series, fold options
# ===========================================================================

def test_output_backtesting_foundation_single_fold_stride():
    """
    Test backtesting with fold_stride < steps (overlapping folds).
    fold_stride=2, steps=3 → overlapping test windows; more than 12 rows in output.
    """
    forecaster = make_forecaster()
    cv = TimeSeriesFold(
        steps=3,
        initial_train_size=38,
        fold_stride=2,
        refit=False,
        fixed_train_size=False,
        gap=0,
        allow_incomplete_fold=True,
        verbose=False,
    )
    with patch(
        "skforecast.model_selection._validation.deepcopy_forecaster",
        side_effect=deepcopy,
    ):
        metric, backtest_predictions = backtesting_foundation(
            forecaster=forecaster,
            series=y,
            cv=cv,
            metric="mean_absolute_error",
            verbose=False,
            show_progress=False,
        )

    # fold_stride=2, steps=3, 12 available test obs → overlapping folds
    # produce 17 total rows (confirmed with exact expected value)
    assert backtest_predictions.shape == (17, 5)
    np.testing.assert_array_almost_equal(
        backtest_predictions["pred"].values, np.full(17, 0.5)
    )
    assert "fold" in backtest_predictions.columns


def test_output_backtesting_foundation_single_gap():
    """
    Test backtesting with gap=2 between train end and test start.
    With gap=2 and steps=3, the effective y_true values are from obs 40 onwards.
    MAE = mean(|40-0.5|, ..., |49-0.5|) = 44.0 (10 rows, last fold truncated).
    """
    forecaster = make_forecaster()
    cv = TimeSeriesFold(
        steps=3,
        initial_train_size=38,
        refit=False,
        fixed_train_size=False,
        gap=2,
        allow_incomplete_fold=True,
        verbose=False,
    )
    with patch(
        "skforecast.model_selection._validation.deepcopy_forecaster",
        side_effect=deepcopy,
    ):
        metric, backtest_predictions = backtesting_foundation(
            forecaster=forecaster,
            series=y,
            cv=cv,
            metric="mean_absolute_error",
            verbose=False,
            show_progress=False,
        )

    expected_metric = pd.DataFrame({"mean_absolute_error": [44.0]})
    expected_metric.insert(1, 'n_evaluated', [10])
    pd.testing.assert_frame_equal(expected_metric, metric)
    assert backtest_predictions.shape == (10, 5)


# ===========================================================================
# Multi-series, point forecast
# ===========================================================================

def test_output_backtesting_foundation_multiseries_dataframe_no_refit():
    """
    Test backtesting with wide DataFrame input (two series), no refit.
    Expected MAE: series_1=43.0, series_2=93.0; with aggregated rows.
    """
    forecaster = make_forecaster()
    cv = TimeSeriesFold(
        steps=3,
        initial_train_size=38,
        refit=False,
        verbose=False,
    )
    with patch(
        "skforecast.model_selection._validation.deepcopy_forecaster",
        side_effect=deepcopy,
    ):
        metric, backtest_predictions = backtesting_foundation(
            forecaster=forecaster,
            series=series_wide,
            cv=cv,
            metric="mean_absolute_error",
            add_aggregated_metric=True,
            verbose=False,
            show_progress=False,
        )

    # Metric DataFrame: series_1, series_2 + 3 aggregated rows
    assert "levels" in metric.columns
    assert "mean_absolute_error" in metric.columns
    assert metric.shape[0] == 5
    s1_mae = metric.loc[metric["levels"] == "series_1", "mean_absolute_error"].iloc[0]
    s2_mae = metric.loc[metric["levels"] == "series_2", "mean_absolute_error"].iloc[0]
    assert s1_mae == pytest.approx(43.0)
    assert s2_mae == pytest.approx(93.0)

    # Predictions: 2 series × 12 steps = 24 rows; includes 'level' column
    assert backtest_predictions.shape == (24, 5)
    assert "level" in backtest_predictions.columns
    assert set(backtest_predictions["level"].unique()) == {"series_1", "series_2"}
    assert (backtest_predictions["pred"] == 0.5).all()


def test_output_backtesting_foundation_multiseries_dataframe_refit():
    """
    Test backtesting with wide DataFrame input, refit=True.
    """
    forecaster = make_forecaster()
    cv = TimeSeriesFold(
        steps=3,
        initial_train_size=38,
        refit=True,
        verbose=False,
    )
    with patch(
        "skforecast.model_selection._validation.deepcopy_forecaster",
        side_effect=deepcopy,
    ):
        metric, backtest_predictions = backtesting_foundation(
            forecaster=forecaster,
            series=series_wide,
            cv=cv,
            metric="mean_absolute_error",
            add_aggregated_metric=False,
            verbose=False,
            show_progress=False,
        )

    # 2 series without aggregated rows
    assert metric.shape[0] == 2
    s1_mae = metric.loc[metric["levels"] == "series_1", "mean_absolute_error"].iloc[0]
    s2_mae = metric.loc[metric["levels"] == "series_2", "mean_absolute_error"].iloc[0]
    assert s1_mae == pytest.approx(43.0)
    assert s2_mae == pytest.approx(93.0)
    assert backtest_predictions.shape == (24, 5)


def test_output_backtesting_foundation_multiseries_dict_no_refit():
    """
    Test that dict input produces the same result as equivalent wide DataFrame input.
    """
    forecaster_df = make_forecaster()
    forecaster_dict = make_forecaster()
    cv = TimeSeriesFold(
        steps=3,
        initial_train_size=38,
        refit=False,
        verbose=False,
    )
    with patch(
        "skforecast.model_selection._validation.deepcopy_forecaster",
        side_effect=deepcopy,
    ):
        metric_df, preds_df = backtesting_foundation(
            forecaster=forecaster_df,
            series=series_wide,
            cv=cv,
            metric="mean_absolute_error",
            add_aggregated_metric=False,
            verbose=False,
            show_progress=False,
        )
        metric_dict, preds_dict = backtesting_foundation(
            forecaster=forecaster_dict,
            series=series_dict,
            cv=cv,
            metric="mean_absolute_error",
            add_aggregated_metric=False,
            verbose=False,
            show_progress=False,
        )

    pd.testing.assert_frame_equal(metric_df, metric_dict, check_like=True)
    assert preds_df.shape == preds_dict.shape


# ===========================================================================
# Multi-series, levels filter
# ===========================================================================

def test_output_backtesting_foundation_multiseries_levels_filter():
    """
    Test that passing levels=['series_1'] restricts predictions and metric
    evaluation to that series only.
    """
    forecaster = make_forecaster()
    cv = TimeSeriesFold(
        steps=3,
        initial_train_size=38,
        refit=False,
        verbose=False,
    )
    with patch(
        "skforecast.model_selection._validation.deepcopy_forecaster",
        side_effect=deepcopy,
    ):
        metric, backtest_predictions = backtesting_foundation(
            forecaster=forecaster,
            series=series_wide,
            cv=cv,
            metric="mean_absolute_error",
            levels=["series_1"],
            add_aggregated_metric=False,
            verbose=False,
            show_progress=False,
        )

    assert metric.shape[0] == 1
    assert metric["levels"].iloc[0] == "series_1"
    assert metric["mean_absolute_error"].iloc[0] == pytest.approx(43.0)
    assert backtest_predictions.shape == (12, 5)
    assert set(backtest_predictions["level"].unique()) == {"series_1"}


# ===========================================================================
# Multi-series, intervals and quantiles
# ===========================================================================

def test_output_backtesting_foundation_multiseries_quantiles_without_median():
    """
    Test backtesting with quantiles=[0.1, 0.9] in multi-series mode.
    The median (0.5) is not added. Output DataFrame must have columns
    level, fold, step, y_true, pred, q_0.1, q_0.9.
    """
    forecaster = make_forecaster()
    cv = TimeSeriesFold(
        steps=3,
        initial_train_size=38,
        refit=False,
        verbose=False,
    )
    with patch(
        "skforecast.model_selection._validation.deepcopy_forecaster",
        side_effect=deepcopy,
    ):
        metric, backtest_predictions = backtesting_foundation(
            forecaster=forecaster,
            series=series_wide,
            cv=cv,
            metric="mean_absolute_error",
            quantiles=[0.1, 0.9],
            add_aggregated_metric=False,
            verbose=False,
            show_progress=False,
        )

    assert backtest_predictions.columns.tolist() == [
        "level", "fold", "step", "y_true", "pred", "q_0.1", "q_0.9"
    ]
    assert backtest_predictions.shape == (24, 7)
    np.testing.assert_array_almost_equal(
        backtest_predictions["pred"].values, np.full(24, 0.5)
    )
    np.testing.assert_array_almost_equal(
        backtest_predictions["q_0.1"].values, np.full(24, 0.1)
    )
    np.testing.assert_array_almost_equal(
        backtest_predictions["q_0.9"].values, np.full(24, 0.9)
    )


@pytest.mark.parametrize(
    "quantiles, expected_interval_width",
    [([0.1, 0.9], 0.8),
     ([0.1, 0.5, 0.9], 0.8),
     ([0.5, 0.9], 0.4),
     ([0.05, 0.1, 0.9, 0.95], None)],
    ids=lambda dt: f"quantiles, expected_interval_width: {dt}"
)
def test_output_backtesting_foundation_multiseries_interval_metrics_when_quantiles(
    quantiles, expected_interval_width
):
    """
    Test that the interval metrics (`coverage`, `interval_width`) are added,
    for each level and aggregated, when `quantiles` has 2 quantiles, optionally
    with the median, with the bounds taken from those 2 quantiles. With more
    quantiles they are not added. The fake model predicts each quantile as
    its own value, so the series (values >= 0.9) are never covered.
    """
    forecaster = make_forecaster()
    cv = TimeSeriesFold(
        steps=3,
        initial_train_size=38,
        refit=False,
        verbose=False,
    )
    with patch(
        "skforecast.model_selection._validation.deepcopy_forecaster",
        side_effect=deepcopy,
    ):
        metric, _ = backtesting_foundation(
            forecaster=forecaster,
            series=series_wide,
            cv=cv,
            metric="mean_absolute_error",
            quantiles=quantiles,
            verbose=False,
            show_progress=False,
        )

    expected_metric = pd.DataFrame({
        "levels": [
            "series_1", "series_2", "average", "weighted_average", "pooling"
        ],
        "mean_absolute_error": [43.0, 93.0, 68.0, 68.0, 68.0],
    })
    if expected_interval_width is not None:
        expected_metric["coverage"] = [0.0, 0.0, 0.0, 0.0, 0.0]
        expected_metric["interval_width"] = [expected_interval_width] * 5
    expected_metric["n_evaluated"] = [12, 12, 24, 24, 24]

    pd.testing.assert_frame_equal(metric, expected_metric)


def test_output_backtesting_foundation_multiseries_quantiles():
    """
    Test backtesting with quantiles=[0.1, 0.5, 0.9] in multi-series mode.
    Output DataFrame must have columns level, fold, step, y_true, pred,
    q_0.1, q_0.5, q_0.9.
    """
    forecaster = make_forecaster()
    cv = TimeSeriesFold(
        steps=3,
        initial_train_size=38,
        refit=False,
        verbose=False,
    )
    with patch(
        "skforecast.model_selection._validation.deepcopy_forecaster",
        side_effect=deepcopy,
    ):
        metric, backtest_predictions = backtesting_foundation(
            forecaster=forecaster,
            series=series_wide,
            cv=cv,
            metric="mean_absolute_error",
            quantiles=[0.1, 0.5, 0.9],
            add_aggregated_metric=False,
            verbose=False,
            show_progress=False,
        )

    assert backtest_predictions.columns.tolist() == [
        "level", "fold", "step", "y_true", "pred", "q_0.1", "q_0.5", "q_0.9"
    ]
    assert backtest_predictions.shape == (24, 8)
    np.testing.assert_array_almost_equal(
        backtest_predictions["q_0.1"].values, np.full(24, 0.1)
    )
    np.testing.assert_array_almost_equal(
        backtest_predictions["q_0.9"].values, np.full(24, 0.9)
    )


# ===========================================================================
# Multi-series, aggregated metrics
# ===========================================================================

def test_output_backtesting_foundation_multiseries_add_aggregated_metric_true():
    """
    Test that add_aggregated_metric=True includes average, weighted_average, and
    pooling rows in the returned metric DataFrame.
    """
    forecaster = make_forecaster()
    cv = TimeSeriesFold(
        steps=3,
        initial_train_size=38,
        refit=False,
        verbose=False,
    )
    with patch(
        "skforecast.model_selection._validation.deepcopy_forecaster",
        side_effect=deepcopy,
    ):
        metric, _ = backtesting_foundation(
            forecaster=forecaster,
            series=series_wide,
            cv=cv,
            metric="mean_absolute_error",
            add_aggregated_metric=True,
            verbose=False,
            show_progress=False,
        )

    # 2 series + 3 aggregated
    assert metric.shape[0] == 5
    assert set(metric["levels"]) == {
        "series_1", "series_2", "average", "weighted_average", "pooling"
    }


def test_output_backtesting_foundation_multiseries_add_aggregated_metric_false():
    """
    Test that add_aggregated_metric=False returns only the per-series metric rows.
    """
    forecaster = make_forecaster()
    cv = TimeSeriesFold(
        steps=3,
        initial_train_size=38,
        refit=False,
        verbose=False,
    )
    with patch(
        "skforecast.model_selection._validation.deepcopy_forecaster",
        side_effect=deepcopy,
    ):
        metric, _ = backtesting_foundation(
            forecaster=forecaster,
            series=series_wide,
            cv=cv,
            metric="mean_absolute_error",
            add_aggregated_metric=False,
            verbose=False,
            show_progress=False,
        )

    # Exactly 2 series rows, no aggregated rows
    assert metric.shape[0] == 2
    assert set(metric["levels"]) == {"series_1", "series_2"}
    # average, weighted_average, pooling must NOT be present
    assert "average" not in metric["levels"].values


# ===========================================================================
# Multi-series, fold options
# ===========================================================================

# series_2 is NaN from position 46 onwards, so it is skipped in the folds
# whose test window falls entirely in that range.
_series_2_tail_nan = np.arange(50, 100, dtype=float)
_series_2_tail_nan[46:] = np.nan
series_dict_tail_nan = {
    "series_1": pd.Series(np.arange(50, dtype=float), index=_index, name="series_1"),
    "series_2": pd.Series(_series_2_tail_nan, index=_index, name="series_2"),
}


def test_output_backtesting_foundation_multiseries_gap():
    """
    Test multi-series backtesting with gap=2. The rows of each fold are
    step-major (all levels for step 1, then step 2, ...) and the first
    `len(levels_predict) * gap` rows are dropped, also in the folds where
    only series_1 is predicted (series_2 has no observed value in the test
    window of folds 2 and 3).
    """
    forecaster = make_forecaster()
    cv = TimeSeriesFold(
        steps=3,
        initial_train_size=38,
        refit=False,
        gap=2,
        allow_incomplete_fold=True,
        verbose=False,
    )
    metric, backtest_predictions = backtesting_foundation(
        forecaster=forecaster,
        series=series_dict_tail_nan,
        cv=cv,
        metric="mean_absolute_error",
        add_aggregated_metric=False,
        verbose=False,
        show_progress=False,
    )

    expected_metric = pd.DataFrame(
        {"levels": ["series_1", "series_2"], "mean_absolute_error": [44.0, 92.0]}
    )
    expected_index = pd.DatetimeIndex(
        ["2023-05-31"] * 2 + ["2023-06-30"] * 2 + ["2023-07-31"] * 2
        + ["2023-08-31"] * 2 + ["2023-09-30"] * 2 + ["2023-10-31"] * 2
        + ["2023-11-30", "2023-12-31", "2024-01-31", "2024-02-29"]
    )
    expected_predictions = pd.DataFrame(
        {
            "level": ["series_1", "series_2"] * 6 + ["series_1"] * 4,
            "fold": [0] * 6 + [1] * 6 + [2] * 3 + [3],
            "pred": [0.5] * 16,
        },
        index=expected_index,
    )

    expected_metric.insert(2, 'n_evaluated', [10, 6])
    pd.testing.assert_frame_equal(metric, expected_metric)
    expected_predictions.insert(2, 'step', [
        3, 3, 4, 4, 5, 5, 3, 3, 4, 4, 5, 5, 3, 4, 5, 3
    ])
    expected_predictions.insert(3, 'y_true', [
        40.0, 90.0, 41.0, 91.0, 42.0, 92.0, 43.0, 93.0, 44.0, 94.0, 45.0, 95.0, 46.0,
        47.0, 48.0, 49.0
    ])
    pd.testing.assert_frame_equal(backtest_predictions, expected_predictions)


def test_output_backtesting_foundation_multiseries_fold_stride():
    """
    Test multi-series backtesting with fold_stride=2 < steps=3 (overlapping
    test windows). Overlapping dates appear once per fold in the output, the
    metrics keep the last prediction of each date, and a series is skipped
    in the folds whose test window has no observed value (series_2 in folds
    4 and 5) while its NaN dates in earlier folds are masked.
    """
    forecaster = make_forecaster()
    cv = TimeSeriesFold(
        steps=3,
        initial_train_size=38,
        fold_stride=2,
        refit=False,
        gap=0,
        allow_incomplete_fold=True,
        verbose=False,
    )
    metric, backtest_predictions = backtesting_foundation(
        forecaster=forecaster,
        series=series_dict_tail_nan,
        cv=cv,
        metric="mean_absolute_error",
        add_aggregated_metric=False,
        verbose=False,
        show_progress=False,
    )

    expected_metric = pd.DataFrame(
        {"levels": ["series_1", "series_2"], "mean_absolute_error": [43.0, 91.0]}
    )
    expected_index = pd.DatetimeIndex(
        ["2023-03-31"] * 2 + ["2023-04-30"] * 2 + ["2023-05-31"] * 2
        + ["2023-05-31"] * 2 + ["2023-06-30"] * 2 + ["2023-07-31"] * 2
        + ["2023-07-31"] * 2 + ["2023-08-31"] * 2 + ["2023-09-30"] * 2
        + ["2023-09-30"] * 2 + ["2023-10-31"] * 2 + ["2023-11-30"] * 2
        + ["2023-11-30", "2023-12-31", "2024-01-31"]
        + ["2024-01-31", "2024-02-29"]
    )
    expected_predictions = pd.DataFrame(
        {
            "level": ["series_1", "series_2"] * 12 + ["series_1"] * 5,
            "fold": [0] * 6 + [1] * 6 + [2] * 6 + [3] * 6 + [4] * 3 + [5] * 2,
            "pred": [0.5] * 23 + [np.nan] + [0.5] * 5,
        },
        index=expected_index,
    )

    expected_metric.insert(2, 'n_evaluated', [12, 8])
    pd.testing.assert_frame_equal(metric, expected_metric)
    expected_predictions.insert(2, 'step', [
        1, 1, 2, 2, 3, 3, 1, 1, 2, 2, 3, 3, 1, 1, 2, 2, 3, 3, 1, 1, 2, 2, 3, 3, 1, 2,
        3, 1, 2
    ])
    expected_predictions.insert(3, 'y_true', [
        38.0, 88.0, 39.0, 89.0, 40.0, 90.0, 40.0, 90.0, 41.0, 91.0, 42.0, 92.0, 42.0,
        92.0, 43.0, 93.0, 44.0, 94.0, 44.0, 94.0, 45.0, 95.0, 46.0, np.nan, 46.0, 47.0,
        48.0, 48.0, 49.0
    ])
    pd.testing.assert_frame_equal(backtest_predictions, expected_predictions)


# ===========================================================================
# Multi-series, exogenous variables
# ===========================================================================

def test_output_backtesting_foundation_multiseries_exog():
    """
    Test backtesting in multi-series mode with exog as a per-series dict.
    FakePipeline ignores input data, so metric values are the same as without exog.
    """
    forecaster = make_forecaster()
    cv = TimeSeriesFold(
        steps=3,
        initial_train_size=38,
        refit=False,
        verbose=False,
    )
    with patch(
        "skforecast.model_selection._validation.deepcopy_forecaster",
        side_effect=deepcopy,
    ):
        metric, backtest_predictions = backtesting_foundation(
            forecaster=forecaster,
            series=series_wide,
            exog=exog_dict,
            cv=cv,
            metric="mean_absolute_error",
            add_aggregated_metric=False,
            verbose=False,
            show_progress=False,
        )

    assert metric.shape[0] == 2
    s1_mae = metric.loc[metric["levels"] == "series_1", "mean_absolute_error"].iloc[0]
    s2_mae = metric.loc[metric["levels"] == "series_2", "mean_absolute_error"].iloc[0]
    assert s1_mae == pytest.approx(43.0)
    assert s2_mae == pytest.approx(93.0)
    assert backtest_predictions.shape == (24, 5)


# ===========================================================================
# IgnoredArgumentWarning
# ===========================================================================

def test_backtesting_foundation_warns_IgnoredArgumentWarning_when_refit_True():
    """
    Test that an IgnoredArgumentWarning is raised when refit=True is passed,
    because foundation models are zero-shot and do not use refit.
    The warning fires when the user explicitly sets non-default values
    (refit=True or fixed_train_size=False), signalling they expect specific
    behaviour that does not apply to foundation models.
    """
    forecaster = make_forecaster()
    cv = TimeSeriesFold(
        steps=3,
        initial_train_size=38,
        refit=True,
        fixed_train_size=False,
        verbose=False,
    )
    with patch(
        "skforecast.model_selection._validation.deepcopy_forecaster",
        side_effect=deepcopy,
    ):
        with pytest.warns(
            IgnoredArgumentWarning,
            match="`refit` and `fixed_train_size` have no effect",
        ):
            backtesting_foundation(
                forecaster=forecaster,
                series=y,
                cv=cv,
                metric="mean_absolute_error",
                show_progress=False,
            )



# ===========================================================================
# Multi-series, heterogeneous series (different lengths, NaN, short exog)
# ===========================================================================

# Four monthly series over a 50-period span: `s1` is complete, `s2` has a NaN
# block at positions 40..43 (inside the test windows of folds 0 and 1 and at
# the end of the train span of fold 2), `s3` ends at position 41 and its exog
# ends with it, `s4` ends at position 29 (before the first test window).
_hetero_index = pd.date_range("2020-01-31", periods=50, freq="ME")
_s2_values = np.arange(50, 100, dtype=float)
_s2_values[40:44] = np.nan
series_dict_hetero = {
    "s1": pd.Series(np.arange(50, dtype=float), index=_hetero_index, name="s1"),
    "s2": pd.Series(_s2_values, index=_hetero_index, name="s2"),
    "s3": pd.Series(np.arange(100, 142, dtype=float), index=_hetero_index[:42], name="s3"),
    "s4": pd.Series(np.arange(200, 230, dtype=float), index=_hetero_index[:30], name="s4"),
}
exog_dict_hetero = {
    name: pd.DataFrame({"feat_a": np.arange(len(s), dtype=float)}, index=s.index)
    for name, s in series_dict_hetero.items()
}


def test_output_backtesting_foundation_multiseries_heterogeneous_series():
    """
    Test backtesting with series of different lengths, a NaN block and an
    exog that ends before the horizon. Every prediction is dated inside its
    fold, a series is predicted in a fold only if it has an actual value in
    the test window (`s2` is skipped in fold 1, `s3` after fold 1, `s4`
    always), the exog ending early is reindexed with a MissingValuesWarning,
    and the metric of a never predicted series is NaN.
    """
    forecaster = make_forecaster()
    cv = TimeSeriesFold(
        steps=3,
        initial_train_size=38,
        refit=False,
        verbose=False,
    )
    warn_msg = re.escape(
        "`exog` for series ['s3'] has been reindexed to match the expected "
        "forecast horizon. Missing timestamps were filled with NaN."
    )
    with patch(
        "skforecast.model_selection._validation.deepcopy_forecaster",
        side_effect=deepcopy,
    ), pytest.warns(MissingValuesWarning, match=warn_msg):
        metric, backtest_predictions = backtesting_foundation(
            forecaster=forecaster,
            series=series_dict_hetero,
            exog=exog_dict_hetero,
            cv=cv,
            metric="mean_absolute_error",
            add_aggregated_metric=False,
            verbose=False,
            show_progress=False,
        )

    expected_metric = pd.DataFrame(
        {
            "levels": ["s1", "s2", "s3", "s4"],
            "mean_absolute_error": [43.0, 94.0, 139.0, np.nan],
        }
    )
    expected_index = pd.DatetimeIndex(
        ["2023-03-31"] * 3 + ["2023-04-30"] * 3 + ["2023-05-31"] * 3
        + ["2023-06-30"] * 2 + ["2023-07-31"] * 2 + ["2023-08-31"] * 2
        + ["2023-09-30"] * 2 + ["2023-10-31"] * 2 + ["2023-11-30"] * 2
        + ["2023-12-31"] * 2 + ["2024-01-31"] * 2 + ["2024-02-29"] * 2
    )
    expected_predictions = pd.DataFrame(
        {
            "level": (
                ["s1", "s2", "s3"] * 3 + ["s1", "s3"] * 3 + ["s1", "s2"] * 6
            ),
            "fold": [0] * 9 + [1] * 6 + [2] * 6 + [3] * 6,
            "pred": [
                0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, np.nan, 0.5,
                0.5, 0.5, 0.5, np.nan, 0.5, np.nan,
                0.5, 0.5, 0.5, 0.5, 0.5, 0.5,
                0.5, 0.5, 0.5, 0.5, 0.5, 0.5,
            ],
        },
        index=expected_index,
    )

    expected_metric.insert(2, 'n_evaluated', [12, 8, 4, 0])
    pd.testing.assert_frame_equal(metric, expected_metric)
    expected_predictions.insert(2, 'step', [
        1, 1, 1, 2, 2, 2, 3, 3, 3, 1, 1, 2, 2, 3, 3, 1, 1, 2, 2, 3, 3, 1, 1, 2, 2, 3,
        3
    ])
    expected_predictions.insert(3, 'y_true', [
        38.0, 88.0, 138.0, 39.0, 89.0, 139.0, 40.0, np.nan, 140.0, 41.0, 141.0, 42.0,
        np.nan, 43.0, np.nan, 44.0, 94.0, 45.0, 95.0, 46.0, 96.0, 47.0, 97.0, 48.0,
        98.0, 49.0, 99.0
    ])
    pd.testing.assert_frame_equal(backtest_predictions, expected_predictions)


def test_output_backtesting_foundation_fold_skipped_when_no_levels_to_predict():
    """
    Test that a fold where none of the requested levels has an observed value
    in the test window is skipped and contributes no rows, while the other
    folds are predicted and the metric is computed (`s2` has a NaN block
    covering the whole test window of fold 1). No MissingValuesWarning is
    raised, there is nothing to evaluate in that fold.
    """
    forecaster = make_forecaster()
    cv = TimeSeriesFold(
        steps=3,
        initial_train_size=38,
        refit=False,
        verbose=False,
    )
    with patch(
        "skforecast.model_selection._validation.deepcopy_forecaster",
        side_effect=deepcopy,
    ), warnings.catch_warnings():
        warnings.simplefilter("error", category=MissingValuesWarning)
        metric, backtest_predictions = backtesting_foundation(
            forecaster=forecaster,
            series=series_dict_hetero,
            cv=cv,
            levels="s2",
            metric="mean_absolute_error",
            add_aggregated_metric=False,
            verbose=False,
            show_progress=False,
        )

    expected_metric = pd.DataFrame(
        {"levels": ["s2"], "mean_absolute_error": [94.0]}
    )
    expected_predictions = pd.DataFrame(
        {
            "level": ["s2"] * 9,
            "fold": [0, 0, 0, 2, 2, 2, 3, 3, 3],
            "pred": [0.5, 0.5, np.nan, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5],
        },
        index=pd.DatetimeIndex(
            ["2023-03-31", "2023-04-30", "2023-05-31",
             "2023-09-30", "2023-10-31", "2023-11-30",
             "2023-12-31", "2024-01-31", "2024-02-29"]
        ),
    )

    expected_metric.insert(2, 'n_evaluated', [8])
    pd.testing.assert_frame_equal(metric, expected_metric)
    expected_predictions.insert(2, 'step', [1, 2, 3, 1, 2, 3, 1, 2, 3])
    expected_predictions.insert(3, 'y_true', [
        88.0, 89.0, np.nan, 94.0, 95.0, 96.0, 97.0, 98.0, 99.0
    ])
    pd.testing.assert_frame_equal(backtest_predictions, expected_predictions)


def test_output_backtesting_foundation_level_dtype_when_fold_skipped_single_series():
    """
    Test that, with a single series, a skipped fold does not change the dtype
    of the `level` column: it is the text dtype of pandas (`object` in pandas
    2, `str` in pandas 3), as when no fold is skipped.
    """
    cv = TimeSeriesFold(
        steps=3,
        initial_train_size=38,
        refit=False,
        verbose=False,
    )
    with patch(
        "skforecast.model_selection._validation.deepcopy_forecaster",
        side_effect=deepcopy,
    ):
        _, backtest_predictions = backtesting_foundation(
            forecaster=make_forecaster(),
            series=series_dict_hetero["s2"],
            cv=cv,
            metric="mean_absolute_error",
            verbose=False,
            show_progress=False,
        )

    assert backtest_predictions["fold"].unique().tolist() == [0, 2, 3]
    assert backtest_predictions["level"].dtype == pd.Series(["s2"]).dtype


def test_output_backtesting_foundation_all_folds_skipped():
    """
    Test that, when the requested level ends before every test window, every
    fold is skipped without a MissingValuesWarning (there is nothing to
    evaluate), the predictions DataFrame is empty but keeps its columns and
    the metric is None (backtesting_forecaster_multiseries raises a
    ValueError instead).
    """
    forecaster = make_forecaster()
    cv = TimeSeriesFold(
        steps=3,
        initial_train_size=38,
        refit=False,
        verbose=False,
    )
    with patch(
        "skforecast.model_selection._validation.deepcopy_forecaster",
        side_effect=deepcopy,
    ), warnings.catch_warnings():
        warnings.simplefilter("error", category=MissingValuesWarning)
        metric, backtest_predictions = backtesting_foundation(
            forecaster=forecaster,
            series=series_dict_hetero,
            cv=cv,
            levels="s4",
            metric="mean_absolute_error",
            add_aggregated_metric=False,
            verbose=False,
            show_progress=False,
        )

    expected_metric = pd.DataFrame(
        {"levels": ["s4"], "mean_absolute_error": [None]}
    )

    expected_metric.insert(2, 'n_evaluated', [0])
    pd.testing.assert_frame_equal(metric, expected_metric)
    assert backtest_predictions.empty
    assert list(backtest_predictions.columns) == ["level", "fold", "step", "y_true", "pred"]


def test_output_backtesting_foundation_series_skipped_when_context_window_all_nan():
    """
    Test that a series is not predicted in a fold when the last
    `context_length` observations before the train end are all NaN, even if
    it has observed values in the test window (`s5` has NaN at positions
    20..37 and `context_length=10`, so its fold 0 context is entirely NaN),
    that it is predicted in the later folds once its context has values, and
    that a MissingValuesWarning names it, also when the fold is skipped
    because it was the only level to predict. The series is skipped before
    calling `predict`, which therefore does not warn about it.
    """
    _s5_values = np.arange(100, 150, dtype=float)
    _s5_values[20:38] = np.nan
    series_dict_nan_context = {
        "s1": series_dict_hetero["s1"],
        "s5": pd.Series(_s5_values, index=_hetero_index, name="s5"),
    }
    forecaster = make_forecaster(context_length=10)
    cv = TimeSeriesFold(
        steps=3,
        initial_train_size=38,
        refit=False,
        verbose=False,
    )
    warn_msg = re.escape(
        "  - No observed values in the context window: 's5' (folds 0)."
    )
    with pytest.warns(MissingValuesWarning, match=warn_msg) as record:
        metric, backtest_predictions = backtesting_foundation(
            forecaster=forecaster,
            series=series_dict_nan_context,
            cv=cv,
            metric="mean_absolute_error",
            add_aggregated_metric=False,
            verbose=False,
            show_progress=False,
        )

    assert not any(
        "have no observed values in their context" in str(w.message)
        for w in record
    )
    expected_metric = pd.DataFrame(
        {"levels": ["s1", "s5"], "mean_absolute_error": [43.0, 144.5]}
    )
    expected_index = pd.DatetimeIndex(
        ["2023-03-31", "2023-04-30", "2023-05-31"]
        + ["2023-06-30"] * 2 + ["2023-07-31"] * 2 + ["2023-08-31"] * 2
        + ["2023-09-30"] * 2 + ["2023-10-31"] * 2 + ["2023-11-30"] * 2
        + ["2023-12-31"] * 2 + ["2024-01-31"] * 2 + ["2024-02-29"] * 2
    )
    expected_predictions = pd.DataFrame(
        {
            "level": ["s1"] * 3 + ["s1", "s5"] * 9,
            "fold": [0] * 3 + [1] * 6 + [2] * 6 + [3] * 6,
            "pred": [0.5] * 21,
        },
        index=expected_index,
    )

    expected_metric.insert(2, 'n_evaluated', [12, 9])
    pd.testing.assert_frame_equal(metric, expected_metric)
    expected_predictions.insert(2, 'step', [
        1, 2, 3, 1, 1, 2, 2, 3, 3, 1, 1, 2, 2, 3, 3, 1, 1, 2, 2, 3, 3
    ])
    expected_predictions.insert(3, 'y_true', [
        38.0, 39.0, 40.0, 41.0, 141.0, 42.0, 142.0, 43.0, 143.0, 44.0, 144.0, 45.0,
        145.0, 46.0, 146.0, 47.0, 147.0, 48.0, 148.0, 49.0, 149.0
    ])
    pd.testing.assert_frame_equal(backtest_predictions, expected_predictions)

    with pytest.warns(MissingValuesWarning, match=warn_msg):
        backtesting_foundation(
            forecaster=forecaster,
            series=series_dict_nan_context,
            cv=cv,
            levels="s5",
            metric="mean_absolute_error",
            add_aggregated_metric=False,
            verbose=False,
            show_progress=False,
        )


def test_output_backtesting_foundation_series_predicted_when_context_has_one_observation():
    """
    Test a series with a single observation in the context window of a fold
    is predicted in that fold: foundation models need no window to create
    predictors, so one observation is enough. `series_2` starts at the last
    position of the training set of fold 0.
    """
    series = {
        "series_1": series_dict["series_1"],
        "series_2": series_dict["series_2"].iloc[37:],
    }
    forecaster = make_forecaster()
    cv = TimeSeriesFold(
        steps=3,
        initial_train_size=38,
        refit=False,
        verbose=False,
    )
    with patch(
        "skforecast.model_selection._validation.deepcopy_forecaster",
        side_effect=deepcopy,
    ):
        metric, backtest_predictions = backtesting_foundation(
            forecaster=forecaster,
            series=series,
            cv=cv,
            metric="mean_absolute_error",
            add_aggregated_metric=False,
            verbose=False,
            show_progress=False,
        )

    expected_metric = pd.DataFrame(
        {
            "levels": ["series_1", "series_2"],
            "mean_absolute_error": [43.0, 93.0],
        }
    )
    expected_predictions = pd.DataFrame(
        {
            "level": ["series_1", "series_2"] * 12,
            "fold": np.repeat([0, 1, 2, 3], 6),
            "pred": np.full(24, 0.5),
        },
        index=_test_index.repeat(2),
    )

    expected_metric.insert(2, 'n_evaluated', [12, 12])
    pd.testing.assert_frame_equal(metric, expected_metric)
    expected_predictions.insert(2, 'step', [
        1, 1, 2, 2, 3, 3, 1, 1, 2, 2, 3, 3, 1, 1, 2, 2, 3, 3, 1, 1, 2, 2, 3, 3
    ])
    expected_predictions.insert(3, 'y_true', [
        38.0, 88.0, 39.0, 89.0, 40.0, 90.0, 41.0, 91.0, 42.0, 92.0, 43.0, 93.0, 44.0,
        94.0, 45.0, 95.0, 46.0, 96.0, 47.0, 97.0, 48.0, 98.0, 49.0, 99.0
    ])
    pd.testing.assert_frame_equal(backtest_predictions, expected_predictions)


def test_output_backtesting_foundation_initial_train_size_greater_than_longest_series():
    """
    Test backtesting when the series do not cover the same period and
    `initial_train_size` (35) is greater than the length of the longest series
    (30) but smaller than the span of the series (50), over which the folds
    are built. `series_1` ends before the end of the training set, so it is
    never predicted and its metric is NaN.
    """
    series = {
        "series_1": series_dict["series_1"].iloc[:30],
        "series_2": series_dict["series_2"].iloc[20:],
    }
    forecaster = make_forecaster()
    cv = TimeSeriesFold(
        steps=5,
        initial_train_size=35,
        refit=False,
        verbose=False,
    )
    with patch(
        "skforecast.model_selection._validation.deepcopy_forecaster",
        side_effect=deepcopy,
    ):
        metric, backtest_predictions = backtesting_foundation(
            forecaster=forecaster,
            series=series,
            cv=cv,
            metric="mean_absolute_error",
            add_aggregated_metric=False,
            verbose=False,
            show_progress=False,
        )

    expected_metric = pd.DataFrame(
        {
            "levels": ["series_1", "series_2"],
            "mean_absolute_error": [np.nan, 91.5],
        }
    )
    expected_predictions = pd.DataFrame(
        {
            "level": ["series_2"] * 15,
            "fold": np.repeat([0, 1, 2], 5),
            "pred": np.full(15, 0.5),
        },
        index=_index[35:],
    )

    expected_metric.insert(2, 'n_evaluated', [0, 15])
    pd.testing.assert_frame_equal(metric, expected_metric)
    expected_predictions.insert(2, 'step', [
        1, 2, 3, 4, 5, 1, 2, 3, 4, 5, 1, 2, 3, 4, 5
    ])
    expected_predictions.insert(3, 'y_true', [
        85.0, 86.0, 87.0, 88.0, 89.0, 90.0, 91.0, 92.0, 93.0, 94.0, 95.0, 96.0, 97.0,
        98.0, 99.0
    ])
    pd.testing.assert_frame_equal(backtest_predictions, expected_predictions)


def test_output_backtesting_foundation_fold_skipped_when_series_end_and_start_late():
    """
    Test a panel where a series ends ('s4' ends in the test set of fold 0)
    and another starts late ('s6' starts at the test start of fold 1). No
    series has a context window in fold 1, so it is skipped and listed in the
    MissingValuesWarning, while the folds before and after it are predicted.
    """
    series_dict_end_start = {
        "s4": pd.Series(
            np.arange(200, 240, dtype=float), index=_hetero_index[:40], name="s4"
        ),
        "s6": pd.Series(
            np.arange(300, 309, dtype=float), index=_hetero_index[41:], name="s6"
        ),
    }
    forecaster = make_forecaster()
    cv = TimeSeriesFold(
        steps=3,
        initial_train_size=38,
        refit=False,
        verbose=False,
    )
    warn_msg = re.escape(
        "  - No observed values in the context window: 's6' (folds 1).\n"
        "\nFolds skipped, no level can be predicted in them: 1."
    )
    with patch(
        "skforecast.model_selection._validation.deepcopy_forecaster",
        side_effect=deepcopy,
    ), pytest.warns(MissingValuesWarning, match=warn_msg):
        metric, backtest_predictions = backtesting_foundation(
            forecaster=forecaster,
            series=series_dict_end_start,
            cv=cv,
            metric="mean_absolute_error",
            verbose=False,
            show_progress=False,
        )

    expected_metric = pd.DataFrame(
        {
            "levels": ["s4", "s6", "average", "weighted_average", "pooling"],
            "mean_absolute_error": [238.0, 305.0, 271.5, 288.25, 288.25],
        }
    )
    expected_predictions = pd.DataFrame(
        {
            "level": ["s4"] * 3 + ["s6"] * 6,
            "fold": [0] * 3 + [2] * 3 + [3] * 3,
            "pred": [0.5, 0.5, np.nan, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5],
        },
        index=pd.DatetimeIndex(
            ["2023-03-31", "2023-04-30", "2023-05-31",
             "2023-09-30", "2023-10-31", "2023-11-30",
             "2023-12-31", "2024-01-31", "2024-02-29"]
        ),
    )

    expected_metric.insert(2, 'n_evaluated', [2, 6, 8, 8, 8])
    pd.testing.assert_frame_equal(metric, expected_metric)
    expected_predictions.insert(2, 'step', [1, 2, 3, 1, 2, 3, 1, 2, 3])
    expected_predictions.insert(3, 'y_true', [
        238.0, 239.0, np.nan, 303.0, 304.0, 305.0, 306.0, 307.0, 308.0
    ])
    pd.testing.assert_frame_equal(backtest_predictions, expected_predictions)


@pytest.mark.parametrize(
    "quantiles",
    [None, [0.1, 0.5, 0.9]],
    ids=lambda quantiles: f"quantiles: {quantiles}"
)
def test_output_backtesting_foundation_single_step_y_true_and_n_evaluated(quantiles):
    """
    Test the columns `step` and `y_true` of the predictions and `n_evaluated`
    of the metrics with a single series, `gap`, overlapping folds and an
    incomplete last fold. With `quantiles`, `pred` comes before the quantile
    columns and the metrics, and `n_evaluated`, use it. The date without a
    true value is left out of the metrics: the metric is the one calculated
    by hand without it.
    """
    y_nan = y.copy()
    y_nan.iloc[45] = np.nan
    forecaster = make_forecaster()
    cv = TimeSeriesFold(
        steps                 = 4,
        initial_train_size    = 38,
        fold_stride           = 3,
        gap                   = 1,
        allow_incomplete_fold = True,
        verbose               = False,
    )

    with patch(
        "skforecast.model_selection._validation.deepcopy_forecaster",
        side_effect=deepcopy,
    ):
        metric, backtest_predictions = backtesting_foundation(
            forecaster    = forecaster,
            series        = y_nan,
            cv            = cv,
            metric        = "mean_absolute_error",
            quantiles     = quantiles,
            verbose       = False,
            show_progress = False,
        )

    prediction_columns = (
        ["pred"] if quantiles is None else ["pred", "q_0.1", "q_0.5", "q_0.9"]
    )
    assert backtest_predictions.columns.tolist() == [
        "level", "fold", "step", "y_true", *prediction_columns
    ]
    expected_step = backtest_predictions.groupby("fold").cumcount() + 2
    np.testing.assert_array_equal(backtest_predictions["step"], expected_step)
    assert backtest_predictions["step"].max() == 5
    np.testing.assert_array_equal(
        backtest_predictions["y_true"], y_nan.loc[backtest_predictions.index].to_numpy()
    )
    # Dates 39 to 49 are predicted (the first one is the gap); 45 has no value.
    assert metric.loc[0, "n_evaluated"] == 10
    predictions_metrics = backtest_predictions.loc[
        ~backtest_predictions.index.duplicated(keep="last")
    ]
    predictions_metrics = predictions_metrics.loc[predictions_metrics["y_true"].notna()]
    expected_mae = np.mean(
        np.abs(predictions_metrics["y_true"] - predictions_metrics["pred"])
    )
    assert metric.loc[0, "mean_absolute_error"] == pytest.approx(expected_mae)


def test_output_backtesting_foundation_multiseries_step_y_true_and_n_evaluated():
    """
    Test the columns `step` and `y_true` of the predictions and `n_evaluated`
    of the metrics in multi-series mode, with `gap` and a series with missing
    values in the test set: their predictions (`pred` and the quantiles) are
    NaN, and `n_evaluated` is the sum over the levels in the aggregated rows.
    """
    series = series_wide.copy()
    series.iloc[[42, 43], 1] = np.nan
    forecaster = make_forecaster()
    cv = TimeSeriesFold(
        steps              = 4,
        initial_train_size = 38,
        gap                = 2,
        verbose            = False,
    )
    with patch(
        "skforecast.model_selection._validation.deepcopy_forecaster",
        side_effect=deepcopy,
    ):
        metric, backtest_predictions = backtesting_foundation(
            forecaster    = forecaster,
            series        = series,
            cv            = cv,
            metric        = "mean_absolute_error",
            quantiles     = [0.1, 0.5, 0.9],
            verbose       = False,
            show_progress = False,
        )

    assert backtest_predictions.columns.tolist() == [
        "level", "fold", "step", "y_true", "pred", "q_0.1", "q_0.5", "q_0.9"
    ]
    assert backtest_predictions["step"].min() == 3
    assert backtest_predictions["step"].max() == 6
    expected_y_true = [
        series.loc[date, level]
        for date, level in zip(backtest_predictions.index, backtest_predictions["level"])
    ]
    np.testing.assert_array_equal(backtest_predictions["y_true"], expected_y_true)
    is_not_observed = backtest_predictions["y_true"].isna()
    assert is_not_observed.sum() == 2
    assert (
        backtest_predictions.loc[is_not_observed, ["pred", "q_0.1", "q_0.5", "q_0.9"]]
        .isna().all().all()
    )

    # 10 dates predicted per series (12 test dates, 2 of gap); 2 missing in series_2.
    assert metric.set_index("levels")["n_evaluated"].to_dict() == {
        "series_1": 10, "series_2": 8, "average": 18, "weighted_average": 18,
        "pooling": 18
    }


def test_output_backtesting_foundation_MissingValuesWarning_when_predicted_dates_not_in_series():
    """
    Test that the predicted dates that are not in the series get NaN in
    `y_true` and `step` and are left out of the metrics, with a
    MissingValuesWarning. `predict` is patched so that the dates of the last
    two folds are one hour later.
    """
    forecaster = make_forecaster()
    cv = TimeSeriesFold(steps=3, initial_train_size=38, refit=False)

    warn_msg = re.escape(
        "The index of the series does not contain 6 of the predicted "
        "dates (the first is 2023-09-30 01:00:00)"
    )
    with (
        patch.object(
            ForecasterFoundation, "predict",
            predict_shifted(ForecasterFoundation.predict, start=y.index[44])
        ),
        patch(
            "skforecast.model_selection._validation.deepcopy_forecaster",
            side_effect=deepcopy,
        ),
    ):
        with pytest.warns(MissingValuesWarning, match=warn_msg):
            metric, backtest_predictions = backtesting_foundation(
                forecaster    = forecaster,
                series        = y,
                cv            = cv,
                metric        = "mean_absolute_error",
                verbose       = False,
                show_progress = False,
            )

    expected_metric = pd.DataFrame(
        {"mean_absolute_error": [40.0], "n_evaluated": [6]}
    )

    pd.testing.assert_frame_equal(metric, expected_metric)
    np.testing.assert_array_equal(
        backtest_predictions["step"], np.array([1., 2., 3.] * 2 + [np.nan] * 6)
    )
    np.testing.assert_array_equal(
        backtest_predictions["y_true"],
        np.array([38., 39., 40., 41., 42., 43.] + [np.nan] * 6)
    )


# ===========================================================================
# Columns declared in past_only_exog
# ===========================================================================

@pytest.mark.parametrize(
    "past_only_exog, expected_future_covariates",
    [(None, ["feat_a", "feat_b"]), ("feat_b", ["feat_a"])],
    ids=lambda value: f"{value}",
)
def test_backtesting_foundation_past_only_exog_never_passed_as_future_covariate(
    monkeypatch, past_only_exog, expected_future_covariates
):
    """
    Test that, in every fold and for every series, a column declared in
    `past_only_exog` reaches the backend as a past covariate only, while the
    undeclared columns are also passed as future covariates. Without a
    declaration every column is a future covariate. The exog passed by the
    user is not modified.
    """
    calls = record_pipeline_inputs(monkeypatch)
    forecaster = ForecasterFoundation(
        estimator=FoundationModel(
            "autogluon/chronos-2-small", context_length=24,
            past_only_exog=past_only_exog,
        )
    )
    exog_two_columns = {
        name: series_exog.assign(feat_b=series_exog["feat_a"] * 10)
        for name, series_exog in exog_dict.items()
    }
    cv = TimeSeriesFold(steps=3, initial_train_size=38, refit=False, verbose=False)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        metric, backtest_predictions = backtesting_foundation(
            forecaster=forecaster,
            series=series_dict,
            exog=exog_two_columns,
            cv=cv,
            metric="mean_absolute_error",
            add_aggregated_metric=False,
            verbose=False,
            show_progress=False,
        )

    assert len(calls) == 4
    for inputs in calls:
        assert len(inputs) == 2
        for series_input in inputs:
            assert sorted(series_input["past_covariates"]) == ["feat_a", "feat_b"]
            assert (
                sorted(series_input["future_covariates"]) == expected_future_covariates
            )
    assert backtest_predictions.shape == (24, 5)
    assert list(exog_two_columns["series_1"].columns) == ["feat_a", "feat_b"]


@pytest.mark.parametrize(
    "exog_backtesting, available_names",
    [(exog_dict, ["feat_a"]), (None, [])],
    ids=["exog_without_the_name", "no_exog"],
)
def test_backtesting_foundation_ValueError_when_past_only_exog_not_in_exog(
    exog_backtesting, available_names
):
    """
    Test that backtesting_foundation raises ValueError before predicting any
    fold when a name declared in `past_only_exog` is not a column of the
    exog of any series, also when no exog is passed.
    """
    forecaster = make_forecaster(past_only_exog="typo")
    cv = TimeSeriesFold(steps=3, initial_train_size=38, refit=False, verbose=False)

    err_msg = re.escape(
        f"`past_only_exog` contains names that are not in the historical "
        f"exog of any series: ['typo']. Available exog columns: "
        f"{available_names}."
    )
    with pytest.raises(ValueError, match=err_msg):
        backtesting_foundation(
            forecaster=forecaster,
            series=series_dict,
            exog=exog_backtesting,
            cv=cv,
            metric="mean_absolute_error",
            verbose=False,
            show_progress=False,
        )


def test_output_backtesting_foundation_bool_exog_when_series_ends_inside_test_window(
    monkeypatch
):
    """
    Test backtesting_foundation with a bool exog column, a backend that only
    accepts numeric covariates (TimesFM 3.0) and a series that ends inside a
    test window. The future exog of that series lacks the timestamps after
    its end, so the bool column becomes object when it is aligned to the
    forecast horizon: it must reach the backend as numeric values, with NaN
    in the missing timestamps.
    """
    received = []

    class RecordingForecaster(FakeTimesFM3Forecaster):

        def predict_batch(self, contexts, horizon, **kwargs):
            received.append(kwargs["past_future_covariates"])
            return super().predict_batch(contexts, horizon, **kwargs)

    def load_model(self):
        if self._model is None:
            self._model = RecordingForecaster()

    monkeypatch.setattr(TimesFM3Adapter, "_load_model", load_model)
    index = pd.date_range("2020-01-01", periods=20, freq="D")
    series = {
        "s1": pd.Series(np.arange(20, dtype=float), index=index, name="s1"),
        "s2": pd.Series(np.arange(17, dtype=float), index=index[:17], name="s2"),
    }
    exog_bool = pd.DataFrame({"promo": np.arange(20) % 2 == 0}, index=index)
    forecaster = ForecasterFoundation(
        estimator=FoundationModel("google/timesfm-3.0-pytorch", context_length=8)
    )
    cv = TimeSeriesFold(steps=4, initial_train_size=12, verbose=False)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", MissingValuesWarning)
        metric, backtest_predictions = backtesting_foundation(
            forecaster=forecaster,
            series=series,
            exog=exog_bool,
            cv=cv,
            metric="mean_absolute_error",
            verbose=False,
            show_progress=False,
        )

    promo = [1.0, 0.0] * 6
    expected = [
        [promo, promo],
        [promo, promo[:9] + [np.nan] * 3],
    ]
    assert len(received) == 2
    for fold_received, fold_expected in zip(received, expected):
        for covariates, covariates_expected in zip(fold_received, fold_expected):
            assert covariates.dtype == np.float32
            np.testing.assert_array_equal(
                covariates, np.array([covariates_expected], dtype=np.float32)
            )
    assert backtest_predictions["level"].tolist() == ["s1", "s2"] * 8
    assert backtest_predictions["pred"].isna().tolist() == (
        [False] * 10 + [False, True] * 3
    )
    assert exog_bool["promo"].dtype == bool


# ===========================================================================
# Point forecast with quantiles
# ===========================================================================

@pytest.mark.parametrize(
    "series",
    [y, series_dict],
    ids=["single_series", "multiseries"],
)
def test_output_backtesting_foundation_metric_same_with_and_without_quantiles_when_point_is_mean(
    series
):
    """
    Test that, with an adapter whose point forecast is not the 0.5 quantile
    (Nori with the default `point_estimate='mean'`, whose fake backend
    returns the mean of the context), `pred` and the metric are the same with
    and without `quantiles`, and the quantile columns follow `pred`.
    """
    forecaster = ForecasterFoundation(estimator=FoundationModel("Synthefy/Nori"))
    forecaster.estimator.adapter._model = FakeNoriRegressor()
    cv = TimeSeriesFold(
        steps=3,
        initial_train_size=38,
        verbose=False,
    )
    metric, backtest_predictions = backtesting_foundation(
        forecaster=forecaster,
        series=series,
        cv=cv,
        metric="mean_absolute_error",
        show_progress=False,
    )
    metric_quantiles, backtest_predictions_quantiles = backtesting_foundation(
        forecaster=forecaster,
        series=series,
        cv=cv,
        metric="mean_absolute_error",
        quantiles=[0.1, 0.9],
        show_progress=False,
    )

    assert backtest_predictions_quantiles.columns.tolist() == [
        "level", "fold", "step", "y_true", "pred", "q_0.1", "q_0.9"
    ]
    assert not np.allclose(backtest_predictions["pred"].to_numpy(), 0.5)
    pd.testing.assert_frame_equal(
        backtest_predictions_quantiles[backtest_predictions.columns],
        backtest_predictions,
    )
    np.testing.assert_array_equal(
        backtest_predictions_quantiles["q_0.1"].to_numpy(), 0.1
    )
    np.testing.assert_array_equal(
        backtest_predictions_quantiles["q_0.9"].to_numpy(), 0.9
    )
    pd.testing.assert_frame_equal(
        metric_quantiles.drop(columns=["coverage", "interval_width"]), metric
    )


@pytest.mark.parametrize(
    "quantiles, expected_columns",
    [
        ([0.9, 0.1], ["q_0.9", "q_0.1"]),
        ((0.1, 0.9), ["q_0.1", "q_0.9"]),
    ],
    ids=["unsorted_list", "tuple"],
)
def test_output_backtesting_foundation_quantiles_in_requested_order_without_median(
    quantiles, expected_columns
):
    """
    Test that the quantile columns follow `pred` in the requested order,
    also when `quantiles` is a tuple, without adding the 0.5 quantile and
    without warnings, and that the interval metrics use the 2 quantiles.
    """
    forecaster = make_forecaster()
    cv = TimeSeriesFold(
        steps=3,
        initial_train_size=38,
        verbose=False,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        metric, backtest_predictions = backtesting_foundation(
            forecaster=forecaster,
            series=y,
            cv=cv,
            metric="mean_absolute_error",
            quantiles=quantiles,
            show_progress=False,
        )

    assert backtest_predictions.columns.tolist() == [
        "level", "fold", "step", "y_true", "pred", *expected_columns
    ]
    expected_metric = pd.DataFrame({
        "mean_absolute_error": [43.0],
        "coverage": [0.0],
        "interval_width": [0.8000000000000002],
        "n_evaluated": [12],
    })
    pd.testing.assert_frame_equal(metric, expected_metric)


def test_output_backtesting_foundation_no_interval_metrics_when_single_quantile():
    """
    Test that, with a single quantile level, the predictions have `pred` and
    that level, and the metrics have no interval metrics, since the 0.5
    quantile is not added to be used as the other bound.
    """
    forecaster = make_forecaster()
    cv = TimeSeriesFold(
        steps=3,
        initial_train_size=38,
        verbose=False,
    )
    metric, backtest_predictions = backtesting_foundation(
        forecaster=forecaster,
        series=y,
        cv=cv,
        metric="mean_absolute_error",
        quantiles=[0.9],
        show_progress=False,
    )

    assert backtest_predictions.columns.tolist() == [
        "level", "fold", "step", "y_true", "pred", "q_0.9"
    ]
    expected_metric = pd.DataFrame({
        "mean_absolute_error": [43.0],
        "n_evaluated": [12],
    })
    pd.testing.assert_frame_equal(metric, expected_metric)


def test_output_backtesting_foundation_quantiles_when_first_fold_skipped():
    """
    Test that, when the first fold is skipped (the only level has no value
    in its test window), the empty frame of that fold keeps the columns of
    the others, `pred` before the quantiles, so the output keeps that order.
    """
    values = np.arange(50, dtype=float)
    values[38:41] = np.nan
    series = {
        "s1": pd.Series(np.arange(50, dtype=float), index=_index, name="s1"),
        "s2": pd.Series(values, index=_index, name="s2"),
    }
    forecaster = make_forecaster()
    cv = TimeSeriesFold(
        steps=3,
        initial_train_size=38,
        verbose=False,
    )
    metric, backtest_predictions = backtesting_foundation(
        forecaster=forecaster,
        series=series,
        cv=cv,
        levels="s2",
        metric="mean_absolute_error",
        quantiles=[0.1, 0.9],
        add_aggregated_metric=False,
        show_progress=False,
    )

    assert backtest_predictions.columns.tolist() == [
        "level", "fold", "step", "y_true", "pred", "q_0.1", "q_0.9"
    ]
    assert backtest_predictions["fold"].unique().tolist() == [1, 2, 3]
    assert backtest_predictions["level"].dtype == pd.Series(["s2"]).dtype
    np.testing.assert_array_equal(backtest_predictions["pred"].to_numpy(), 0.5)
    assert metric.loc[0, "n_evaluated"] == 9
    assert metric.loc[0, "mean_absolute_error"] == pytest.approx(
        np.mean(np.abs(values[41:50] - 0.5))
    )


def test_backtesting_foundation_loads_the_weights_from_the_location_in_model(
    monkeypatch
):
    """
    Test that backtesting_foundation predicts with the weights loaded from
    the location passed in `model`, not from `model_id`.
    """

    loaded_from = []

    def load_pipeline(self):
        if self._model is None:
            loaded_from.append(self._weights_source())
            self._model = FakePipeline()

    monkeypatch.setattr(ChronosAdapter, "_load_pipeline", load_pipeline)

    forecaster = ForecasterFoundation(
        estimator=FoundationModel(
            "autogluon/chronos-2-small", model="my-user/my-chronos"
        )
    )
    cv = TimeSeriesFold(steps=5, initial_train_size=40)
    backtesting_foundation(
        forecaster=forecaster,
        series=y,
        cv=cv,
        metric="mean_absolute_error",
        show_progress=False,
    )

    assert len(loaded_from) > 0
    assert set(loaded_from) == {"my-user/my-chronos"}


def test_output_backtesting_foundation_when_quantile_repeated_and_missing_y_true():
    """
    Test that a repeated quantile, which has only one column in the
    predictions, does not raise an error when a date has no observed value
    (its predictions are set to NaN).
    """
    series = series_wide.copy()
    series.iloc[40, 0] = np.nan
    _, backtest_predictions = backtesting_foundation(
        forecaster=make_forecaster(),
        series=series,
        cv=TimeSeriesFold(steps=3, initial_train_size=38, verbose=False),
        metric="mean_absolute_error",
        quantiles=[0.1, 0.1],
        show_progress=False,
    )

    assert backtest_predictions.columns.tolist() == [
        "level", "fold", "step", "y_true", "pred", "q_0.1"
    ]
    assert backtest_predictions[["pred", "q_0.1"]].isna().sum().tolist() == [1, 1]


# ===========================================================================
# Interval
# ===========================================================================

def test_backtesting_foundation_ValueError_when_quantiles_and_interval():
    """
    Test that ValueError is raised when `quantiles` and `interval` are both
    provided.
    """
    err_msg = re.escape(
        "`quantiles` and `interval` cannot be used together. Use `interval` "
        "to return `lower_bound` and `upper_bound`, or `quantiles` to return "
        "one column per quantile."
    )
    with pytest.raises(ValueError, match=err_msg):
        backtesting_foundation(
            forecaster=make_forecaster(),
            series=y,
            cv=TimeSeriesFold(steps=3, initial_train_size=38, verbose=False),
            metric="mean_absolute_error",
            quantiles=[0.1, 0.9],
            interval=0.8,
            show_progress=False,
        )


@pytest.mark.parametrize(
    "interval, error",
    [([0.1, 0.5, 0.9], ValueError), (1.5, ValueError), ("bootstrapping", TypeError)],
    ids=lambda dt: f"{dt}",
)
def test_backtesting_foundation_error_when_interval_not_valid_and_all_folds_skipped(
    interval, error
):
    """
    Test that a value of `interval` that is not valid raises an error also
    when every fold is skipped (`s4` ends before every test window), so
    `predict_interval` is never called.
    """
    with pytest.raises(error, match="`interval` must"):
        backtesting_foundation(
            forecaster=make_forecaster(),
            series=series_dict_hetero,
            cv=TimeSeriesFold(steps=3, initial_train_size=38, verbose=False),
            levels="s4",
            metric="mean_absolute_error",
            interval=interval,
            show_progress=False,
        )


@pytest.mark.parametrize(
    "interval",
    [0.8, np.float32(0.8), [0.1, 0.9], (0.1, 0.9)],
    ids=["float", "float32", "list", "tuple"],
)
def test_output_backtesting_foundation_single_interval(interval):
    """
    Test the predictions and the metrics with `interval`, as a nominal
    coverage or as two quantiles. The fake model predicts each quantile as
    its own value.
    """
    metric, backtest_predictions = backtesting_foundation(
        forecaster=make_forecaster(),
        series=y,
        cv=TimeSeriesFold(steps=3, initial_train_size=38, verbose=False),
        metric="mean_absolute_error",
        interval=interval,
        show_progress=False,
    )

    assert backtest_predictions.columns.tolist() == [
        "level", "fold", "step", "y_true", "pred", "lower_bound", "upper_bound"
    ]
    assert backtest_predictions.shape == (12, 7)
    np.testing.assert_array_almost_equal(
        backtest_predictions[["pred", "lower_bound", "upper_bound"]].to_numpy(),
        np.tile([0.5, 0.1, 0.9], (12, 1)),
    )
    expected_metric = pd.DataFrame({
        "mean_absolute_error": [43.0],
        "coverage": [0.0],
        "interval_width": [0.8],
        "n_evaluated": [12],
    })
    pd.testing.assert_frame_equal(metric, expected_metric)


@pytest.mark.parametrize(
    "cv_kwargs",
    [{}, {"gap": 2}, {"fold_stride": 1}],
    ids=["no_gap", "gap", "overlapping_folds"],
)
@pytest.mark.parametrize(
    "series, levels",
    [(series_dict_hetero["s1"], None),
     (series_dict_hetero, None),
     (series_dict_hetero, "s4")],
    ids=["single_series", "multiseries", "all_folds_skipped"],
)
@pytest.mark.parametrize(
    "model_id, backend",
    [("autogluon/chronos-2-small", FakePipeline),
     ("Synthefy/Nori", FakeNoriRegressor)],
    ids=["point_is_median", "point_is_mean"],
)
def test_output_backtesting_foundation_interval_same_as_quantiles(
    model_id, backend, series, levels, cv_kwargs
):
    """
    Test that `interval=0.8` returns the same predictions and metrics as
    `quantiles=[0.1, 0.9]`, with the names `lower_bound` and `upper_bound`:
    with series of different lengths and missing values (the bounds of the
    dates without `y_true` are NaN), folds skipped, `gap` and overlapping
    folds. With Nori, `pred` is the mean, not the 0.5 quantile.
    """
    results = []
    for kwargs in ({"interval": 0.8}, {"quantiles": [0.1, 0.9]}):
        forecaster = ForecasterFoundation(estimator=FoundationModel(model_id))
        forecaster.estimator.adapter._model = backend()
        results.append(
            backtesting_foundation(
                forecaster=forecaster,
                series=series,
                cv=TimeSeriesFold(
                    steps=3, initial_train_size=38, verbose=False, **cv_kwargs
                ),
                levels=levels,
                metric="mean_absolute_error",
                show_progress=False,
                suppress_warnings=True,
                **kwargs,
            )
        )
    (metric, predictions), (metric_quantiles, predictions_quantiles) = results

    assert predictions.empty == (levels == "s4")
    if isinstance(series, dict) and levels is None:
        assert predictions["y_true"].isna().any()
    pd.testing.assert_frame_equal(metric, metric_quantiles)
    pd.testing.assert_frame_equal(
        predictions,
        predictions_quantiles.rename(
            columns={"q_0.1": "lower_bound", "q_0.9": "upper_bound"}
        ),
    )
