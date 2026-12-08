# Unit test backtesting_forecaster
# ==============================================================================
import re
import sys
import pickle
import threading
import warnings
import pytest
from collections import Counter
from unittest.mock import patch
import numpy as np
import pandas as pd
from joblib import Parallel, cpu_count, effective_n_jobs, parallel_config
from scipy.stats import norm
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
)
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from skforecast.recursive import ForecasterRecursive
from skforecast.recursive import ForecasterRecursiveClassifier
from skforecast.recursive import ForecasterRecursiveMultiSeries
from skforecast.direct import ForecasterDirect
from skforecast.metrics import (
    mean_absolute_scaled_error,
    root_mean_squared_scaled_error,
)
from skforecast.model_selection import backtesting_forecaster
from skforecast.model_selection._split import TimeSeriesFold
from skforecast.model_selection._validation import _deserialize_forecaster_and_run_fold
from skforecast.model_selection._validation import _fit_predict_forecaster
from skforecast.exceptions import IgnoredArgumentWarning, MissingValuesWarning

# Fixtures
from ..fixtures_model_selection import y, y_clf, exog
from ..fixtures_model_selection import raise_joblib_temp_folder_error
from ..fixtures_model_selection import predict_shifted


def test_backtesting_forecaster_TypeError_when_forecaster_not_supported_types():
    """
    Test TypeError is raised in backtesting_forecaster if Forecaster is not one 
    of the types supported by the function.
    """
    forecaster = ForecasterRecursiveMultiSeries(
                    estimator = Ridge(random_state=123),
                    lags      = 2
                 )
    forecaters_allowed = [
        'ForecasterRecursive', 
        'ForecasterDirect',
        'ForecasterEquivalentDate',
        'ForecasterRecursiveClassifier'
    ]
    cv = TimeSeriesFold(
            steps                 = 3,
            initial_train_size    = len(y[:-12]),
            window_size           = None,
            refit                 = False,
            fixed_train_size      = True,
            gap                   = 0,
            skip_folds            = None,
            allow_incomplete_fold = True,
            return_all_indexes    = False,
        )
    err_msg = re.escape(
        f"`forecaster` must be of type {forecaters_allowed}. For all other "
        f"types of forecasters use the other functions available in the "
        f"`model_selection` module."
    )
    
    with pytest.raises(TypeError, match = err_msg):
        backtesting_forecaster(
            forecaster            = forecaster,
            y                     = y,
            cv                    = cv,
            metric                = 'mean_absolute_error',
            exog                  = None,
            verbose               = False,
            show_progress         = False
        )


@pytest.mark.parametrize(
    "interval",
    [None, [0.1, 0.3, 0.9], [0.05, 0.1, 0.9, 0.95], 'bootstrapping', norm],
    ids = lambda interval: f'interval: {interval}'
)
def test_backtesting_forecaster_no_interval_metrics_when_interval_has_not_two_bounds(interval):
    """
    Test that the interval metrics (`coverage`, `interval_width`) are not added 
    to the metrics when `interval` is None, a list of quantiles that is not 2
    quantiles (optionally with the median), 'bootstrapping' or a scipy.stats
    distribution.
    """
    forecaster = ForecasterRecursive(
                     estimator = Ridge(random_state=123),
                     lags      = 2
                 )
    cv = TimeSeriesFold(
             steps              = 3,
             initial_train_size = len(y[:-12]),
             refit              = False
         )

    metric, _ = backtesting_forecaster(
                    forecaster    = forecaster,
                    y             = y,
                    cv            = cv,
                    metric        = 'mean_absolute_error',
                    interval      = interval,
                    n_boot        = 10,
                    show_progress = False
                )

    assert list(metric.columns) == ['mean_absolute_error', 'n_evaluated']


def test_backtesting_forecaster_cv_differentiation_is_deprecated_and_ignored():
    """
    Test that `differentiation` of the cv is deprecated and has no effect: a
    value different from the one of the forecaster raises a FutureWarning and
    gives the same predictions as `None`. Backtesting does not raise the
    warning, the same cv object works with forecasters with different
    `differentiation` and it is not modified.
    """
    forecaster_diff = ForecasterRecursive(estimator=Ridge(), lags=3, differentiation=1)
    forecaster_no_diff = ForecasterRecursive(estimator=Ridge(), lags=3)
    cv = TimeSeriesFold(steps=4, initial_train_size=30, refit=True, verbose=False)
    warn_msg = re.escape("`differentiation` is deprecated since version 0.27.0")
    with pytest.warns(FutureWarning, match=warn_msg):
        cv_explicit = TimeSeriesFold(
            steps=4, initial_train_size=30, refit=True, differentiation=2,
            verbose=False
        )

    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=warn_msg, category=FutureWarning)
        metric, predictions = backtesting_forecaster(
            forecaster=forecaster_diff, y=y, cv=cv, metric='mean_absolute_error',
            show_progress=False
        )
        metric_no_diff, _ = backtesting_forecaster(
            forecaster=forecaster_no_diff, y=y, cv=cv, metric='mean_absolute_error',
            show_progress=False
        )
    metric_explicit, predictions_explicit = backtesting_forecaster(
        forecaster=forecaster_diff, y=y, cv=cv_explicit, metric='mean_absolute_error',
        show_progress=False
    )

    pd.testing.assert_frame_equal(metric, metric_explicit)
    pd.testing.assert_frame_equal(predictions, predictions_explicit)
    assert not metric.equals(metric_no_diff)
    assert cv.differentiation is None
    assert cv.window_size is None


# Series with a missing value in `exog` at position 41: with `gap=2`, the first
# fold predicts positions 40 to 46 and scores 42 to 46, so 41 is a gap row.
rng_gap = np.random.default_rng(0)
idx_gap = pd.date_range("2020-01-01", periods=60, freq="D")
y_gap = pd.Series(rng_gap.normal(size=60).cumsum(), index=idx_gap, name="y")
exog_gap = pd.DataFrame({"x": rng_gap.normal(size=60)}, index=idx_gap)
exog_gap.iloc[41, 0] = np.nan

nan_predictions_msg = (
    "5 backtesting predictions are NaN at dates with observed values (first: "
    "2020-02-12 00:00:00), so the metrics cannot be calculated. The most likely "
    "cause is a missing value in the series or in `exog`, used as a predictor "
    "of these dates, with an estimator that does not accept NaN (for example, "
    "a linear model). Fill the missing values, or use an estimator that "
    "accepts them, for example HistGradientBoostingRegressor or LGBMRegressor."
)


def nan_predictions_differentiation_msg(n_predictions, first_date):
    return (
        f"{n_predictions} backtesting predictions are NaN at dates with observed "
        f"values (first: {first_date}), so the metrics cannot be calculated. The "
        f"most likely causes are a missing value in the series or in `exog`, "
        f"used as a predictor of these dates, with an estimator that does not "
        f"accept NaN (for example, a linear model), or a missing last value of "
        f"the series before the fold, from which the differentiation is "
        f"reverted (with any estimator). Fill the missing values, or, in the "
        f"first case, use an estimator that accepts them, for example "
        f"HistGradientBoostingRegressor or LGBMRegressor."
    )


@pytest.mark.parametrize(
    "forecaster, expected_metric",
    [(ForecasterRecursive(Ridge(), lags=[10]), 7.409637384641371),
     (ForecasterDirect(Ridge(), lags=[10], steps=7), 8.101181293781048)],
    ids=lambda x: f"{type(x).__name__}"
)
def test_backtesting_forecaster_output_when_exog_has_NaN_only_in_gap_steps(
    forecaster, expected_metric
):
    """
    Test backtesting_forecaster output when `exog` has a missing value in a
    step of the `gap`, which is predicted and discarded, and the estimator is
    a linear model. The missing value does not reach any lag of the scored
    steps (`lags=[10]`), so the backtesting completes without NaN predictions
    and with the same metric as before the check of NaN predictors. Before
    the fix of the gap, ForecasterRecursive raised when predicting the gap
    step. ForecasterDirect does not predict the steps of the gap.
    """
    cv = TimeSeriesFold(steps=5, initial_train_size=40, gap=2, refit=False)
    metric, predictions = backtesting_forecaster(
                              forecaster    = forecaster,
                              y             = y_gap,
                              exog          = exog_gap,
                              cv            = cv,
                              metric        = 'mean_absolute_error',
                              verbose       = False,
                              show_progress = False
                          )

    assert len(predictions) == 18
    assert not predictions['pred'].isna().any()
    np.testing.assert_almost_equal(metric.iloc[0, 0], expected_metric)


@pytest.mark.parametrize(
    "forecaster, err_msg",
    [(ForecasterRecursive(Ridge(), lags=[1]), nan_predictions_msg),
     (ForecasterRecursive(Ridge(), lags=[10], differentiation=1),
      nan_predictions_differentiation_msg(5, "2020-02-12 00:00:00")),
     (ForecasterDirect(Ridge(), lags=[10], steps=7, differentiation=1),
      nan_predictions_differentiation_msg(5, "2020-02-12 00:00:00"))],
    ids=["recursive_lags_1", "recursive_differentiation", "direct_differentiation"]
)
def test_backtesting_forecaster_ValueError_when_exog_NaN_in_gap_reaches_scored_steps(
    forecaster, err_msg
):
    """
    Test backtesting_forecaster raises a ValueError before the metrics, with
    the number of NaN predictions, the first date, the likely cause and the
    remedy, when a missing value of `exog` in a step of the `gap` reaches the
    scored steps: as a lag of the following steps (`lags=[1]`), or when the
    differentiation is reverted. Before, the metric raised 'Input contains
    NaN.'. The forecaster of the user is not modified, so its `predict` still
    raises with the missing value.
    """
    cv = TimeSeriesFold(steps=5, initial_train_size=40, gap=2, refit=False)

    with pytest.raises(ValueError, match=re.escape(err_msg)):
        backtesting_forecaster(
            forecaster    = forecaster,
            y             = y_gap,
            exog          = exog_gap,
            cv            = cv,
            metric        = 'mean_absolute_error',
            verbose       = False,
            show_progress = False
        )

    assert forecaster._allow_nan_predictions is False
    forecaster.fit(y=y_gap.iloc[:40], exog=exog_gap.iloc[:40])
    err_msg = re.escape(
        "Input X contains NaN in the predictors ['x'] at step 2 "
        "(2020-02-11 00:00:00). Ridge does not accept missing values encoded "
        "as NaN, so its predictions would be NaN."
    )
    with pytest.raises(ValueError, match=err_msg):
        forecaster.predict(
            steps=7, exog=exog_gap.iloc[40:], suppress_warnings=True
        )


# Series with a missing value at position 44, the last value before the second
# fold (positions 45 to 49) when `initial_train_size=40` and `steps=5`.
y_nan_before_fold = y_gap.copy()
y_nan_before_fold.iloc[44] = np.nan


@pytest.mark.parametrize(
    "forecaster",
    [ForecasterRecursive(Ridge(), lags=[3], differentiation=1),
     ForecasterRecursive(
         HistGradientBoostingRegressor(max_iter=10, random_state=123),
         lags=[3], differentiation=1
     ),
     ForecasterDirect(Ridge(), lags=[3], steps=5, differentiation=1),
     ForecasterDirect(
         HistGradientBoostingRegressor(max_iter=10, random_state=123),
         lags=[3], steps=5, differentiation=1
     )],
    ids=["recursive_Ridge", "recursive_HGBR", "direct_Ridge", "direct_HGBR"]
)
def test_backtesting_forecaster_ValueError_when_NaN_last_value_before_fold_and_differentiation(
    forecaster
):
    """
    Test backtesting_forecaster raises the ValueError of the NaN predictions,
    with differentiation as a cause, when the last value of the series before
    a fold is NaN and `differentiation=1`, with any estimator. No predictor
    of the fold reads it (`lags=[3]`), but the differentiation is reverted
    from it: `predict` of the copy used by backtesting does not raise, the
    predictions of the fold are NaN and the error is raised before the
    metrics.
    """
    cv = TimeSeriesFold(steps=5, initial_train_size=40, refit=False)

    err_msg = nan_predictions_differentiation_msg(5, "2020-02-15 00:00:00")
    with pytest.raises(ValueError, match=re.escape(err_msg)):
        backtesting_forecaster(
            forecaster    = forecaster,
            y             = y_nan_before_fold,
            cv            = cv,
            metric        = 'mean_absolute_error',
            verbose       = False,
            show_progress = False
        )

    assert forecaster._allow_nan_predictions is False



@pytest.mark.parametrize(
    "forecaster",
    [ForecasterRecursive(estimator=Ridge(), lags=3),
     ForecasterDirect(estimator=Ridge(), lags=3, steps=6)],
    ids=lambda forecaster: f"forecaster: {type(forecaster).__name__}"
)
@pytest.mark.parametrize(
    "cv_kwargs, expected_index, expected_fold, expected_step",
    [
        # gap=2 and an incomplete last fold: the steps start at gap + 1.
        ({"steps": 4, "initial_train_size": 38, "gap": 2},
         range(40, 50),
         [0, 0, 0, 0, 1, 1, 1, 1, 2, 2],
         [3, 4, 5, 6, 3, 4, 5, 6, 3, 4]),
        # fold_stride < steps: the predictions of overlapping folds are kept.
        ({"steps": 4, "initial_train_size": 42, "fold_stride": 2},
         [42, 43, 44, 45, 44, 45, 46, 47, 46, 47, 48, 49, 48, 49],
         [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3],
         [1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4, 1, 2]),
        # skip_folds: the folds kept have all their steps.
        ({"steps": 3, "initial_train_size": 38, "skip_folds": 2},
         [38, 39, 40, 44, 45, 46],
         [0, 0, 0, 2, 2, 2],
         [1, 2, 3, 1, 2, 3]),
    ],
    ids=["gap and incomplete fold", "fold_stride < steps", "skip_folds"]
)
def test_backtesting_forecaster_step_y_true_and_n_evaluated(
    forecaster, cv_kwargs, expected_index, expected_fold, expected_step
):
    """
    Test the columns `step` (position of the date in the test set of its fold,
    gap included) and `y_true` of the predictions, and `n_evaluated` of the
    metrics (dates evaluated once, with the prediction of the last fold that
    predicts them), with `gap`, an incomplete last fold, overlapping folds
    and `skip_folds`, for recursive and direct forecasters.
    """
    cv = TimeSeriesFold(refit=False, allow_incomplete_fold=True, **cv_kwargs)
    metric, backtest_predictions = backtesting_forecaster(
        forecaster    = forecaster,
        y             = y,
        cv            = cv,
        metric        = "mean_absolute_error",
        show_progress = False
    )

    assert backtest_predictions.columns.tolist() == ["fold", "step", "y_true", "pred"]
    np.testing.assert_array_equal(backtest_predictions.index, expected_index)
    np.testing.assert_array_equal(backtest_predictions["fold"], expected_fold)
    np.testing.assert_array_equal(backtest_predictions["step"], expected_step)
    np.testing.assert_array_equal(
        backtest_predictions["y_true"], y.loc[expected_index].to_numpy()
    )

    last_predictions = backtest_predictions.loc[
        ~backtest_predictions.index.duplicated(keep="last")
    ]
    assert metric.columns.tolist() == ["mean_absolute_error", "n_evaluated"]
    assert metric.loc[0, "n_evaluated"] == len(set(expected_index))
    assert metric.loc[0, "mean_absolute_error"] == pytest.approx(
        mean_absolute_error(y.loc[last_predictions.index], last_predictions["pred"])
    )


def test_backtesting_forecaster_columns_order_when_interval_and_return_predictors():
    """
    Test the order of the columns of the predictions with an interval and
    `return_predictors=True`: `fold`, `step` and `y_true` first, then the
    predictions and the predictors.
    """
    forecaster = ForecasterRecursive(estimator=Ridge(), lags=3)
    cv = TimeSeriesFold(steps=4, initial_train_size=38, gap=1)
    metric, backtest_predictions = backtesting_forecaster(
        forecaster        = forecaster,
        y                 = y,
        cv                = cv,
        metric            = "mean_absolute_error",
        interval          = [0.1, 0.9],
        interval_method   = "conformal",
        return_predictors = True,
        show_progress     = False
    )

    assert backtest_predictions.columns.tolist() == [
        "fold", "step", "y_true", "pred", "lower_bound", "upper_bound",
        "lag_1", "lag_2", "lag_3"
    ]
    assert metric.columns.tolist() == [
        "mean_absolute_error", "coverage", "interval_width", "n_evaluated"
    ]
    assert backtest_predictions["step"].tolist() == [2, 3, 4, 5] * 2 + [2, 3, 4]
    assert metric.loc[0, "n_evaluated"] == 11


@pytest.mark.parametrize(
    "interval_method",
    ["conformal", "bootstrapping"],
    ids=lambda x: f"interval_method: {x}"
)
def test_backtesting_forecaster_output_when_interval_is_numpy_float32(
    interval_method
):
    """
    Test backtesting_forecaster with `interval` as a numpy float32 gives the
    same metrics and predictions as the equivalent Python float.
    """
    cv = TimeSeriesFold(steps=4, initial_train_size=38)
    kwargs = {
        "y": y,
        "cv": cv,
        "metric": "mean_absolute_error",
        "interval_method": interval_method,
        "n_boot": 50,
        "random_state": 123,
        "show_progress": False,
    }
    interval = np.float32(0.8)
    metric, backtest_predictions = backtesting_forecaster(
        forecaster=ForecasterRecursive(estimator=Ridge(), lags=3),
        interval=interval,
        **kwargs
    )
    expected_metric, expected_predictions = backtesting_forecaster(
        forecaster=ForecasterRecursive(estimator=Ridge(), lags=3),
        interval=float(interval),
        **kwargs
    )

    pd.testing.assert_frame_equal(metric, expected_metric)
    pd.testing.assert_frame_equal(backtest_predictions, expected_predictions)
    assert "coverage" in metric.columns


@pytest.mark.parametrize(
    "refit",
    [False, True],
    ids=lambda x: f"refit: {x}"
)
def test_backtesting_forecaster_metrics_leave_out_dates_without_true_values(
    refit
):
    """
    Test that the dates without a true value are left out of the metrics (as
    in the multi-series backtesting), also of the scaled metrics, whose scale
    in the second fold (forecast origin 45, with or without refit) is
    calculated with a missing value: the metrics are the ones calculated by
    hand without those dates, and they never receive a missing value. The
    predictions keep the rows of those dates, with `step` and `y_true` NaN,
    and they are not counted in `n_evaluated`.
    """
    y_nan = y.copy()
    y_nan.iloc[[42, 47]] = np.nan

    received = []

    def spy_metric(y_true, y_pred):
        received.append(np.asarray(y_true))
        return 0.

    forecaster = ForecasterRecursive(
        estimator=HistGradientBoostingRegressor(max_iter=5, random_state=123), lags=3
    )
    cv = TimeSeriesFold(steps=5, initial_train_size=40, refit=refit)
    metric, backtest_predictions = backtesting_forecaster(
        forecaster    = forecaster,
        y             = y_nan,
        cv            = cv,
        metric        = [
            "mean_absolute_error",
            mean_absolute_scaled_error,
            root_mean_squared_scaled_error,
            spy_metric,
        ],
        show_progress = False
    )

    assert backtest_predictions["y_true"].isna().tolist() == (
        [False, False, True] + [False] * 4 + [True] + [False] * 2
    )
    assert backtest_predictions["step"].tolist() == [1, 2, 3, 4, 5] * 2
    assert backtest_predictions["pred"].notna().all()

    is_observed = backtest_predictions["y_true"].notna().to_numpy()
    errors = (
        backtest_predictions["y_true"].to_numpy()[is_observed]
        - backtest_predictions["pred"].to_numpy()[is_observed]
    )
    # NOTE: Each error is scaled with the naive forecast over the values before
    # the forecast origin of its fold (40 and 45, the end of the last window).
    origins = np.where(backtest_predictions["fold"].to_numpy() == 0, 40, 45)[is_observed]
    scale_abs = np.array(
        [np.nanmean(np.abs(np.diff(y_nan.to_numpy()[:o]))) for o in origins]
    )
    scale_sq = np.array(
        [np.nanmean(np.diff(y_nan.to_numpy()[:o]) ** 2) for o in origins]
    )
    expected_metric = pd.DataFrame({
        "mean_absolute_error": [np.mean(np.abs(errors))],
        "mean_absolute_scaled_error": [np.mean(np.abs(errors) / scale_abs)],
        "root_mean_squared_scaled_error": [np.sqrt(np.mean(errors ** 2 / scale_sq))],
        "spy_metric": [0.],
        "n_evaluated": [8],
    })
    pd.testing.assert_frame_equal(metric, expected_metric)
    assert len(received) == 1
    assert len(received[0]) == 8
    assert not np.isnan(received[0]).any()


def test_backtesting_forecaster_ValueError_when_no_true_values_in_test_set():
    """
    Test ValueError is raised when no date of the test set has a true value,
    so the metrics cannot be calculated.
    """
    y_nan = y.copy()
    y_nan.iloc[40:] = np.nan

    forecaster = ForecasterRecursive(
        estimator=HistGradientBoostingRegressor(max_iter=5, random_state=123), lags=3
    )
    cv = TimeSeriesFold(steps=5, initial_train_size=40)

    err_msg = re.escape(
        "The series has no observed values in the test set of the folds, so the "
        "metrics cannot be calculated. Review `initial_train_size` of `cv`, or "
        "the span of the series."
    )
    with pytest.raises(ValueError, match=err_msg):
        backtesting_forecaster(
            forecaster    = forecaster,
            y             = y_nan,
            cv            = cv,
            metric        = "mean_absolute_error",
            show_progress = False
        )


def test_backtesting_forecaster_ForecasterRecursiveClassifier_metrics_without_true_values():
    """
    Test that, with ForecasterRecursiveClassifier, the dates without a true
    value are left out of the metrics: the metric is the one calculated by
    hand without those dates, which previously raised a `TypeError` when
    sorting the classes with NaN.
    """
    y_clf_nan = y_clf.copy()
    y_clf_nan.iloc[[42, 47]] = np.nan

    forecaster = ForecasterRecursiveClassifier(
        estimator=HistGradientBoostingClassifier(max_iter=5, random_state=123), lags=3
    )
    cv = TimeSeriesFold(steps=5, initial_train_size=40)
    metric, backtest_predictions = backtesting_forecaster(
        forecaster    = forecaster,
        y             = y_clf_nan,
        cv            = cv,
        metric        = "accuracy_score",
        show_progress = False
    )

    assert backtest_predictions["y_true"].isna().sum() == 2
    observed = backtest_predictions.loc[backtest_predictions["y_true"].notna()]
    expected_accuracy = np.mean(
        observed["y_true"].to_numpy() == observed["pred"].to_numpy()
    )
    assert metric.loc[0, "accuracy_score"] == pytest.approx(expected_accuracy)
    assert metric.loc[0, "n_evaluated"] == 8


def test_backtesting_forecaster_y_true_ForecasterRecursiveClassifier():
    """
    Test that `y_true` contains the classes of the series with
    ForecasterRecursiveClassifier, before the predicted class and the
    probabilities.
    """
    forecaster = ForecasterRecursiveClassifier(estimator=LogisticRegression(), lags=3)
    cv = TimeSeriesFold(steps=5, initial_train_size=40)
    metric, backtest_predictions = backtesting_forecaster(
        forecaster    = forecaster,
        y             = y_clf,
        cv            = cv,
        metric        = "accuracy_score",
        show_progress = False
    )

    assert backtest_predictions.columns.tolist()[:4] == ["fold", "step", "y_true", "pred"]
    assert backtest_predictions["y_true"].tolist() == y_clf.iloc[40:].tolist()
    assert metric.loc[0, "n_evaluated"] == 10


@pytest.mark.parametrize(
    "n_jobs",
    [1, 2],
    ids=lambda n_jobs: f"n_jobs: {n_jobs}",
)
def test_backtesting_forecaster_classifier_classes_change_between_folds(n_jobs):
    """
    Test that, with ForecasterRecursiveClassifier and refit, each fold predicts
    with the classes of its own model when a class only appears in the training
    set of the later folds (`train`, replaced by `bus` in the first 30 values):
    the folds 0 to 2 do not predict it and give it probability 0, and the
    output is the same with `n_jobs=1` and `n_jobs=2`. The expected values
    match, fold by fold, a forecaster fitted on the training set of the fold.
    """
    y_clf_new_class = y_clf.copy()
    y_clf_new_class.iloc[:30] = y_clf_new_class.iloc[:30].replace("train", "bus")
    forecaster = ForecasterRecursiveClassifier(estimator=LogisticRegression(), lags=3)
    cv = TimeSeriesFold(steps=5, initial_train_size=20, refit=True, verbose=False)

    metric, backtest_predictions = backtesting_forecaster(
        forecaster    = forecaster,
        y             = y_clf_new_class,
        cv            = cv,
        metric        = "accuracy_score",
        n_jobs        = n_jobs,
        show_progress = False
    )

    expected_metric = pd.DataFrame(
        {"accuracy_score": [0.5666666666666667], "n_evaluated": [30]}
    )
    expected_predictions = pd.DataFrame(
        {
            "fold": np.repeat(np.arange(6), 5),
            "step": np.tile(np.arange(1, 6), 6),
            "y_true": y_clf_new_class.iloc[20:].tolist(),
            "pred": (
                ["bus"] * 15
                + ["train", "bus", "train", "bus", "train"]
                + ["bus", "train", "bus", "train", "bus"]
                + ["bus", "train", "bus", "train", "bus"]
            ),
            "bus_proba": [
                0.83240641, 0.83240641, 0.83240641, 0.83240641, 0.83240641,
                0.71815998, 0.84718801, 0.71815998, 0.7656482, 0.7656482,
                0.68667775, 0.80441292, 0.68667775, 0.66097045, 0.66097045,
                0.40458482, 0.87041172, 0.40458482, 0.87041172, 0.40458482,
                0.90032525, 0.14644845, 0.90032525, 0.14644845, 0.90032525,
                0.69629959, 0.10095449, 0.75905004, 0.10095449, 0.75905004,
            ],
            "car_proba": [
                0.16759359, 0.16759359, 0.16759359, 0.16759359, 0.16759359,
                0.28184002, 0.15281199, 0.28184002, 0.2343518, 0.2343518,
                0.31332225, 0.19558708, 0.31332225, 0.33902955, 0.33902955,
                0.07373005, 0.0874031, 0.07373005, 0.0874031, 0.07373005,
                0.07564648, 0.0424643, 0.07564648, 0.0424643, 0.07564648,
                0.26204265, 0.03652864, 0.19465042, 0.03652864, 0.19465042,
            ],
            "train_proba": [
                0.0, 0.0, 0.0, 0.0, 0.0,
                0.0, 0.0, 0.0, 0.0, 0.0,
                0.0, 0.0, 0.0, 0.0, 0.0,
                0.52168514, 0.04218519, 0.52168514, 0.04218519, 0.52168514,
                0.02402827, 0.81108725, 0.02402827, 0.81108725, 0.02402827,
                0.04165776, 0.86251687, 0.04629953, 0.86251687, 0.04629953,
            ],
        },
        index=pd.RangeIndex(start=20, stop=50, step=1),
    )

    pd.testing.assert_frame_equal(metric, expected_metric)
    pd.testing.assert_frame_equal(backtest_predictions, expected_predictions)


@pytest.mark.parametrize(
    "n_jobs",
    [1, 2],
    ids=lambda n_jobs: f"n_jobs: {n_jobs}",
)
def test_backtesting_forecaster_classifier_class_only_in_the_lags_of_a_fold(n_jobs):
    """
    Test that, with ForecasterRecursiveClassifier, refit and a fixed training
    size, a fold whose training set has a class ('b') only in its first
    `window_size` values (it is about to leave the window) does not fail: the
    estimator of that fold does not know the class, its probability is 0 and
    it is not predicted. Fold 1 trains on the values 5 to 24 and 'b' is the
    value 5. The predictions of fold 1 match a forecaster fitted on that
    training set, and the output is the same with `n_jobs=1` and `n_jobs=2`.
    """
    rng = np.random.default_rng(123)
    values = rng.choice(['a', 'c'], size=40).astype(object)
    values[5] = 'b'
    y_local = pd.Series(values, name='y')
    forecaster = ForecasterRecursiveClassifier(estimator=LogisticRegression(), lags=3)
    cv = TimeSeriesFold(
             steps              = 5,
             initial_train_size = 20,
             refit              = True,
             fixed_train_size   = True,
             verbose            = False
         )

    _, backtest_predictions = backtesting_forecaster(
        forecaster    = forecaster,
        y             = y_local,
        cv            = cv,
        metric        = "accuracy_score",
        n_jobs        = n_jobs,
        show_progress = False
    )

    forecaster_fold_1 = ForecasterRecursiveClassifier(
                            estimator=LogisticRegression(), lags=3
                        )
    forecaster_fold_1.fit(y=y_local.iloc[5:25])
    expected_fold_1 = forecaster_fold_1.predict_proba(steps=5)
    predictions_fold_1 = backtest_predictions.loc[
        backtest_predictions["fold"] == 1, expected_fold_1.columns
    ]

    assert forecaster_fold_1.classes_ == ['a', 'b', 'c']
    assert (expected_fold_1["b_proba"] == 0).all()
    pred_fold_1 = backtest_predictions.loc[backtest_predictions["fold"] == 1, "pred"]
    assert not (pred_fold_1 == "b").any()
    pd.testing.assert_frame_equal(predictions_fold_1, expected_fold_1, check_freq=False)


@pytest.mark.parametrize(
    "n_jobs, refit, min_work, expected_n_jobs",
    [('auto', True, 0.0, min(max(1, cpu_count() - 1), 4)),
     ('auto', True, 1e6, 1),
     ('auto', False, 0.0, 1),
     (2, True, 1e6, 2),
     (10, True, 1e6, 4),
     (-1, False, 1e6, min(cpu_count(), 4))],
    ids=['auto, enough work', 'auto, too little work', 'auto, no refit', 'int',
         'int above folds', '-1']
)
def test_backtesting_forecaster_n_jobs_auto_limited_by_the_workload(
    n_jobs, refit, min_work, expected_n_jobs
):
    """
    Test that, with `n_jobs='auto'`, backtesting_forecaster runs the folds with one job
    when the work estimated from the initial fit is below the minimum of the
    platform (`min_work`, patched) or, without refit, the work estimated from
    the prediction of the first two folds is below its own minimum (patched to
    a value that is never reached), and otherwise with the jobs of
    `select_n_jobs_backtesting` limited to the number of folds (4). An integer
    `n_jobs` (`-1` is all the processors) is only limited to the number of
    folds. `Parallel` is mocked with a sequential one, so no workers are
    started.
    """
    forecaster = ForecasterRecursive(
                     estimator=HistGradientBoostingRegressor(max_iter=5), lags=3
                 )
    cv = TimeSeriesFold(
             steps              = 10,
             initial_train_size = 10,
             refit              = refit,
             fixed_train_size   = False,
             verbose            = False
         )

    with (
        patch.dict(
            "skforecast.model_selection._utils._MIN_PARALLEL_WORKLOAD_SECONDS",
            {sys.platform: min_work}
        ),
        patch(
            "skforecast.model_selection._utils._MIN_PARALLEL_WORKLOAD_SECONDS_DEFAULT",
            min_work
        ),
        patch.dict(
            "skforecast.model_selection._utils._MIN_PARALLEL_PREDICTION_SECONDS",
            {sys.platform: 1e6}
        ),
        patch(
            "skforecast.model_selection._utils."
            "_MIN_PARALLEL_PREDICTION_SECONDS_DEFAULT",
            1e6
        ),
        patch(
            "skforecast.model_selection._validation.Parallel",
            side_effect=lambda **kwargs: Parallel(n_jobs=1)
        ) as mock_parallel
    ):
        backtesting_forecaster(
            forecaster    = forecaster,
            y             = y,
            cv            = cv,
            metric        = 'mean_absolute_error',
            n_jobs        = n_jobs,
            show_progress = False
        )

    assert mock_parallel.call_args.kwargs == {'n_jobs': expected_n_jobs}


def _backtesting_exog_with_nan(n_jobs):
    """
    Backtesting of a `HistGradientBoostingRegressor` (its folds run in parallel
    with `n_jobs` other than 1) with a missing value in `exog` in the test set,
    so `predict` warns in the folds that use it.
    """
    exog_nan = exog.copy()
    exog_nan.iloc[[42, 47]] = np.nan
    forecaster = ForecasterRecursive(
        HistGradientBoostingRegressor(max_iter=5, random_state=123), lags=3
    )
    backtesting_forecaster(
        forecaster    = forecaster,
        y             = y,
        exog          = exog_nan,
        cv            = TimeSeriesFold(steps=2, initial_train_size=40, refit=False),
        metric        = "mean_absolute_error",
        n_jobs        = n_jobs,
        show_progress = False,
    )


@pytest.mark.parametrize(
    "backend",
    ["loky", "threading"],
    ids=lambda backend: f"backend: {backend}",
)
def test_backtesting_forecaster_warnings_of_folds_in_parallel_same_as_n_jobs_1(backend):
    """
    Test that the warnings raised in the folds that run in parallel (worker
    processes of loky, or threads) reach the main process once each, with the
    same category, text and location as with `n_jobs=1`. With worker processes
    they are also shown in the same order.
    """
    def warnings_shown(n_jobs):
        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("always")
            _backtesting_exog_with_nan(n_jobs=n_jobs)

        return [(w.category, str(w.message), w.filename, w.lineno) for w in record]

    expected = warnings_shown(n_jobs=1)
    with parallel_config(backend=backend):
        results = warnings_shown(n_jobs=2)

    assert len(expected) == 4
    assert {category for category, _, _, _ in expected} == {MissingValuesWarning}
    if backend == "threading":
        # NOTE: The folds run at the same time in the main process and each
        # warning is shown when it is raised, so the warnings of two folds can
        # be interleaved. Only their order changes.
        assert Counter(results) == Counter(expected)
    else:
        assert results == expected


def test_backtesting_forecaster_warnings_of_folds_in_processes_go_through_filters():
    """
    Test that the warnings of the folds that run in worker processes go through
    the filters of the user: ignored with 'ignore', and raised as an error,
    after the folds, with 'error'.
    """
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        warnings.simplefilter("ignore", category=MissingValuesWarning)
        _backtesting_exog_with_nan(n_jobs=2)

    assert [w for w in record if w.category is MissingValuesWarning] == []

    with warnings.catch_warnings():
        warnings.simplefilter("error", category=MissingValuesWarning)
        with pytest.raises(MissingValuesWarning, match="`exog` has missing values"):
            _backtesting_exog_with_nan(n_jobs=2)


class RidgeWarnsThenFailsPredictingOneRow(Ridge):
    """
    Ridge that, when it predicts one row (the steps of a recursive forecast, not
    the in-sample residuals of `fit`), warns and then raises an error. It is
    not a class of scikit-learn, so the forecaster calls its `predict`.
    """

    def predict(self, X):
        if len(X) == 1:
            warnings.warn("Warning before the error of the fold.", UserWarning)
            raise ValueError("Error of the fold.")
        return super().predict(X)


def test_backtesting_forecaster_warnings_of_fold_that_fails_in_process_same_as_n_jobs_1():
    """
    Test that, when a fold that runs in a worker process warns and then raises
    an error, its warning is shown in the main process and the error is the
    same as with `n_jobs=1`.
    """
    def warnings_and_error(n_jobs):
        forecaster = ForecasterRecursive(RidgeWarnsThenFailsPredictingOneRow(), lags=3)
        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("always")
            with pytest.raises(ValueError) as exc_info:
                backtesting_forecaster(
                    forecaster    = forecaster,
                    y             = y,
                    cv            = TimeSeriesFold(steps=2, initial_train_size=40, refit=False),
                    metric        = "mean_absolute_error",
                    n_jobs        = n_jobs,
                    show_progress = False,
                )

        warnings_shown = [(w.category, str(w.message), w.filename, w.lineno) for w in record]

        return warnings_shown, type(exc_info.value), str(exc_info.value)

    expected = warnings_and_error(n_jobs=1)
    results = warnings_and_error(n_jobs=2)

    assert expected[0][0][:2] == (UserWarning, "Warning before the error of the fold.")
    assert expected[1:] == (ValueError, "Error of the fold.")
    assert results == expected


class RidgeWarnsWhenUnpickled(Ridge):
    """
    Ridge that warns when it is unpickled, as the worker processes do with the
    forecaster serialized once in the main process.
    """

    def __setstate__(self, state):
        warnings.warn("Ridge unpickled.", UserWarning)
        super().__setstate__(state)


def test_backtesting_forecaster_unpickling_warnings_not_shown_as_fold_warnings():
    """
    Test that the warnings raised when the worker processes unpickle the
    forecaster are not shown in the main process as warnings of the folds: the
    warnings are the same as with `n_jobs=1`, where the forecaster is not
    unpickled.
    """
    cv = TimeSeriesFold(steps=5, initial_train_size=30, refit=False, verbose=False)

    def warnings_shown(n_jobs):
        forecaster = ForecasterRecursive(RidgeWarnsWhenUnpickled(), lags=3)
        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("always")
            backtesting_forecaster(
                forecaster    = forecaster,
                y             = y,
                cv            = cv,
                metric        = "mean_absolute_error",
                n_jobs        = n_jobs,
                show_progress = False,
            )

        return [(w.category, str(w.message), w.filename, w.lineno) for w in record]

    expected = warnings_shown(n_jobs=1)
    results = warnings_shown(n_jobs=2)

    assert results == expected


def expected_scaled_metrics_per_origin(y, backtest_predictions, folds):
    """
    Reference MASE and RMSSE: the error of each prediction is scaled with the
    error of the one-step naive forecast over the values of `y` before its
    forecast origin, the end of the last window of its fold (`fold[2][1]`).
    The repeated dates of overlapping folds keep the prediction of the last
    fold.
    """
    origin_by_fold = {fold[0]: fold[2][1] for fold in folds}
    predictions = backtest_predictions.loc[
        ~backtest_predictions.index.duplicated(keep="last")
    ]
    predictions = predictions.loc[predictions["y_true"].notna()]
    values = y.to_numpy()
    errors = (predictions["y_true"] - predictions["pred"]).to_numpy()
    origins = predictions["fold"].map(origin_by_fold).to_numpy()
    scale_abs = np.array([np.nanmean(np.abs(np.diff(values[:o]))) for o in origins])
    scale_sq = np.array([np.nanmean(np.diff(values[:o]) ** 2) for o in origins])

    return (
        np.mean(np.abs(errors) / scale_abs),
        np.sqrt(np.mean(errors ** 2 / scale_sq))
    )


@pytest.mark.parametrize(
    "forecaster, cv_kwargs",
    [
        (ForecasterRecursive(Ridge(random_state=123), lags=3), {}),
        (ForecasterRecursive(Ridge(random_state=123), lags=10), {}),
        (ForecasterRecursive(Ridge(random_state=123), lags=10, differentiation=1), {}),
        (ForecasterDirect(Ridge(random_state=123), lags=10, steps=5), {}),
        (ForecasterRecursive(Ridge(random_state=123), lags=10), {"refit": True}),
        (
            ForecasterRecursive(Ridge(random_state=123), lags=10),
            {"refit": True, "fixed_train_size": True}
        ),
        (ForecasterRecursive(Ridge(random_state=123), lags=10), {"gap": 2}),
        (ForecasterRecursive(Ridge(random_state=123), lags=10), {"fold_stride": 3}),
        (
            ForecasterRecursive(Ridge(random_state=123), lags=10),
            {"steps": 4, "allow_incomplete_fold": True}
        ),
    ],
    ids=[
        "lags 3", "lags 10", "differentiation", "direct", "refit",
        "refit fixed_train_size", "gap", "fold_stride", "incomplete last fold"
    ]
)
def test_backtesting_forecaster_scaled_metrics_scaled_by_forecast_origin(
    forecaster, cv_kwargs
):
    """
    Test that `mean_absolute_scaled_error` and `root_mean_squared_scaled_error`
    scale the error of each prediction with the naive forecast over the values
    before its forecast origin (the end of the last window of its fold), the
    same for every forecaster (`window_size`), `refit`, `fixed_train_size`,
    `gap`, overlapping folds and incomplete last fold.
    """
    kwargs = {"steps": 5, "initial_train_size": 30, "refit": False}
    kwargs.update(cv_kwargs)
    cv = TimeSeriesFold(**kwargs)
    metric, backtest_predictions = backtesting_forecaster(
        forecaster    = forecaster,
        y             = y,
        cv            = cv,
        metric        = [mean_absolute_scaled_error, root_mean_squared_scaled_error],
        show_progress = False
    )

    folds = TimeSeriesFold(**kwargs, window_size=forecaster.window_size).split(
        X=y, as_pandas=False
    )
    expected_mase, expected_rmsse = expected_scaled_metrics_per_origin(
        y=y, backtest_predictions=backtest_predictions, folds=folds
    )
    np.testing.assert_almost_equal(
        metric.loc[0, "mean_absolute_scaled_error"], expected_mase
    )
    np.testing.assert_almost_equal(
        metric.loc[0, "root_mean_squared_scaled_error"], expected_rmsse
    )


def test_backtesting_forecaster_scaled_metrics_same_predictions_same_value():
    """
    Test that the scaled metrics of two forecasters with different
    `window_size` are equal when their predictions are equal: the scale does
    not depend on the forecaster. An estimator that predicts the first lag
    (the naive forecast) gives the same predictions with 3 and 10 lags.
    """

    class LastValue(BaseEstimator, RegressorMixin):
        def fit(self, X, y):
            return self

        def predict(self, X):
            return np.asarray(X)[:, 0]

    results = []
    for lags in [3, 10]:
        metric, predictions = backtesting_forecaster(
            forecaster    = ForecasterRecursive(LastValue(), lags=lags),
            y             = y,
            cv            = TimeSeriesFold(steps=5, initial_train_size=30),
            metric        = [
                "mean_absolute_error",
                mean_absolute_scaled_error,
                root_mean_squared_scaled_error
            ],
            show_progress = False
        )
        results.append((metric, predictions))

    pd.testing.assert_frame_equal(results[0][1], results[1][1])
    pd.testing.assert_frame_equal(results[0][0], results[1][0])


def test_backtesting_forecaster_metric_with_y_train_receives_values_before_first_origin():
    """
    Test that a metric with the argument `y_train`, other than the scaled
    metrics of skforecast, receives the values of `y` before the first
    forecast origin (`initial_train_size`), with any `refit`.
    """
    received = []

    def custom_metric(y_true, y_pred, y_train):
        received.append(y_train)
        return 0.

    for refit in [False, True]:
        backtesting_forecaster(
            forecaster    = ForecasterRecursive(Ridge(random_state=123), lags=10),
            y             = y,
            cv            = TimeSeriesFold(steps=5, initial_train_size=30, refit=refit),
            metric        = custom_metric,
            show_progress = False
        )

    for y_train in received:
        pd.testing.assert_series_equal(y_train, y.iloc[:30])


def test_backtesting_forecaster_RuntimeWarning_and_NaN_when_scale_is_zero():
    """
    Test that the scaled metrics leave out the points whose scale is zero
    (constant series before the forecast origin), warning about it, and are
    NaN when no point is left.
    """
    y_constant = pd.Series(np.full(50, 5.0))
    warn_msg = re.escape(
        "The scale of `mean_absolute_scaled_error` and "
        "`root_mean_squared_scaled_error` (the error of the one-step naive "
        "forecast over the observations before the forecast origin) is zero "
        "or missing for 20 of the 20 points evaluated"
    )
    with pytest.warns(RuntimeWarning, match=warn_msg):
        metric, _ = backtesting_forecaster(
            forecaster    = ForecasterRecursive(Ridge(random_state=123), lags=3),
            y             = y_constant,
            cv            = TimeSeriesFold(steps=5, initial_train_size=30),
            metric        = [
                "mean_absolute_error",
                mean_absolute_scaled_error,
                root_mean_squared_scaled_error
            ],
            show_progress = False
        )

    assert metric.loc[0, "mean_absolute_error"] == 0.
    assert np.isnan(metric.loc[0, "mean_absolute_scaled_error"])
    assert np.isnan(metric.loc[0, "root_mean_squared_scaled_error"])
    assert metric.loc[0, "n_evaluated"] == 20


@pytest.mark.parametrize(
    "refit",
    [True, False],
    ids=lambda refit: f"refit: {refit}",
)
def test_backtesting_forecaster_folds_in_processes_same_output_as_n_jobs_1(refit):
    """
    Test that the folds that run in worker processes, which receive the
    forecaster serialized once in the main process, return the same metrics
    and predictions (intervals included) as with `n_jobs=1`. The forecaster
    has a lambda as `weight_func`, which only `cloudpickle` can serialize.
    """
    def run_backtesting(n_jobs):
        forecaster = ForecasterRecursive(
            estimator   = Ridge(random_state=123),
            lags        = 3,
            weight_func = lambda index: np.where(index < 20, 0.5, 1.0)
        )
        cv = TimeSeriesFold(
                 steps              = 5,
                 initial_train_size = 30,
                 refit              = refit,
                 verbose            = False
             )

        return backtesting_forecaster(
                   forecaster    = forecaster,
                   y             = y,
                   exog          = exog,
                   cv            = cv,
                   metric        = "mean_absolute_error",
                   interval      = [0.1, 0.9],
                   n_jobs        = n_jobs,
                   show_progress = False
               )

    expected_metric, expected_predictions = run_backtesting(n_jobs=1)
    metric, predictions = run_backtesting(n_jobs=2)

    pd.testing.assert_frame_equal(metric, expected_metric)
    pd.testing.assert_frame_equal(predictions, expected_predictions)


def test_backtesting_forecaster_serializes_forecaster_once_with_n_jobs_above_1():
    """
    Test that, with `n_jobs` greater than 1, the folds receive the forecaster
    serialized once, as the same numpy array, and that, with `n_jobs=1`, they
    receive the forecaster itself. `Parallel` is mocked with a sequential one,
    so no workers are started.
    """
    received = []

    def run_fold_recording(forecaster, **kwargs):
        received.append(forecaster)
        return _deserialize_forecaster_and_run_fold(forecaster=forecaster, **kwargs)

    cv = TimeSeriesFold(steps=10, initial_train_size=30, refit=True, verbose=False)
    for n_jobs in [1, 2]:
        with (
            patch(
                "skforecast.model_selection._validation.Parallel",
                side_effect=lambda **kwargs: Parallel(n_jobs=1)
            ),
            patch(
                "skforecast.model_selection._validation."
                "_deserialize_forecaster_and_run_fold",
                side_effect=run_fold_recording
            )
        ):
            backtesting_forecaster(
                forecaster    = ForecasterRecursive(estimator=Ridge(), lags=3),
                y             = y,
                cv            = cv,
                metric        = "mean_absolute_error",
                n_jobs        = n_jobs,
                show_progress = False
            )

    received_n_jobs_1, received_n_jobs_2 = received[:2], received[2:]
    assert len(received_n_jobs_1) == len(received_n_jobs_2) == 2
    assert all(isinstance(f, ForecasterRecursive) for f in received_n_jobs_1)
    assert all(isinstance(f, np.ndarray) for f in received_n_jobs_2)
    assert received_n_jobs_2[0] is received_n_jobs_2[1]


@pytest.mark.parametrize(
    "refit",
    [True, False],
    ids=lambda refit: f"refit: {refit}",
)
def test_backtesting_forecaster_threading_backend_same_output_as_n_jobs_1(refit):
    """
    Test that, when the active backend of joblib runs the folds in threads,
    they return the same metrics and predictions as with `n_jobs=1`. Each fold
    receives its own copy of the forecaster, so the folds with refit do not fit
    the same forecaster at the same time.
    """
    def run_backtesting(n_jobs):
        forecaster = ForecasterRecursive(estimator=Ridge(random_state=123), lags=3)
        cv = TimeSeriesFold(
                 steps              = 5,
                 initial_train_size = 30,
                 refit              = refit,
                 verbose            = False
             )

        return backtesting_forecaster(
                   forecaster    = forecaster,
                   y             = y,
                   exog          = exog,
                   cv            = cv,
                   metric        = "mean_absolute_error",
                   n_jobs        = n_jobs,
                   show_progress = False
               )

    expected_metric, expected_predictions = run_backtesting(n_jobs=1)
    with parallel_config(backend="threading"):
        metric, predictions = run_backtesting(n_jobs=4)

    pd.testing.assert_frame_equal(metric, expected_metric)
    pd.testing.assert_frame_equal(predictions, expected_predictions)


class RidgeNotPicklable(Ridge):
    """
    Ridge that stores a lock when it is fitted, so a fitted forecaster with it
    cannot be pickled.
    """

    def fit(self, X, y, sample_weight=None):
        self.lock_ = threading.Lock()
        return super().fit(X, y, sample_weight=sample_weight)


@pytest.mark.parametrize(
    "refit",
    [True, False],
    ids=lambda refit: f"refit: {refit}",
)
def test_backtesting_forecaster_sequential_backend_does_not_serialize_forecaster(refit):
    """
    Test that, when the active backend of joblib runs the folds one after
    another in the main process (sequential backend), the forecaster is not
    serialized even if `n_jobs` is greater than 1: a forecaster that cannot be
    pickled returns the same metrics and predictions as with `n_jobs=1`.
    """
    def run_backtesting(n_jobs):
        forecaster = ForecasterRecursive(estimator=RidgeNotPicklable(), lags=3)
        cv = TimeSeriesFold(
                 steps              = 5,
                 initial_train_size = 30,
                 refit              = refit,
                 verbose            = False
             )

        return backtesting_forecaster(
                   forecaster    = forecaster,
                   y             = y,
                   exog          = exog,
                   cv            = cv,
                   metric        = "mean_absolute_error",
                   n_jobs        = n_jobs,
                   show_progress = False
               )

    expected_metric, expected_predictions = run_backtesting(n_jobs=1)
    with parallel_config(backend="sequential"):
        metric, predictions = run_backtesting(n_jobs=4)

    pd.testing.assert_frame_equal(metric, expected_metric)
    pd.testing.assert_frame_equal(predictions, expected_predictions)


@pytest.mark.parametrize(
    "min_work, expected_n_jobs",
    [(0.0, min(max(1, cpu_count() - 1), 3)),
     (1e6, 1)],
    ids=["enough work", "too little work"]
)
def test_backtesting_forecaster_n_jobs_auto_no_refit_limited_by_the_prediction_workload(
    min_work, expected_n_jobs
):
    """
    Test that, with `n_jobs='auto'` and no refit, backtesting_forecaster with a
    `HistGradientBoostingRegressor` predicts the first two folds in the main
    process, and runs the other 3 folds in parallel only if their estimated
    work is above the minimum of the platform (`min_work`, patched), with at
    most one job per fold. The predictions are the same as with `n_jobs=1`.
    `Parallel` is mocked with a sequential one, so no workers are started.
    """
    cv = TimeSeriesFold(steps=4, initial_train_size=30, refit=False, verbose=False)

    def run_backtesting(n_jobs):
        forecaster = ForecasterRecursive(
                         estimator=HistGradientBoostingRegressor(max_iter=5), lags=3
                     )
        return backtesting_forecaster(
                   forecaster    = forecaster,
                   y             = y,
                   cv            = cv,
                   metric        = "mean_absolute_error",
                   n_jobs        = n_jobs,
                   show_progress = False
               )

    expected_metric, expected_predictions = run_backtesting(n_jobs=1)
    with (
        patch.dict(
            "skforecast.model_selection._utils._MIN_PARALLEL_PREDICTION_SECONDS",
            {sys.platform: min_work}
        ),
        patch(
            "skforecast.model_selection._utils."
            "_MIN_PARALLEL_PREDICTION_SECONDS_DEFAULT",
            min_work
        ),
        patch(
            "skforecast.model_selection._validation.Parallel",
            side_effect=lambda **kwargs: Parallel(n_jobs=1)
        ) as mock_parallel
    ):
        metric, predictions = run_backtesting(n_jobs="auto")

    assert mock_parallel.call_args.kwargs == {"n_jobs": expected_n_jobs}
    pd.testing.assert_frame_equal(metric, expected_metric)
    pd.testing.assert_frame_equal(predictions, expected_predictions)


class ClockMovedByTheFolds:
    """
    Replacement of the `time` module in `_validation`, whose only use there is
    `perf_counter`. The time does not pass on its own: it is moved by the test,
    so the time measured for each fold does not depend on the machine.
    """

    def __init__(self):
        self.now = 0.0

    def perf_counter(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds


@pytest.mark.parametrize(
    "steps, slow_folds, expected_n_jobs",
    [(4, {0: 0.5}, 1),
     (4, {1: 0.5}, 1),
     (4, {0: 0.5, 1: 0.5}, 3),
     (7, {0: 2.0, 1: 2.0, 2: 2.0}, 1),
     (5, {0: 2.0, 1: 2.0, 2: 2.0, 3: 2.0}, 2)],
    ids=["5 folds, slow first fold", "5 folds, slow second fold",
         "5 folds, slow first two folds", "3 slow folds", "4 slow folds"]
)
def test_backtesting_forecaster_n_jobs_auto_no_refit_uses_fastest_of_first_two_folds(
    steps, slow_folds, expected_n_jobs
):
    """
    Test that, with `n_jobs='auto'` and no refit, backtesting_forecaster
    estimates the work of the folds with the fastest of the first two, so a
    slow first prediction (the first one of a process pays costs that the next
    ones do not) does not start the workers, and neither does a second fold
    that is slow by chance. The folds take the seconds of `slow_folds`, or 0.01
    seconds, in a clock moved by the test, and the minimum work to run in
    parallel is patched to 1 second:

    - 5 folds, slow first fold: 3 folds left * 0.01 seconds, one job.
    - 5 folds, slow second fold: 3 folds left * 0.01 seconds, one job.
    - 5 folds, slow first two folds: 3 folds left * 0.5 seconds, 3 jobs.
    - 3 slow folds: with fewer than 4 folds none is timed, one job.
    - 4 slow folds: 2 folds left * 2 seconds, 2 jobs.

    `select_n_jobs_backtesting` is patched to 4 jobs, so the result does not
    depend on the processors of the machine, and `Parallel` is mocked with a
    sequential one, so no workers are started. The predictions are the same as
    with `n_jobs=1`.
    """
    cv = TimeSeriesFold(steps=steps, initial_train_size=30, refit=False, verbose=False)

    def run_backtesting(n_jobs):
        forecaster = ForecasterRecursive(
                         estimator=HistGradientBoostingRegressor(max_iter=5), lags=3
                     )
        return backtesting_forecaster(
                   forecaster    = forecaster,
                   y             = y,
                   cv            = cv,
                   metric        = "mean_absolute_error",
                   n_jobs        = n_jobs,
                   show_progress = False
               )

    clock = ClockMovedByTheFolds()

    def fit_predict_moving_the_clock(**kwargs):
        clock.advance(slow_folds.get(kwargs["fold"][0], 0.01))
        return _fit_predict_forecaster(**kwargs)

    expected_metric, expected_predictions = run_backtesting(n_jobs=1)
    with (
        patch("skforecast.model_selection._validation.time", clock),
        patch(
            "skforecast.model_selection._validation.select_n_jobs_backtesting",
            return_value=4
        ),
        patch(
            "skforecast.model_selection._validation._fit_predict_forecaster",
            side_effect=fit_predict_moving_the_clock
        ),
        patch.dict(
            "skforecast.model_selection._utils._MIN_PARALLEL_PREDICTION_SECONDS",
            {sys.platform: 1.0}
        ),
        patch(
            "skforecast.model_selection._utils."
            "_MIN_PARALLEL_PREDICTION_SECONDS_DEFAULT",
            1.0
        ),
        patch(
            "skforecast.model_selection._validation.Parallel",
            side_effect=lambda **kwargs: Parallel(n_jobs=1)
        ) as mock_parallel
    ):
        metric, predictions = run_backtesting(n_jobs="auto")

    assert mock_parallel.call_args.kwargs == {"n_jobs": expected_n_jobs}
    pd.testing.assert_frame_equal(metric, expected_metric)
    pd.testing.assert_frame_equal(predictions, expected_predictions)


def test_backtesting_forecaster_n_jobs_auto_no_refit_warnings_same_as_n_jobs_1():
    """
    Test that, with `n_jobs='auto'` and no refit, the warnings raised in the
    two folds predicted in the main process (the second one warns) and in the
    folds that run in worker processes (the fourth one warns) are shown once
    each, with the same text, location and order as with `n_jobs=1`.
    `select_n_jobs_backtesting` is patched to 2 jobs and the minimum work to
    run in parallel to 0 seconds, so the folds left always run in workers.
    Only the warnings of the folds (`MissingValuesWarning`) are compared, not
    those that joblib may raise when it starts the workers.
    """
    def warnings_shown(n_jobs):
        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("always")
            _backtesting_exog_with_nan(n_jobs=n_jobs)

        return [
            (str(w.message), w.filename, w.lineno)
            for w in record
            if w.category is MissingValuesWarning
        ]

    expected = warnings_shown(n_jobs=1)
    with (
        patch(
            "skforecast.model_selection._validation.select_n_jobs_backtesting",
            return_value=2
        ),
        patch.dict(
            "skforecast.model_selection._utils._MIN_PARALLEL_PREDICTION_SECONDS",
            {sys.platform: 0.0}
        ),
        patch(
            "skforecast.model_selection._utils."
            "_MIN_PARALLEL_PREDICTION_SECONDS_DEFAULT",
            0.0
        ),
        patch(
            "skforecast.model_selection._validation.Parallel",
            side_effect=Parallel
        ) as mock_parallel
    ):
        results = warnings_shown(n_jobs="auto")

    assert mock_parallel.call_args.kwargs == {"n_jobs": 2}
    assert len(expected) == 4
    assert results == expected


def test_backtesting_forecaster_refit_with_in_place_transformers():
    """
    Test backtesting_forecaster with refit does not modify y and exog when
    the transformers write into their input (`StandardScaler(copy=False)`,
    also inside a Pipeline), so each fold is trained with the original data.
    """
    y_local = y.copy()
    exog_local = exog.copy()
    y_copy = y_local.copy()
    exog_copy = exog_local.copy()
    forecaster = ForecasterRecursive(
                     estimator        = Ridge(random_state=123),
                     lags             = 3,
                     transformer_y    = StandardScaler(copy=False),
                     transformer_exog = make_pipeline(StandardScaler(copy=False))
                 )
    cv = TimeSeriesFold(steps=5, initial_train_size=30, refit=True)

    metric, predictions = backtesting_forecaster(
                              forecaster    = forecaster,
                              y             = y_local,
                              exog          = exog_local,
                              cv            = cv,
                              metric        = 'mean_absolute_error',
                              show_progress = False
                          )

    expected_metric = pd.DataFrame(
        {'mean_absolute_error': [0.20581842374949408],
         'n_evaluated': [20]}
    )
    expected_predictions = pd.Series(
        data  = np.array([0.5529943509303938, 0.44468250372498735, 0.499618464515808,
                          0.5359711073124629, 0.48049600811673987, 0.437379006150009,
                          0.4576063805213535, 0.4464441831030807, 0.4447874201244352,
                          0.4501510754297612, 0.4478070043902567, 0.4960083322138661,
                          0.5186123537052421, 0.44921063487890267, 0.4514353011151097,
                          0.6304570032646761, 0.626060031922705, 0.49443812251542385,
                          0.5207804467729616, 0.5110457023621588]),
        index = pd.RangeIndex(start=30, stop=50, step=1),
        name  = 'pred'
    )

    pd.testing.assert_series_equal(y_local, y_copy)
    pd.testing.assert_series_equal(exog_local, exog_copy)
    pd.testing.assert_frame_equal(metric, expected_metric)
    pd.testing.assert_series_equal(predictions['pred'], expected_predictions)


@pytest.mark.parametrize(
    "n_jobs, refit, expected_n_jobs",
    [(-1, True, 4),
     (-2, True, 3),
     (-10, True, 1),
     (2, 0, 2)],
    ids=['-1', '-2', '-10', 'refit 0']
)
def test_backtesting_forecaster_integer_n_jobs_negative_and_refit_0(
    n_jobs, refit, expected_n_jobs
):
    """
    Test that backtesting_forecaster, with 4 CPUs (`joblib.cpu_count` patched)
    and 4 folds, resolves a negative `n_jobs` with the rule of joblib
    (`-1` all the CPUs, `-2` all but one, at least 1), and that `refit=0` is
    handled as `refit=False` (folds in parallel, without the warning of the
    intermittent refit). `Parallel` is mocked with a sequential one, so no
    workers are started.
    """
    forecaster = ForecasterRecursive(estimator=Ridge(random_state=123), lags=3)
    cv = TimeSeriesFold(
             steps              = 10,
             initial_train_size = 10,
             refit              = refit,
             fixed_train_size   = False,
             verbose            = False
         )

    with (
        warnings.catch_warnings(),
        patch("joblib.cpu_count", return_value=4),
        patch(
            "skforecast.model_selection._validation.Parallel",
            side_effect=lambda **kwargs: Parallel(n_jobs=1)
        ) as mock_parallel
    ):
        warnings.simplefilter("error", category=IgnoredArgumentWarning)
        backtesting_forecaster(
            forecaster    = forecaster,
            y             = y,
            cv            = cv,
            metric        = 'mean_absolute_error',
            n_jobs        = n_jobs,
            show_progress = False
        )

    assert mock_parallel.call_args.kwargs == {'n_jobs': expected_n_jobs}


@pytest.mark.parametrize(
    "refit",
    [True, False, 2],
    ids=lambda refit: f'refit: {refit}'
)
def test_backtesting_forecaster_ValueError_when_n_jobs_is_0(refit):
    """
    Test ValueError is raised in backtesting_forecaster when `n_jobs` is 0,
    with and without refit, and with intermittent refit (which runs with one
    job).
    """
    forecaster = ForecasterRecursive(estimator=Ridge(random_state=123), lags=3)
    cv = TimeSeriesFold(
             steps              = 10,
             initial_train_size = 10,
             refit              = refit,
             fixed_train_size   = False,
             verbose            = False
         )

    err_msg = re.escape("`n_jobs` must be a non-zero integer or 'auto'. Got 0.")
    with pytest.raises(ValueError, match=err_msg):
        backtesting_forecaster(
            forecaster    = forecaster,
            y             = y,
            cv            = cv,
            metric        = 'mean_absolute_error',
            n_jobs        = 0,
            show_progress = False
        )


def test_backtesting_forecaster_PicklingError_explained_when_joblib_cannot_write_temp_folder():
    """
    Test that the error raised by joblib when it cannot write the arrays of
    the tasks to its temporary folder explains the cause and how to solve it.
    `Parallel` is mocked with one that raises that error, so no workers are
    started.
    """
    forecaster = ForecasterRecursive(estimator=Ridge(random_state=123), lags=3)
    cv = TimeSeriesFold(steps=10, initial_train_size=30, refit=False, verbose=False)

    err_msg = re.escape(
        "Could not pickle the task to send it to the workers. joblib could not "
        "write to its temporary folder the large arrays that it sends to the "
        "worker processes (more than 1 MB by default)."
    )
    with (
        patch(
            "skforecast.model_selection._validation.Parallel",
            side_effect=lambda **kwargs: raise_joblib_temp_folder_error
        ),
        pytest.raises(pickle.PicklingError, match=err_msg)
    ):
        backtesting_forecaster(
            forecaster    = forecaster,
            y             = y,
            cv            = cv,
            metric        = 'mean_absolute_error',
            n_jobs        = 2,
            show_progress = False
        )


def test_backtesting_forecaster_PicklingError_explained_with_unwritable_joblib_temp_folder(
    tmp_path, monkeypatch
):
    """
    Test that, when the folds run in worker processes and joblib cannot write
    a forecaster of more than 1 MB to its temporary folder, the error explains
    the cause, and that the backtesting runs inside
    `parallel_config(max_nbytes=None)`, as the error suggests, with the same
    output as with `n_jobs=1`. `JOBLIB_TEMP_FOLDER` is a path below a file, so
    it cannot be created in any operating system. The forecaster has a
    `KNeighborsRegressor`, which stores its training data.
    """
    if effective_n_jobs(2) == 1:
        pytest.skip("joblib runs the folds in the main process.")

    not_a_folder = tmp_path / "not_a_folder"
    not_a_folder.write_text("")
    monkeypatch.setenv("JOBLIB_TEMP_FOLDER", str(not_a_folder / "joblib"))

    y_large = pd.Series(np.arange(20_000, dtype=float), name="y")
    cv = TimeSeriesFold(
             steps              = 5,
             initial_train_size = 19_990,
             refit              = False,
             verbose            = False
         )

    def run_backtesting(n_jobs):
        forecaster = ForecasterRecursive(estimator=KNeighborsRegressor(), lags=10)

        return backtesting_forecaster(
                   forecaster    = forecaster,
                   y             = y_large,
                   cv            = cv,
                   metric        = "mean_absolute_error",
                   n_jobs        = n_jobs,
                   show_progress = False
               )

    err_msg = re.escape(
        "Could not pickle the task to send it to the workers. joblib could not "
        "write to its temporary folder the large arrays that it sends to the "
        "worker processes (more than 1 MB by default)."
    )
    with pytest.raises(pickle.PicklingError, match=err_msg):
        run_backtesting(n_jobs=2)

    with parallel_config(max_nbytes=None):
        metric, predictions = run_backtesting(n_jobs=2)
    expected_metric, expected_predictions = run_backtesting(n_jobs=1)

    pd.testing.assert_frame_equal(metric, expected_metric)
    pd.testing.assert_frame_equal(predictions, expected_predictions)
    # NOTE: The 5 nearest neighbors of every window to predict are the last 5
    # windows of the training set, whose targets are 19985, ..., 19989.
    assert metric.loc[0, "mean_absolute_error"] == pytest.approx(7.5)
    np.testing.assert_allclose(predictions["pred"].to_numpy(), np.full(10, 19987.0))


def test_output_backtesting_forecaster_MissingValuesWarning_when_predicted_dates_not_in_y():
    """
    Test that the predicted dates that are not in `y` get NaN in `y_true` and
    `step` and are left out of the metrics, with a MissingValuesWarning,
    instead of taking the last value of `y` as their true value. `predict` is
    patched so that the dates of the last fold are one hour later.
    """
    y_dt = y.set_axis(pd.date_range('2020-01-01', periods=50, freq='D'))
    forecaster = ForecasterRecursive(estimator=Ridge(random_state=123), lags=3)
    cv = TimeSeriesFold(steps=5, initial_train_size=35, refit=False)

    warn_msg = re.escape(
        "The index of the series does not contain 5 of the predicted "
        "dates (the first is 2020-02-15 01:00:00)"
    )
    with patch.object(
        ForecasterRecursive, 'predict',
        predict_shifted(ForecasterRecursive.predict, start=y_dt.index[45])
    ):
        with pytest.warns(MissingValuesWarning, match=warn_msg):
            metric, backtest_predictions = backtesting_forecaster(
                forecaster    = forecaster,
                y             = y_dt,
                cv            = cv,
                metric        = 'mean_absolute_error',
                n_jobs        = 1,
                verbose       = False,
                show_progress = False
            )

    expected_metric = pd.DataFrame(
        {'mean_absolute_error': [0.22700850405574421], 'n_evaluated': [10]}
    )
    expected_predictions = pd.DataFrame(
        data={
            'fold': [0] * 5 + [1] * 5 + [2] * 5,
            'step': [1., 2., 3., 4., 5.] * 2 + [np.nan] * 5,
            'y_true': [
                0.31226122, 0.42635131, 0.89338916, 0.94416002, 0.50183668,
                0.62395295, 0.1156184, 0.31728548, 0.41482621, 0.86630916
            ] + [np.nan] * 5,
            'pred': np.array([
                0.4748269463085115, 0.4908065357372855, 0.482754974331425,
                0.4863679116866385, 0.4889410537959156, 0.5113349057477493,
                0.5404154678889908, 0.4949538732556976, 0.4892545791576037,
                0.4940788662289188, 0.5174023640001992, 0.4647775685496166,
                0.5257273888451635, 0.4973159906661339, 0.4851841483637773
            ])
        },
        index=pd.date_range('2020-02-05', periods=10, freq='D').append(
            pd.date_range('2020-02-15 01:00', periods=5, freq='D')
        ).as_unit(y_dt.index.unit)
    )

    pd.testing.assert_frame_equal(metric, expected_metric)
    pd.testing.assert_frame_equal(
        backtest_predictions, expected_predictions, check_freq=False
    )
