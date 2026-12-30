# Unit test _evaluate_grid_hyperparameters_stats
# ==============================================================================
import os
import re
import pytest
from unittest.mock import patch
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import ParameterGrid
from skforecast.stats import Sarimax, Ets
from skforecast.recursive import ForecasterStats
from skforecast.model_selection._split import TimeSeriesFold
from skforecast.model_selection._search import _evaluate_grid_hyperparameters_stats

# Fixtures
# from skforecast.recursive.tests.tests_forecaster_stats.fixtures_forecaster_stats import y_datetime
from ....recursive.tests.tests_forecaster_stats.fixtures_forecaster_stats import y_datetime
from ....recursive.tests.tests_forecaster_stats.fixtures_forecaster_stats import exog_datetime

from tqdm import tqdm
from functools import partialmethod
tqdm.__init__ = partialmethod(tqdm.__init__, disable=True)  # hide progress bar


def test_ValueError_evaluate_grid_hyperparameters_stats_when_multiple_estimators():
    """
    Test ValueError is raised in _evaluate_grid_hyperparameters_stats when 
    forecaster has more than one estimator.
    """
    forecaster = ForecasterStats(
                     estimator = [
                         Sarimax(order=(1, 1, 1)), Ets(model='AAN')
                     ]
                 )

    cv = TimeSeriesFold(
             steps              = 3,
             initial_train_size = len(y_datetime) - 12,
             refit              = False,
         )

    err_msg = re.escape(
        "Hyperparameter search with `ForecasterStats` is only available when "
        "the forecaster contains a single estimator. Got 2 "
        "estimators: ['skforecast.Sarimax', 'skforecast.Ets']. Initialize `ForecasterStats` with a single "
        "estimator to perform hyperparameter search."
    )
    with pytest.raises(ValueError, match=err_msg):
        _evaluate_grid_hyperparameters_stats(
            forecaster  = forecaster,
            y           = y_datetime,
            cv          = cv,
            param_grid  = [{'order': (1, 1, 1)}, {'order': (1, 2, 2)}],
            metric      = 'mean_absolute_error',
            return_best = False,
            verbose     = False
        )


def test_ValueError_evaluate_grid_hyperparameters_stats_when_return_best_and_len_y_exog_different():
    """
    Test ValueError is raised in _evaluate_grid_hyperparameters_stats when return_best 
    and length of `y` and `exog` do not match.
    """
    forecaster = ForecasterStats(
                     estimator = Sarimax(order=(3, 2, 0), maxiter=1000, method='cg', disp=False)
                 )
    exog_test = exog_datetime[:30].copy()
    
    cv = TimeSeriesFold(
             steps                 = 3,
             initial_train_size    = len(y_datetime) - 12,
             refit                 = False,
             fixed_train_size      = False,
             gap                   = 0,
             allow_incomplete_fold = True
         )

    err_msg = re.escape(
        (f'`exog` must have same number of samples as `y`. '
         f'length `exog`: ({len(exog_test)}), length `y`: ({len(y_datetime)})')
    )
    with pytest.raises(ValueError, match = err_msg):
        _evaluate_grid_hyperparameters_stats(
            forecaster  = forecaster,
            y           = y_datetime,
            cv          = cv,
            exog        = exog_test,
            param_grid  = [{'order': (1, 1, 1)}, {'order': (1, 2, 2)}, {'order': (1, 2, 3)}],
            metric      = 'mean_absolute_error',
            return_best = True,
            verbose     = False
        )

def test_evaluate_grid_hyperparameters_stats_warn_when_non_valid_params():
    """
    Test that a single warning is raised when non valid params are included in
    param_grid, with the candidate skipped.
    """

    param_grid = {
        "order": [(0, 1, 0)],
        "seasonal_order": [(0, 0, 0, 0)],
        "trend": [None, "no-valid-value"],
    }
    param_grid = list(ParameterGrid(param_grid))
    forecaster = ForecasterStats(estimator=Sarimax(order=(1, 1, 1), maxiter=500))
    cv = TimeSeriesFold(steps=12, initial_train_size=20)

    # The reason that follows comes from statsmodels and changes between versions
    msg = re.escape(
        "Parameters skipped: 1 of 2 candidates raises an error, so it is not in "
        "the results.\n"
    )
    with pytest.warns(RuntimeWarning, match=msg) as record:
        results = _evaluate_grid_hyperparameters_stats(
            forecaster=forecaster,
            y=y_datetime,
            cv=cv,
            param_grid=param_grid,
            metric="mean_absolute_error",
            return_best=False,
            suppress_warnings=True,
        )

    skipped_messages = [
        str(w.message) for w in record if "Parameters skipped" in str(w.message)
    ]
    assert len(skipped_messages) == 1
    assert (
        "  - params: {'order': (0, 1, 0), 'seasonal_order': (0, 0, 0, 0), "
        "'trend': 'no-valid-value'}"
    ) in skipped_messages[0]

    expected_results = pd.DataFrame(
        {
            "params": {
                0: {"order": (0, 1, 0), "seasonal_order": (0, 0, 0, 0), "trend": None}
            },
            "mean_absolute_error": {0: 0.14257583299999999},
            "order": {0: (0, 1, 0)},
            "seasonal_order": {0: (0, 0, 0, 0)},
            "trend": {0: None},
        }
    )
    expected_results.insert(2, 'n_evaluated', [30] * 1)
    pd.testing.assert_frame_equal(results, expected_results)


def test_ValueError_evaluate_grid_hyperparameters_stats_when_all_params_raise_exceptions():
    """
    Test that, when every combination of parameters raises an error during its
    evaluation, the RuntimeWarning of the candidates skipped is shown
    and a ValueError is raised from the first error, also with
    `return_best=False`.
    """
    # All trend values are invalid for Sarimax
    param_grid = [
        {"order": (0, 1, 0), "seasonal_order": (0, 0, 0, 0), "trend": "no-valid-1"},
        {"order": (0, 1, 0), "seasonal_order": (0, 0, 0, 0), "trend": "no-valid-2"},
    ]
    forecaster = ForecasterStats(estimator=Sarimax(order=(1, 1, 1), maxiter=500))
    cv = TimeSeriesFold(steps=12, initial_train_size=20)

    warn_msg = re.escape(
        "Parameters skipped: 2 of 2 candidates raise an error, so they are not in "
        "the results."
    )
    error_msg = re.escape(
        "None of the 2 candidates could be evaluated, so the search has no "
        "results. First error:\nValueError: "
    )
    with (
        pytest.warns(RuntimeWarning, match=warn_msg),
        pytest.raises(ValueError, match=f"^{error_msg}") as exc_info
    ):
        _evaluate_grid_hyperparameters_stats(
            forecaster    = forecaster,
            y             = y_datetime,
            cv            = cv,
            param_grid    = param_grid,
            metric        = "mean_absolute_error",
            return_best   = False,
            suppress_warnings = True,
            show_progress = False,
        )

    assert type(exc_info.value.__cause__).__name__ == "ValueError"
    assert not forecaster.is_fitted


def test_ValueError_evaluate_grid_hyperparameters_stats_when_metric_is_nan_in_all_candidates():
    """
    Test that a ValueError is raised when the metric is NaN in every candidate
    and that the forecaster is not modified.
    """
    def nan_metric(y_true, y_pred):
        return np.nan

    forecaster = ForecasterStats(estimator=Sarimax(order=(1, 0, 0)))

    err_msg = re.escape("The metric 'nan_metric' is NaN in the 2 candidates evaluated")
    with pytest.raises(ValueError, match=f"^{err_msg}"):
        _evaluate_grid_hyperparameters_stats(
            forecaster    = forecaster,
            y             = y_datetime,
            cv            = TimeSeriesFold(steps=12, initial_train_size=20),
            param_grid    = [{"order": (0, 1, 0)}, {"order": (0, 1, 1)}],
            metric        = nan_metric,
            return_best   = True,
            show_progress = False
        )

    assert not forecaster.is_fitted
    assert forecaster.estimators[0].order == (1, 0, 0)


def test_exception_evaluate_grid_hyperparameters_stats_metric_list_duplicate_names():
    """
    Test exception is raised in _evaluate_grid_hyperparameters_stats when a `list` of 
    metrics is used with duplicate names.
    """
    forecaster = ForecasterStats(
                     estimator = Sarimax(order=(3, 2, 0), maxiter=1000, method='cg', disp=False)
                 )
    
    cv = TimeSeriesFold(
             steps                 = 3,
             initial_train_size    = len(y_datetime) - 12,
             refit                 = False,
             fixed_train_size      = False,
             gap                   = 0,
             allow_incomplete_fold = True
         )
    
    err_msg = re.escape('When `metric` is a `list`, each metric name must be unique.')
    with pytest.raises(ValueError, match = err_msg):
        _evaluate_grid_hyperparameters_stats(
            forecaster  = forecaster,
            y           = y_datetime,
            cv          = cv,
            exog        = exog_datetime,
            param_grid  = [{'order': (1, 1, 1)}, {'order': (1, 2, 2)}, {'order': (1, 2, 3)}],
            metric      = ['mean_absolute_error', mean_absolute_error],
            return_best = True,
            verbose     = False
        )


def test_ValueError_evaluate_grid_hyperparameters_stats_when_metric_named_n_evaluated():
    """
    Test ValueError is raised in _evaluate_grid_hyperparameters_stats, before
    evaluating any candidate, when a metric is named `n_evaluated`, the column
    of the backtesting metrics with the number of points evaluated.
    """
    forecaster = ForecasterStats(
                     estimator = Sarimax(order=(3, 2, 0), maxiter=1000, method='cg', disp=False)
                 )
    cv = TimeSeriesFold(steps=3, initial_train_size=len(y_datetime) - 12, refit=False)

    def n_evaluated(y_true, y_pred):  # pragma: no cover
        return float(np.mean(np.abs(np.asarray(y_true) - np.asarray(y_pred))))

    err_msg = re.escape(
        "The backtesting metrics include the column 'n_evaluated' with the "
        "number of points evaluated. Rename the metric 'n_evaluated' passed in "
        "`metric`."
    )
    with pytest.raises(ValueError, match = err_msg):
        _evaluate_grid_hyperparameters_stats(
            forecaster  = forecaster,
            y           = y_datetime,
            cv          = cv,
            param_grid  = [{'order': (1, 1, 1)}, {'order': (1, 2, 2)}],
            metric      = n_evaluated,
            return_best = False,
            verbose     = False
        )


def test_output_evaluate_grid_hyperparameters_stats_with_mocked():
    """
    Test output of _evaluate_grid_hyperparameters_stats in ForecasterStats with mocked
    (mocked done in Skforecast v0.7.0).
    """
    forecaster = ForecasterStats(
                     estimator = Sarimax(order=(3, 2, 0), maxiter=1000, method='cg', disp=False)
                 )
    
    cv = TimeSeriesFold(
             steps                 = 3,
             initial_train_size    = len(y_datetime) - 12,
             refit                 = False,
             fixed_train_size      = False,
             gap                   = 0,
             allow_incomplete_fold = True
         )
    
    param_grid = [{'order': (3, 2, 0), 'trend': None}, 
                  {'order': (3, 2, 0), 'trend': 'c'}]

    results = _evaluate_grid_hyperparameters_stats(
                  forecaster  = forecaster,
                  y           = y_datetime,
                  cv          = cv,
                  param_grid  = param_grid,
                  metric      = 'mean_squared_error',
                  return_best = False,
                  verbose     = False
              )
    
    expected_results = pd.DataFrame(
        data  = {'params'            : [{'order': (3, 2, 0), 'trend': None}, 
                                        {'order': (3, 2, 0), 'trend': 'c'}],
                 'mean_squared_error': np.array([0.03683793, 0.03740798]),
                 'order'             : [(3, 2, 0), (3, 2, 0)],
                 'trend'             : [None, 'c']},
        index = pd.Index(np.array([0, 1]), dtype='int64')
    )

    expected_results.insert(2, 'n_evaluated', [12] * 2)
    pd.testing.assert_frame_equal(results, expected_results, atol=0.0001)


def test_output_evaluate_grid_hyperparameters_stats_exog_with_mocked():
    """
    Test output of _evaluate_grid_hyperparameters_stats in ForecasterStats 
    with exog with mocked (mocked done in Skforecast v0.7.0).
    """
    forecaster = ForecasterStats(
                     estimator = Sarimax(order=(3, 2, 0), maxiter=1000, method='cg', disp=False)
                 )
    
    cv = TimeSeriesFold(
             steps                 = 3,
             initial_train_size    = len(y_datetime) - 12,
             refit                 = False,
             fixed_train_size      = False,
             gap                   = 0,
             allow_incomplete_fold = True
         )
    
    param_grid = [{'order': (3, 2, 0), 'trend': None}, 
                  {'order': (3, 2, 0), 'trend': 'c'}]

    results = _evaluate_grid_hyperparameters_stats(
                  forecaster  = forecaster,
                  y           = y_datetime,
                  cv          = cv,
                  exog        = exog_datetime,
                  param_grid  = param_grid,
                  metric      = 'mean_squared_error',
                  return_best = False,
                  verbose     = False
              )
    
    expected_results = pd.DataFrame(
        data  = {'params'            : [{'order': (3, 2, 0), 'trend': None}, 
                                        {'order': (3, 2, 0), 'trend': 'c'}],
                 'mean_squared_error': np.array([0.18551857, 0.19151678]),
                 'order'             : [(3, 2, 0), (3, 2, 0)],
                 'trend'             : [None, 'c']},
        index = pd.Index(np.array([0, 1]), dtype='int64')
    )

    expected_results.insert(2, 'n_evaluated', [12] * 2)
    pd.testing.assert_frame_equal(results, expected_results, atol=0.0001)


def test_output_evaluate_grid_hyperparameters_stats_metric_list_with_mocked():
    """
    Test output of _evaluate_grid_hyperparameters_stats in ForecasterStats 
    with multiple metrics with mocked (mocked done in Skforecast v0.7.0).
    """
    forecaster = ForecasterStats(
                     estimator = Sarimax(order=(3, 2, 0), maxiter=1000, method='cg', disp=False)
                 )
    
    cv = TimeSeriesFold(
             steps                 = 3,
             initial_train_size    = len(y_datetime) - 12,
             refit                 = True,
             fixed_train_size      = False,
             gap                   = 0,
             allow_incomplete_fold = True
         )
    
    param_grid = [{'order': (3, 2, 0), 'trend': None}, 
                  {'order': (3, 2, 0), 'trend': 'c'}]

    results = _evaluate_grid_hyperparameters_stats(
                  forecaster  = forecaster,
                  y           = y_datetime,
                  cv          = cv,
                  param_grid  = param_grid,
                  metric      = [mean_absolute_error, 'mean_squared_error'],
                  return_best = False,
                  verbose     = False
              )
    
    expected_results = pd.DataFrame(
        data  = {'params'             : [{'order': (3, 2, 0), 'trend': None}, 
                                         {'order': (3, 2, 0), 'trend': 'c'}],
                 'mean_absolute_error': np.array([0.15724498, 0.16638452]),
                 'mean_squared_error' : np.array([0.0387042 , 0.04325543]),
                 'order'              : [(3, 2, 0), (3, 2, 0)],
                 'trend'              : [None, 'c']},
        index = pd.Index(np.array([0, 1]), dtype='int64')
    )

    expected_results.insert(3, 'n_evaluated', [12] * 2)
    pd.testing.assert_frame_equal(results, expected_results, atol=0.0001)
    

def test_evaluate_grid_hyperparameters_stats_when_return_best():
    """
    Test forecaster is refitted when return_best=True in 
    _evaluate_grid_hyperparameters_stats.
    """
    forecaster = ForecasterStats(
                     estimator = Sarimax(order=(3, 2, 0), maxiter=1000, method='cg', disp=False)
                 )
    
    cv = TimeSeriesFold(
             steps                 = 3,
             initial_train_size    = len(y_datetime) - 12,
             refit                 = True,
             fixed_train_size      = True,
             gap                   = 0,
             allow_incomplete_fold = True
         )
    
    param_grid = [{'order': (3, 2, 0), 'trend': None}, 
                  {'order': (3, 2, 0), 'trend': 'c'}]

    _evaluate_grid_hyperparameters_stats(
        forecaster        = forecaster,
        y                 = y_datetime,
        cv                = cv,
        param_grid        = param_grid,
        metric            = mean_absolute_error,
        return_best       = True,
        suppress_warnings = False,
        verbose           = True
    )
    
    expected_params = {
        'concentrate_scale': False,
        'dates': None,
        'disp': False,
        'enforce_invertibility': True,
        'enforce_stationarity': True,
        'freq': None,
        'hamilton_representation': False,
        'maxiter': 1000,
        'measurement_error': False,
        'method': 'cg',
        'missing': 'none',
        'mle_regression': True,
        'order': (3, 2, 0),
        'seasonal_order': (0, 0, 0, 0),
        'simple_differencing': False,
        'sm_fit_kwargs': {},
        'sm_init_kwargs': {},
        'sm_predict_kwargs': {},
        'start_params': None,
        'time_varying_regression': False,
        'trend': None,
        'trend_offset': 1,
        'use_exact_diffuse': False,
        'validate_specification': True
    }
    
    estimator_id = forecaster.estimator_ids[0]
    assert expected_params == forecaster.estimator_params_[estimator_id]


def test_evaluate_grid_hyperparameters_stats_output_file_when_single_metric():
    """
    Test output file is created when output_file is passed to
    _evaluate_grid_hyperparameters_stats and single metric.
    """
    forecaster = ForecasterStats(
                     estimator = Sarimax(order=(3, 2, 0), maxiter=1000, method='cg', disp=False)
                 )
    
    cv = TimeSeriesFold(
             steps                 = 3,
             initial_train_size    = len(y_datetime) - 12,
             refit                 = False,
             fixed_train_size      = False,
             gap                   = 0,
             allow_incomplete_fold = True
         )
    
    param_grid = [{'order': (3, 2, 0), 'trend': None}, 
                  {'order': (1, 1, 0), 'trend': 'c'}]
    output_file = 'test_evaluate_grid_hyperparameters_stats_output_file.txt'

    results = _evaluate_grid_hyperparameters_stats(
                  forecaster  = forecaster,
                  y           = y_datetime,
                  cv          = cv,
                  param_grid  = param_grid,
                  metric      = 'mean_squared_error',
                  return_best = False,
                  verbose     = False,
                  output_file = output_file
              )
    results  = results.astype({'params': str, 'order': str})

    def convert_none(val):  # pragma: no cover
        if val == 'None':
            return None
        return val

    assert os.path.isfile(output_file)
    output_file_content = pd.read_csv(output_file, sep='\t', low_memory=False, converters={'trend': convert_none})
    output_file_content = output_file_content.sort_values(by='mean_squared_error').reset_index(drop=True)
    output_file_content = output_file_content.astype({'params': str, 'order': str})
    pd.testing.assert_frame_equal(results, output_file_content)
    os.remove(output_file)


def test_evaluate_grid_hyperparameters_stats_output_file_when_metric_list():
    """
    Test output file is created when output_file is passed to
    _evaluate_grid_hyperparameters_stats and metric as list.
    """
    forecaster = ForecasterStats(
                     estimator = Sarimax(order=(3, 2, 0), maxiter=1000, method='cg', disp=False)
                 )
    
    cv = TimeSeriesFold(
             steps                 = 3,
             initial_train_size    = len(y_datetime) - 12,
             refit                 = True,
             fixed_train_size      = False,
             gap                   = 0,
             allow_incomplete_fold = True
         )
    
    param_grid = [{'order': (3, 2, 0), 'trend': None}, 
                  {'order': (1, 1, 0), 'trend': 'c'}]
    output_file = 'test_evaluate_grid_hyperparameters_stats_output_file.txt'

    results = _evaluate_grid_hyperparameters_stats(
                  forecaster  = forecaster,
                  y           = y_datetime,
                  cv          = cv,
                  param_grid  = param_grid,
                  metric      = [mean_absolute_error, 'mean_squared_error'],
                  return_best = False,
                  verbose     = False,
                  output_file = output_file
              )
    results  = results.astype({'params': str, 'order': str})

    def convert_none(val):  # pragma: no cover
        if val == 'None': 
            return None
        return val

    assert os.path.isfile(output_file)
    output_file_content = pd.read_csv(output_file, sep='\t', low_memory=False, converters={'trend': convert_none})
    output_file_content = output_file_content.sort_values(by='mean_squared_error').reset_index(drop=True)
    output_file_content = output_file_content.astype({'params': str, 'order': str})
    pd.testing.assert_frame_equal(results, output_file_content)
    os.remove(output_file)


def test_ValueError_evaluate_grid_hyperparameters_stats_when_n_jobs_is_0():
    """
    Test ValueError is raised in _evaluate_grid_hyperparameters_stats when
    `n_jobs` is 0, before any candidate is evaluated (instead of skipping every
    candidate with the same error).
    """
    forecaster = ForecasterStats(estimator=Sarimax(order=(1, 0, 0)))
    cv = TimeSeriesFold(
             steps              = 3,
             initial_train_size = len(y_datetime) - 12,
             refit              = False,
             fixed_train_size   = False
         )

    err_msg = re.escape("`n_jobs` must be a non-zero integer or 'auto'. Got 0.")
    with (
        patch("skforecast.model_selection._search.backtesting_stats") as mock_backtesting,
        pytest.raises(ValueError, match=err_msg)
    ):
        _evaluate_grid_hyperparameters_stats(
            forecaster    = forecaster,
            y             = y_datetime,
            cv            = cv,
            param_grid    = [{'order': (1, 0, 0)}, {'order': (2, 0, 0)}],
            metric        = 'mean_absolute_error',
            return_best   = False,
            n_jobs        = 0,
            verbose       = False,
            show_progress = False
        )

    mock_backtesting.assert_not_called()
