# Unit test backtesting_stats
# ==============================================================================
import re
import pickle
import warnings
import platform
from unittest.mock import patch
import pytest
import numpy as np
import pandas as pd
from joblib import Parallel, cpu_count, parallel_config
from sklearn.linear_model import Ridge
import skforecast.stats._arima as arima_module
import skforecast.stats._ets as ets_module
from skforecast.stats import Sarimax, Arar, Ets, Arima
from skforecast.recursive import ForecasterRecursive
from skforecast.recursive import ForecasterStats
from skforecast.model_selection._split import TimeSeriesFold
from skforecast.model_selection import backtesting_stats
from skforecast.model_selection._validation import _deserialize_forecaster_and_run_fold
from skforecast.exceptions import IgnoredArgumentWarning, MissingValuesWarning

# Fixtures
from ..fixtures_model_selection import y
from ..fixtures_model_selection import raise_joblib_temp_folder_error
from ..fixtures_model_selection import predict_shifted
from ....stats.tests.tests_arima.fixtures_arima import air_passengers, tol_pred
from ....recursive.tests.tests_forecaster_stats.fixtures_forecaster_stats import y_datetime
from ....recursive.tests.tests_forecaster_stats.fixtures_forecaster_stats import exog_datetime


def test_backtesting_forecaster_TypeError_when_forecaster_not_supported_types():
    """
    Test TypeError is raised in backtesting_forecaster if Forecaster is not one 
    of the types supported by the function.
    """
    forecaster = ForecasterRecursive(
                    estimator = Ridge(random_state=123),
                    lags      = 2
                 )
    
    cv = TimeSeriesFold(
             steps                 = 3,
             initial_train_size    = len(y_datetime) - 12,
             refit                 = False,
             fixed_train_size      = False,
             gap                   = 0,
             allow_incomplete_fold = True
         )

    err_msg = re.escape(
        "`forecaster` must be of type `ForecasterStats`. For all other "
        "types of forecasters use the other functions available in the "
        "`model_selection` module."
    )
    with pytest.raises(TypeError, match = err_msg):
        backtesting_stats(
            forecaster    = forecaster,
            y             = y_datetime,
            cv            = cv,
            metric        = 'mean_absolute_error',
            exog          = None,
            alpha         = None,
            interval      = None,
            verbose       = False,
            show_progress = False
        )


@pytest.mark.parametrize("n_jobs", [1, -1, 'auto'],
                         ids=lambda n: f'n_jobs: {n}')
def test_output_backtesting_stats_no_refit_no_exog_no_remainder_with_mocked(n_jobs):
    """
    Test output of backtesting_stats with backtesting mocked, Series y is mocked, no exog, 
    no refit, 12 observations to backtest, steps=3 (no remainder), metric='mean_squared_error'. 
    Mocked done with skforecast 0.7.0.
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
    
    metric, backtest_predictions = backtesting_stats(
                                       forecaster = forecaster,
                                       y          = y_datetime,
                                       cv         = cv,
                                       metric     = 'mean_squared_error',
                                       alpha      = None,
                                       interval   = None,
                                       n_jobs     = n_jobs,
                                       verbose    = True
                                   )
    
    expected_metric = pd.DataFrame({"mean_squared_error": [0.03683793335495359]})
    expected_preds = pd.DataFrame(
        data    = np.array([0.51853756, 0.5165776 , 0.51790214, 0.80140303, 0.84979734,
                            0.91918321, 0.84363512, 0.8804787 , 0.91651026, 0.42747836,
                            0.39041178, 0.23407875]),
        columns = ['pred'],
        index   = pd.date_range(start='2038', periods=12, freq='YE')
    )
    expected_preds.insert(0, 'fold', [0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3])

    expected_metric.insert(1, 'n_evaluated', [12])
    pd.testing.assert_frame_equal(expected_metric, metric, atol=0.0001)
    expected_preds.insert(1, 'step', [1, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2, 3])
    expected_preds.insert(2, 'y_true', [
        0.58897764, 0.62313362, 0.74083723, 0.72537176, 0.81580302, 0.81400947,
        0.92665305, 0.93727594, 0.52876165, 0.55933994, 0.57787166, 0.61492741
    ])
    pd.testing.assert_frame_equal(expected_preds, backtest_predictions, atol=0.0001)


@pytest.mark.parametrize("initial_train_size", 
                         [len(y_datetime) - 12, "2037-12-31"],
                         ids=lambda init: f'initial_train_size: {init}')
def test_output_backtesting_stats_no_refit_no_exog_remainder_with_mocked(initial_train_size):
    """
    Test output of backtesting_stats with backtesting mocked, Series y is mocked, no exog, 
    yes refit, 12 observations to backtest, steps=5 (remainder), metric='mean_squared_error'. 
    Mocked done with skforecast 0.7.0.
    """
    forecaster = ForecasterStats(
                     estimator = Sarimax(order=(3, 2, 0), maxiter=1000, method='cg', disp=False)
                 )
    
    cv = TimeSeriesFold(
             steps                 = 5,
             initial_train_size    = initial_train_size,
             refit                 = False,
             fixed_train_size      = False,
             gap                   = 0,
             allow_incomplete_fold = True
         )
    
    metric, backtest_predictions = backtesting_stats(
                                       forecaster = forecaster,
                                       y          = y_datetime,
                                       cv         = cv,
                                       metric     = 'mean_squared_error',
                                       alpha      = None,
                                       interval   = None,
                                       verbose    = False
                                   )
    
    expected_metric = pd.DataFrame({"mean_squared_error": [0.07396344749165738]})
    expected_preds = pd.DataFrame(
        data    = np.array([0.51853756, 0.5165776 , 0.51790214, 0.51193703, 0.4991191 ,
                            0.89343704, 0.95023804, 1.00278782, 1.07322123, 1.13932909,
                            0.5673885 , 0.43713008]),
        columns = ['pred'],
        index   = pd.date_range(start='2038', periods=12, freq='YE')
    )
    expected_preds.insert(0, 'fold', [0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 2, 2])

    expected_metric.insert(1, 'n_evaluated', [12])
    pd.testing.assert_frame_equal(expected_metric, metric, atol=0.0001)
    expected_preds.insert(1, 'step', [1, 2, 3, 4, 5, 1, 2, 3, 4, 5, 1, 2])
    expected_preds.insert(2, 'y_true', [
        0.58897764, 0.62313362, 0.74083723, 0.72537176, 0.81580302, 0.81400947,
        0.92665305, 0.93727594, 0.52876165, 0.55933994, 0.57787166, 0.61492741
    ])
    pd.testing.assert_frame_equal(expected_preds, backtest_predictions, atol=0.0001)


@pytest.mark.parametrize("n_jobs", [1, -1, 'auto'],
                         ids=lambda n: f'n_jobs: {n}')
def test_output_backtesting_stats_yes_refit_no_exog_no_remainder_with_mocked(n_jobs):
    """
    Test output of backtesting_stats with backtesting mocked, Series y is mocked, 
    no exog, yes refit, 12 observations to backtest, steps=3 (no remainder), 
    metric='mean_squared_error'. (Mocked done with skforecast 0.7.0.)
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
    
    metric, backtest_predictions = backtesting_stats(
                                       forecaster = forecaster,
                                       y          = y_datetime,
                                       cv         = cv,
                                       metric     = 'mean_squared_error',
                                       alpha      = None,
                                       interval   = None,
                                       n_jobs     = n_jobs,
                                       verbose    = False
                                   )
    
    expected_metric = pd.DataFrame({"mean_squared_error": [0.038704200731126036]})
    expected_preds = pd.DataFrame(
        data    = np.array([0.51853756, 0.5165776 , 0.51790214, 0.80295192, 0.85238217,
                            0.9244119 , 0.84173367, 0.8793909 , 0.91329115, 0.42336972,
                            0.38434305, 0.2093133 ]),
        columns = ['pred'],
        index   = pd.date_range(start='2038', periods=12, freq='YE')
    )
    expected_preds.insert(0, 'fold', [0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3])

    expected_metric.insert(1, 'n_evaluated', [12])
    pd.testing.assert_frame_equal(expected_metric, metric, atol=0.0001)
    expected_preds.insert(1, 'step', [1, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2, 3])
    expected_preds.insert(2, 'y_true', [
        0.58897764, 0.62313362, 0.74083723, 0.72537176, 0.81580302, 0.81400947,
        0.92665305, 0.93727594, 0.52876165, 0.55933994, 0.57787166, 0.61492741
    ])
    pd.testing.assert_frame_equal(expected_preds, backtest_predictions, atol=0.0001)


@pytest.mark.parametrize("n_jobs", [1, -1, "auto"],
                         ids=lambda n: f'n_jobs: {n}')
def test_output_backtesting_stats_yes_refit_no_exog_remainder_with_mocked(n_jobs):
    """
    Test output of backtesting_stats with backtesting mocked, Series y is mocked, 
    no exog, yes refit, 12 observations to backtest, steps=5 (remainder), 
    metric='mean_squared_error'. (Mocked done with skforecast 0.7.0.)
    """
    forecaster = ForecasterStats(
                     estimator = Sarimax(order=(3, 2, 0), maxiter=1000, method='cg', disp=False)
                 )
    
    cv = TimeSeriesFold(
             steps                 = 5,
             initial_train_size    = len(y_datetime) - 12,
             refit                 = True,
             fixed_train_size      = False,
             gap                   = 0,
             allow_incomplete_fold = True
         )
    
    metric, backtest_predictions = backtesting_stats(
                                        forecaster = forecaster,
                                        y          = y_datetime,
                                        cv         = cv,
                                        metric     = 'mean_squared_error',
                                        alpha      = None,
                                        interval   = None,
                                        n_jobs     = n_jobs,
                                        verbose    = False
                                   )
    
    expected_metric = pd.DataFrame({"mean_squared_error": [0.0754085450012623]})
    expected_preds = pd.DataFrame(
        data    = np.array([0.51853756, 0.5165776 , 0.51790214, 0.51193703, 0.4991191 ,
                            0.89513678, 0.94913026, 1.00437767, 1.07534674, 1.14049886,
                            0.56289528, 0.40343592]),
        columns = ['pred'],
        index   = pd.date_range(start='2038', periods=12, freq='YE')
    )
    expected_preds.insert(0, 'fold', [0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 2, 2])

    expected_metric.insert(1, 'n_evaluated', [12])
    pd.testing.assert_frame_equal(expected_metric, metric, atol=0.0001)
    expected_preds.insert(1, 'step', [1, 2, 3, 4, 5, 1, 2, 3, 4, 5, 1, 2])
    expected_preds.insert(2, 'y_true', [
        0.58897764, 0.62313362, 0.74083723, 0.72537176, 0.81580302, 0.81400947,
        0.92665305, 0.93727594, 0.52876165, 0.55933994, 0.57787166, 0.61492741
    ])
    pd.testing.assert_frame_equal(expected_preds, backtest_predictions, atol=0.0001)


def test_output_backtesting_stats_yes_refit_fixed_train_size_no_exog_no_remainder_with_mocked():
    """
    Test output of backtesting_stats with backtesting mocked, Series y is mocked, no exog, 
    yes refit, fixed_train_size yes, 12 observations to backtest, steps=3 (no remainder), 
    metric='mean_squared_error'. Mocked done with skforecast 0.7.0.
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
    
    metric, backtest_predictions = backtesting_stats(
                                        forecaster = forecaster,
                                        y          = y_datetime,
                                        cv         = cv,
                                        metric     = 'mean_squared_error',
                                        alpha      = None,
                                        interval   = None,
                                        verbose    = False
                                   )
    
    expected_metric = pd.DataFrame({"mean_squared_error": [0.04116499283290456]})
    expected_preds = pd.DataFrame(
        data    = np.array([0.51853756, 0.5165776 , 0.51790214, 0.80320348, 0.85236718,
                            0.92421562, 0.85060945, 0.88539784, 0.92172861, 0.41776604,
                            0.37024487, 0.1878739 ]),
        columns = ['pred'],
        index   = pd.date_range(start='2038', periods=12, freq='YE')
    )
    expected_preds.insert(0, 'fold', [0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3])

    expected_metric.insert(1, 'n_evaluated', [12])
    pd.testing.assert_frame_equal(expected_metric, metric, atol=0.0001)
    expected_preds.insert(1, 'step', [1, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2, 3])
    expected_preds.insert(2, 'y_true', [
        0.58897764, 0.62313362, 0.74083723, 0.72537176, 0.81580302, 0.81400947,
        0.92665305, 0.93727594, 0.52876165, 0.55933994, 0.57787166, 0.61492741
    ])
    pd.testing.assert_frame_equal(expected_preds, backtest_predictions, atol=0.0001)


def test_output_backtesting_stats_yes_refit_fixed_train_size_no_exog_remainder_with_mocked():
    """
    Test output of backtesting_stats with backtesting mocked, Series y is mocked, no exog, 
    yes refit, fixed_train_size yes, 12 observations to backtest, steps=5 (remainder), 
    metric='mean_squared_error'. Mocked done with skforecast 0.7.0.
    """
    forecaster = ForecasterStats(
                     estimator = Sarimax(order=(3, 2, 0), maxiter=1000, method='cg', disp=False)
                 )
    
    cv = TimeSeriesFold(
             steps                 = 5,
             initial_train_size    = len(y_datetime) - 12,
             refit                 = True,
             fixed_train_size      = True,
             gap                   = 0,
             allow_incomplete_fold = True
         )
    
    metric, backtest_predictions = backtesting_stats(
                                        forecaster = forecaster,
                                        y          = y_datetime,
                                        cv         = cv,
                                        metric     = 'mean_squared_error',
                                        alpha      = None,
                                        interval   = None,
                                        verbose    = False
                                   )
    
    expected_metric = pd.DataFrame({"mean_squared_error": [0.07571810495568278]})
    expected_preds = pd.DataFrame(
        data    = np.array([0.51853756, 0.5165776 , 0.51790214, 0.51193703, 0.4991191 ,
                            0.8959923 , 0.95147449, 1.00612185, 1.07723486, 1.14356597,
                            0.56321268, 0.40920121]),
        columns = ['pred'],
        index   = pd.date_range(start='2038', periods=12, freq='YE')
    )
    expected_preds.insert(0, 'fold', [0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 2, 2])

    expected_metric.insert(1, 'n_evaluated', [12])
    pd.testing.assert_frame_equal(expected_metric, metric, atol=0.0001)
    expected_preds.insert(1, 'step', [1, 2, 3, 4, 5, 1, 2, 3, 4, 5, 1, 2])
    expected_preds.insert(2, 'y_true', [
        0.58897764, 0.62313362, 0.74083723, 0.72537176, 0.81580302, 0.81400947,
        0.92665305, 0.93727594, 0.52876165, 0.55933994, 0.57787166, 0.61492741
    ])
    pd.testing.assert_frame_equal(expected_preds, backtest_predictions, atol=0.0001)
    

def test_output_backtesting_stats_no_refit_yes_exog_with_mocked():
    """
    Test output of backtesting_stats with backtesting mocked, Series y is mocked, yes exog, 
    no refit, 12 observations to backtest, steps=3 (no remainder), metric='mean_squared_error'. 
    Mocked done with skforecast 0.7.0.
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
    
    metric, backtest_predictions = backtesting_stats(
                                        forecaster = forecaster,
                                        y          = y_datetime,
                                        cv         = cv,
                                        exog       = exog_datetime,
                                        metric     = 'mean_squared_error',
                                        alpha      = None,
                                        interval   = None,
                                        verbose    = False
                                   )
    
    expected_metric = pd.DataFrame({"mean_squared_error": [0.18551856781581755]})
    expected_preds = pd.DataFrame(
        data    = np.array([ 0.59409098,  0.78323365,  0.99609033,  0.87882152,  1.02722143,
                             1.16176993,  0.85860472,  0.86636317,  0.68987477,  0.17788782,
                            -0.13577   , -0.50570715]),
        columns = ['pred'],
        index   = pd.date_range(start='2038', periods=12, freq='YE')
    )
    expected_preds.insert(0, 'fold', [0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3])

    expected_metric.insert(1, 'n_evaluated', [12])
    pd.testing.assert_frame_equal(expected_metric, metric, atol=0.0001)
    expected_preds.insert(1, 'step', [1, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2, 3])
    expected_preds.insert(2, 'y_true', [
        0.58897764, 0.62313362, 0.74083723, 0.72537176, 0.81580302, 0.81400947,
        0.92665305, 0.93727594, 0.52876165, 0.55933994, 0.57787166, 0.61492741
    ])
    pd.testing.assert_frame_equal(expected_preds, backtest_predictions, atol=0.0001)


def test_output_backtesting_stats_yes_refit_yes_exog_with_mocked():
    """
    Test output of backtesting_stats with backtesting mocked, Series y is mocked, yes exog, 
    yes refit, 12 observations to backtest, steps=3 (no remainder), metric='mean_squared_error'. 
    Mocked done with skforecast 0.7.0.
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
    
    metric, backtest_predictions = backtesting_stats(
                                        forecaster = forecaster,
                                        y          = y_datetime,
                                        cv         = cv,
                                        exog       = exog_datetime,
                                        metric     = 'mean_squared_error',
                                        alpha      = None,
                                        interval   = None,
                                        verbose    = False
                                   )
    
    expected_metric = pd.DataFrame({"mean_squared_error": [0.198652574804823]})
    expected_preds = pd.DataFrame(
        data    = np.array([ 0.59409098,  0.78323365,  0.99609033,  0.8786089 ,  1.02218448,
                             1.15283534,  0.8597644 ,  0.87093769,  0.71221024,  0.16839089,
                            -0.16421948, -0.55386343]),
        columns = ['pred'],
        index   = pd.date_range(start='2038', periods=12, freq='YE')
    )
    expected_preds.insert(0, 'fold', [0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3])

    expected_metric.insert(1, 'n_evaluated', [12])
    pd.testing.assert_frame_equal(expected_metric, metric, atol=0.0001)
    expected_preds.insert(1, 'step', [1, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2, 3])
    expected_preds.insert(2, 'y_true', [
        0.58897764, 0.62313362, 0.74083723, 0.72537176, 0.81580302, 0.81400947,
        0.92665305, 0.93727594, 0.52876165, 0.55933994, 0.57787166, 0.61492741
    ])
    pd.testing.assert_frame_equal(expected_preds, backtest_predictions, atol=0.0001)


def test_output_backtesting_stats_yes_refit_fixed_train_size_yes_exog_with_mocked():
    """
    Test output of backtesting_stats with backtesting mocked, Series y is mocked, yes exog, 
    yes refit, fixed_train_size, 12 observations to backtest, steps=5 (remainder), 
    metric='mean_squared_error'. Mocked done with skforecast 0.7.0.
    """
    forecaster = ForecasterStats(
                     estimator = Sarimax(order=(3, 2, 0), maxiter=1000, method='cg', disp=False)
                 )
    
    cv = TimeSeriesFold(
             steps                 = 5,
             initial_train_size    = len(y_datetime) - 12,
             refit                 = True,
             fixed_train_size      = True,
             gap                   = 0,
             allow_incomplete_fold = True
         )
    
    metric, backtest_predictions = backtesting_stats(
                                        forecaster = forecaster,
                                        y          = y_datetime,
                                        cv         = cv,
                                        exog       = exog_datetime,
                                        metric     = 'mean_squared_error',
                                        alpha      = None,
                                        interval   = None,
                                        verbose    = False
                                   )
    
    expected_metric = pd.DataFrame({"mean_squared_error": [0.0917642049564646]})
    expected_preds = pd.DataFrame(
        data    = np.array([0.59409098, 0.78323365, 0.99609033, 1.21449931, 1.4574755 ,
                            0.89448353, 0.99712901, 1.05090061, 0.92362208, 0.76795064,
                            0.45382855, 0.26823527]),
        columns = ['pred'],
        index   = pd.date_range(start='2038', periods=12, freq='YE')
    )
    expected_preds.insert(0, 'fold', [0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 2, 2])

    expected_metric.insert(1, 'n_evaluated', [12])
    pd.testing.assert_frame_equal(expected_metric, metric, atol=0.0001)
    expected_preds.insert(1, 'step', [1, 2, 3, 4, 5, 1, 2, 3, 4, 5, 1, 2])
    expected_preds.insert(2, 'y_true', [
        0.58897764, 0.62313362, 0.74083723, 0.72537176, 0.81580302, 0.81400947,
        0.92665305, 0.93727594, 0.52876165, 0.55933994, 0.57787166, 0.61492741
    ])
    pd.testing.assert_frame_equal(expected_preds, backtest_predictions, atol=0.0001)


def my_metric(y_true, y_pred):  # pragma: no cover
    """
    Callable metric
    """
    metric = ((y_true - y_pred) / len(y_true)).mean()
    
    return metric


def test_output_backtesting_stats_no_refit_yes_exog_callable_metric_with_mocked():
    """
    Test output of backtesting_stats with backtesting mocked, Series y is mocked, yes exog, 
    no refit, 12 observations to backtest, steps=3 (no remainder), callable metric. 
    Mocked done with skforecast 0.7.0.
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
    
    metric, backtest_predictions = backtesting_stats(
                                        forecaster = forecaster,
                                        y          = y_datetime,
                                        cv         = cv,
                                        exog       = exog_datetime,
                                        metric     = my_metric,
                                        alpha      = None,
                                        interval   = None,
                                        verbose    = False
                                   )
    
    expected_metric = pd.DataFrame({"my_metric": [0.007364452865679387]})
    expected_preds = pd.DataFrame(
        data    = np.array([ 0.59409098,  0.78323365,  0.99609033,  0.87882152,  1.02722143,
                             1.16176993,  0.85860472,  0.86636317,  0.68987477,  0.17788782,
                            -0.13577   , -0.50570715]),
        columns = ['pred'],
        index   = pd.date_range(start='2038', periods=12, freq='YE')
    )
    expected_preds.insert(0, 'fold', [0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3])

    expected_metric.insert(1, 'n_evaluated', [12])
    pd.testing.assert_frame_equal(expected_metric, metric, atol=0.0001)
    expected_preds.insert(1, 'step', [1, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2, 3])
    expected_preds.insert(2, 'y_true', [
        0.58897764, 0.62313362, 0.74083723, 0.72537176, 0.81580302, 0.81400947,
        0.92665305, 0.93727594, 0.52876165, 0.55933994, 0.57787166, 0.61492741
    ])
    pd.testing.assert_frame_equal(expected_preds, backtest_predictions, atol=0.0001)


def test_output_backtesting_stats_no_refit_no_exog_list_of_metrics_with_mocked():
    """
    Test output of backtesting_stats with backtesting mocked, Series y is mocked, yes exog, 
    no refit, 12 observations to backtest, steps=3 (no remainder), list of metrics. 
    Mocked done with skforecast 0.7.0.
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
    
    metric, backtest_predictions = backtesting_stats(
                                        forecaster = forecaster,
                                        y          = y_datetime,
                                        cv         = cv,
                                        metric     = [my_metric, 'mean_absolute_error'],
                                        alpha      = None,
                                        interval   = None,
                                        verbose    = False
                                   )
    
    expected_metric = pd.DataFrame({"my_metric": [0.004423392707787538], 
                                    "mean_absolute_error": [0.1535720350789038]})
    expected_preds = pd.DataFrame(
        data    = np.array([0.51853756, 0.5165776 , 0.51790214, 0.80140303, 0.84979734,
                            0.91918321, 0.84363512, 0.8804787 , 0.91651026, 0.42747836,
                            0.39041178, 0.23407875]),
        columns = ['pred'],
        index   = pd.date_range(start='2038', periods=12, freq='YE')
    )
    expected_preds.insert(0, 'fold', [0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3])

    expected_metric.insert(2, 'n_evaluated', [12])
    pd.testing.assert_frame_equal(expected_metric, metric, atol=0.0001)
    expected_preds.insert(1, 'step', [1, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2, 3])
    expected_preds.insert(2, 'y_true', [
        0.58897764, 0.62313362, 0.74083723, 0.72537176, 0.81580302, 0.81400947,
        0.92665305, 0.93727594, 0.52876165, 0.55933994, 0.57787166, 0.61492741
    ])
    pd.testing.assert_frame_equal(expected_preds, backtest_predictions, atol=0.0001)


def test_output_backtesting_stats_yes_refit_no_exog_callable_metric_with_mocked():
    """
    Test output of backtesting_stats with backtesting mocked, Series y is mocked, no exog, 
    yes refit, 12 observations to backtest, steps=3 (no remainder), callable metric. 
    Mocked done with skforecast 0.7.0.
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
    
    metric, backtest_predictions = backtesting_stats(
                                        forecaster = forecaster,
                                        y          = y_datetime,
                                        cv         = cv,
                                        metric     = my_metric,
                                        alpha      = None,
                                        interval   = None,
                                        verbose    = False
                                   )
    
    expected_metric = pd.DataFrame({"my_metric": [0.004644148042633733]})
    expected_preds = pd.DataFrame(
        data    = np.array([0.51853756, 0.5165776 , 0.51790214, 0.80295192, 0.85238217,
                            0.9244119 , 0.84173367, 0.8793909 , 0.91329115, 0.42336972,
                            0.38434305, 0.2093133 ]),
        columns = ['pred'],
        index   = pd.date_range(start='2038', periods=12, freq='YE')
    )
    expected_preds.insert(0, 'fold', [0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3])

    expected_metric.insert(1, 'n_evaluated', [12])
    pd.testing.assert_frame_equal(expected_metric, metric, atol=0.0001)
    expected_preds.insert(1, 'step', [1, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2, 3])
    expected_preds.insert(2, 'y_true', [
        0.58897764, 0.62313362, 0.74083723, 0.72537176, 0.81580302, 0.81400947,
        0.92665305, 0.93727594, 0.52876165, 0.55933994, 0.57787166, 0.61492741
    ])
    pd.testing.assert_frame_equal(expected_preds, backtest_predictions, atol=0.0001)


def test_output_backtesting_stats_yes_refit_fixed_train_size_yes_exog_list_of_metrics_with_mocked():
    """
    Test output of backtesting_stats with backtesting mocked, Series y is mocked, yes exog, 
    yes refit, fixed_train_size, 12 observations to backtest, steps=3 (no remainder), 
    list of metrics. Mocked done with skforecast 0.7.0.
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
    
    metric, backtest_predictions = backtesting_stats(
                                        forecaster = forecaster,
                                        y          = y_datetime,
                                        cv         = cv,
                                        exog       = exog_datetime,
                                        metric     = [my_metric, 'mean_absolute_scaled_error'],
                                        alpha      = None,
                                        interval   = None,
                                        verbose    = False
                                   )
    
    expected_metric = pd.DataFrame({"my_metric": [0.007877420102652216], 
                                    "mean_absolute_scaled_error": [3.9807353314434977]})
    expected_preds = pd.DataFrame(
        data    = np.array([ 0.59409098,  0.78323365,  0.99609033,  0.88202026,  1.03241114,
                             1.16808941,  0.86535534,  0.87277596,  0.69357041,  0.16628876,
                            -0.17189178, -0.56342057]),
        columns = ['pred'],
        index   = pd.date_range(start='2038', periods=12, freq='YE')
    )
    expected_preds.insert(0, 'fold', [0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3])

    expected_metric.insert(2, 'n_evaluated', [12])
    pd.testing.assert_frame_equal(expected_metric, metric, atol=0.0001)
    expected_preds.insert(1, 'step', [1, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2, 3])
    expected_preds.insert(2, 'y_true', [
        0.58897764, 0.62313362, 0.74083723, 0.72537176, 0.81580302, 0.81400947,
        0.92665305, 0.93727594, 0.52876165, 0.55933994, 0.57787166, 0.61492741
    ])
    pd.testing.assert_frame_equal(expected_preds, backtest_predictions, atol=0.0001)
    

def test_output_backtesting_stats_no_refit_yes_exog_interval_with_mocked():
    """
    Test output of backtesting_stats with backtesting mocked, Series y is mocked, yes exog, 
    no refit, 12 observations to backtest, steps=3 (no remainder), metric='mean_absolute_error',
    interval. Mocked done with skforecast 0.7.0.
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
    
    metric, backtest_predictions = backtesting_stats(
                                        forecaster = forecaster,
                                        y          = y_datetime,
                                        cv         = cv,
                                        exog       = exog_datetime,
                                        metric     = ['mean_absolute_error'],
                                        interval   = [0.025, 0.975],
                                        verbose    = False
                                   )
    
    expected_metric = pd.DataFrame({"mean_absolute_error": [0.3040748056175932]})
    expected_metric["coverage"] = [1.0]
    expected_metric["interval_width"] = [6.667294827683887]
    expected_values = np.array([[ 0.59409098, -1.08941968,  2.27760163],
                                [ 0.78323365, -2.51570095,  4.08216824],
                                [ 0.99609033, -4.02240666,  6.01458732],
                                [ 0.87882152, -0.80468913,  2.56233218],
                                [ 1.02722143, -2.27171317,  4.32615603],
                                [ 1.16176993, -3.85672705,  6.18026692],
                                [ 0.85860472, -0.82490594,  2.54211537],
                                [ 0.86636317, -2.43257143,  4.16529777],
                                [ 0.68987477, -4.32862221,  5.70837176],
                                [ 0.17788782, -1.50562283,  1.86139848],
                                [-0.13577   , -3.4347046 ,  3.16316459],
                                [-0.50570715, -5.52420413,  4.51278984]])

    expected_backtest_predictions = pd.DataFrame(
                                        data    = expected_values,
                                        columns = ['pred', 'lower_bound', 'upper_bound'],
                                        index   = pd.date_range(start='2038', periods=12, freq='YE')
                                    )  
    expected_backtest_predictions.insert(0, 'fold', [0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3])                                                   

    expected_metric.insert(3, 'n_evaluated', [12])
    pd.testing.assert_frame_equal(expected_metric, metric, atol=0.0001)
    expected_backtest_predictions.insert(1, 'step', [1, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2, 3])
    expected_backtest_predictions.insert(2, 'y_true', [
        0.58897764, 0.62313362, 0.74083723, 0.72537176, 0.81580302, 0.81400947,
        0.92665305, 0.93727594, 0.52876165, 0.55933994, 0.57787166, 0.61492741
    ])
    pd.testing.assert_frame_equal(expected_backtest_predictions, backtest_predictions, atol=0.0001)


def test_output_backtesting_stats_yes_refit_yes_exog_interval_with_mocked():
    """
    Test output of backtesting_stats with backtesting mocked, Series y is mocked, yes exog, 
    yes refit, 12 observations to backtest, steps=3 (no remainder), 
    metric='mean_absolute_error', interval. Mocked done with skforecast 0.7.0.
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
    
    metric, backtest_predictions = backtesting_stats(
                                        forecaster = forecaster,
                                        y          = y_datetime,
                                        cv         = cv,
                                        exog       = exog_datetime,
                                        metric     = 'mean_absolute_error',
                                        interval   = [0.025, 0.975],
                                        verbose    = False
                                   )
    
    expected_metric = pd.DataFrame({"mean_absolute_error": [0.31145145397674484]})
    expected_metric["coverage"] = [1.0]
    expected_metric["interval_width"] = [6.657028326924074]
    expected_values = np.array([[ 0.59409098, -1.08941968,  2.27760163],
                                [ 0.78323365, -2.51570095,  4.08216824],
                                [ 0.99609033, -4.02240666,  6.01458732],
                                [ 0.8786089 , -0.8166216 ,  2.57383939],
                                [ 1.02218448, -2.25140783,  4.29577679],
                                [ 1.15283534, -3.7591572 ,  6.06482787],
                                [ 0.8597644 , -0.84109595,  2.56062475],
                                [ 0.87093769, -2.39317559,  4.13505098],
                                [ 0.71221024, -4.21947832,  5.64389879],
                                [ 0.16839089, -1.52752939,  1.86431116],
                                [-0.16421948, -3.50117442,  3.17273546],
                                [-0.55386343, -5.6847384 ,  4.57701154]])

    expected_backtest_predictions = pd.DataFrame(
                                        data    = expected_values,
                                        columns = ['pred', 'lower_bound', 'upper_bound'],
                                        index   = pd.date_range(start='2038', periods=12, freq='YE')
                                    )  
    expected_backtest_predictions.insert(0, 'fold', [0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3])                                                     

    expected_metric.insert(3, 'n_evaluated', [12])
    pd.testing.assert_frame_equal(expected_metric, metric, atol=0.0001)
    expected_backtest_predictions.insert(1, 'step', [1, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2, 3])
    expected_backtest_predictions.insert(2, 'y_true', [
        0.58897764, 0.62313362, 0.74083723, 0.72537176, 0.81580302, 0.81400947,
        0.92665305, 0.93727594, 0.52876165, 0.55933994, 0.57787166, 0.61492741
    ])
    pd.testing.assert_frame_equal(expected_backtest_predictions, backtest_predictions, atol=0.0001)


def test_output_backtesting_stats_yes_refit_fixed_train_size_yes_exog_interval_with_mocked():
    """
    Test output of backtesting_stats with backtesting mocked, Series y is mocked, yes exog, 
    yes refit, fixed_train_size, 12 observations to backtest, steps=3 (no remainder), 
    metric='mean_absolute_error', interval. Mocked done with skforecast 0.7.0.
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
    
    metric, backtest_predictions = backtesting_stats(
                                       forecaster = forecaster,
                                       y          = y_datetime,
                                       cv         = cv,
                                       exog       = exog_datetime,
                                       metric     = ['mean_absolute_error'],
                                       interval   = [0.025, 0.975],
                                       verbose    = False
                                   )
    
    expected_metric = pd.DataFrame({"mean_absolute_error": [0.31329767191681507]})
    expected_metric["coverage"] = [1.0]
    expected_metric["interval_width"] = [6.696882579371329]
    expected_values = np.array([[ 0.59409098, -1.08941968,  2.27760163],
                                [ 0.78323365, -2.51570095,  4.08216824],
                                [ 0.99609033, -4.02240666,  6.01458732],
                                [ 0.88202026, -0.79712278,  2.56116331],
                                [ 1.03241114, -2.26295601,  4.32777829],
                                [ 1.16808941, -3.82752621,  6.16370504],
                                [ 0.86535534, -0.82088676,  2.55159744],
                                [ 0.87277596, -2.39786807,  4.14342   ],
                                [ 0.69357041, -4.32350585,  5.71064667],
                                [ 0.16628876, -1.53370994,  1.86628747],
                                [-0.17189178, -3.5242321 ,  3.18044855],
                                [-0.56342057, -5.74734656,  4.62050543]])

    expected_backtest_predictions = pd.DataFrame(
                                        data    = expected_values,
                                        columns = ['pred', 'lower_bound', 'upper_bound'],
                                        index   = pd.date_range(start='2038', periods=12, freq='YE')
                                    )
    expected_backtest_predictions.insert(0, 'fold', [0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3])                                                    

    expected_metric.insert(3, 'n_evaluated', [12])
    pd.testing.assert_frame_equal(expected_metric, metric, atol=0.0001)
    expected_backtest_predictions.insert(1, 'step', [1, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2, 3])
    expected_backtest_predictions.insert(2, 'y_true', [
        0.58897764, 0.62313362, 0.74083723, 0.72537176, 0.81580302, 0.81400947,
        0.92665305, 0.93727594, 0.52876165, 0.55933994, 0.57787166, 0.61492741
    ])
    pd.testing.assert_frame_equal(expected_backtest_predictions, backtest_predictions, atol=0.0001)


def test_output_backtesting_stats_fold_stride_with_mocked():
    """
    Test output of backtesting_stats with backtesting mocked, Series y is mocked, yes exog, 
    yes refit, fixed_train_size, 12 observations to backtest, steps=3 (no remainder), 
    fold stride. Mocked done with skforecast 0.18.0.
    """
    forecaster = ForecasterStats(
                     estimator = Sarimax(order=(3, 2, 0), maxiter=1000, method='cg', disp=False)
                 )
    
    cv = TimeSeriesFold(
             steps                 = 6,
             initial_train_size    = len(y_datetime) - 12,
             fold_stride           = 3,
             refit                 = True,
             fixed_train_size      = True,
             gap                   = 0,
             allow_incomplete_fold = True
         )
    
    metric, backtest_predictions = backtesting_stats(
                                        forecaster = forecaster,
                                        y          = y_datetime,
                                        cv         = cv,
                                        exog       = exog_datetime,
                                        metric     = 'mean_absolute_error',
                                        alpha      = None,
                                        interval   = None,
                                        verbose    = False
                                   )
    
    expected_metric = pd.DataFrame({"mean_absolute_error": [0.313297672064354]})
    expected_preds = pd.DataFrame(
        data    = np.array([
                      [0.        ,  0.59409098],
                      [0.        ,  0.78323365],
                      [0.        ,  0.99609033],
                      [0.        ,  1.21449931],
                      [0.        ,  1.4574755 ],
                      [0.        ,  1.68696099],
                      [1.        ,  0.88202026],
                      [1.        ,  1.03241114],
                      [1.        ,  1.16808941],
                      [1.        ,  1.34390467],
                      [1.        ,  1.4696968 ],
                      [1.        ,  1.41286359],
                      [2.        ,  0.86535534],
                      [2.        ,  0.87277596],
                      [2.        ,  0.69357041],
                      [2.        ,  0.48557182],
                      [2.        ,  0.28762654],
                      [2.        ,  0.05433193],
                      [3.        ,  0.16628876],
                      [3.        , -0.17189178],
                      [3.        , -0.56342057]]),
        columns = ['fold', 'pred'],
        index   = pd.DatetimeIndex([
                    '2038-12-31', '2039-12-31', '2040-12-31', '2041-12-31',
                    '2042-12-31', '2043-12-31', '2041-12-31', '2042-12-31',
                    '2043-12-31', '2044-12-31', '2045-12-31', '2046-12-31',
                    '2044-12-31', '2045-12-31', '2046-12-31', '2047-12-31',
                    '2048-12-31', '2049-12-31', '2047-12-31', '2048-12-31',
                    '2049-12-31'
                ])
    ).astype({'fold': int})

    expected_metric.insert(1, 'n_evaluated', [12])
    pd.testing.assert_frame_equal(expected_metric, metric, atol=0.0001)
    expected_preds.insert(1, 'step', [
        1, 2, 3, 4, 5, 6, 1, 2, 3, 4, 5, 6, 1, 2, 3, 4, 5, 6, 1, 2, 3
    ])
    expected_preds.insert(2, 'y_true', [
        0.58897764, 0.62313362, 0.74083723, 0.72537176, 0.81580302, 0.81400947,
        0.72537176, 0.81580302, 0.81400947, 0.92665305, 0.93727594, 0.52876165,
        0.92665305, 0.93727594, 0.52876165, 0.55933994, 0.57787166, 0.61492741,
        0.55933994, 0.57787166, 0.61492741
    ])
    pd.testing.assert_frame_equal(expected_preds, backtest_predictions, atol=0.0001)


def test_output_backtesting_stats_fold_stride_greater_than_steps_with_mocked():
    """
    Test output of backtesting_stats with backtesting mocked, Series y is mocked, yes exog, 
    yes refit, fixed_train_size, 12 observations to backtest, steps=3 (no remainder), 
    fold stride greater than steps. Mocked done with skforecast 0.18.0.
    """
    forecaster = ForecasterStats(
                     estimator = Sarimax(order=(3, 2, 0), maxiter=1000, method='cg', disp=False)
                 )
    
    cv = TimeSeriesFold(
             steps                 = 2,
             initial_train_size    = len(y_datetime) - 12,
             fold_stride           = 4,
             refit                 = True,
             fixed_train_size      = True,
             gap                   = 0,
             allow_incomplete_fold = True
         )
    
    metric, backtest_predictions = backtesting_stats(
                                        forecaster = forecaster,
                                        y          = y_datetime,
                                        cv         = cv,
                                        exog       = exog_datetime,
                                        metric     = 'mean_absolute_error',
                                        alpha      = None,
                                        interval   = None,
                                        verbose    = False
                                   )
    
    expected_metric = pd.DataFrame({"mean_absolute_error": [0.080745243332592]})
    expected_preds = pd.DataFrame(
        data    = np.array([
                      [0.        , 0.59409098],
                      [0.        , 0.78323365],
                      [1.        , 0.76895405],
                      [1.        , 0.81593985],
                      [2.        , 0.77460313],
                      [2.        , 0.5839772 ]]),
        columns = ['fold', 'pred'],
        index   = pd.DatetimeIndex([
                    '2038-12-31', '2039-12-31', '2042-12-31', '2043-12-31',
                    '2046-12-31', '2047-12-31'
                ])
    ).astype({'fold': int})

    expected_metric.insert(1, 'n_evaluated', [6])
    pd.testing.assert_frame_equal(expected_metric, metric, atol=0.0001)
    expected_preds.insert(1, 'step', [1, 2, 1, 2, 1, 2])
    expected_preds.insert(2, 'y_true', [
        0.58897764, 0.62313362, 0.81580302, 0.81400947, 0.52876165, 0.55933994
    ])
    pd.testing.assert_frame_equal(expected_preds, backtest_predictions, atol=0.0001)


@pytest.mark.skipif(
    platform.system() == 'Darwin',
    reason="Ets optimizer converges to different local minima on macOS"
)
def test_output_backtesting_stats_multiple_estimators_refit_False_with_mocked():
    """
    Test output of backtesting_stats with multiple estimators, refit=False,
    12 observations to backtest, steps=3, metric='mean_squared_error'.
    Note: Estimators different from Sarimax require refitting, so refit is
    internally set to True regardless of the value provided.
    """
    estimators = [
        Sarimax(order=(3, 2, 0), maxiter=1000, method='cg', disp=False),
        Arar(),
        Ets(),
        Arima(order=(1, 1, 1))
    ]
    forecaster = ForecasterStats(estimator=estimators)
    
    cv = TimeSeriesFold(
             steps                 = 3,
             initial_train_size    = len(y_datetime) - 12,
             refit                 = False,
             fixed_train_size      = False,
             gap                   = 0,
             allow_incomplete_fold = True
         )
    
    warn_msg = re.escape(
        "Estimators different from `skforecast.stats.Sarimax` require refitting "
        "since predictions must start from the end of the training set. `refit` "
        "is set to `True`, regardless of the value provided."
    )
    with pytest.warns(IgnoredArgumentWarning, match=warn_msg):
        metric, backtest_predictions = backtesting_stats(
                                            forecaster = forecaster,
                                            y          = y_datetime,
                                            cv         = cv,
                                            metric     = 'mean_squared_error',
                                            alpha      = None,
                                            interval   = None,
                                            verbose    = False
                                       )
    
    expected_metric = pd.DataFrame({
        'estimator_id': ['skforecast.Sarimax', 'skforecast.Arar', 
                         'skforecast.Ets', 'skforecast.Arima'],
        'mean_squared_error': [0.03870420, 0.00075339, 0.01301904, 0.01282563]
    })
    
    expected_preds = pd.DataFrame(
        data = {
            'fold': [0]*4 + [0]*4 + [0]*4 + [1]*4 + [1]*4 + [1]*4 + 
                    [2]*4 + [2]*4 + [2]*4 + [3]*4 + [3]*4 + [3]*4,
            'estimator_id': ['skforecast.Sarimax', 'skforecast.Arar', 
                             'skforecast.Ets', 'skforecast.Arima'] * 12,
            'pred': np.array([
                0.51853756, 0.59008805, 0.57787066, 0.56450749,
                0.5165776 , 0.6215785 , 0.59537616  , 0.5666523 ,
                0.51790214, 0.72728926, 0.61288166, 0.56806442,
                0.80295192, 0.74408697, 0.75445515, 0.73782662,
                0.85238217, 0.75550972, 0.77427814, 0.7397932 ,
                0.9244119 , 0.82159729, 0.79410112, 0.7385086 ,
                0.84173367, 0.95293211, 0.83545194, 0.80561376,
                0.8793909 , 0.93913951, 0.85577473, 0.8113779 ,
                0.91329115, 0.5480628 , 0.87609752, 0.80742048,
                0.42336972, 0.6195116 , 0.57297374, 0.57027113,
                0.38434305, 0.58648398, 0.59043320, 0.59693343,
                0.2093133 , 0.62192848, 0.60789266, 0.61405911
            ])
        },
        index = pd.DatetimeIndex(
            ['2038-12-31']*4 + ['2039-12-31']*4 + ['2040-12-31']*4 +
            ['2041-12-31']*4 + ['2042-12-31']*4 + ['2043-12-31']*4 +
            ['2044-12-31']*4 + ['2045-12-31']*4 + ['2046-12-31']*4 +
            ['2047-12-31']*4 + ['2048-12-31']*4 + ['2049-12-31']*4
        )
    )

    expected_metric.insert(2, 'n_evaluated', [12, 12, 12, 12])
    pd.testing.assert_frame_equal(expected_metric, metric, atol=0.0001)
    expected_preds.insert(0, 'estimator_id', expected_preds.pop('estimator_id'))
    expected_preds.insert(2, 'step', [
        1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3,
        1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3
    ])
    expected_preds.insert(3, 'y_true', [
        0.58897764, 0.58897764, 0.58897764, 0.58897764, 0.62313362, 0.62313362,
        0.62313362, 0.62313362, 0.74083723, 0.74083723, 0.74083723, 0.74083723,
        0.72537176, 0.72537176, 0.72537176, 0.72537176, 0.81580302, 0.81580302,
        0.81580302, 0.81580302, 0.81400947, 0.81400947, 0.81400947, 0.81400947,
        0.92665305, 0.92665305, 0.92665305, 0.92665305, 0.93727594, 0.93727594,
        0.93727594, 0.93727594, 0.52876165, 0.52876165, 0.52876165, 0.52876165,
        0.55933994, 0.55933994, 0.55933994, 0.55933994, 0.57787166, 0.57787166,
        0.57787166, 0.57787166, 0.61492741, 0.61492741, 0.61492741, 0.61492741
    ])
    pd.testing.assert_frame_equal(expected_preds, backtest_predictions, atol=0.0001)


@pytest.mark.skipif(
    platform.system() == 'Darwin',
    reason="Ets optimizer converges to different local minima on macOS"
)
def test_output_backtesting_stats_multiple_estimators_refit_True_with_mocked():
    """
    Test output of backtesting_stats with multiple estimators, refit=True,
    12 observations to backtest, steps=3, metric='mean_squared_error'.
    """
    estimators = [
        Sarimax(order=(3, 2, 0), maxiter=1000, method='cg', disp=False),
        Arar(),
        Ets(),
        Arima(order=(1, 1, 1))
    ]
    forecaster = ForecasterStats(estimator=estimators)
    
    cv = TimeSeriesFold(
             steps                 = 3,
             initial_train_size    = len(y_datetime) - 12,
             refit                 = True,
             fixed_train_size      = False,
             gap                   = 0,
             allow_incomplete_fold = True
         )
    
    metric, backtest_predictions = backtesting_stats(
                                        forecaster = forecaster,
                                        y          = y_datetime,
                                        cv         = cv,
                                        metric     = 'mean_squared_error',
                                        alpha      = None,
                                        interval   = None,
                                        verbose    = False
                                   )
    
    expected_metric = pd.DataFrame({
        'estimator_id': ['skforecast.Sarimax', 'skforecast.Arar', 
                         'skforecast.Ets', 'skforecast.Arima'],
        'mean_squared_error': [0.03870420, 0.00075339, 0.01301904, 0.01282563]
    })
    
    expected_preds = pd.DataFrame(
        data = {
            'fold': [0]*4 + [0]*4 + [0]*4 + [1]*4 + [1]*4 + [1]*4 + 
                    [2]*4 + [2]*4 + [2]*4 + [3]*4 + [3]*4 + [3]*4,
            'estimator_id': ['skforecast.Sarimax', 'skforecast.Arar', 
                             'skforecast.Ets', 'skforecast.Arima'] * 12,
            'pred': np.array([
                0.51853756, 0.59008805, 0.57787066, 0.56450749,
                0.5165776 , 0.6215785 , 0.59537616  , 0.5666523 ,
                0.51790214, 0.72728926, 0.61288166, 0.56806442,
                0.80295192, 0.74408697, 0.75445515, 0.73782662,
                0.85238217, 0.75550972, 0.77427814, 0.7397932 ,
                0.9244119 , 0.82159729, 0.79410112, 0.7385086 ,
                0.84173367, 0.95293211, 0.83545194, 0.80561376,
                0.8793909 , 0.93913951, 0.85577473, 0.8113779 ,
                0.91329115, 0.5480628 , 0.87609752, 0.80742048,
                0.42336972, 0.6195116 , 0.57297374, 0.57027113,
                0.38434305, 0.58648398, 0.59043320, 0.59693343,
                0.2093133 , 0.62192848, 0.60789266, 0.61405911
            ])
        },
        index = pd.DatetimeIndex(
            ['2038-12-31'] * 4 + ['2039-12-31'] * 4 + ['2040-12-31'] * 4 +
            ['2041-12-31'] * 4 + ['2042-12-31'] * 4 + ['2043-12-31'] * 4 +
            ['2044-12-31'] * 4 + ['2045-12-31'] * 4 + ['2046-12-31'] * 4 +
            ['2047-12-31'] * 4 + ['2048-12-31'] * 4 + ['2049-12-31'] * 4
        )
    )

    expected_metric.insert(2, 'n_evaluated', [12, 12, 12, 12])
    pd.testing.assert_frame_equal(expected_metric, metric, atol=0.0001)
    expected_preds.insert(0, 'estimator_id', expected_preds.pop('estimator_id'))
    expected_preds.insert(2, 'step', [
        1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3,
        1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3
    ])
    expected_preds.insert(3, 'y_true', [
        0.58897764, 0.58897764, 0.58897764, 0.58897764, 0.62313362, 0.62313362,
        0.62313362, 0.62313362, 0.74083723, 0.74083723, 0.74083723, 0.74083723,
        0.72537176, 0.72537176, 0.72537176, 0.72537176, 0.81580302, 0.81580302,
        0.81580302, 0.81580302, 0.81400947, 0.81400947, 0.81400947, 0.81400947,
        0.92665305, 0.92665305, 0.92665305, 0.92665305, 0.93727594, 0.93727594,
        0.93727594, 0.93727594, 0.52876165, 0.52876165, 0.52876165, 0.52876165,
        0.55933994, 0.55933994, 0.55933994, 0.55933994, 0.57787166, 0.57787166,
        0.57787166, 0.57787166, 0.61492741, 0.61492741, 0.61492741, 0.61492741
    ])
    pd.testing.assert_frame_equal(expected_preds, backtest_predictions, atol=0.0001)


def test_output_backtesting_stats_multiple_estimators_refit_False_interval_with_mocked():
    """
    Test output of backtesting_stats with multiple estimators, refit=False,
    12 observations to backtest, steps=3, metric='mean_squared_error', interval.
    Note: Estimators different from Sarimax require refitting, so refit is
    internally set to True regardless of the value provided.
    This test verifies the structure and columns of the output, but not exact
    interval values due to numerical variability in statistical models.
    """
    estimators = [
        Sarimax(order=(2, 1, 0)),
        Arar(),
        Ets(model='ANN'),
        Arima(order=(1, 1, 0))
    ]
    forecaster = ForecasterStats(estimator=estimators)
    
    cv = TimeSeriesFold(
             steps                 = 3,
             initial_train_size    = len(y_datetime) - 12,
             refit                 = False,
             fixed_train_size      = False,
             gap                   = 0,
             allow_incomplete_fold = True
         )
    
    warn_msg = re.escape(
        "Estimators different from `skforecast.stats.Sarimax` require refitting "
        "since predictions must start from the end of the training set. `refit` "
        "is set to `True`, regardless of the value provided."
    )
    with pytest.warns(IgnoredArgumentWarning, match=warn_msg):
        metric, backtest_predictions = backtesting_stats(
                                            forecaster = forecaster,
                                            y          = y_datetime,
                                            cv         = cv,
                                            metric     = 'mean_squared_error',
                                            interval   = [0.025, 0.975],
                                            verbose    = False
                                       )
    
    # Check metric structure
    assert list(metric.columns) == [
        'estimator_id', 'mean_squared_error', 'coverage', 'interval_width',
        'n_evaluated'
    ]
    assert metric['coverage'].between(0, 1).all()
    assert (metric['interval_width'] > 0).all()
    assert len(metric) == 4
    assert list(metric['estimator_id']) == [
        'skforecast.Sarimax', 'skforecast.Arar', 
        'skforecast.Ets', 'skforecast.Arima'
    ]
    
    # Check predictions structure
    assert list(backtest_predictions.columns) == [
        'estimator_id', 'fold', 'step', 'y_true', 'pred', 'lower_bound',
        'upper_bound'
    ]
    assert len(backtest_predictions) == 48  # 12 timesteps x 4 estimators
    assert set(backtest_predictions['estimator_id']) == {
        'skforecast.Sarimax', 'skforecast.Arar', 
        'skforecast.Ets', 'skforecast.Arima'
    }
    
    # Check that lower_bound < pred < upper_bound
    assert (backtest_predictions['lower_bound'] < backtest_predictions['pred']).all()
    assert (backtest_predictions['pred'] < backtest_predictions['upper_bound']).all()


def test_output_backtesting_stats_multiple_estimators_refit_True_interval_with_mocked():
    """
    Test output of backtesting_stats with multiple estimators, refit=True,
    12 observations to backtest, steps=3, metric='mean_squared_error', interval.
    This test verifies the structure and columns of the output, but not exact
    interval values due to numerical variability in statistical models.
    """
    estimators = [
        Sarimax(order=(2, 1, 0)),
        Arar(),
        Ets(model='ANN'),
        Arima(order=(1, 1, 0))
    ]
    forecaster = ForecasterStats(estimator=estimators)
    
    cv = TimeSeriesFold(
             steps                 = 3,
             initial_train_size    = len(y_datetime) - 12,
             refit                 = True,
             fixed_train_size      = False,
             gap                   = 0,
             allow_incomplete_fold = True
         )
    
    metric, backtest_predictions = backtesting_stats(
                                        forecaster = forecaster,
                                        y          = y_datetime,
                                        cv         = cv,
                                        metric     = 'mean_squared_error',
                                        interval   = [0.025, 0.975],
                                        verbose    = False
                                   )
    
    # Check metric structure
    assert list(metric.columns) == [
        'estimator_id', 'mean_squared_error', 'coverage', 'interval_width',
        'n_evaluated'
    ]
    assert metric['coverage'].between(0, 1).all()
    assert (metric['interval_width'] > 0).all()
    assert len(metric) == 4
    assert list(metric['estimator_id']) == [
        'skforecast.Sarimax', 'skforecast.Arar', 
        'skforecast.Ets', 'skforecast.Arima'
    ]
    
    # Check predictions structure
    assert list(backtest_predictions.columns) == [
        'estimator_id', 'fold', 'step', 'y_true', 'pred', 'lower_bound',
        'upper_bound'
    ]
    assert len(backtest_predictions) == 48  # 12 timesteps x 4 estimators
    assert set(backtest_predictions['estimator_id']) == {
        'skforecast.Sarimax', 'skforecast.Arar', 
        'skforecast.Ets', 'skforecast.Arima'
    }
    
    # Check that lower_bound < pred < upper_bound
    assert (backtest_predictions['lower_bound'] < backtest_predictions['pred']).all()
    assert (backtest_predictions['pred'] < backtest_predictions['upper_bound']).all()


@pytest.mark.parametrize("interval",
                         [None, [0.1, 0.9]],
                         ids = lambda interval: f'interval: {interval}')
@pytest.mark.parametrize("fold_stride",
                         [1, 2],
                         ids = lambda fold_stride: f'fold_stride: {fold_stride}')
def test_output_backtesting_stats_multiple_estimators_overlapping_folds(fold_stride, interval):
    """
    Test output of backtesting_stats with multiple estimators and overlapping
    folds (fold_stride < steps). The metrics and predictions of each estimator
    must be equal to those obtained backtesting each estimator alone.
    """
    estimators = [Arima(order=(1, 1, 1)), Arar()]
    cv = TimeSeriesFold(
             steps                 = 3,
             initial_train_size    = len(y_datetime) - 12,
             fold_stride           = fold_stride,
             refit                 = True,
             fixed_train_size      = False,
             gap                   = 0,
             allow_incomplete_fold = True
         )
    metrics = ['mean_absolute_error', 'mean_squared_error']

    forecaster = ForecasterStats(estimator=estimators)
    metric, backtest_predictions = backtesting_stats(
                                       forecaster = forecaster,
                                       y          = y_datetime,
                                       cv         = cv,
                                       metric     = metrics,
                                       interval   = interval,
                                       n_jobs     = 1,
                                       verbose    = False
                                   )

    expected_metric = []
    expected_preds = []
    for estimator in estimators:
        forecaster_alone = ForecasterStats(estimator=estimator)
        metric_alone, preds_alone = backtesting_stats(
                                        forecaster = forecaster_alone,
                                        y          = y_datetime,
                                        cv         = cv,
                                        metric     = metrics,
                                        interval   = interval,
                                        n_jobs     = 1,
                                        verbose    = False
                                    )
        estimator_id = forecaster_alone.estimator_ids[0]
        metric_alone.insert(0, 'estimator_id', estimator_id)
        preds_alone.insert(0, 'estimator_id', estimator_id)
        expected_metric.append(metric_alone)
        expected_preds.append(preds_alone)

    expected_metric = pd.concat(expected_metric, ignore_index=True)
    expected_preds = pd.concat(expected_preds)

    pd.testing.assert_frame_equal(expected_metric, metric)
    for estimator_id, preds in expected_preds.groupby('estimator_id', sort=False):
        pd.testing.assert_frame_equal(
            preds,
            backtest_predictions.query("estimator_id == @estimator_id")
        )


def test_output_backtesting_stats_auto_arima_arar_freeze_params_False_gap_air_passengers():
    """
    Test output of backtesting_stats with Arima in auto mode (order=None, 
    seasonal_order=None) and Arar estimators, freeze_params=False, gap=2.
    """

    arima_model = Arima(
        order=None,
        seasonal_order=None,
        start_p=0,
        start_q=0,
        max_p=3,
        max_q=3,
        max_P=1,
        max_Q=1,
        max_order=5,
        max_d=1,
        max_D=1,
        ic="aic",
        seasonal=True,
        test="kpss",
        nmodels=94,
        optim_method="BFGS",
        m=12,
        trace=False,
        stepwise=True,
    )

    forecaster = ForecasterStats(estimator=[arima_model, Arar()])
    
    cv = TimeSeriesFold(
             steps                 = 4,
             initial_train_size    = len(air_passengers) - 25,
             refit                 = True,
             fixed_train_size      = True,
             gap                   = 2,
             allow_incomplete_fold = True
         )
    
    metric, backtest_predictions = backtesting_stats(
                                        forecaster        = forecaster,
                                        y                 = air_passengers,
                                        cv                = cv,
                                        metric            = 'mean_squared_error',
                                        freeze_params     = False,
                                        verbose           = False,
                                        suppress_warnings = True
                                   )

    if platform.system() == 'Darwin':
        pred = np.array([
            324.3888933238531 , 340.1022930848203 , 368.3644198271058 , 395.86900010458464,
            354.37037090344916, 383.12152567620683, 369.36892381519647, 400.3651377066498 ,
            470.6037555950083 , 489.4700840646859 , 525.0055208965889 , 550.55008118621   ,
            537.7832843767532 , 564.5599864390709 , 435.8485892960508 , 462.0237303755497 ,
            399.0551320208363 , 407.7558921439507 , 348.58729481260735, 353.68722631437146,
            372.60142153113503, 386.24074228767284, 394.40093929516644, 410.6727684488692 ,
            381.5574768027353 , 385.7882862955174 , 443.9238817703871 , 453.4080742128472 ,
            432.00517369495793, 446.68136058648525, 454.9773438939827 , 472.6193871857283 ,
            495.5811056857534 , 518.4513859043446 , 570.03133396408   , 600.4843657784583 ,
            582.9000008013726 , 616.9713216265418 , 487.1105987117078 , 511.45349940155796,
            478.39991957321723, 456.124603123395  , 433.48790956078415, 405.13228126838396,
            476.4615951652013 , 444.53909803131955
        ])
        mse_expected = np.array([903.511301356675, 180.79811204373473])
    elif platform.system() == 'Windows':
        pred = np.array([
            324.38889332, 340.10229308, 368.36441983, 395.8690001 ,
            354.3703709 , 383.12152568, 369.36892382, 400.36513771,
            470.60298406, 489.47008406, 525.00476301, 550.55008119,
            537.7825933 , 564.55998644, 435.84799243, 462.02373038,
            399.05682793, 407.75589214, 348.58783703, 353.68722631,
            372.60249443, 386.24074229, 394.40163969, 410.67276845,
            381.5500481 , 385.7882863 , 443.91474634, 453.40807421,
            431.99676052, 446.68136059, 454.96905687, 472.61938719,
            495.55903236, 518.4513859 , 570.01156597, 600.48436578,
            582.88010159, 616.97132163, 487.09260001, 511.4534994 ,
            478.39991957, 456.12460312, 433.48790956, 405.13228127,
            476.46159517, 444.53909803
        ])
        mse_expected = np.array([903.76691146, 180.79811204])
    else:
        # Linux
        pred = np.array([
            324.38862224342733, 340.10229308482025, 368.36417129854203, 395.86900010458476,
            354.37011552092054, 383.12152567620683, 369.3686704324034 , 400.3651377066498 ,
            470.60420895680375, 489.47008406468586, 525.0059874505745 , 550.5500811862099 ,
            537.7837353341293 , 564.5599864390708 , 435.84900868307875, 462.02373037554946,
            399.05333990523394, 407.75589214395075, 348.5852343047034 , 353.68722631437146,
            372.59940222148856, 386.2407422876728 , 394.39929107773685, 410.67276844886914,
            381.54812252741   , 385.78828629551776, 443.91356781439504, 453.40807421284745,
            431.9952417396795 , 446.68136058648554, 454.96797249152047, 472.6193871857287 ,
            495.56634271805706, 518.4513859043446 , 570.0196020501702 , 600.4843657784581 ,
            582.8886961252969 , 616.9713216265417 , 487.10142821616745, 511.453499401558  ,
            478.4001324133968 , 456.12460312339476, 433.4880884281886 , 405.13228126838385,
            476.46178673191844, 444.53909803131955
        ])
        mse_expected = np.array([903.6933361983822, 180.79811204373485])
    
    expected_metric = pd.DataFrame({
        'estimator_id': ['skforecast.Arima', 'skforecast.Arar'],
        'mean_squared_error': mse_expected
    })
    
    expected_preds = pd.DataFrame(
        data = {
            'fold': [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2,
                     2, 2, 3, 3, 3, 3, 3, 3, 3, 3, 4, 4, 4, 4, 4, 4, 4, 4, 5, 5, 5, 5,
                     5, 5],
            'estimator_id': ['skforecast.Arima', 'skforecast.Arar', 'skforecast.Arima',
                             'skforecast.Arar', 'skforecast.Arima', 'skforecast.Arar',
                             'skforecast.Arima', 'skforecast.Arar', 'skforecast.Arima',
                             'skforecast.Arar', 'skforecast.Arima', 'skforecast.Arar',
                             'skforecast.Arima', 'skforecast.Arar', 'skforecast.Arima',
                             'skforecast.Arar', 'skforecast.Arima', 'skforecast.Arar',
                             'skforecast.Arima', 'skforecast.Arar', 'skforecast.Arima',
                             'skforecast.Arar', 'skforecast.Arima', 'skforecast.Arar',
                             'skforecast.Arima', 'skforecast.Arar', 'skforecast.Arima',
                             'skforecast.Arar', 'skforecast.Arima', 'skforecast.Arar',
                             'skforecast.Arima', 'skforecast.Arar', 'skforecast.Arima',
                             'skforecast.Arar', 'skforecast.Arima', 'skforecast.Arar',
                             'skforecast.Arima', 'skforecast.Arar', 'skforecast.Arima',
                             'skforecast.Arar', 'skforecast.Arima', 'skforecast.Arar',
                             'skforecast.Arima', 'skforecast.Arar', 'skforecast.Arima',
                             'skforecast.Arar'],
            'pred': pred,
            'estimator_params': [
                'AutoArima(1,1,0)(0,1,0)[12]', 'Arar(lags=(1, 2, 12, 13))',
                'AutoArima(1,1,0)(0,1,0)[12]', 'Arar(lags=(1, 2, 12, 13))',
                'AutoArima(1,1,0)(0,1,0)[12]', 'Arar(lags=(1, 2, 12, 13))',
                'AutoArima(1,1,0)(0,1,0)[12]', 'Arar(lags=(1, 2, 12, 13))',
                'AutoArima(1,0,0)(0,1,0)[12]', 'Arar(lags=(1, 2, 12, 13))',
                'AutoArima(1,0,0)(0,1,0)[12]', 'Arar(lags=(1, 2, 12, 13))',
                'AutoArima(1,0,0)(0,1,0)[12]', 'Arar(lags=(1, 2, 12, 13))',
                'AutoArima(1,0,0)(0,1,0)[12]', 'Arar(lags=(1, 2, 12, 13))',
                'AutoArima(3,0,0)(0,1,0)[12]', 'Arar(lags=(1, 2, 9, 10))',
                'AutoArima(3,0,0)(0,1,0)[12]', 'Arar(lags=(1, 2, 9, 10))',
                'AutoArima(3,0,0)(0,1,0)[12]', 'Arar(lags=(1, 2, 9, 10))',
                'AutoArima(3,0,0)(0,1,0)[12]', 'Arar(lags=(1, 2, 9, 10))',
                'AutoArima(3,0,0)(0,1,0)[12]', 'Arar(lags=(1, 2, 10, 13))',
                'AutoArima(3,0,0)(0,1,0)[12]', 'Arar(lags=(1, 2, 10, 13))',
                'AutoArima(3,0,0)(0,1,0)[12]', 'Arar(lags=(1, 2, 10, 13))',
                'AutoArima(3,0,0)(0,1,0)[12]', 'Arar(lags=(1, 2, 10, 13))',
                'AutoArima(1,0,0)(1,1,0)[12]', 'Arar(lags=(1, 2, 9, 10))',
                'AutoArima(1,0,0)(1,1,0)[12]', 'Arar(lags=(1, 2, 9, 10))',
                'AutoArima(1,0,0)(1,1,0)[12]', 'Arar(lags=(1, 2, 9, 10))',
                'AutoArima(1,0,0)(1,1,0)[12]', 'Arar(lags=(1, 2, 9, 10))',
                'AutoArima(1,1,0)(0,1,0)[12]', 'Arar(lags=(1, 2, 9, 10))',
                'AutoArima(1,1,0)(0,1,0)[12]', 'Arar(lags=(1, 2, 9, 10))',
                'AutoArima(1,1,0)(0,1,0)[12]', 'Arar(lags=(1, 2, 9, 10))'
            ]
        },
        index = pd.Index([121, 121, 122, 122, 123, 123, 124, 124, 125, 125, 126, 126, 127, 127,
                          128, 128, 129, 129, 130, 130, 131, 131, 132, 132, 133, 133, 134, 134,
                          135, 135, 136, 136, 137, 137, 138, 138, 139, 139, 140, 140, 141, 141,
                          142, 142, 143, 143])
    )

    expected_metric.insert(2, 'n_evaluated', [23, 23])
    pd.testing.assert_frame_equal(expected_metric, metric, rtol=0.01)
    expected_preds.insert(0, 'estimator_id', expected_preds.pop('estimator_id'))
    expected_preds.insert(2, 'step', [
        3, 3, 4, 4, 5, 5, 6, 6, 3, 3, 4, 4, 5, 5, 6, 6, 3, 3, 4, 4, 5, 5, 6, 6, 3, 3,
        4, 4, 5, 5, 6, 6, 3, 3, 4, 4, 5, 5, 6, 6, 3, 3, 4, 4, 5, 5
    ])
    expected_preds.insert(3, 'y_true', [
        342.0, 342.0, 406.0, 406.0, 396.0, 396.0, 420.0, 420.0, 472.0, 472.0, 548.0,
        548.0, 559.0, 559.0, 463.0, 463.0, 407.0, 407.0, 362.0, 362.0, 405.0, 405.0,
        417.0, 417.0, 391.0, 391.0, 419.0, 419.0, 461.0, 461.0, 472.0, 472.0, 535.0,
        535.0, 622.0, 622.0, 606.0, 606.0, 508.0, 508.0, 461.0, 461.0, 390.0, 390.0,
        432.0, 432.0
    ])
    pd.testing.assert_frame_equal(expected_preds, backtest_predictions, rtol=0.01)


@pytest.mark.parametrize(
    "freeze_params",
    [True, False],
    ids=lambda freeze: f'freeze_params: {freeze}'
)
def test_output_backtesting_stats_single_estimator_gap_no_interval(freeze_params):
    """
    Test output of backtesting_stats with a single estimator, gap > 0 and no
    interval. In this case `predict` returns a pandas Series, so the gap must
    be removed without column indexing. Predictions are compared with a
    manual fit and predict of each fold.
    """
    forecaster = ForecasterStats(estimator=Arima(order=(1, 1, 0)))
    cv = TimeSeriesFold(
             steps                 = 4,
             initial_train_size    = len(air_passengers) - 25,
             refit                 = True,
             gap                   = 2,
             allow_incomplete_fold = True
         )

    metric, backtest_predictions = backtesting_stats(
                                        forecaster        = forecaster,
                                        y                 = air_passengers,
                                        cv                = cv,
                                        metric            = 'mean_absolute_error',
                                        freeze_params     = freeze_params,
                                        n_jobs            = 1,
                                        show_progress     = False,
                                        suppress_warnings = True
                                   )

    cv.set_params({'window_size': 1, 'verbose': False})
    expected_preds = []
    for fold in cv.split(X=air_passengers, as_pandas=False):
        train_iloc_start, train_iloc_end = fold[1]
        test_iloc_start, test_iloc_end = fold[3]
        forecaster_fold = ForecasterStats(estimator=Arima(order=(1, 1, 0)))
        forecaster_fold.fit(y=air_passengers.iloc[train_iloc_start:train_iloc_end])
        pred = forecaster_fold.predict(steps=test_iloc_end - test_iloc_start)
        expected_preds.append(pred.iloc[2:].to_frame().assign(fold=fold[0]))
    expected_preds = pd.concat(expected_preds)[['fold', 'pred']]
    if not freeze_params:
        expected_preds['estimator_params'] = 'Arima(1,1,0)'

    expected_metric = pd.DataFrame({
        'mean_absolute_error': [
            np.mean(np.abs(
                air_passengers.loc[expected_preds.index] - expected_preds['pred']
            ))
        ]
    })

    assert backtest_predictions.shape[0] == 23
    expected_preds.insert(1, 'step', [
        3, 4, 5, 6, 3, 4, 5, 6, 3, 4, 5, 6, 3, 4, 5, 6, 3, 4, 5, 6, 3, 4, 5
    ])
    expected_preds.insert(2, 'y_true', [
        342.0, 406.0, 396.0, 420.0, 472.0, 548.0, 559.0, 463.0, 407.0, 362.0, 405.0,
        417.0, 391.0, 419.0, 461.0, 472.0, 535.0, 622.0, 606.0, 508.0, 461.0, 390.0,
        432.0
    ])
    pd.testing.assert_frame_equal(expected_preds, backtest_predictions)
    expected_metric.insert(1, 'n_evaluated', [23])
    pd.testing.assert_frame_equal(expected_metric, metric)


@pytest.mark.parametrize(
    "freeze_params, expected_metric",
    [(True, 2.8926272263334054), (False, 2.7797731527375893)],
    ids=lambda value: f'{value}'
)
def test_output_backtesting_stats_auto_arima_with_drift_and_exog(
    freeze_params, expected_metric
):
    """
    Test output of backtesting_stats with auto ARIMA when the selected model
    includes a drift term and exogenous variables. Before the fix, prediction
    failed because the future drift column was not added and, with
    `freeze_params=True`, the frozen model lost the drift term. The first fit
    selects ARIMA(2,1,2) with drift, which `freeze_params=True` keeps in every
    fold (the expected metric is the one of backtesting that model set by
    hand), while `freeze_params=False` selects ARIMA(0,1,0) in some folds.
    Data follow a random walk with drift 0.5 plus 2 * x.
    """
    rng = np.random.RandomState(123)
    n = 150
    idx = pd.date_range("2020-01-01", periods=n, freq="D")
    x = rng.normal(0, 1, n)
    y = pd.Series(np.cumsum(0.5 + rng.normal(0, 1, n)) + 2 * x, index=idx, name="y")
    exog = pd.Series(x, index=idx, name="x")

    forecaster = ForecasterStats(estimator=Arima(order=None, seasonal_order=None))
    cv = TimeSeriesFold(steps=10, initial_train_size=120, refit=True, verbose=False)
    metric, predictions = backtesting_stats(
                              forecaster    = forecaster,
                              y             = y,
                              exog          = exog,
                              cv            = cv,
                              metric        = 'mean_absolute_error',
                              freeze_params = freeze_params,
                              show_progress = False
                          )

    expected_pred_first_fold = np.array([
        53.05455301243655, 52.84403933832447, 54.62085697324249,
        56.37693992373822, 58.51309599304228, 55.19445992985424,
        57.79232775521178, 57.646267725872065, 58.028279498479925,
        56.400873088166044
    ])

    # Values that depend on where the optimizer stops, see `tol_pred`
    np.testing.assert_allclose(
        metric.loc[0, 'mean_absolute_error'], expected_metric, **tol_pred
    )
    # The predictions differ by up to 5e-7 (relative) between the CI runners
    # and by up to 1e-6 under perturbations, far less than `tol_pred`.
    np.testing.assert_allclose(
        predictions['pred'].to_numpy()[:10], expected_pred_first_fold, rtol=1e-4
    )


@pytest.mark.parametrize(
    "n_jobs",
    [1, 2],
    ids=lambda n_jobs: f'n_jobs: {n_jobs}'
)
def test_output_backtesting_stats_freeze_params_True_equal_to_selected_params_set_by_hand(n_jobs):
    """
    Test that backtesting_stats with automatic Arima and Ets and
    `freeze_params=True` gives the same output as backtesting the models
    selected in the first fit, with their parameters set by hand. Before the
    fix, each refit cloned the automatic estimators and the selection was
    repeated in every fold. The forecaster passed by the user is not modified.
    """
    forecaster = ForecasterStats(
                     estimator=[Arima(order=None, seasonal_order=None, m=12), Ets(m=12)]
                 )
    initial_train_size = len(air_passengers) - 36
    cv = TimeSeriesFold(
             steps              = 12,
             initial_train_size = initial_train_size,
             refit              = True,
             fixed_train_size   = False,
             verbose            = False
         )
    metric, backtest_predictions = backtesting_stats(
                                       forecaster        = forecaster,
                                       y                 = air_passengers,
                                       cv                = cv,
                                       metric            = 'mean_absolute_error',
                                       freeze_params     = True,
                                       n_jobs            = n_jobs,
                                       show_progress     = False,
                                       suppress_warnings = True
                                   )

    forecaster_first_fit = ForecasterStats(
        estimator=[Arima(order=None, seasonal_order=None, m=12), Ets(m=12)]
    )
    forecaster_first_fit.fit(y=air_passengers.iloc[:initial_train_size])
    forecaster_frozen = ForecasterStats(
        estimator=[
            type(estimator)(**estimator.best_params_)
            for estimator in forecaster_first_fit.estimators_
        ]
    )
    expected_metric, expected_predictions = backtesting_stats(
                                                forecaster        = forecaster_frozen,
                                                y                 = air_passengers,
                                                cv                = cv,
                                                metric            = 'mean_absolute_error',
                                                n_jobs            = 1,
                                                show_progress     = False,
                                                suppress_warnings = True
                                            )

    pd.testing.assert_frame_equal(metric, expected_metric)
    pd.testing.assert_frame_equal(backtest_predictions, expected_predictions)
    assert not forecaster.is_fitted
    assert [estimator.is_auto for estimator in forecaster.estimators] == [True, True]
    assert forecaster.estimators[0].get_params() == (
        Arima(order=None, seasonal_order=None, m=12).get_params()
    )
    assert forecaster.estimators[1].get_params() == Ets(m=12).get_params()


@pytest.mark.parametrize(
    "estimators, expected_kwargs",
    [([Sarimax(order=(1, 0, 0))], {'n_jobs': 2, 'mmap_mode': 'c'}),
     ([Arima(order=(1, 0, 0)), Sarimax(order=(1, 0, 0))],
      {'n_jobs': 2, 'mmap_mode': 'c'}),
     ([Arima(order=(1, 0, 0))], {'n_jobs': 2})],
    ids=['Sarimax', 'Arima and Sarimax', 'Arima']
)
def test_backtesting_stats_Parallel_mmap_mode_c_only_with_Sarimax(
    estimators, expected_kwargs
):
    """
    Test that backtesting_stats passes `mmap_mode='c'` to joblib only when the
    forecaster has a Sarimax. joblib sends the arrays over 1 MB to the workers
    as read-only memmaps by default, and the Kalman filter of a fitted Sarimax
    cannot be unpickled from them (`ValueError: buffer source array is
    read-only`). `Parallel` is mocked with a sequential one, so no workers
    are started.
    """
    forecaster = ForecasterStats(estimator=estimators)
    cv = TimeSeriesFold(
             steps              = 6,
             initial_train_size = len(y_datetime) - 12,
             refit              = True,
             fixed_train_size   = False,
             verbose            = False
         )

    with patch(
        'skforecast.model_selection._validation.Parallel',
        side_effect=lambda **kwargs: Parallel(n_jobs=1)
    ) as mock_parallel:
        backtesting_stats(
            forecaster        = forecaster,
            y                 = y_datetime,
            cv                = cv,
            metric            = 'mean_absolute_error',
            n_jobs            = 2,
            show_progress     = False,
            suppress_warnings = True
        )

    assert mock_parallel.call_args.kwargs == expected_kwargs


@pytest.mark.parametrize(
    "n_jobs, expected_n_jobs",
    [(1, 1), (10, 2), (-1, min(cpu_count(), 2))],
    ids=["1", "int above folds", "-1"]
)
def test_backtesting_stats_n_jobs_limited_by_the_number_of_folds(
    n_jobs, expected_n_jobs
):
    """
    Test that backtesting_stats starts no more workers than there are folds
    (2), also with an integer `n_jobs` (`-1` is all the processors). `Parallel`
    is mocked with a sequential one, so no workers are started.
    """
    forecaster = ForecasterStats(estimator=Arima(order=(1, 0, 0)))
    cv = TimeSeriesFold(
             steps              = 6,
             initial_train_size = len(y_datetime) - 12,
             refit              = True,
             fixed_train_size   = False,
             verbose            = False
         )

    with patch(
        "skforecast.model_selection._validation.Parallel",
        side_effect=lambda **kwargs: Parallel(n_jobs=1)
    ) as mock_parallel:
        backtesting_stats(
            forecaster        = forecaster,
            y                 = y_datetime,
            cv                = cv,
            metric            = "mean_absolute_error",
            n_jobs            = n_jobs,
            show_progress     = False,
            suppress_warnings = True
        )

    assert mock_parallel.call_args.kwargs == {"n_jobs": expected_n_jobs}


def test_backtesting_stats_serializes_forecaster_once_with_n_jobs_above_1():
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

    cv = TimeSeriesFold(
             steps              = 6,
             initial_train_size = len(y_datetime) - 12,
             refit              = True,
             fixed_train_size   = False,
             verbose            = False
         )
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
            backtesting_stats(
                forecaster        = ForecasterStats(estimator=Arima(order=(1, 0, 0))),
                y                 = y_datetime,
                cv                = cv,
                metric            = "mean_absolute_error",
                n_jobs            = n_jobs,
                show_progress     = False,
                suppress_warnings = True
            )

    received_n_jobs_1, received_n_jobs_2 = received[:2], received[2:]
    assert len(received_n_jobs_1) == len(received_n_jobs_2) == 2
    assert all(isinstance(f, ForecasterStats) for f in received_n_jobs_1)
    assert all(isinstance(f, np.ndarray) for f in received_n_jobs_2)
    assert received_n_jobs_2[0] is received_n_jobs_2[1]


def test_backtesting_stats_threading_backend_same_output_as_n_jobs_1():
    """
    Test that, when the active backend of joblib runs the folds in threads,
    they return the same metrics and predictions as with `n_jobs=1`. Each fold
    receives its own copy of the forecaster, so the folds with refit do not fit
    the same forecaster at the same time. Only with refit: without it,
    `backtesting_stats` runs with one job (and an `Arima` is always refitted).
    """
    def run_backtesting(n_jobs):
        forecaster = ForecasterStats(estimator=Arima(order=(1, 0, 0)))
        cv = TimeSeriesFold(
                 steps              = 3,
                 initial_train_size = len(y_datetime) - 12,
                 refit              = True,
                 fixed_train_size   = False,
                 verbose            = False
             )

        return backtesting_stats(
                   forecaster        = forecaster,
                   y                 = y_datetime,
                   cv                = cv,
                   metric            = "mean_absolute_error",
                   n_jobs            = n_jobs,
                   show_progress     = False,
                   suppress_warnings = True
               )

    expected_metric, expected_predictions = run_backtesting(n_jobs=1)
    with parallel_config(backend="threading"):
        metric, predictions = run_backtesting(n_jobs=4)

    pd.testing.assert_frame_equal(metric, expected_metric)
    pd.testing.assert_frame_equal(predictions, expected_predictions)


@pytest.mark.parametrize(
    "freeze_params, expected_n_searches",
    [(True, 1), (False, 3)],
    ids=lambda value: f'{value}'
)
def test_backtesting_stats_freeze_params_number_of_automatic_searches(
    freeze_params, expected_n_searches
):
    """
    Test that, with `refit=True`, the automatic selection of Arima and Ets runs
    only in the first fit when `freeze_params=True` and in every fit (3 folds)
    when `freeze_params=False`, where the selected models are returned in the
    `estimator_params` column.
    """
    forecaster = ForecasterStats(
                     estimator=[Arima(order=None, seasonal_order=None, m=12), Ets(m=12)]
                 )
    cv = TimeSeriesFold(
             steps              = 12,
             initial_train_size = len(air_passengers) - 36,
             refit              = True,
             verbose            = False
         )

    with (
        patch(
            'skforecast.stats._arima.auto_arima', wraps=arima_module.auto_arima
        ) as mock_auto_arima,
        patch(
            'skforecast.stats._ets.auto_ets', wraps=ets_module.auto_ets
        ) as mock_auto_ets,
    ):
        _, backtest_predictions = backtesting_stats(
                                      forecaster        = forecaster,
                                      y                 = air_passengers,
                                      cv                = cv,
                                      metric            = 'mean_absolute_error',
                                      freeze_params     = freeze_params,
                                      n_jobs            = 1,
                                      show_progress     = False,
                                      suppress_warnings = True
                                  )

    assert mock_auto_arima.call_count == expected_n_searches
    assert mock_auto_ets.call_count == expected_n_searches
    assert ('estimator_params' in backtest_predictions.columns) is not freeze_params


def test_output_backtesting_stats_freeze_params_refit_False_Sarimax():
    """
    Test that `freeze_params` does not change the predictions with
    `refit=False` (only allowed with Sarimax, which has no automatic
    selection). With `freeze_params=False`, the `estimator_params` column is
    added.
    """
    forecaster = ForecasterStats(estimator=Sarimax(order=(1, 1, 0), disp=False))
    cv = TimeSeriesFold(
             steps              = 12,
             initial_train_size = len(air_passengers) - 36,
             refit              = False,
             verbose            = False
         )

    results = {
        freeze_params: backtesting_stats(
                           forecaster        = forecaster,
                           y                 = air_passengers,
                           cv                = cv,
                           metric            = 'mean_absolute_error',
                           freeze_params     = freeze_params,
                           show_progress     = False,
                           suppress_warnings = True
                       )
        for freeze_params in [True, False]
    }

    pd.testing.assert_frame_equal(results[True][0], results[False][0])
    pd.testing.assert_frame_equal(
        results[True][1], results[False][1].drop(columns='estimator_params')
    )
    assert results[False][1]['estimator_params'].unique().tolist() == [
        'Sarimax(1,1,0)(0,0,0)[0]'
    ]


def test_backtesting_stats_IgnoredArgumentWarning_integer_refit_with_non_Sarimax():
    """
    Test that an integer `refit` other than 1 (intermittent refit) with an
    estimator different from Sarimax issues an IgnoredArgumentWarning and is
    set to True, the same as `refit=False`. Before the fix, it raised a
    NotImplementedError about `last_window` in the folds without refit.
    """
    forecaster = ForecasterStats(estimator=Arima(order=(1, 1, 1)))
    cv = TimeSeriesFold(
             steps              = 3,
             initial_train_size = len(y_datetime) - 12,
             refit              = 2,
             verbose            = False
         )

    warn_msg = re.escape(
        "Estimators different from `skforecast.stats.Sarimax` require refitting "
        "since predictions must start from the end of the training set. `refit` "
        "is set to `True`, regardless of the value provided."
    )
    with pytest.warns(IgnoredArgumentWarning, match=warn_msg):
        metric, predictions = backtesting_stats(
                                  forecaster    = forecaster,
                                  y             = y_datetime,
                                  cv            = cv,
                                  metric        = 'mean_squared_error',
                                  show_progress = False
                              )

    # The squared error of small residuals amplifies the platform differences
    # of the predictions (see `tol_pred`), so the metric is compared with a
    # looser tolerance.
    np.testing.assert_allclose(
        metric.loc[0, 'mean_squared_error'], 0.01505251113240201, rtol=1e-2
    )
    assert len(predictions) == 12


def test_backtesting_stats_ValueError_when_alpha_and_interval_are_provided():
    """
    Test ValueError is raised when both `alpha` and `interval` are provided.
    """
    forecaster = ForecasterStats(estimator=Arima(order=(1, 1, 0)))
    cv = TimeSeriesFold(
             steps              = 3,
             initial_train_size = len(y_datetime) - 12,
             refit              = True
         )

    err_msg = re.escape(
        "`alpha` and `interval` cannot be used together. Use only one "
        "of them: `alpha=0.05` is equivalent to `interval=[0.025, 0.975]`."
    )
    with pytest.raises(ValueError, match=err_msg):
        backtesting_stats(
            forecaster = forecaster,
            y          = y_datetime,
            cv         = cv,
            metric     = 'mean_absolute_error',
            alpha      = 0.05,
            interval   = [0.1, 0.9]
        )


def test_output_backtesting_stats_alpha_is_alias_of_interval():
    """
    Test backtesting_stats returns the same output with `alpha` as with the
    equivalent `interval`.
    """
    forecaster = ForecasterStats(
                     estimator = Arima(order=(1, 1, 0))
                 )
    cv = TimeSeriesFold(
             steps                 = 3,
             initial_train_size    = len(y_datetime) - 12,
             refit                 = True,
             fixed_train_size      = False,
             gap                   = 0,
             allow_incomplete_fold = True
         )

    metric, backtest_predictions = backtesting_stats(
                                       forecaster    = forecaster,
                                       y             = y_datetime,
                                       cv            = cv,
                                       metric        = 'mean_absolute_error',
                                       alpha         = 0.2,
                                       n_jobs        = 1,
                                       show_progress = False
                                   )
    expected_metric, expected_predictions = backtesting_stats(
                                                forecaster    = forecaster,
                                                y             = y_datetime,
                                                cv            = cv,
                                                metric        = 'mean_absolute_error',
                                                interval      = [0.1, 0.9],
                                                n_jobs        = 1,
                                                show_progress = False
                                            )

    pd.testing.assert_frame_equal(metric, expected_metric)
    pd.testing.assert_frame_equal(backtest_predictions, expected_predictions)


@pytest.mark.parametrize(
    "estimators, of_estimator",
    [([Arima(order=(1, 0, 0))], ""),
     ([Arima(order=(1, 0, 0)), Arima(order=(0, 0, 1))],
      " of estimator 'skforecast.Arima'")],
    ids=lambda x: f"{x}"
)
def test_backtesting_stats_ValueError_when_NaN_predictions_at_observed_dates(
    estimators, of_estimator
):
    """
    Test backtesting_stats raises a ValueError with the number of NaN
    predictions and the first date when `exog` has a missing value in the
    test set of a fold and the model predicts NaN at a date with observed
    value. Before, the metric raised 'Input contains NaN.'.
    """
    idx = pd.date_range("2020-01-01", periods=60, freq="D")
    rng = np.random.default_rng(0)
    y = pd.Series(rng.normal(100, 5, 60), index=idx, name="y")
    exog = pd.Series(rng.normal(0, 1, 60), index=idx, name="x")
    exog.iloc[45] = np.nan
    forecaster = ForecasterStats(estimators)
    cv = TimeSeriesFold(steps=5, initial_train_size=40, refit=False)

    err_msg = re.escape(
        f"1 backtesting predictions{of_estimator} are NaN at dates with "
        f"observed values (first: 2020-02-15 00:00:00), so the metrics cannot "
        f"be calculated."
    )
    with pytest.raises(ValueError, match=err_msg):
        backtesting_stats(
            forecaster        = forecaster,
            y                 = y,
            exog              = exog,
            cv                = cv,
            metric            = 'mean_absolute_error',
            show_progress     = False,
            suppress_warnings = True
        )


@pytest.mark.parametrize(
    "fold_stride",
    [None, 2],
    ids=lambda fold_stride: f"fold_stride: {fold_stride}"
)
def test_output_backtesting_stats_step_y_true_and_n_evaluated_multiple_estimators(fold_stride):
    """
    Test the columns `estimator_id` (first, as `level` in the multi-series
    backtesting), `step` and `y_true` of the predictions, and `n_evaluated`
    of the metrics, with several estimators, `gap`, an incomplete last fold
    and, optionally, overlapping folds. Each date has one row per estimator,
    with the same step and true value.
    """
    forecaster = ForecasterStats(estimator=[Arima(order=(1, 0, 0)), Ets()])
    cv = TimeSeriesFold(
             steps                 = 4,
             initial_train_size    = len(y_datetime) - 11,
             fold_stride           = fold_stride,
             gap                   = 2,
             refit                 = True,
             allow_incomplete_fold = True
         )
    metric, backtest_predictions = backtesting_stats(
                                       forecaster    = forecaster,
                                       y             = y_datetime,
                                       cv            = cv,
                                       metric        = 'mean_absolute_error',
                                       interval      = [0.1, 0.9],
                                       show_progress = False
                                   )

    assert backtest_predictions.columns.tolist() == [
        'estimator_id', 'fold', 'step', 'y_true', 'pred', 'lower_bound', 'upper_bound'
    ]
    for estimator_id, preds in backtest_predictions.groupby('estimator_id'):
        expected_step = preds.groupby('fold').cumcount() + 3
        np.testing.assert_array_equal(preds['step'], expected_step)
        np.testing.assert_array_equal(
            preds['y_true'], y_datetime.loc[preds.index].to_numpy()
        )
    assert backtest_predictions['step'].min() == 3
    assert backtest_predictions['step'].max() == 6

    # The test set has 11 dates; the first 2 are the gap of the first fold.
    assert metric.columns.tolist() == [
        'estimator_id', 'mean_absolute_error', 'coverage', 'interval_width', 'n_evaluated'
    ]
    assert metric['n_evaluated'].tolist() == [9, 9]


@pytest.mark.parametrize(
    "estimator",
    [
        Sarimax(order=(1, 0, 0)),
        [Sarimax(order=(1, 0, 0)), Sarimax(order=(2, 0, 0))],
    ],
    ids=["n_estimators: 1", "n_estimators: 2"]
)
def test_output_backtesting_stats_metrics_leave_out_dates_without_true_values(
    estimator
):
    """
    Test that the dates without a true value are left out of the metrics and
    of `n_evaluated` (Sarimax with `refit=False` accepts missing values in the
    test set), with one and several estimators: the metrics of each estimator
    are the ones calculated by hand without those dates. The predictions keep
    the rows of those dates, with `y_true` NaN.
    """
    y_nan = y_datetime.copy()
    y_nan.iloc[[41, 45]] = np.nan

    forecaster = ForecasterStats(estimator=estimator)
    cv = TimeSeriesFold(
             steps              = 3,
             initial_train_size = len(y_nan) - 12,
             refit              = False
         )
    metric, backtest_predictions = backtesting_stats(
                                       forecaster    = forecaster,
                                       y             = y_nan,
                                       cv            = cv,
                                       metric        = 'mean_absolute_error',
                                       interval      = [0.1, 0.9],
                                       show_progress = False
                                   )

    n_estimators = len(estimator) if isinstance(estimator, list) else 1
    assert len(backtest_predictions) == 12 * n_estimators
    assert backtest_predictions['y_true'].isna().sum() == 2 * n_estimators
    assert backtest_predictions['pred'].notna().all()

    if n_estimators == 1:
        groups = [backtest_predictions]
    else:
        groups = [
            group for _, group
            in backtest_predictions.groupby('estimator_id', sort=False)
        ]
    expected_mae = []
    expected_coverage = []
    for group in groups:
        observed = group.loc[group['y_true'].notna()]
        expected_mae.append(np.mean(np.abs(observed['y_true'] - observed['pred'])))
        expected_coverage.append(np.mean(
            (observed['y_true'] >= observed['lower_bound'])
            & (observed['y_true'] <= observed['upper_bound'])
        ))
    np.testing.assert_allclose(metric['mean_absolute_error'], expected_mae)
    np.testing.assert_allclose(metric['coverage'], expected_coverage)
    assert metric['n_evaluated'].tolist() == [10] * n_estimators


def test_backtesting_stats_warnings_of_folds_in_processes_same_as_n_jobs_1():
    """
    Test that the warnings raised in the folds that run in worker processes
    (`n_jobs=2`, `refit=True`) reach the main process once each, with the same
    category, text, location and order as with `n_jobs=1`: an Arima with one
    iteration warns of a convergence problem in every fit.
    """
    def warnings_shown(n_jobs):
        forecaster = ForecasterStats(
            estimator=Arima(order=(1, 0, 1), optim_kwargs={"maxiter": 1})
        )
        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("always")
            backtesting_stats(
                forecaster    = forecaster,
                y             = air_passengers,
                cv            = TimeSeriesFold(
                                    steps=12, initial_train_size=len(air_passengers) - 36,
                                    refit=True
                                ),
                metric        = 'mean_absolute_error',
                n_jobs        = n_jobs,
                show_progress = False,
            )

        return [(w.category, str(w.message), w.filename, w.lineno) for w in record]

    expected = warnings_shown(n_jobs=1)
    results = warnings_shown(n_jobs=2)

    assert len(expected) == 3
    assert {category for category, _, _, _ in expected} == {UserWarning}
    assert results == expected


@pytest.mark.parametrize(
    "refit",
    [False, True],
    ids=lambda refit: f"refit: {refit}"
)
def test_backtesting_stats_scaled_metrics_scaled_by_forecast_origin(refit):
    """
    Test that `mean_absolute_scaled_error` and `root_mean_squared_scaled_error`
    scale the error of each prediction with the naive forecast over the values
    before its forecast origin (the start of the test set of its fold), with
    and without `refit`: the training sets of later folds are not used.
    """
    from skforecast.metrics import (
        mean_absolute_scaled_error,
        root_mean_squared_scaled_error,
    )

    forecaster = ForecasterStats(estimator=Sarimax(order=(1, 0, 0)))
    metric, predictions = backtesting_stats(
        forecaster        = forecaster,
        y                 = y_datetime,
        cv                = TimeSeriesFold(steps=5, initial_train_size=30, refit=refit),
        metric            = [mean_absolute_scaled_error, root_mean_squared_scaled_error],
        show_progress     = False,
        suppress_warnings = True
    )

    values = y_datetime.to_numpy()
    errors = (predictions["y_true"] - predictions["pred"]).to_numpy()
    origins = 30 + 5 * predictions["fold"].to_numpy()
    scale_abs = np.array([np.mean(np.abs(np.diff(values[:o]))) for o in origins])
    scale_sq = np.array([np.mean(np.diff(values[:o]) ** 2) for o in origins])
    np.testing.assert_almost_equal(
        metric.loc[0, "mean_absolute_scaled_error"], np.mean(np.abs(errors) / scale_abs)
    )
    np.testing.assert_almost_equal(
        metric.loc[0, "root_mean_squared_scaled_error"],
        np.sqrt(np.mean(errors ** 2 / scale_sq))
    )


@pytest.mark.parametrize(
    "n_jobs, expected_n_jobs",
    [(-1, 4), (-2, 3), (-10, 1)],
    ids=['-1', '-2', '-10']
)
def test_backtesting_stats_negative_n_jobs_resolved_with_the_rule_of_joblib(
    n_jobs, expected_n_jobs
):
    """
    Test that backtesting_stats, with 4 CPUs (`joblib.cpu_count` patched) and
    4 folds with refit, resolves a negative `n_jobs` with the rule of joblib
    (`-1` all the CPUs, `-2` all but one, at least 1). `Parallel` is mocked
    with a sequential one, so no workers are started.
    """
    forecaster = ForecasterStats(estimator=Arima(order=(1, 0, 0)))
    cv = TimeSeriesFold(
             steps              = 3,
             initial_train_size = len(y_datetime) - 12,
             refit              = True,
             fixed_train_size   = False,
             verbose            = False
         )

    with (
        patch("joblib.cpu_count", return_value=4),
        patch(
            "skforecast.model_selection._validation.Parallel",
            side_effect=lambda **kwargs: Parallel(n_jobs=1)
        ) as mock_parallel
    ):
        backtesting_stats(
            forecaster        = forecaster,
            y                 = y_datetime,
            cv                = cv,
            metric            = "mean_absolute_error",
            n_jobs            = n_jobs,
            show_progress     = False,
            suppress_warnings = True
        )

    assert mock_parallel.call_args.kwargs == {"n_jobs": expected_n_jobs}


@pytest.mark.parametrize(
    "refit",
    [True, False, 2],
    ids=lambda refit: f'refit: {refit}'
)
def test_backtesting_stats_ValueError_when_n_jobs_is_0(refit):
    """
    Test ValueError is raised in backtesting_stats when `n_jobs` is 0, with
    and without refit (where `n_jobs` is set to 1), and with intermittent
    refit.
    """
    forecaster = ForecasterStats(estimator=Arima(order=(1, 0, 0)))
    cv = TimeSeriesFold(
             steps              = 3,
             initial_train_size = len(y_datetime) - 12,
             refit              = refit,
             fixed_train_size   = False,
             verbose            = False
         )

    err_msg = re.escape("`n_jobs` must be a non-zero integer or 'auto'. Got 0.")
    with pytest.raises(ValueError, match=err_msg):
        backtesting_stats(
            forecaster        = forecaster,
            y                 = y_datetime,
            cv                = cv,
            metric            = "mean_absolute_error",
            n_jobs            = 0,
            show_progress     = False,
            suppress_warnings = True
        )


def test_backtesting_stats_PicklingError_explained_when_joblib_cannot_write_temp_folder():
    """
    Test that the error raised by joblib when it cannot write the arrays of
    the tasks to its temporary folder explains the cause and how to solve it.
    `Parallel` is mocked with one that raises that error, so no workers are
    started.
    """
    forecaster = ForecasterStats(estimator=Arima(order=(1, 0, 0)))
    cv = TimeSeriesFold(
             steps              = 6,
             initial_train_size = len(y_datetime) - 12,
             refit              = False,
             verbose            = False
         )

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
        backtesting_stats(
            forecaster        = forecaster,
            y                 = y_datetime,
            cv                = cv,
            metric            = "mean_absolute_error",
            n_jobs            = 2,
            show_progress     = False,
            suppress_warnings = True
        )


@pytest.mark.parametrize(
    "seed",
    [32, 44, 57],
    ids=lambda seed: f'seed: {seed}'
)
def test_output_backtesting_stats_auto_ets_freeze_params_predictions_in_range(seed):
    """
    Test that backtesting_stats with an automatic Ets and freeze_params=True
    (the default) returns predictions in the range of the series in all the
    folds. The refits with the smoothing parameters of the first fit returned
    negative predictions, of the order of -1e10 with some seeds, from the
    second fold on.
    """
    rng = np.random.default_rng(seed)
    t = np.arange(80)
    y = pd.Series(
        (100 - 0.3 * t)
        * np.tile([1.2, 0.9, 0.85, 1.05], 20)
        * (1 + rng.normal(0, 0.15, 80)),
        index = pd.date_range("2000-01-01", periods=80, freq="QS"),
        name  = "y"
    )
    forecaster = ForecasterStats(estimator=Ets(m=4))
    cv = TimeSeriesFold(
             steps              = 4,
             initial_train_size = 68,
             refit              = True,
             fixed_train_size   = False
         )

    metric, predictions = backtesting_stats(
                              forecaster    = forecaster,
                              y             = y,
                              cv            = cv,
                              metric        = "mean_absolute_error",
                              freeze_params = True,
                              n_jobs        = 1,
                              show_progress = False
                          )

    assert predictions["pred"].min() > 0.5 * y.min()
    assert predictions["pred"].max() < 1.5 * y.max()
    assert metric["mean_absolute_error"].iloc[0] < 20


def test_output_backtesting_stats_MissingValuesWarning_when_predicted_dates_not_in_y():
    """
    Test that the predicted dates that are not in `y` get NaN in `y_true` and
    `step` and are left out of the metrics, with a MissingValuesWarning,
    instead of taking the last value of `y` as their true value. `predict` is
    patched so that the dates of the last fold are one hour later.
    """
    y_dt = y.set_axis(pd.date_range('2020-01-01', periods=50, freq='D'))
    forecaster = ForecasterStats(estimator=Arima(order=(1, 0, 0)))
    cv = TimeSeriesFold(steps=5, initial_train_size=35, refit=True)

    warn_msg = re.escape(
        "The index of the series does not contain 5 of the predicted "
        "dates (the first is 2020-02-15 01:00:00)"
    )
    with patch.object(
        ForecasterStats, 'predict',
        predict_shifted(ForecasterStats.predict, start=y_dt.index[45])
    ):
        with pytest.warns(MissingValuesWarning, match=warn_msg):
            metric, backtest_predictions = backtesting_stats(
                forecaster    = forecaster,
                y             = y_dt,
                cv            = cv,
                metric        = 'mean_absolute_error',
                n_jobs        = 1,
                verbose       = False,
                show_progress = False
            )

    expected_metric = pd.DataFrame(
        {'mean_absolute_error': [0.22474763519930638], 'n_evaluated': [10]}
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
                0.4723237022382315, 0.4800833582100929, 0.481378429014815,
                0.481594573698977, 0.4816306478072969, 0.4983137272663979,
                0.4974419238102401, 0.4972261839682265, 0.4971727961557519,
                0.4971595846019924, 0.5664953423523724, 0.5005549635436843,
                0.4860521844805002, 0.4828624757715807, 0.4821609383901291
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
