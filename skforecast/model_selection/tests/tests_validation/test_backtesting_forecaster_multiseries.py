# Unit test backtesting_forecaster_multiseries
# ==============================================================================
import re
import sys
import pickle
import warnings
import pytest
from unittest.mock import patch
import numpy as np
import pandas as pd
import sklearn
from packaging import version
from lightgbm import LGBMRegressor
from xgboost import XGBRegressor
from catboost import CatBoostRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.compose import make_column_transformer, make_column_selector
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error
from scipy.stats import norm
from joblib import Parallel, cpu_count, parallel_config

from skforecast.exceptions import IgnoredArgumentWarning
from skforecast.metrics import create_mean_pinball_loss
from skforecast.exceptions import MissingValuesWarning
from skforecast.recursive import ForecasterRecursive
from skforecast.recursive import ForecasterRecursiveMultiSeries
from skforecast.direct import ForecasterDirectMultiVariate
from skforecast.preprocessing import RollingFeatures, CalendarFeatures
from skforecast.preprocessing import reshape_series_wide_to_long
from skforecast.model_selection import TimeSeriesFold, backtesting_forecaster_multiseries
from skforecast.model_selection._validation import _deserialize_forecaster_and_run_fold

# Fixtures
from ..fixtures_model_selection import raise_joblib_temp_folder_error
from ..fixtures_model_selection import predict_shifted
from ....recursive.tests.tests_forecaster_recursive_multiseries.fixtures_forecaster_recursive_multiseries import expected_df_to_long_format
from ..fixtures_model_selection_multiseries import (
    series_wide_range,
    exog as exog_multiseries,
    series_wide_dt,
    series_wide_dt_intermittent,
    series_wide_dt_nans,
    series_long_dt,
    series_long_dt_nans,
    series_dict_range,
    series_dict_dt,
    series_dict_dt_different_periods,
    series_dict_nans,
    exog_dict_nans,
    series_dict_nans_train,
    exog_dict_nans_train,
    custom_metric
)


def test_backtesting_forecaster_multiseries_TypeError_when_forecaster_not_a_forecaster_multiseries():
    """
    Test TypeError is raised in backtesting_forecaster_multiseries when 
    forecaster is not of type 'ForecasterRecursiveMultiSeries', 
    'ForecasterRnn' or 'ForecasterDirectMultiVariate'.
    """
    forecaster = ForecasterRecursive(
                     estimator = Ridge(random_state=123),
                     lags      = 2
                 )
    cv = TimeSeriesFold(
            initial_train_size = 12,
            steps              = 4,
            refit              = False,
            fixed_train_size   = False
         )
    err_msg = re.escape(
        "`backtesting_forecaster_multiseries` does not accept a "
        "`ForecasterRecursive`. Use `backtesting_forecaster` instead."
    )
    with pytest.raises(TypeError, match = err_msg):
        backtesting_forecaster_multiseries(
            forecaster            = forecaster,
            series                = series_wide_range,
            cv                    = cv,
            levels                = 'l1',
            metric                = 'mean_absolute_error',
            add_aggregated_metric = False,
            exog                  = None,
            verbose               = False
        )


# ForecasterRecursiveMultiSeries
# ======================================================================================================================
@pytest.mark.parametrize("forecaster, n_jobs", 
                         [(ForecasterRecursiveMultiSeries(estimator=Ridge(random_state=123), 
                                                          lags=2, transformer_series=None,
                                                          encoding='onehot'), -1),
                          (ForecasterRecursiveMultiSeries(estimator=Ridge(random_state=123), 
                                                          lags=2, transformer_series=None,
                                                          encoding='onehot'), 1),
                          (ForecasterRecursiveMultiSeries(estimator=Ridge(random_state=123), 
                                                          lags=2, transformer_series=None,
                                                          encoding='onehot'), 'auto')], 
                         ids=['n_jobs: -1', 'n_jobs: 1', 'n_jobs: auto'])
def test_output_backtesting_forecaster_multiseries_ForecasterRecursiveMultiSeries_not_refit(forecaster, n_jobs):
    """
    Test output of backtesting_forecaster_multiseries in ForecasterRecursiveMultiSeries 
    without refit with mocked (mocked done in Skforecast v0.5.0).
    """
    cv = TimeSeriesFold(
            initial_train_size = len(series_dict_range['l1']) - 12,
            steps              = 3,
            refit              = False,
            fixed_train_size   = False
         )

    metrics_levels, backtest_predictions = backtesting_forecaster_multiseries(
                                               forecaster            = forecaster,
                                               series                = series_dict_range,
                                               cv                    = cv,
                                               levels                = 'l1',
                                               metric                = 'mean_absolute_error',
                                               add_aggregated_metric = False,
                                               exog                  = None,
                                               verbose               = True,
                                               n_jobs                = n_jobs
                                           )
    
    expected_metric = pd.DataFrame({'levels': ['l1'],
                                    'mean_absolute_error': [0.20754847190853098]})
    expected_predictions = pd.DataFrame({
                               'l1': np.array([0.4978839 , 0.46288427, 0.48433446, 
                                               0.48767779, 0.477799  , 0.48523814, 
                                               0.49341916, 0.48967772, 0.48517846, 
                                               0.49868447, 0.4859614 , 0.48480032])},
                               index=pd.RangeIndex(start=38, stop=50, step=1)
                           )
    expected_predictions.insert(1, 'fold', [0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3])
    expected_predictions = expected_df_to_long_format(
        expected_predictions, method='backtesting-predict'
    )
                                   
    expected_metric.insert(2, 'n_evaluated', [12])
    pd.testing.assert_frame_equal(expected_metric, metrics_levels)
    expected_predictions.insert(2, 'step', [1, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2, 3])
    expected_predictions.insert(3, 'y_true', [
        0.94416002, 0.50183668, 0.62395295, 0.1156184, 0.31728548, 0.41482621,
        0.86630916, 0.25045537, 0.48303426, 0.98555979, 0.51948512, 0.61289453
    ])
    pd.testing.assert_frame_equal(expected_predictions, backtest_predictions)


def test_output_backtesting_forecaster_multiseries_ForecasterRecursiveMultiSeries_not_refit_not_initial_train_size_with_mocked():
    """
    Test output of backtesting_forecaster_multiseries in ForecasterRecursiveMultiSeries 
    without refit and initial_train_size is None with mocked, forecaster must 
    be fitted, (mocked done in Skforecast v0.5.0).
    """

    forecaster = ForecasterRecursiveMultiSeries(
        estimator          = Ridge(random_state=123),
        lags               = 2,
        transformer_series = None,
        encoding           = "onehot",
    )
    forecaster.fit(series=series_dict_range)

    cv = TimeSeriesFold(
            initial_train_size = None,
            steps              = 1,
            refit              = False,
            fixed_train_size   = False
         )

    metrics_levels, backtest_predictions = backtesting_forecaster_multiseries(
                                               forecaster            = forecaster,
                                               series                = series_dict_range,
                                               cv                    = cv,
                                               levels                = 'l1',
                                               metric                = mean_absolute_error,
                                               add_aggregated_metric = False,
                                               exog                  = None,
                                               verbose               = False
                                           )
    
    expected_metric = pd.DataFrame({'levels': ['l1'],
                                    'mean_absolute_error': [0.18616882305307128]})
    expected_predictions = pd.DataFrame({
        'l1': np.array([0.48459053, 0.49259742, 0.51314434, 0.51387387, 0.49192289,
                        0.53266761, 0.49986433, 0.496257  , 0.49677997, 0.49641078,
                        0.52024409, 0.49255581, 0.47860725, 0.50888892, 0.51923275,
                        0.4773962 , 0.49249923, 0.51342903, 0.50350073, 0.50946515,
                        0.51912045, 0.50583902, 0.50272475, 0.51237963, 0.48600893,
                        0.49942566, 0.49056705, 0.49810661, 0.51591527, 0.47512221,
                        0.51005943, 0.5003548 , 0.50409177, 0.49838669, 0.49366925,
                        0.50348344, 0.52748975, 0.51740335, 0.49023212, 0.50969436,
                        0.47668736, 0.50262471, 0.50267211, 0.52623492, 0.47776998,
                        0.50850968, 0.53127329, 0.49010354])},
        index=pd.RangeIndex(start=2, stop=50, step=1)
    )
    expected_predictions.insert(1, 'fold', np.arange(0, 48))
    expected_predictions = expected_df_to_long_format(
        expected_predictions, method='backtesting-predict'
    )
                                   
    expected_metric.insert(2, 'n_evaluated', [48])
    pd.testing.assert_frame_equal(expected_metric, metrics_levels)
    expected_predictions.insert(2, 'step', [
        1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
        1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1
    ])
    expected_predictions.insert(3, 'y_true', [
        0.22685145, 0.55131477, 0.71946897, 0.42310646, 0.9807642, 0.68482974,
        0.4809319, 0.39211752, 0.34317802, 0.72904971, 0.43857224, 0.0596779,
        0.39804426, 0.73799541, 0.18249173, 0.17545176, 0.53155137, 0.53182759,
        0.63440096, 0.84943179, 0.72445532, 0.61102351, 0.72244338, 0.32295891,
        0.36178866, 0.22826323, 0.29371405, 0.63097612, 0.09210494, 0.43370117,
        0.43086276, 0.4936851, 0.42583029, 0.31226122, 0.42635131, 0.89338916,
        0.94416002, 0.50183668, 0.62395295, 0.1156184, 0.31728548, 0.41482621,
        0.86630916, 0.25045537, 0.48303426, 0.98555979, 0.51948512, 0.61289453
    ])
    pd.testing.assert_frame_equal(expected_predictions, backtest_predictions)


@pytest.mark.parametrize("forecaster, n_jobs", 
                         [(ForecasterRecursiveMultiSeries(estimator=Ridge(random_state=123), 
                                                        lags=2, transformer_series=None,
                                                        encoding='onehot'), -1),
                          (ForecasterRecursiveMultiSeries(estimator=Ridge(random_state=123), 
                                                        lags=2, transformer_series=None,
                                                        encoding='onehot'), 1),
                          (ForecasterRecursiveMultiSeries(estimator=Ridge(random_state=123), 
                                                        lags=2, transformer_series=None,
                                                        encoding='onehot'), 'auto')], 
                         ids=['n_jobs: -1', 'n_jobs: 1', 'n_jobs: auto'])
def test_output_backtesting_forecaster_multiseries_ForecasterRecursiveMultiSeries_refit_fixed_train_size_with_mocked(forecaster, n_jobs):
    """
    Test output of backtesting_forecaster_multiseries in ForecasterRecursiveMultiSeries 
    with refit, fixed_train_size and custom metric with mocked 
    (mocked done in Skforecast v0.5.0).
    """
    cv = TimeSeriesFold(
            initial_train_size = len(series_dict_range['l1']) - 12,
            steps              = 3,
            refit              = True,
            fixed_train_size   = True
         )
    metrics_levels, backtest_predictions = backtesting_forecaster_multiseries(
                                               forecaster            = forecaster,
                                               series                = series_dict_range,
                                               cv                    = cv,
                                               levels                = ['l1'],
                                               metric                = custom_metric,
                                               add_aggregated_metric = False,
                                               exog                  = None,
                                               verbose               = True,
                                               n_jobs                = n_jobs
                                           )
    
    expected_metric = pd.DataFrame({'levels': ['l1'],
                                    'custom_metric': [0.21651617115803679]})
    expected_predictions = pd.DataFrame({
                               'l1': np.array([0.4978839 , 0.46288427, 0.48433446, 
                                               0.50853803, 0.50006415, 0.50105623,
                                               0.46764379, 0.46845675, 0.46768947, 
                                               0.48298309, 0.47778385, 0.47776533])},
                               index=pd.RangeIndex(start=38, stop=50, step=1)
                           )
    expected_predictions.insert(1, 'fold', [0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3])
    expected_predictions = expected_df_to_long_format(
        expected_predictions, method='backtesting-predict'
    )
                                   
    expected_metric.insert(2, 'n_evaluated', [12])
    pd.testing.assert_frame_equal(expected_metric, metrics_levels)
    expected_predictions.insert(2, 'step', [1, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2, 3])
    expected_predictions.insert(3, 'y_true', [
        0.94416002, 0.50183668, 0.62395295, 0.1156184, 0.31728548, 0.41482621,
        0.86630916, 0.25045537, 0.48303426, 0.98555979, 0.51948512, 0.61289453
    ])
    pd.testing.assert_frame_equal(expected_predictions, backtest_predictions)


@pytest.mark.parametrize("forecaster, n_jobs", 
                         [(ForecasterRecursiveMultiSeries(estimator=Ridge(random_state=123), 
                                                        lags=2, transformer_series=None,
                                                        encoding='onehot'), -1),
                          (ForecasterRecursiveMultiSeries(estimator=Ridge(random_state=123), 
                                                        lags=2, transformer_series=None,
                                                        encoding='onehot'), 1),
                          (ForecasterRecursiveMultiSeries(estimator=Ridge(random_state=123), 
                                                        lags=2, transformer_series=None,
                                                        encoding='onehot'), 'auto')], 
                         ids=['n_jobs: -1', 'n_jobs: 1', 'n_jobs: auto'])
def test_output_backtesting_forecaster_multiseries_ForecasterRecursiveMultiSeries_refit_with_mocked(forecaster, n_jobs):
    """
    Test output of backtesting_forecaster_multiseries in ForecasterRecursiveMultiSeries 
    with refit with mocked (mocked done in Skforecast v0.5.0).
    """

    cv = TimeSeriesFold(
            initial_train_size = len(series_dict_range['l1']) - 12,
            steps              = 3,
            refit              = True,
            fixed_train_size   = False
        )
    metrics_levels, backtest_predictions = backtesting_forecaster_multiseries(
                                               forecaster            = forecaster,
                                               series                = series_dict_range,
                                               cv                    = cv,
                                               levels                = 'l1',
                                               metric                = 'mean_absolute_error',
                                               add_aggregated_metric = False,
                                               exog                  = None,
                                               verbose               = False,
                                               n_jobs                = n_jobs
                                           )
    
    expected_metric = pd.DataFrame({'levels': ['l1'], 
                                    'mean_absolute_error': [0.2124129141233719]})
    expected_predictions = pd.DataFrame({
        'l1': np.array([0.4978838984103099, 0.46288426670127997, 0.48433446479429937, 
                        0.510664891759972, 0.49734477162307983, 0.5009680695304023,
                        0.48647770856843825, 0.4884651517014008, 0.48643766346259326, 
                        0.4973047492523979, 0.4899104838474172, 0.4891085370228432])},
        index=pd.RangeIndex(start=38, stop=50, step=1)
    )
    expected_predictions.insert(1, 'fold', [0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3])
    expected_predictions = expected_df_to_long_format(
        expected_predictions, method='backtesting-predict'
    )
                                   
    expected_metric.insert(2, 'n_evaluated', [12])
    pd.testing.assert_frame_equal(expected_metric, metrics_levels)
    expected_predictions.insert(2, 'step', [1, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2, 3])
    expected_predictions.insert(3, 'y_true', [
        0.94416002, 0.50183668, 0.62395295, 0.1156184, 0.31728548, 0.41482621,
        0.86630916, 0.25045537, 0.48303426, 0.98555979, 0.51948512, 0.61289453
    ])
    pd.testing.assert_frame_equal(expected_predictions, backtest_predictions)


@pytest.mark.parametrize("series", 
                         [series_wide_range, series_dict_range],
                         ids = lambda series: f'series type: {type(series)}')
def test_output_backtesting_forecaster_multiseries_ForecasterRecursiveMultiSeries_refit_list_metrics_with_mocked_metrics(series):
    """
    Test output of backtesting_forecaster_multiseries in ForecasterRecursiveMultiSeries 
    with refit and list of metrics with mocked and list of metrics 
    (mocked done in Skforecast v0.5.0).
    """
    if isinstance(series, pd.DataFrame):
        series = series.rename(columns={'1': 'l1', '2': 'l2'})
    
    forecaster = ForecasterRecursiveMultiSeries(
        estimator=Ridge(random_state=123), lags=2, transformer_series=None, encoding='onehot'
    )
    cv = TimeSeriesFold(
            initial_train_size = len(series['l1']) - 12,
            steps              = 3,
            refit              = True,
            fixed_train_size   = False
         )

    metrics_levels, backtest_predictions = backtesting_forecaster_multiseries(
                                               forecaster            = forecaster,
                                               series                = series,
                                               cv                    = cv,
                                               levels                = 'l1',
                                               metric                = ['mean_absolute_error', custom_metric],
                                               add_aggregated_metric = False,
                                               exog                  = None,
                                               verbose               = False
                                           )
    
    expected_metric = pd.DataFrame(
        data    = [['l1', 0.2124129141233719, 0.2124129141233719]],
        columns = ['levels', 'mean_absolute_error', 'custom_metric']
    )
    expected_predictions = pd.DataFrame({
        'l1': np.array([0.4978838984103099, 0.46288426670127997, 0.48433446479429937, 
                        0.510664891759972, 0.49734477162307983, 0.5009680695304023,
                        0.48647770856843825, 0.4884651517014008, 0.48643766346259326, 
                        0.4973047492523979, 0.4899104838474172, 0.4891085370228432])},
        index=pd.RangeIndex(start=38, stop=50, step=1)
    )
    expected_predictions.insert(1, 'fold', [0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3])
    expected_predictions = expected_df_to_long_format(
        expected_predictions, method='backtesting-predict'
    )
                                   
    expected_metric.insert(3, 'n_evaluated', [12])
    pd.testing.assert_frame_equal(expected_metric, metrics_levels)
    expected_predictions.insert(2, 'step', [1, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2, 3])
    expected_predictions.insert(3, 'y_true', [
        0.94416002, 0.50183668, 0.62395295, 0.1156184, 0.31728548, 0.41482621,
        0.86630916, 0.25045537, 0.48303426, 0.98555979, 0.51948512, 0.61289453
    ])
    pd.testing.assert_frame_equal(expected_predictions, backtest_predictions)


def test_output_backtesting_forecaster_multiseries_ForecasterRecursiveMultiSeries_no_refit_levels_metrics_remainder_with_mocked():
    """
    Test output of backtesting_forecaster_multiseries in ForecasterRecursiveMultiSeries 
    with no refit, remainder, multiple levels and metrics with mocked 
    (mocked done in Skforecast v0.5.0).
    """
    forecaster = ForecasterRecursiveMultiSeries(
        estimator=Ridge(random_state=123), lags=2, transformer_series=None, encoding='onehot'
    )

    cv = TimeSeriesFold(
            initial_train_size = len(series_dict_range['l1']) - 12,
            steps              = 5,
            refit              = False,
            fixed_train_size   = False
         )

    metrics_levels, backtest_predictions = backtesting_forecaster_multiseries(
                                               forecaster            = forecaster,
                                               series                = series_dict_range,
                                               cv                    = cv,
                                               levels                = None,
                                               metric                = ['mean_absolute_error', custom_metric],
                                               add_aggregated_metric = False,
                                               exog                  = None,
                                               verbose               = False
                                           )
    
    expected_metric = pd.DataFrame(
        data    = [['l1', 0.21143995953996186, 0.21143995953996186],
                   ['l2', 0.2194174144550234, 0.2194174144550234]],
        columns = ['levels', 'mean_absolute_error', 'custom_metric']
    )
    expected_predictions = pd.DataFrame({
        'l1': np.array([0.4978839 , 0.46288427, 0.48433446, 0.48677605, 0.48562473,
                        0.50259242, 0.49536197, 0.48478881, 0.48496106, 0.48555902,
                        0.49673897, 0.4576795 ]),
        'l2': np.array([0.50266337, 0.53045945, 0.50527774, 0.50315834, 0.50452649,
                        0.47372756, 0.51226827, 0.50650107, 0.50420766, 0.50448097,
                        0.52211914, 0.51092531])},
        index=pd.RangeIndex(start=38, stop=50, step=1)
    )
    expected_predictions.insert(1, 'fold', [0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 2, 2])
    expected_predictions = expected_df_to_long_format(
        expected_predictions, method='backtesting-predict'
    )
                                   
    expected_metric.insert(3, 'n_evaluated', [12, 12])
    pd.testing.assert_frame_equal(expected_metric, metrics_levels)
    expected_predictions.insert(2, 'step', [
        1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 1, 1, 2, 2
    ])
    expected_predictions.insert(3, 'y_true', [
        0.94416002, 0.30476807, 0.50183668, 0.39818568, 0.62395295, 0.70495883,
        0.1156184, 0.99535848, 0.31728548, 0.35591487, 0.41482621, 0.76254781,
        0.86630916, 0.59317692, 0.25045537, 0.6917018, 0.48303426, 0.15112745,
        0.98555979, 0.39887629, 0.51948512, 0.2408559, 0.61289453, 0.34345601
    ])
    pd.testing.assert_frame_equal(expected_predictions, backtest_predictions)


def test_output_backtesting_forecaster_multiseries_ForecasterRecursiveMultiSeries_refit_levels_metrics_remainder_with_mocked():
    """
    Test output of backtesting_forecaster_multiseries in ForecasterRecursiveMultiSeries 
    with refit, remainder, multiple levels and metrics with mocked 
    (mocked done in Skforecast v0.5.0).
    """
    forecaster = ForecasterRecursiveMultiSeries(
        estimator=Ridge(random_state=123), lags=2, transformer_series=None, encoding='onehot'
    )

    cv = TimeSeriesFold(
            initial_train_size = len(series_dict_range['l1']) - 12,
            steps              = 5,
            refit              = True,
            fixed_train_size   = False
         )

    metrics_levels, backtest_predictions = backtesting_forecaster_multiseries(
                                               forecaster            = forecaster,
                                               series                = series_dict_range,
                                               cv                    = cv,
                                               levels                = None,
                                               metric                = ['mean_absolute_error', custom_metric],
                                               add_aggregated_metric = False,
                                               exog                  = None,
                                               verbose               = False
                                           )
    
    expected_metric = pd.DataFrame(
        data    = [['l1', 0.20809130188099298, 0.20809130188099298],
                   ['l2', 0.22082212805693338, 0.22082212805693338]],
        columns = ['levels', 'mean_absolute_error', 'custom_metric']
    )
    expected_predictions = pd.DataFrame({
        'l1': np.array([0.4978839 , 0.46288427, 0.48433446, 0.48677605, 0.48562473,
                        0.49724331, 0.4990606 , 0.4886555 , 0.48776085, 0.48830266,
                        0.52381728, 0.47432451]),
        'l2': np.array([0.50266337, 0.53045945, 0.50527774, 0.50315834, 0.50452649,
                        0.46847508, 0.5144631 , 0.51135241, 0.50842259, 0.50838289,
                        0.52555989, 0.51801796])},
        index=pd.RangeIndex(start=38, stop=50, step=1)
    )
    expected_predictions.insert(1, 'fold', [0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 2, 2])
    expected_predictions = expected_df_to_long_format(
        expected_predictions, method='backtesting-predict'
    )
                                   
    expected_metric.insert(3, 'n_evaluated', [12, 12])
    pd.testing.assert_frame_equal(expected_metric, metrics_levels)
    expected_predictions.insert(2, 'step', [
        1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 1, 1, 2, 2
    ])
    expected_predictions.insert(3, 'y_true', [
        0.94416002, 0.30476807, 0.50183668, 0.39818568, 0.62395295, 0.70495883,
        0.1156184, 0.99535848, 0.31728548, 0.35591487, 0.41482621, 0.76254781,
        0.86630916, 0.59317692, 0.25045537, 0.6917018, 0.48303426, 0.15112745,
        0.98555979, 0.39887629, 0.51948512, 0.2408559, 0.61289453, 0.34345601
    ])
    pd.testing.assert_frame_equal(expected_predictions, backtest_predictions)


def test_output_backtesting_forecaster_multiseries_ForecasterRecursiveMultiSeries_not_refit_exog_interval_with_mocked():
    """
    Test output of backtesting_forecaster_multiseries in ForecasterRecursiveMultiSeries 
    without refit with mocked using exog and intervals (mocked done in Skforecast v0.5.0).
    """
    forecaster = ForecasterRecursiveMultiSeries(
        estimator=Ridge(random_state=123), lags=2, transformer_series=None, encoding='onehot'
    )

    cv = TimeSeriesFold(
            initial_train_size = len(series_dict_range['l1']) - 12,
            steps              = 3,
            refit              = False,
            fixed_train_size   = False
         )

    metrics_levels, backtest_predictions = backtesting_forecaster_multiseries(
                                               forecaster              = forecaster,
                                               series                  = series_dict_range,
                                               cv                      = cv,
                                               levels                  = ['l1'],
                                               metric                  = 'mean_absolute_error',
                                               add_aggregated_metric   = False,
                                               exog                    = series_dict_range['l1'].rename('exog_1'),
                                               interval                = [0.05, 0.95],
                                               interval_method         = "bootstrapping",
                                               n_boot                  = 500,
                                               random_state            = 123,
                                               use_in_sample_residuals = True,
                                               use_binned_residuals    = False,
                                               verbose                 = False
                                           )
    
    expected_metric = pd.DataFrame({'levels': ['l1'], 
                                    'mean_absolute_error': [0.14238176570382063]})
    expected_metric['coverage'] = [0.6666666666666666]
    expected_metric['interval_width'] = [0.5088251973883504]
    expected_predictions = pd.DataFrame(
                               data = np.array([[0.64371728, 0.4255348 , 0.8903798 ],
                                                [0.47208179, 0.19965087, 0.71918954],
                                                [0.52132498, 0.2490416 , 0.79113351],
                                                [0.3685079 , 0.15032541, 0.61517042],
                                                [0.42192697, 0.14949604, 0.66903471],
                                                [0.46785602, 0.19557264, 0.73766456],
                                                [0.61543694, 0.39725445, 0.86209946],
                                                [0.41627752, 0.1438466 , 0.66338527],
                                                [0.4765156 , 0.20423222, 0.74632413],
                                                [0.65858347, 0.44040098, 0.90524599],
                                                [0.49986428, 0.22743336, 0.74697203],
                                                [0.51750994, 0.24522656, 0.78731848]]),
                               columns = ['l1', 'l1_lower_bound', 'l1_upper_bound'],
                               index = pd.RangeIndex(start=38, stop=50, step=1)
                           )
    expected_predictions.insert(1, 'fold', [0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3])
    expected_predictions = expected_df_to_long_format(
        expected_predictions, method='backtesting-interval'
    )
                                   
    expected_metric.insert(4, 'n_evaluated', [12])
    pd.testing.assert_frame_equal(expected_metric, metrics_levels)
    expected_predictions.insert(2, 'step', [1, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2, 3])
    expected_predictions.insert(3, 'y_true', [
        0.94416002, 0.50183668, 0.62395295, 0.1156184, 0.31728548, 0.41482621,
        0.86630916, 0.25045537, 0.48303426, 0.98555979, 0.51948512, 0.61289453
    ])
    pd.testing.assert_frame_equal(expected_predictions, backtest_predictions)


def test_output_backtesting_forecaster_multiseries_ForecasterRecursiveMultiSeries_refit_fixed_train_size_exog_interval_with_mocked():
    """
    Test output of backtesting_forecaster_multiseries in ForecasterRecursiveMultiSeries 
    with refit and fixed_train_size with mocked using exog and intervals 
    (mocked done in Skforecast v0.5.0).
    """
    forecaster = ForecasterRecursiveMultiSeries(
        estimator=Ridge(random_state=123), lags=2, transformer_series=None, encoding='onehot'
    )

    cv = TimeSeriesFold(
            initial_train_size = len(series_dict_range['l1']) - 12,
            steps              = 3,
            refit              = True,
            fixed_train_size   = True
         )

    metrics_levels, backtest_predictions = backtesting_forecaster_multiseries(
                                               forecaster              = forecaster,
                                               series                  = series_dict_range,
                                               cv                      = cv,
                                               levels                  = 'l1',
                                               metric                  = 'mean_absolute_error',
                                               add_aggregated_metric   = False,
                                               exog                    = series_dict_range['l1'].rename('exog_1'),
                                               interval                = [0.05, 0.95],
                                               interval_method         = "bootstrapping",
                                               n_boot                  = 500,
                                               random_state            = 123,
                                               use_in_sample_residuals = True,
                                               use_binned_residuals    = False,
                                               verbose                 = False
                                           )
    
    expected_metric = pd.DataFrame({'levels': ['l1'], 
                                    'mean_absolute_error': [0.1509587543248219]})
    expected_metric['coverage'] = [0.8333333333333334]
    expected_metric['interval_width'] = [0.5425038109312446]
    expected_predictions = pd.DataFrame(
                               data = np.array([[0.64371728, 0.4255348 , 0.8903798 ],
                                                [0.47208179, 0.19965087, 0.71918954],
                                                [0.52132498, 0.2490416 , 0.79113351],
                                                [0.38179014, 0.0984125 , 0.64923866],
                                                [0.43343713, 0.16869732, 0.70945522],
                                                [0.4695322 , 0.1874821 , 0.72854573],
                                                [0.57891069, 0.29994629, 0.8852084 ],
                                                [0.41212578, 0.1370795 , 0.68793307],
                                                [0.46851038, 0.19263402, 0.75231849],
                                                [0.63190066, 0.35803673, 0.92190809],
                                                [0.49132695, 0.23368778, 0.76411531],
                                                [0.51665452, 0.24370733, 0.80453074]]),
                               columns = ['l1', 'l1_lower_bound', 'l1_upper_bound'],
                               index = pd.RangeIndex(start=38, stop=50, step=1)
                           )
    expected_predictions.insert(1, 'fold', [0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3])
    expected_predictions = expected_df_to_long_format(
        expected_predictions, method='backtesting-interval'
    )
                                   
    expected_metric.insert(4, 'n_evaluated', [12])
    pd.testing.assert_frame_equal(expected_metric, metrics_levels)
    expected_predictions.insert(2, 'step', [1, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2, 3])
    expected_predictions.insert(3, 'y_true', [
        0.94416002, 0.50183668, 0.62395295, 0.1156184, 0.31728548, 0.41482621,
        0.86630916, 0.25045537, 0.48303426, 0.98555979, 0.51948512, 0.61289453
    ])
    pd.testing.assert_frame_equal(expected_predictions, backtest_predictions)


def test_output_backtesting_forecaster_multiseries_ForecasterRecursiveMultiSeries_no_refit_exog_interval_gap_with_mocked():
    """
    Test output of backtesting_forecaster_multiseries in ForecasterRecursiveMultiSeries 
    with no refit and gap with mocked using exog and intervals 
    (mocked done in Skforecast v0.5.0).
    """
    forecaster = ForecasterRecursiveMultiSeries(
        estimator=Ridge(random_state=123), lags=2, transformer_series=None, encoding='onehot'
    )

    cv = TimeSeriesFold(
            initial_train_size = len(series_dict_range['l1']) - 20,
            steps              = 5,
            gap                = 3,
            refit              = False,
            fixed_train_size   = False
         )

    metrics_levels, backtest_predictions = backtesting_forecaster_multiseries(
                                               forecaster              = forecaster,
                                               series                  = series_dict_range,
                                               cv                      = cv,
                                               levels                  = None,
                                               metric                  = 'mean_absolute_error',
                                               add_aggregated_metric   = False,
                                               exog                    = series_dict_range['l1'].rename('exog_1'),
                                               interval                = [0.05, 0.95],
                                               interval_method         = "bootstrapping",
                                               n_boot                  = 150,
                                               random_state            = 123,
                                               use_in_sample_residuals = True,
                                               use_binned_residuals    = False,
                                               verbose                 = False
                                           )

    expected_metric = pd.DataFrame(
        {'levels': ['l1', 'l2'],
         'mean_absolute_error': [0.12454132173965092, 0.27469835002689663]}
    )
    expected_metric['coverage'] = [0.7058823529411765, 0.7647058823529411]
    expected_metric['interval_width'] = [0.46677546034005973, 0.8664270806310438]
    expected_predictions = pd.DataFrame(
        data={
            "level": [
                "l1",
                "l2",
                "l1",
                "l2",
                "l1",
                "l2",
                "l1",
                "l2",
                "l1",
                "l2",
                "l1",
                "l2",
                "l1",
                "l2",
                "l1",
                "l2",
                "l1",
                "l2",
                "l1",
                "l2",
                "l1",
                "l2",
                "l1",
                "l2",
                "l1",
                "l2",
                "l1",
                "l2",
                "l1",
                "l2",
                "l1",
                "l2",
                "l1",
                "l2",
            ],
            "fold": [
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                1,
                1,
                1,
                1,
                1,
                1,
                1,
                1,
                1,
                1,
                2,
                2,
                2,
                2,
                2,
                2,
                2,
                2,
                2,
                2,
                3,
                3,
                3,
                3,
            ],
            "pred": [
                0.49730036243537784,
                0.4998402577520187,
                0.47420842953795883,
                0.47674469563507416,
                0.4353776720245559,
                0.4379138356939922,
                0.4743644399072573,
                0.4769006315978118,
                0.6336613001675475,
                0.6361974926695857,
                0.6507444028348909,
                0.6533103400863456,
                0.4989678150521124,
                0.5015041166715075,
                0.5403001666320686,
                0.542836128765268,
                0.3684756420744971,
                0.3710118333555373,
                0.43668441377416667,
                0.43922060783578604,
                0.4712609487756162,
                0.4737907296720655,
                0.624431491108326,
                0.6269679682275641,
                0.41464205849840485,
                0.41717830059257244,
                0.49248162880625845,
                0.49501781891590835,
                0.665206915274275,
                0.6677431071682638,
                0.5060918367467624,
                0.5086115456199943,
                0.5364289684440446,
                0.5389649676269659,
            ],
            "lower_bound": [
                0.28665806709134994,
                0.0016639673904948753,
                0.2627403857990317,
                -0.08198462790327045,
                0.14792272535427037,
                -0.01721379281157473,
                0.26492951126379966,
                -0.022945795607171405,
                0.38057452866433383,
                0.18163384112960576,
                0.4401021074908629,
                0.15513404972482184,
                0.28749977131318527,
                -0.05722520686683701,
                0.252845219961783,
                0.08770850025970103,
                0.15904071343103957,
                -0.12883459384944596,
                0.1835976422709529,
                -0.015343043704193848,
                0.26061865343158824,
                -0.024385560689458324,
                0.41296344736939894,
                0.06823864468921947,
                0.12718711182811931,
                -0.03794932791299452,
                0.2830467001628009,
                -0.004828608289074926,
                0.4121201437710612,
                0.21317945562828403,
                0.29544954140273444,
                0.05191842245524596,
                0.3249609247051175,
                0.04175542357060692,
            ],
            "upper_bound": [
                0.7766114097999868,
                0.873459347707239,
                0.6716035154929846,
                0.8474974824443811,
                0.6681203376544204,
                0.8137785233427846,
                0.7072111453567272,
                0.8549721590887374,
                0.8647342609948074,
                1.0110735673917544,
                0.9300554501994998,
                1.026929430041566,
                0.6963629010071382,
                0.8722569034808145,
                0.773042832261933,
                0.9187008164140603,
                0.6013223475239671,
                0.7490833608464628,
                0.6677573746014266,
                0.8140966825579546,
                0.7505719961402251,
                0.8474098196272858,
                0.8218265770633518,
                0.997720755036871,
                0.6473847241282694,
                0.7930429882413648,
                0.7253283342557284,
                0.8730893464068338,
                0.8962798761015348,
                1.0426191818904327,
                0.7854028841113713,
                0.8861773289228698,
                0.7338240543990704,
                0.9178744245002909,
            ],
        },
        columns=["level", "fold", "pred", "lower_bound", "upper_bound"],
        index=pd.Index(
            [
                33,
                33,
                34,
                34,
                35,
                35,
                36,
                36,
                37,
                37,
                38,
                38,
                39,
                39,
                40,
                40,
                41,
                41,
                42,
                42,
                43,
                43,
                44,
                44,
                45,
                45,
                46,
                46,
                47,
                47,
                48,
                48,
                49,
                49,
            ]
        ),
    )

    expected_metric.insert(4, 'n_evaluated', [17, 17])
    pd.testing.assert_frame_equal(expected_metric, metrics_levels)
    expected_predictions.insert(2, 'step', [
        4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 4, 4, 5, 5, 6, 6,
        7, 7, 8, 8, 4, 4, 5, 5
    ])
    expected_predictions.insert(3, 'y_true', [
        0.4936851, 0.38895057, 0.42583029, 0.92513249, 0.31226122, 0.84167, 0.42635131,
        0.35739757, 0.89338916, 0.04359146, 0.94416002, 0.30476807, 0.50183668,
        0.39818568, 0.62395295, 0.70495883, 0.1156184, 0.99535848, 0.31728548,
        0.35591487, 0.41482621, 0.76254781, 0.86630916, 0.59317692, 0.25045537,
        0.6917018, 0.48303426, 0.15112745, 0.98555979, 0.39887629, 0.51948512,
        0.2408559, 0.61289453, 0.34345601
    ])
    pd.testing.assert_frame_equal(expected_predictions, backtest_predictions)


def test_output_backtesting_forecaster_multiseries_ForecasterRecursiveMultiSeries_refit_exog_interval_gap_with_mocked():
    """
    Test output of backtesting_forecaster_multiseries in ForecasterRecursiveMultiSeries 
    with refit, gap, allow_incomplete_fold False with mocked using exog and intervals 
    (mocked done in Skforecast v0.5.0).
    """
    forecaster = ForecasterRecursiveMultiSeries(
        estimator=Ridge(random_state=123), lags=2, transformer_series=None, encoding='onehot'
    )

    cv = TimeSeriesFold(
            initial_train_size = len(series_dict_range['l1']) - 20,
            steps              = 5,
            gap                = 3,
            refit              = True,
            fixed_train_size   = False,
            allow_incomplete_fold = False,
         )

    metrics_levels, backtest_predictions = backtesting_forecaster_multiseries(
                                               forecaster              = forecaster,
                                               series                  = series_dict_range,
                                               cv                      = cv,
                                               levels                  = 'l1',
                                               metric                  = 'mean_absolute_error',
                                               add_aggregated_metric   = False,
                                               exog                    = series_dict_range['l1'].rename('exog_1'),
                                               interval                = [0.05, 0.95],
                                               interval_method         = "bootstrapping",
                                               n_boot                  = 150,
                                               random_state            = 123,
                                               use_in_sample_residuals = True,
                                               use_binned_residuals    = False,
                                               verbose                 = False
                                           )
    
    expected_metric = pd.DataFrame({'levels': ['l1'], 
                                    'mean_absolute_error': [0.136188772278576]})
    expected_metric['coverage'] = [0.8]
    expected_metric['interval_width'] = [0.47536156754492137]
    expected_predictions = pd.DataFrame(
                               data = np.array([[0.49730036, 0.28665807, 0.77661141],
                                                [0.47420843, 0.26274039, 0.67160352],
                                                [0.43537767, 0.14792273, 0.66812034],
                                                [0.47436444, 0.26492951, 0.70721115],
                                                [0.6336613 , 0.38057453, 0.86473426],
                                                [0.64530446, 0.44046218, 0.81510852],
                                                [0.48649557, 0.27908693, 0.65686118],
                                                [0.5353094 , 0.29070659, 0.74110867],
                                                [0.34635064, 0.11318645, 0.55271673],
                                                [0.42546209, 0.18120408, 0.6633966 ],
                                                [0.47082006, 0.22911629, 0.74899899],
                                                [0.61511518, 0.38584201, 0.88291368],
                                                [0.42930559, 0.17763009, 0.68681774],
                                                [0.4836202 , 0.20329772, 0.76514001],
                                                [0.6539521 , 0.36508359, 0.93752186]]),
                               columns = ['l1', 'l1_lower_bound', 'l1_upper_bound'],
                               index = pd.RangeIndex(start=33, stop=48, step=1)
                           )
    expected_predictions.insert(1, 'fold', [0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2])
    expected_predictions = expected_df_to_long_format(
        expected_predictions, method='backtesting-interval'
    )
                                   
    expected_metric.insert(4, 'n_evaluated', [15])
    pd.testing.assert_frame_equal(expected_metric, metrics_levels)
    expected_predictions.insert(2, 'step', [
        4, 5, 6, 7, 8, 4, 5, 6, 7, 8, 4, 5, 6, 7, 8
    ])
    expected_predictions.insert(3, 'y_true', [
        0.4936851, 0.42583029, 0.31226122, 0.42635131, 0.89338916, 0.94416002,
        0.50183668, 0.62395295, 0.1156184, 0.31728548, 0.41482621, 0.86630916,
        0.25045537, 0.48303426, 0.98555979
    ])
    pd.testing.assert_frame_equal(expected_predictions, backtest_predictions)


def test_output_backtesting_forecaster_multiseries_ForecasterRecursiveMultiSeries_refit_exog_fixed_train_size_interval_gap_with_mocked():
    """
    Test output of backtesting_forecaster_multiseries in ForecasterRecursiveMultiSeries 
    with refit, fixed_train_size, gap, with mocked using exog and intervals 
    (mocked done in Skforecast v0.5.0).
    """
    forecaster = ForecasterRecursiveMultiSeries(
        estimator=Ridge(random_state=123), lags=2, transformer_series=None, encoding='onehot'
    )

    cv = TimeSeriesFold(
            initial_train_size = len(series_long_dt.loc['l1']) - 20,
            steps              = 5,
            gap                = 5,
            refit              = True,
            fixed_train_size   = True,
            allow_incomplete_fold = False,
         )

    metrics_levels, backtest_predictions = backtesting_forecaster_multiseries(
                                               forecaster              = forecaster,
                                               series                  = series_long_dt,
                                               cv                      = cv,
                                               levels                  = 'l1',
                                               metric                  = 'mean_absolute_error',
                                               add_aggregated_metric   = False,
                                               exog                    = series_dict_dt['l1'].rename('exog_1'),
                                               interval                = [0.05, 0.95],
                                               interval_method         = "bootstrapping",
                                               n_boot                  = 150,
                                               random_state            = 123,
                                               use_in_sample_residuals = True,
                                               use_binned_residuals    = False,
                                               verbose                 = False
                                           )
    
    expected_metric = pd.DataFrame({'levels': ['l1'], 
                                    'mean_absolute_error': [0.13924838761692487]})
    expected_metric['coverage'] = [0.7333333333333333]
    expected_metric['interval_width'] = [0.4880569485959905]
    expected_predictions = pd.DataFrame(
        data = np.array([[0.43537767, 0.14792273, 0.66812034],
                         [0.47436444, 0.26492951, 0.70721115],
                         [0.6336613 , 0.38057453, 0.86473426],
                         [0.6507473 , 0.43794985, 0.88087126],
                         [0.49896782, 0.21084521, 0.73020093],
                         [0.52865114, 0.31806214, 0.72153007],
                         [0.33211557, 0.09961948, 0.51874788],
                         [0.4205642 , 0.16355891, 0.60846567],
                         [0.44468828, 0.21231039, 0.63715056],
                         [0.61301873, 0.35329202, 0.80571696],
                         [0.41671844, 0.13272987, 0.72577332],
                         [0.47385345, 0.19808844, 0.77943379],
                         [0.62360146, 0.36771827, 0.89062182],
                         [0.49407875, 0.20961775, 0.79262603],
                         [0.51234652, 0.28959935, 0.77646864]]),
        columns = ['l1', 'l1_lower_bound', 'l1_upper_bound'],
        index = pd.date_range(start='2020-02-05', periods=15, freq='D')
    )
    expected_predictions.insert(1, 'fold', [0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2])
    expected_predictions = expected_df_to_long_format(
        expected_predictions, method='backtesting-interval'
    )
                                   
    expected_metric.insert(4, 'n_evaluated', [15])
    pd.testing.assert_frame_equal(expected_metric, metrics_levels)
    expected_predictions.insert(2, 'step', [
        6, 7, 8, 9, 10, 6, 7, 8, 9, 10, 6, 7, 8, 9, 10
    ])
    expected_predictions.insert(3, 'y_true', [
        0.31226122, 0.42635131, 0.89338916, 0.94416002, 0.50183668, 0.62395295,
        0.1156184, 0.31728548, 0.41482621, 0.86630916, 0.25045537, 0.48303426,
        0.98555979, 0.51948512, 0.61289453
    ])
    pd.testing.assert_frame_equal(expected_predictions, backtest_predictions)


def test_output_backtesting_forecaster_multiseries_ForecasterRecursiveMultiSeries_no_refit_different_lengths_with_mocked():
    """
    Test output of backtesting_forecaster_multiseries in ForecasterRecursiveMultiSeries 
    with no refit and gap with mocked using exog and intervals and series 
    with different lengths (mocked done in Skforecast v0.5.0).
    """
    forecaster = ForecasterRecursiveMultiSeries(
        estimator=Ridge(random_state=123), lags=2, transformer_series=None, encoding='onehot'
    )

    exog_long_dt = series_wide_dt['l1'].copy().rename('exog_1').to_frame()
    exog_long_dt.index.name = "datetime"
    exog_long_dt = [exog_long_dt.assign(series_id=f"l{i}") for i in range(1, 3)]
    exog_long_dt = pd.concat(exog_long_dt)
    exog_long_dt = exog_long_dt.set_index(["series_id", exog_long_dt.index])

    cv = TimeSeriesFold(
            initial_train_size = len(series_long_dt.loc['l1']) - 20,
            steps              = 5,
            gap                = 3,
            refit              = False,
            fixed_train_size   = False,
            allow_incomplete_fold = True,
         )

    metrics_levels, backtest_predictions = backtesting_forecaster_multiseries(
                                               forecaster              = forecaster,
                                               series                  = series_long_dt_nans,
                                               cv                      = cv,
                                               levels                  = 'l1',
                                               metric                  = 'mean_absolute_error',
                                               add_aggregated_metric   = False,
                                               exog                    = exog_long_dt,
                                               interval                = [0.05, 0.95],
                                               interval_method         = "bootstrapping",
                                               n_boot                  = 150,
                                               random_state            = 123,
                                               use_in_sample_residuals = True,
                                               use_binned_residuals    = False,
                                               verbose                 = False
                                           )
    
    expected_metric = pd.DataFrame({'levels': ['l1'], 
                                    'mean_absolute_error': [0.11243765852459384]})
    expected_metric['coverage'] = [0.7058823529411765]
    expected_metric['interval_width'] = [0.4324028962520794]
    expected_predictions = pd.DataFrame(
        data = np.array([[0.49746847, 0.29550116, 0.74555927],
                        [0.46715961, 0.2507391 , 0.64732398],
                        [0.42170236, 0.16610213, 0.64208341],
                        [0.47242371, 0.29346814, 0.68859381],
                        [0.66450589, 0.42917887, 0.87949769],
                        [0.67311291, 0.47114561, 0.92120371],
                        [0.48788629, 0.27146579, 0.66805066],
                        [0.55141437, 0.29581413, 0.77179541],
                        [0.33369285, 0.15473728, 0.54986294],
                        [0.43287852, 0.19755151, 0.64787033],
                        [0.46643379, 0.26446648, 0.71452459],
                        [0.6535986 , 0.43717809, 0.83376297],
                        [0.38328273, 0.12768249, 0.60366377],
                        [0.49931045, 0.32035488, 0.71548055],
                        [0.70119564, 0.46586862, 0.91618744],
                        [0.49290276, 0.29093545, 0.74099356],
                        [0.54653561, 0.3301151 , 0.72669998]]),
        columns = ['l1', 'l1_lower_bound', 'l1_upper_bound'],
        index = pd.date_range(start='2020-02-03', periods=17, freq='D')
    )
    expected_predictions.insert(1, 'fold', [0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 3, 3])
    expected_predictions = expected_df_to_long_format(
        expected_predictions, method='backtesting-interval'
    )
                                   
    expected_metric.insert(4, 'n_evaluated', [17])
    pd.testing.assert_frame_equal(expected_metric, metrics_levels)
    expected_predictions.insert(2, 'step', [
        4, 5, 6, 7, 8, 4, 5, 6, 7, 8, 4, 5, 6, 7, 8, 4, 5
    ])
    expected_predictions.insert(3, 'y_true', [
        0.4936851, 0.42583029, 0.31226122, 0.42635131, 0.89338916, 0.94416002,
        0.50183668, 0.62395295, 0.1156184, 0.31728548, 0.41482621, 0.86630916,
        0.25045537, 0.48303426, 0.98555979, 0.51948512, 0.61289453
    ])
    pd.testing.assert_frame_equal(expected_predictions, backtest_predictions)


def test_output_backtesting_forecaster_multiseries_ForecasterRecursiveMultiSeries_refit_different_lengths_with_mocked():
    """
    Test output of backtesting_forecaster_multiseries in ForecasterRecursiveMultiSeries 
    with refit, gap, allow_incomplete_fold False with mocked using exog and intervals 
    (mocked done in Skforecast v0.5.0).
    """
    forecaster = ForecasterRecursiveMultiSeries(
        estimator=Ridge(random_state=123), lags=2, transformer_series=None, encoding='onehot'
    )
    exog_wide_dt_nans = series_wide_dt_nans['l1'].copy().rename('exog_1')

    cv = TimeSeriesFold(
            initial_train_size = len(series_long_dt.loc['l1']) - 20,
            steps              = 5,
            gap                = 3,
            refit              = True,
            fixed_train_size   = False,
            allow_incomplete_fold = False,
         )

    metrics_levels, backtest_predictions = backtesting_forecaster_multiseries(
                                               forecaster              = forecaster,
                                               series                  = series_long_dt_nans,
                                               cv                      = cv,
                                               levels                  = 'l1',
                                               metric                  = 'mean_absolute_error',
                                               add_aggregated_metric   = False,
                                               exog                    = exog_wide_dt_nans,
                                               interval                = [0.05, 0.95],
                                               interval_method         = "bootstrapping",
                                               n_boot                  = 150,
                                               random_state            = 123,
                                               use_in_sample_residuals = True,
                                               use_binned_residuals    = False,
                                               verbose                 = False
                                           )
    
    expected_metric = pd.DataFrame({'levels': ['l1'], 
                                    'mean_absolute_error': [0.12472922864372042]})
    expected_metric['coverage'] = [0.8]
    expected_metric['interval_width'] = [0.4419651459613951]
    expected_predictions = pd.DataFrame(
                               data = np.array([[0.49746847, 0.29550116, 0.74555927],
                                                [0.46715961, 0.2507391 , 0.64732398],
                                                [0.42170236, 0.16610213, 0.64208341],
                                                [0.47242371, 0.29346814, 0.68859381],
                                                [0.66450589, 0.42917887, 0.87949769],
                                                [0.66852682, 0.47070803, 0.84676133],
                                                [0.47796299, 0.28588773, 0.64102533],
                                                [0.5477168 , 0.33322731, 0.7398035 ],
                                                [0.31418572, 0.11553706, 0.50797078],
                                                [0.42390085, 0.21039766, 0.64473339],
                                                [0.46927962, 0.25424061, 0.74034771],
                                                [0.63294789, 0.42481451, 0.88398601],
                                                [0.41355599, 0.17601853, 0.66530356],
                                                [0.48437311, 0.21791903, 0.74775272],
                                                [0.67731074, 0.40792678, 0.94040138]]),
                               columns = ['l1', 'l1_lower_bound', 'l1_upper_bound'],
                               index = pd.date_range(start='2020-02-03', periods=15, freq='D')
                           )
    expected_predictions.insert(1, 'fold', [0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2])
    expected_predictions = expected_df_to_long_format(
        expected_predictions, method='backtesting-interval'
    )
                                   
    expected_metric.insert(4, 'n_evaluated', [15])
    pd.testing.assert_frame_equal(expected_metric, metrics_levels)
    expected_predictions.insert(2, 'step', [
        4, 5, 6, 7, 8, 4, 5, 6, 7, 8, 4, 5, 6, 7, 8
    ])
    expected_predictions.insert(3, 'y_true', [
        0.4936851, 0.42583029, 0.31226122, 0.42635131, 0.89338916, 0.94416002,
        0.50183668, 0.62395295, 0.1156184, 0.31728548, 0.41482621, 0.86630916,
        0.25045537, 0.48303426, 0.98555979
    ])
    pd.testing.assert_frame_equal(expected_predictions, backtest_predictions)


def test_output_backtesting_forecaster_multiseries_ForecasterRecursiveMultiSeries_refit_fixed_train_size_different_lengths_with_mocked():
    """
    Test output of backtesting_forecaster_multiseries in ForecasterRecursiveMultiSeries 
    with refit, fixed_train_size, gap, with mocked using exog and intervals 
    (mocked done in Skforecast v0.5.0).
    """
    forecaster = ForecasterRecursiveMultiSeries(
        estimator=Ridge(random_state=123), lags=2, transformer_series=None, encoding='onehot'
    )
    exog_wide_dt_nans = series_wide_dt_nans['l1'].copy().rename('exog_1')

    cv = TimeSeriesFold(
            initial_train_size = len(series_long_dt.loc['l1']) - 20,
            steps              = 5,
            gap                = 5,
            refit              = True,
            fixed_train_size   = True,
            allow_incomplete_fold = False,
         )

    metrics_levels, backtest_predictions = backtesting_forecaster_multiseries(
                                               forecaster              = forecaster,
                                               series                  = series_long_dt_nans,
                                               cv                      = cv,
                                               levels                  = 'l1',
                                               metric                  = 'mean_absolute_error',
                                               add_aggregated_metric   = False,
                                               exog                    = exog_wide_dt_nans,
                                               interval                = [0.05, 0.95],
                                               interval_method         = "bootstrapping",
                                               n_boot                  = 150,
                                               random_state            = 123,
                                               use_in_sample_residuals = True,
                                               use_binned_residuals    = False,
                                               verbose                 = False
                                           )
    
    expected_metric = pd.DataFrame({'levels': ['l1'], 
                                    'mean_absolute_error': [0.1355099897175138]})
    expected_metric['coverage'] = [0.7333333333333333]
    expected_metric['interval_width'] = [0.4754266159053663]
    expected_predictions = pd.DataFrame(
        data = np.array([[0.42170236, 0.16610213, 0.64208341],
                         [0.47242371, 0.29346814, 0.68859381],
                         [0.66450589, 0.42917887, 0.87949769],
                         [0.67311586, 0.46594862, 0.88258655],
                         [0.487886  , 0.24037371, 0.69096301],
                         [0.52759202, 0.31779086, 0.72667332],
                         [0.33021382, 0.09341694, 0.51993219],
                         [0.4226274 , 0.17011294, 0.61466733],
                         [0.44647715, 0.21145026, 0.648546  ],
                         [0.61435678, 0.35925221, 0.81778071],
                         [0.41671844, 0.13272987, 0.72577332],
                         [0.47385345, 0.19808844, 0.77943379],
                         [0.62360146, 0.36771827, 0.89062182],
                         [0.49407875, 0.20961775, 0.79262603],
                         [0.51234652, 0.28959935, 0.77646864]]),
        columns = ['l1', 'l1_lower_bound', 'l1_upper_bound'],
        index = pd.date_range(start='2020-02-05', periods=15, freq='D')
    )
    expected_predictions.insert(1, 'fold', [0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2])
    expected_predictions = expected_df_to_long_format(
        expected_predictions, method='backtesting-interval'
    )
                                   
    expected_metric.insert(4, 'n_evaluated', [15])
    pd.testing.assert_frame_equal(expected_metric, metrics_levels)
    expected_predictions.insert(2, 'step', [
        6, 7, 8, 9, 10, 6, 7, 8, 9, 10, 6, 7, 8, 9, 10
    ])
    expected_predictions.insert(3, 'y_true', [
        0.31226122, 0.42635131, 0.89338916, 0.94416002, 0.50183668, 0.62395295,
        0.1156184, 0.31728548, 0.41482621, 0.86630916, 0.25045537, 0.48303426,
        0.98555979, 0.51948512, 0.61289453
    ])
    pd.testing.assert_frame_equal(expected_predictions, backtest_predictions)


def test_output_backtesting_forecaster_multiseries_ForecasterRecursiveMultiSeries_refit_int_interval_yes_exog_yes_remainder_with_mocked():
    """
    Test output of backtesting_forecaster_multiseries in ForecasterRecursiveMultiSeries 
    with refit int, interval, gap, with mocked using exog and intervals 
    (mocked done in Skforecast v0.9.0).
    """
    forecaster = ForecasterRecursiveMultiSeries(
        estimator=Ridge(random_state=123), lags=2, transformer_series=None, encoding='onehot'
    )

    cv = TimeSeriesFold(
            initial_train_size = len(series_dict_range['l1']) - 20,
            steps              = 2,
            gap                = 0,
            refit              = 2,
            fixed_train_size   = True,
            allow_incomplete_fold = False,
         )

    metrics_levels, backtest_predictions = backtesting_forecaster_multiseries(
                                               forecaster              = forecaster,
                                               series                  = series_dict_range,
                                               cv                      = cv,
                                               levels                  = None,
                                               metric                  = 'mean_absolute_error',
                                               add_aggregated_metric   = False,
                                               exog                    = series_dict_range['l1'].rename('exog_1'),
                                               interval                = [0.05, 0.95],
                                               interval_method         = "bootstrapping",
                                               n_boot                  = 150,
                                               random_state            = 123,
                                               use_in_sample_residuals = True,
                                               use_binned_residuals    = False,
                                               verbose                 = False
                                           )
    
    expected_metric = pd.DataFrame(
        {'levels': ['l1', 'l2'], 
         'mean_absolute_error': [0.13341641696298234, 0.2532943228025243]}
    )
    expected_metric['coverage'] = [0.85, 0.8]
    expected_metric['interval_width'] = [0.5144138797066418, 0.913811202740858]
    expected_predictions = pd.DataFrame(
        data = np.array([[ 3.62121311e-01,  7.42133126e-02,  5.16491440e-01,
                           3.65807102e-01, -1.32713926e-01,  7.41872674e-01],
                         [ 4.75603912e-01,  2.64999832e-01,  7.55479197e-01,
                           4.77660870e-01, -8.83834647e-04,  8.53705295e-01],
                         [ 4.78856340e-01,  1.90948342e-01,  6.33226469e-01,
                           4.79828611e-01, -1.86924167e-02,  8.55894183e-01],
                         [ 4.97626059e-01,  2.87021979e-01,  7.77501344e-01,
                           4.98181879e-01,  1.96371748e-02,  8.74226305e-01],
                         [ 4.57502853e-01,  1.78521668e-01,  7.53381877e-01,
                           4.93394245e-01,  7.68545677e-03,  8.60345618e-01],
                         [ 4.19762089e-01,  1.91477424e-01,  6.84027755e-01,
                           4.37345761e-01, -7.41413436e-02,  8.03815999e-01],
                         [ 4.64704145e-01,  1.85722960e-01,  7.60583169e-01,
                           4.95977483e-01,  1.02686947e-02,  8.62928856e-01],
                         [ 6.27792451e-01,  3.99507787e-01,  8.92058118e-01,
                           6.80737238e-01,  1.69250133e-01,  1.04720748e+00],
                         [ 5.87334375e-01,  3.81482355e-01,  8.69376004e-01,
                           6.65280778e-01,  1.23472110e-01,  1.07074278e+00],
                         [ 4.53164888e-01,  1.99428684e-01,  6.63429971e-01,
                           5.17357914e-01, -1.97873941e-02,  9.24306617e-01],
                         [ 4.91347698e-01,  2.85495678e-01,  7.73389327e-01,
                           5.56066550e-01,  1.42578818e-02,  9.61528557e-01],
                         [ 3.58133021e-01,  1.04396816e-01,  5.68398103e-01,
                           3.94861192e-01, -1.42284117e-01,  8.01809894e-01],
                         [ 4.23074894e-01,  1.64994380e-01,  7.17782657e-01,
                           4.56570627e-01, -8.17000863e-02,  9.13597456e-01],
                         [ 4.77639455e-01,  2.66741895e-01,  7.85095439e-01,
                           4.52788025e-01, -7.06830401e-02,  8.79697509e-01],
                         [ 5.90866263e-01,  3.32785749e-01,  8.85574027e-01,
                           6.06068550e-01,  6.77978370e-02,  1.06309538e+00],
                         [ 4.29943139e-01,  2.19045579e-01,  7.37399123e-01,
                           4.22379461e-01, -1.01091604e-01,  8.49288945e-01],
                         [ 4.71297777e-01,  1.72980646e-01,  7.32960612e-01,
                           5.16307783e-01, -5.04225194e-02,  8.72417518e-01],
                         [ 6.45316619e-01,  3.55842080e-01,  9.16796124e-01,
                           6.51701762e-01,  1.00592142e-01,  1.01902812e+00],
                         [ 5.42727946e-01,  2.44410815e-01,  8.04390781e-01,
                           5.10069712e-01, -5.66605897e-02,  8.66179448e-01],
                         [ 5.30915933e-01,  2.41441395e-01,  8.02395438e-01,
                           5.43494604e-01, -7.61501624e-03,  9.10820963e-01]]),
        columns = ['l1', 'l1_lower_bound', 'l1_upper_bound', 'l2', 'l2_lower_bound', 'l2_upper_bound'],
        index = pd.RangeIndex(start=30, stop=50, step=1)
    )
    expected_predictions.insert(1, 'fold', [
        0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9
    ])
    expected_predictions = expected_df_to_long_format(
        expected_predictions, method='backtesting-interval'
    )
                                   
    expected_metric.insert(4, 'n_evaluated', [20, 20])
    pd.testing.assert_frame_equal(expected_metric, metrics_levels)
    expected_predictions.insert(2, 'step', [
        1, 1, 2, 2, 1, 1, 2, 2, 1, 1, 2, 2, 1, 1, 2, 2, 1, 1, 2, 2, 1, 1, 2, 2, 1, 1,
        2, 2, 1, 1, 2, 2, 1, 1, 2, 2, 1, 1, 2, 2
    ])
    expected_predictions.insert(3, 'y_true', [
        0.09210494, 0.31876643, 0.43370117, 0.6919703, 0.43086276, 0.55438325,
        0.4936851, 0.38895057, 0.42583029, 0.92513249, 0.31226122, 0.84167, 0.42635131,
        0.35739757, 0.89338916, 0.04359146, 0.94416002, 0.30476807, 0.50183668,
        0.39818568, 0.62395295, 0.70495883, 0.1156184, 0.99535848, 0.31728548,
        0.35591487, 0.41482621, 0.76254781, 0.86630916, 0.59317692, 0.25045537,
        0.6917018, 0.48303426, 0.15112745, 0.98555979, 0.39887629, 0.51948512,
        0.2408559, 0.61289453, 0.34345601
    ])
    pd.testing.assert_frame_equal(expected_predictions, backtest_predictions)


@pytest.mark.parametrize("initial_train_size", 
                         [len(series_dict_dt['l1']) - 20, "2020-01-30 00:00:00"],
                         ids=lambda init: f'initial_train_size: {init}')
def test_output_backtesting_forecaster_multiseries_ForecasterRecursiveMultiSeries_refit_int_interval_yes_exog_not_allow_remainder_gap_with_mocked(initial_train_size):
    """
    Test output of backtesting_forecaster_multiseries in ForecasterRecursiveMultiSeries 
    with refit int, interval, gap, with mocked using exog and intervals 
    (mocked done in Skforecast v0.9.0).
    """
    forecaster = ForecasterRecursiveMultiSeries(
        estimator=Ridge(random_state=123), lags=2, transformer_series=None, encoding='onehot'
    )

    cv = TimeSeriesFold(
            initial_train_size = initial_train_size,
            steps              = 4,
            gap                = 3,
            refit              = 3,
            fixed_train_size   = False,
            allow_incomplete_fold = False,
         )

    metrics_levels, backtest_predictions = backtesting_forecaster_multiseries(
                                               forecaster              = forecaster,
                                               series                  = series_dict_dt,
                                               cv                      = cv,
                                               levels                  = ['l2'],
                                               metric                  = 'mean_absolute_error',
                                               add_aggregated_metric   = False,
                                               exog                    = series_dict_dt['l1'].rename('exog_1').copy(),
                                               interval                = [0.05, 0.95],
                                               interval_method         = "bootstrapping",
                                               n_boot                  = 100,
                                               random_state            = 123,
                                               use_in_sample_residuals = True,
                                               use_binned_residuals    = False,
                                               verbose                 = False
                                           )
    
    expected_metric = pd.DataFrame(
        {'levels': ['l2'], 
         'mean_absolute_error': [0.2791832310123065]}
    )
    expected_metric['coverage'] = [0.75]
    expected_metric['interval_width'] = [0.8842311454250064]
    expected_predictions = pd.DataFrame(
        data = np.array([[0.49984026, -0.00291582, 0.87744884],
                         [0.4767447 ,  0.01828895, 0.85327192],
                         [0.43791384, -0.0206504 , 0.8127147 ],
                         [0.47690063, -0.02575759, 0.85123134],
                         [0.63619086,  0.13343478, 1.01379943],
                         [0.65328344,  0.1948277 , 1.02981067],
                         [0.50150406,  0.04293982, 0.87630492],
                         [0.54283634,  0.04017811, 0.91716704],
                         [0.37097633, -0.13177975, 0.74858491],
                         [0.43922059, -0.01923515, 0.81574781],
                         [0.47379722,  0.01523298, 0.84859808],
                         [0.62696782,  0.12430959, 1.00129852],
                         [0.45263688, -0.03481576, 0.83425956],
                         [0.5005012 ,  0.01682382, 0.96458419],
                         [0.66342359,  0.09678738, 1.08072056],
                         [0.53547991, -0.00707326, 1.06275125]]),
        columns = ['l2', 'l2_lower_bound', 'l2_upper_bound'],
        index = pd.date_range(start='2020-02-03', periods=16, freq='D')
    )
    expected_predictions.insert(1, 'fold', [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3])
    expected_predictions = expected_df_to_long_format(
        expected_predictions, method='backtesting-interval'
    )
                                   
    expected_metric.insert(4, 'n_evaluated', [16])
    pd.testing.assert_frame_equal(expected_metric, metrics_levels)
    expected_predictions.insert(2, 'step', [
        4, 5, 6, 7, 4, 5, 6, 7, 4, 5, 6, 7, 4, 5, 6, 7
    ])
    expected_predictions.insert(3, 'y_true', [
        0.38895057, 0.92513249, 0.84167, 0.35739757, 0.04359146, 0.30476807,
        0.39818568, 0.70495883, 0.99535848, 0.35591487, 0.76254781, 0.59317692,
        0.6917018, 0.15112745, 0.39887629, 0.2408559
    ])
    pd.testing.assert_frame_equal(expected_predictions, backtest_predictions)


def test_output_backtesting_forecaster_multiseries_ForecasterRecursiveMultiSeries_series_and_exog_dict_with_mocked():
    """
    Test output of backtesting_forecaster_multiseries in ForecasterRecursiveMultiSeries 
    when series and exog are dictionaries (mocked done in Skforecast v0.12.0).
    """
    forecaster = ForecasterRecursiveMultiSeries(
        estimator=LGBMRegressor(
            n_estimators=2, random_state=123, verbose=-1, max_depth=2
        ),
        lags=14,
        encoding='ordinal',
        dropna_from_series=False,
        transformer_series=StandardScaler(),
        transformer_exog=StandardScaler(),
    )
    cv = TimeSeriesFold(
             initial_train_size    = len(series_dict_nans_train['id_1000']),
             steps                 = 24,
             refit                 = False,
             fixed_train_size      = True,
             allow_incomplete_fold = True,
         )
    
    metrics, predictions = backtesting_forecaster_multiseries(
        forecaster            = forecaster,
        series                = series_dict_nans,
        exog                  = exog_dict_nans,
        cv                    = cv,
        metric                = 'mean_absolute_error',
        add_aggregated_metric = False,
        n_jobs                = 'auto',
        verbose               = False,
        show_progress         = False,
        suppress_warnings     = True
    )

    expected_metrics = pd.DataFrame(
        data={
        'levels': ['id_1000', 'id_1001', 'id_1002', 'id_1003', 'id_1004'],
        'mean_absolute_error': [286.6227398656757, 1364.7345740769094,
                                np.nan, 237.4894217124842, 1267.85941538558]
        },
        columns=['levels', 'mean_absolute_error']
    )
    expected_predictions = pd.DataFrame(
        data=np.array([
            [1438.14154717, 2090.79352613, 2166.9832933 , 7285.52781428],
            [1438.14154717, 2089.11038884, 2074.55994929, 7488.18398744],
            [1438.14154717, 2089.11038884, 2035.99448247, 7488.18398744],
            [1403.93625654, 2089.11038884, 2035.99448247, 7488.18398744],
            [1403.93625654, 2089.11038884, 2035.99448247, 7488.18398744],
            [1403.93625654, 2076.10228838, 2035.99448247, 7250.69119259],
            [1403.93625654, 2076.10228838,        np.nan, 7085.32315355],
            [1403.93625654, 2000.42985714,        np.nan, 7285.52781428],
            [1403.93625654, 2013.4379576 ,        np.nan, 7285.52781428],
            [1403.93625654, 2013.4379576 ,        np.nan, 7285.52781428]
        ]),
        index=pd.date_range('2016-08-01', periods=10, freq='D', unit='ns'),
        columns=['id_1000', 'id_1001', 'id_1003', 'id_1004']
    )
    expected_predictions.insert(1, 'fold', [0] * 10)
    expected_predictions = expected_df_to_long_format(
        expected_predictions, method='backtesting-predict'
    )

    expected_metrics.insert(2, 'n_evaluated', [153, 153, 0, 80, 31])
    pd.testing.assert_frame_equal(metrics, expected_metrics)
    expected_predictions.insert(2, 'step', [
        1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 6, 6, 6, 6, 7, 7,
        7, 7, 8, 8, 8, 8, 9, 9, 9, 9, 10, 10, 10, 10
    ])
    expected_predictions.insert(3, 'y_true', [
        1555.5007934570312, 2844.0, 2618.750099182129, 8768.003021240234,
        1477.7504959106443, 2312.000595092773, 1972.2502937316888, 9399.0,
        1414.2501983642578, 37.000099182128906, 1866.8709907531736, 8851.002014160156,
        1339.7501983642578, 1009.0006942749023, 1693.0003967285156, 8814.0,
        1264.5002975463867, 1739.0004959106443, 1643.130500793457, 8437.0,
        1133.0007934570312, 2754.0, 1625.7508926391602, 6979.001007080078,
        906.7504959106444, 2744.0, np.nan, 4741.0, 1502.7508926391602,
        2111.0000009536743, np.nan, 6516.0, 1503.7505950927734, 1466.9996042251587,
        np.nan, 7385.001007080078, 1485.2506942749023, 1118.0001010894775, np.nan,
        8510.002990722656
    ])
    pd.testing.assert_frame_equal(predictions.head(40), expected_predictions)


@pytest.mark.parametrize("initial_train_size", 
                         [len(series_dict_nans_train['id_1000']), "2016-07-31 00:00:00"],
                         ids=lambda init: f'initial_train_size: {init}')
def test_output_backtesting_forecaster_multiseries_ForecasterRecursiveMultiSeries_series_and_exog_dict_with_window_features(initial_train_size):
    """
    Test output of backtesting_forecaster_multiseries in ForecasterRecursiveMultiSeries 
    when series and exog are dictionaries and window features
    (mocked done in Skforecast v0.23.0).
    """
    
    calendar_features = CalendarFeatures(features=None, encoding='cyclical')
    window_features = RollingFeatures(
        stats = ['mean', 'std', 'min', 'max', 'sum', 'median', 'ratio_min_max', 'coef_variation'],
        window_sizes = 10,
    )
    forecaster = ForecasterRecursiveMultiSeries(
        estimator=LGBMRegressor(
            n_estimators=20, random_state=123, verbose=-1
        ),
        lags=14,
        window_features=window_features,
        calendar_features=calendar_features,
        encoding='ordinal',
        dropna_from_series=False,
        transformer_series=StandardScaler(),
        transformer_exog=StandardScaler(),
    )
    cv = TimeSeriesFold(
             initial_train_size    = initial_train_size,
             steps                 = 24,
             refit                 = False,
             fixed_train_size      = True,
             allow_incomplete_fold = True,
         )
    
    metrics, predictions = backtesting_forecaster_multiseries(
        forecaster            = forecaster,
        series                = series_dict_nans,
        exog                  = exog_dict_nans,
        cv                    = cv,
        metric                = 'mean_absolute_error',
        add_aggregated_metric = False,
        n_jobs                = 'auto',
        verbose               = False,
        show_progress         = False,
        suppress_warnings     = True
    )

    expected_metrics = pd.DataFrame(
        data={
        'levels': ['id_1000', 'id_1001', 'id_1002', 'id_1003', 'id_1004'],
        'mean_absolute_error': [199.81518280310684, 1115.045969563983,
                                np.nan, 217.6768703087386, 803.3045534793897]
        },
        columns=['levels', 'mean_absolute_error']
    )
    expected_predictions = pd.DataFrame(
        data=np.array([
            [1367.8168521005518, 2659.7354202594715, 2600.055784615881 , 8287.791231177616],
            [1385.9249194892398, 2572.9304230008293, 2227.4825929716308, 8613.246933061315],
            [1344.7592902188328, 2481.6319457427626, 2238.68774401883  , 8454.948871321445],
            [1355.109921462606 , 2474.5804565731837, 2215.0999465585646, 8223.438440073753],
            [1302.545458685161 , 2223.5689259238375, 2261.4155670366285, 8296.11982882222 ],
            [1109.0701788829365, 1810.9460932226655, 2034.3104117399525, 6500.071443237832],
            [ 967.4810834133982, 1726.4654031028913,             np.nan, 5913.027059523128],
            [1271.2067830112017, 1836.15693661717  ,             np.nan, 8016.960370920512],
            [1350.672861399203 , 2262.059553163019 ,             np.nan, 8711.415912895141],
            [1351.2038198214527, 2342.99402742723  ,             np.nan, 8651.787902986322]
        ]),
        index=pd.date_range('2016-08-01', periods=10, freq='D', unit='ns'),
        columns=['id_1000', 'id_1001', 'id_1003', 'id_1004']
    )
    expected_predictions.insert(1, 'fold', [0] * 10)
    expected_predictions = expected_df_to_long_format(
        expected_predictions, method='backtesting-predict'
    )

    expected_metrics.insert(2, 'n_evaluated', [153, 153, 0, 80, 31])
    pd.testing.assert_frame_equal(metrics, expected_metrics)
    expected_predictions.insert(2, 'step', [
        1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 6, 6, 6, 6, 7, 7,
        7, 7, 8, 8, 8, 8, 9, 9, 9, 9, 10, 10, 10, 10
    ])
    expected_predictions.insert(3, 'y_true', [
        1555.5007934570312, 2844.0, 2618.750099182129, 8768.003021240234,
        1477.7504959106443, 2312.000595092773, 1972.2502937316888, 9399.0,
        1414.2501983642578, 37.000099182128906, 1866.8709907531736, 8851.002014160156,
        1339.7501983642578, 1009.0006942749023, 1693.0003967285156, 8814.0,
        1264.5002975463867, 1739.0004959106443, 1643.130500793457, 8437.0,
        1133.0007934570312, 2754.0, 1625.7508926391602, 6979.001007080078,
        906.7504959106444, 2744.0, np.nan, 4741.0, 1502.7508926391602,
        2111.0000009536743, np.nan, 6516.0, 1503.7505950927734, 1466.9996042251587,
        np.nan, 7385.001007080078, 1485.2506942749023, 1118.0001010894775, np.nan,
        8510.002990722656
    ])
    pd.testing.assert_frame_equal(predictions.head(40), expected_predictions)


def test_output_backtesting_forecaster_multiseries_ForecasterRecursiveMultiSeries_aggregate_metrics_true():
    """
    Test output of backtesting_forecaster_multiseries in ForecasterRecursiveMultiSeries 
    with no refit, remainder, multiple levels and add_aggregated_metric.
    """
    forecaster = ForecasterRecursiveMultiSeries(
        estimator=Ridge(random_state=123), lags=2, transformer_series=None, encoding='onehot'
    )

    cv = TimeSeriesFold(
             initial_train_size = len(series_dict_range['l1']) - 12,
             steps              = 5,
             refit              = False,
             fixed_train_size   = False,
         )

    metrics, backtest_predictions = backtesting_forecaster_multiseries(
                                        forecaster            = forecaster,
                                        series                = series_dict_range,
                                        cv                    = cv,
                                        levels                = None,
                                        metric                = ['mean_absolute_error', 'mean_absolute_scaled_error'],
                                        add_aggregated_metric = True,
                                        exog                  = None,
                                        verbose               = False
                                    )

    expected_metrics = pd.DataFrame(
        {
            "levels": ["l1", "l2", "average", "weighted_average", "pooling"],
            "mean_absolute_error": [
                0.21143995953996186,
                0.2194174144550234,
                0.21542868699749262,
                0.21542868699749262,
                0.21542868699749262,
            ],
            "mean_absolute_scaled_error": [
                0.9117261663403536,
                0.7106713844714342,
                0.8111987754058939,
                0.8111987754058939,
                0.8111987754058939,
            ],
        }
    )
    expected_predictions = pd.DataFrame(
        {
            "l1": [
                0.4978839,
                0.46288427,
                0.48433446,
                0.48677605,
                0.48562473,
                0.50259242,
                0.49536197,
                0.48478881,
                0.48496106,
                0.48555902,
                0.49673897,
                0.4576795,
            ],
            "l2": [
                0.50266337,
                0.53045945,
                0.50527774,
                0.50315834,
                0.50452649,
                0.47372756,
                0.51226827,
                0.50650107,
                0.50420766,
                0.50448097,
                0.52211914,
                0.51092531,
            ],
        },
        index=pd.RangeIndex(start=38, stop=50, step=1),
    )
    expected_predictions.insert(1, 'fold', [0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 2, 2])
    expected_predictions = expected_df_to_long_format(
        expected_predictions, method='backtesting-predict'
    )

    expected_metrics.insert(3, 'n_evaluated', [12, 12, 24, 24, 24])
    pd.testing.assert_frame_equal(expected_metrics, metrics)
    expected_predictions.insert(2, 'step', [
        1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 1, 1, 2, 2
    ])
    expected_predictions.insert(3, 'y_true', [
        0.94416002, 0.30476807, 0.50183668, 0.39818568, 0.62395295, 0.70495883,
        0.1156184, 0.99535848, 0.31728548, 0.35591487, 0.41482621, 0.76254781,
        0.86630916, 0.59317692, 0.25045537, 0.6917018, 0.48303426, 0.15112745,
        0.98555979, 0.39887629, 0.51948512, 0.2408559, 0.61289453, 0.34345601
    ])
    pd.testing.assert_frame_equal(expected_predictions, backtest_predictions)


def test_output_backtesting_forecaster_multiseries_ForecasterRecursiveMultiSeries_series_and_exog_dict_with_mocked_multiple_aggregated_metrics():
    """
    Test output of backtesting_forecaster_multiseries in ForecasterRecursiveMultiSeries 
    when series and exog are dictionaries and multiple aggregated metrics are calculated.
    (mocked done in Skforecast v0.12.0).
    """
    forecaster = ForecasterRecursiveMultiSeries(
        estimator=LGBMRegressor(
            n_estimators=2, random_state=123, verbose=-1, max_depth=2
        ),
        lags=14,
        encoding='ordinal',
        dropna_from_series=False,
        transformer_series=StandardScaler(),
        transformer_exog=StandardScaler(),
    )
    cv = TimeSeriesFold(
            initial_train_size = len(series_dict_nans_train['id_1000']),
            steps              = 24,
            refit              = False,
            fixed_train_size   = True,
         )
    
    metrics, predictions = backtesting_forecaster_multiseries(
        forecaster            = forecaster,
        series                = series_dict_nans,
        exog                  = exog_dict_nans,
        cv                    = cv,
        metric                = ['mean_absolute_error', 'mean_squared_error'],
        add_aggregated_metric = True,
        n_jobs                = 'auto',
        verbose               = False,
        show_progress         = False,
        suppress_warnings     = True
    )

    expected_metrics = pd.DataFrame({
        'levels': {0: 'id_1000',
            1: 'id_1001',
            2: 'id_1002',
            3: 'id_1003',
            4: 'id_1004',
            5: 'average',
            6: 'weighted_average',
            7: 'pooling'},
        'mean_absolute_error': {0: 286.6227398656757,
            1: 1364.7345740769094,
            2: np.nan,
            3: 237.4894217124842,
            4: 1267.85941538558,
            5: 789.1765377601623,
            6: 745.7085483145497,
            7: 745.7085483145497},
        'mean_squared_error': {0: 105816.86051259708,
            1: 2175934.9583102698,
            2: np.nan,
            3: 95856.72602398091,
            4: 2269796.338792736,
            5: 1161851.2209098958,
            6: 1024317.153152019,
            7: 1024317.1531520189}
    })
    
    expected_predictions = pd.DataFrame(
        data=np.array([[1438.14154717, 2090.79352613, 2166.9832933, 7285.52781428],
                       [1438.14154717, 2089.11038884, 2074.55994929, 7488.18398744],
                       [1438.14154717, 2089.11038884, 2035.99448247, 7488.18398744],
                       [1403.93625654, 2089.11038884, 2035.99448247, 7488.18398744],
                       [1403.93625654, 2089.11038884, 2035.99448247, 7488.18398744],
                       [1403.93625654, 2076.10228838, 2035.99448247, 7250.69119259],
                       [1403.93625654, 2076.10228838, np.nan, 7085.32315355],
                       [1403.93625654, 2000.42985714, np.nan, 7285.52781428],
                       [1403.93625654, 2013.4379576, np.nan, 7285.52781428],
                       [1403.93625654, 2013.4379576, np.nan, 7285.52781428]]),
        columns=['id_1000', 'id_1001', 'id_1003', 'id_1004'],
        index=pd.date_range('2016-08-01', periods=10, freq='D', unit='ns')
    )
    expected_predictions.insert(1, 'fold', [0] * 10)
    expected_predictions = expected_df_to_long_format(
        expected_predictions, method='backtesting-predict'
    )

    expected_metrics.insert(3, 'n_evaluated', [153, 153, 0, 80, 31, 417, 417, 417])
    pd.testing.assert_frame_equal(metrics, expected_metrics)
    expected_predictions.insert(2, 'step', [
        1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 6, 6, 6, 6, 7, 7,
        7, 7, 8, 8, 8, 8, 9, 9, 9, 9, 10, 10, 10, 10
    ])
    expected_predictions.insert(3, 'y_true', [
        1555.5007934570312, 2844.0, 2618.750099182129, 8768.003021240234,
        1477.7504959106443, 2312.000595092773, 1972.2502937316888, 9399.0,
        1414.2501983642578, 37.000099182128906, 1866.8709907531736, 8851.002014160156,
        1339.7501983642578, 1009.0006942749023, 1693.0003967285156, 8814.0,
        1264.5002975463867, 1739.0004959106443, 1643.130500793457, 8437.0,
        1133.0007934570312, 2754.0, 1625.7508926391602, 6979.001007080078,
        906.7504959106444, 2744.0, np.nan, 4741.0, 1502.7508926391602,
        2111.0000009536743, np.nan, 6516.0, 1503.7505950927734, 1466.9996042251587,
        np.nan, 7385.001007080078, 1485.2506942749023, 1118.0001010894775, np.nan,
        8510.002990722656
    ])
    pd.testing.assert_frame_equal(predictions.head(40), expected_predictions)


def test_output_backtesting_forecaster_multiseries_ForecasterRecursiveMultiSeries_series_and_exog_dict_with_mocked_skip_folds_2():
    """
    Test output of backtesting_forecaster_multiseries in ForecasterRecursiveMultiSeries 
    when series and exog are dictionaries (mocked done in Skforecast v0.12.0).
    """
    forecaster = ForecasterRecursiveMultiSeries(
        estimator=LGBMRegressor(
            n_estimators=2, random_state=123, verbose=-1, max_depth=2
        ),
        lags=14,
        encoding='ordinal',
        dropna_from_series=False,
        transformer_series=StandardScaler(),
        transformer_exog=StandardScaler(),
    )
    cv = TimeSeriesFold(
            initial_train_size = len(series_dict_nans_train['id_1000']),
            steps              = 5,
            refit              = False,
            fixed_train_size   = True,
            gap                = 0,
            skip_folds         = 2
        )
    
    metrics, predictions = backtesting_forecaster_multiseries(
        forecaster        = forecaster,
        series            = series_dict_nans,
        exog              = exog_dict_nans,
        cv                = cv,
        metric            = 'mean_absolute_error',
        n_jobs            = 'auto',
        verbose           = True,
        show_progress     = True,
        suppress_warnings = True
    )

    expected_metrics = pd.DataFrame(
        data={
        'levels': ['id_1000', 'id_1001', 'id_1002', 'id_1003', 'id_1004',
                   'average', 'weighted_average', 'pooling'],
        'mean_absolute_error': [258.53959034, 1396.68222457, np.nan, 253.72012285,
                                1367.69574404, 819.1594204522052, 753.0251104677614,
                                753.0251104677616]
        },
        columns=['levels', 'mean_absolute_error']
    )
    expected_predictions = pd.DataFrame(
        data=np.array([
            [1438.14154717, 2090.79352613, 2166.9832933 , 7285.52781428],
            [1438.14154717, 2089.11038884, 2074.55994929, 7488.18398744],
            [1438.14154717, 2089.11038884, 2035.99448247, 7488.18398744],
            [1403.93625654, 2089.11038884, 2035.99448247, 7488.18398744],
            [1403.93625654, 2089.11038884, 2035.99448247, 7488.18398744],
            [1432.18965392, 2013.4379576 ,        np.nan, 7488.18398744],
            [1403.93625654, 2013.4379576 ,        np.nan, 7488.18398744],
            [1403.93625654, 2136.7144822 ,        np.nan, 7250.69119259],
            [1403.93625654, 2136.7144822 ,        np.nan, 7085.32315355],
            [1438.14154717, 2013.4379576 ,        np.nan, 7285.52781428]]),
        index=pd.DatetimeIndex([
                '2016-08-01', '2016-08-02', '2016-08-03', '2016-08-04',
                '2016-08-05', '2016-08-11', '2016-08-12', '2016-08-13',
                '2016-08-14', '2016-08-15'],
                dtype='datetime64[ns]', freq=None),
        columns=['id_1000', 'id_1001', 'id_1003', 'id_1004']
    )
    expected_predictions.insert(1, 'fold', [0, 0, 0, 0, 0, 2, 2, 2, 2, 2])
    expected_predictions = expected_df_to_long_format(
        expected_predictions, method='backtesting-predict'
    )

    expected_metrics.insert(2, 'n_evaluated', [78, 78, 0, 43, 16, 215, 215, 215])
    pd.testing.assert_frame_equal(metrics, expected_metrics)
    expected_predictions.insert(2, 'step', [
        1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 1, 1, 1, 1, 2, 2,
        2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5
    ])
    expected_predictions.insert(3, 'y_true', [
        1555.5007934570312, 2844.0, 2618.750099182129, 8768.003021240234,
        1477.7504959106443, 2312.000595092773, 1972.2502937316888, 9399.0,
        1414.2501983642578, 37.000099182128906, 1866.8709907531736, 8851.002014160156,
        1339.7501983642578, 1009.0006942749023, 1693.0003967285156, 8814.0,
        1264.5002975463867, 1739.0004959106443, 1643.130500793457, 8437.0,
        1397.2504959106443, 1614.0004997253418, np.nan, 8898.001007080078,
        1319.0006942749023, 785.9998998641968, np.nan, 8158.001007080078,
        1113.7501983642578, 1370.999800682068, np.nan, 5799.001007080078,
        924.7502975463868, 1505.0003967285156, np.nan, 4030.0, 1506.7504959106443,
        113.0, np.nan, 7653.003021240234
    ])
    pd.testing.assert_frame_equal(predictions.head(40), expected_predictions)


def test_output_backtesting_forecaster_multiseries_ForecasterRecursiveMultiSeries_series_and_exog_dict_encoding_None_differentiation():
    """
    Test output of backtesting_forecaster_multiseries in ForecasterRecursiveMultiSeries 
    when series and exog are dictionaries, encoding=None, and differentiation=1 
    (mocked done in Skforecast v0.13.0).
    """
    forecaster = ForecasterRecursiveMultiSeries(
        estimator=LGBMRegressor(
            n_estimators=30, random_state=123, verbose=-1, max_depth=4
        ),
        lags=[1, 7, 14],
        encoding=None,
        differentiation=1,
        dropna_from_series=False,
        transformer_series=None,
        transformer_exog=StandardScaler(),
    )
    
    cv = TimeSeriesFold(
             initial_train_size = len(series_dict_nans_train['id_1000']),
             steps              = 24,
             refit              = False,
             fixed_train_size   = True,
             gap                = 0
         )
    
    metrics, predictions = backtesting_forecaster_multiseries(
        forecaster        = forecaster,
        series            = series_dict_nans,
        exog              = exog_dict_nans,
        cv                = cv,
        metric            = ['mean_absolute_error', 'mean_absolute_scaled_error'],
        n_jobs            = 'auto',
        verbose           = True,
        show_progress     = True,
        suppress_warnings = True
    )

    expected_metrics = pd.DataFrame(
        data={
            'levels': [
                'id_1000', 'id_1001', 'id_1002', 'id_1003', 'id_1004',
                'average', 'weighted_average', 'pooling'
            ],
            'mean_absolute_error': [
                234.51032919, 1145.83513569, np.nan, 1342.06986733,
                1025.76779699, 937.0457823, 818.85514869, 818.85514869
            ],
            'mean_absolute_scaled_error': [
                1.0314831057460854, 3.1257573375331713, np.nan, 5.569262256891323 ,
                0.8524195756066629 , 2.6447305689443104, 2.5333657921242154, 2.533365792124216
            ]
        }
    )
    expected_predictions = pd.DataFrame(
        data=np.array([
            [1351.44874045, 3267.13419659, 3843.06135374, 7220.15909652],
            [1411.73786344, 3537.21728977, 3823.777024  , 7541.54119992],
            [1367.56233886, 3595.37617537, 3861.96220571, 7599.93110962],
            [1349.98221742, 3730.36025071, 3900.14738742, 7997.86353537],
            [1330.33321825, 3752.7395927 , 3850.39111741, 7923.44398373],
            [1045.2013386 , 2652.15007539, 4227.38385608, 6651.39787084],
            [ 801.6084919 , 2059.57604816,        np.nan, 5625.61804572],
            [1473.95692547, 3159.99921219,        np.nan, 6740.53028097],
            [1596.51499989, 3449.40467366,        np.nan, 7172.21235605],
            [1572.31317919, 3507.56355926,        np.nan, 7506.35124681]]),
        index=pd.date_range('2016-08-01', periods=10, freq='D', unit='ns'),
        columns=['id_1000', 'id_1001', 'id_1003', 'id_1004']
    )
    expected_predictions.insert(1, 'fold', [0] * 10)
    expected_predictions = expected_df_to_long_format(
        expected_predictions, method='backtesting-predict'
    )

    expected_metrics.insert(3, 'n_evaluated', [153, 153, 0, 63, 31, 400, 400, 400])
    pd.testing.assert_frame_equal(metrics, expected_metrics)
    expected_predictions.insert(2, 'step', [
        1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 6, 6, 6, 6, 7, 7,
        7, 7, 8, 8, 8, 8, 9, 9, 9, 9, 10, 10, 10, 10
    ])
    expected_predictions.insert(3, 'y_true', [
        1555.5007934570312, 2844.0, 2618.750099182129, 8768.003021240234,
        1477.7504959106443, 2312.000595092773, 1972.2502937316888, 9399.0,
        1414.2501983642578, 37.000099182128906, 1866.8709907531736, 8851.002014160156,
        1339.7501983642578, 1009.0006942749023, 1693.0003967285156, 8814.0,
        1264.5002975463867, 1739.0004959106443, 1643.130500793457, 8437.0,
        1133.0007934570312, 2754.0, 1625.7508926391602, 6979.001007080078,
        906.7504959106444, 2744.0, np.nan, 4741.0, 1502.7508926391602,
        2111.0000009536743, np.nan, 6516.0, 1503.7505950927734, 1466.9996042251587,
        np.nan, 7385.001007080078, 1485.2506942749023, 1118.0001010894775, np.nan,
        8510.002990722656
    ])
    pd.testing.assert_frame_equal(predictions.head(40), expected_predictions)


def test_output_backtesting_forecaster_multiseries_ForecasterRecursiveMultiSeries_series_and_exog_dict_differentiation_dict():
    """
    Test output of backtesting_forecaster_multiseries in ForecasterRecursiveMultiSeries 
    when series and exog are dictionaries, encoding='ordinal', and differentiation as dict.
    (mocked done in Skforecast v0.15.0).
    """
    differentiation = {
        'id_1000': 1, 'id_1001': 2, 'id_1002': None, 'id_1003': 2, 'id_1004': 1, '_unknown_level': 1
    }

    forecaster = ForecasterRecursiveMultiSeries(
        estimator=LGBMRegressor(
            n_estimators=30, random_state=123, verbose=-1, max_depth=4
        ),
        lags=[1, 7, 14],
        encoding='ordinal',
        differentiation=differentiation,
        dropna_from_series=False,
        transformer_series=None,
        transformer_exog=StandardScaler(),
    )

    cv = TimeSeriesFold(
             initial_train_size = len(series_dict_nans_train['id_1000']),
             steps              = 24,
             refit              = False,
             fixed_train_size   = True,
             gap                = 0
         )
    
    metrics, predictions = backtesting_forecaster_multiseries(
        forecaster        = forecaster,
        series            = series_dict_nans,
        exog              = exog_dict_nans,
        cv                = cv,
        metric            = ['mean_absolute_error', 'mean_absolute_scaled_error'],
        n_jobs            = 'auto',
        verbose           = True,
        show_progress     = True,
        suppress_warnings = True
    )

    expected_metrics = pd.DataFrame(
        {
            "levels": {
                0: "id_1000",
                1: "id_1001",
                2: "id_1002",
                3: "id_1003",
                4: "id_1004",
                5: "average",
                6: "weighted_average",
                7: "pooling",
            },
            "mean_absolute_error": {
                0: 709.932118979991,
                1: 18124.927301272775,
                2: np.nan,
                3: 6434.862937930988,
                4: 677.5474280183303,
                5: 6486.817446550521,
                6: 8270.334566642234,
                7: 8270.334566642236,
            },
            "mean_absolute_scaled_error": {
                0: 3.1280539383999573,
                1: 47.76861032253606,
                2: np.nan,
                3: 26.555845090877643,
                4: 0.5637637226100717,
                5: 19.504068268605934,
                6: 23.694211370123536,
                7: 23.69421137012354,
            },
        }
    )
    expected_predictions = pd.DataFrame(
        data=np.array([
            [1548.71621914,  3897.51607168,  6148.05420402,  8566.05067444],
            [ 1536.05313173,  5635.69476485,  7726.49471767,  9178.12103644],
            [ 1553.93326121,  6886.39340049,  9808.83531995,  9061.45721677],
            [ 1477.30370685,  8185.08084028, 12024.19439089,  9077.12418461],
            [ 1503.35710688,  9446.39566238, 14498.93483814,  8462.20628033],
            [ 1270.65730287,  9966.339615  , 17062.71265964,  6924.19872059],
            [ 1153.69012476, 11367.60163467,         np.nan,  5961.34534784],
            [ 1768.39356058, 13476.42137718,         np.nan,  7960.28068817],
            [ 1902.92132925, 16618.90352301,         np.nan,  8691.77459165],
            [ 1930.50552359, 18784.85993513,         np.nan,  8759.63500202]]),
        index=pd.date_range('2016-08-01', periods=10, freq='D', unit='ns'),
        columns=['id_1000', 'id_1001', 'id_1003', 'id_1004']
    )
    expected_predictions.insert(1, 'fold', [0] * 10)
    expected_predictions = expected_df_to_long_format(
        expected_predictions, method='backtesting-predict'
    )

    expected_metrics.insert(3, 'n_evaluated', [153, 153, 0, 63, 31, 400, 400, 400])
    pd.testing.assert_frame_equal(metrics, expected_metrics)
    expected_predictions.insert(2, 'step', [
        1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 6, 6, 6, 6, 7, 7,
        7, 7, 8, 8, 8, 8, 9, 9, 9, 9, 10, 10, 10, 10
    ])
    expected_predictions.insert(3, 'y_true', [
        1555.5007934570312, 2844.0, 2618.750099182129, 8768.003021240234,
        1477.7504959106443, 2312.000595092773, 1972.2502937316888, 9399.0,
        1414.2501983642578, 37.000099182128906, 1866.8709907531736, 8851.002014160156,
        1339.7501983642578, 1009.0006942749023, 1693.0003967285156, 8814.0,
        1264.5002975463867, 1739.0004959106443, 1643.130500793457, 8437.0,
        1133.0007934570312, 2754.0, 1625.7508926391602, 6979.001007080078,
        906.7504959106444, 2744.0, np.nan, 4741.0, 1502.7508926391602,
        2111.0000009536743, np.nan, 6516.0, 1503.7505950927734, 1466.9996042251587,
        np.nan, 7385.001007080078, 1485.2506942749023, 1118.0001010894775, np.nan,
        8510.002990722656
    ])
    pd.testing.assert_frame_equal(predictions.head(40), expected_predictions)


def test_output_backtesting_forecaster_multiseries_ForecasterRecursiveMultiSeries_series_and_exog_dict_interval_bootstrapping():
    """
    Test output of backtesting_forecaster_multiseries in ForecasterRecursiveMultiSeries 
    when series and exog are dictionaries, encoding='ordinal', and interval as 5
    bootstrapping iterations (mocked done in Skforecast v0.15.0).
    """
    forecaster = ForecasterRecursiveMultiSeries(
        estimator=LGBMRegressor(
            n_estimators=30, random_state=123, verbose=-1, max_depth=4
        ),
        lags=[1, 7, 14],
        encoding='ordinal',
        dropna_from_series=False,
        transformer_series=None,
        transformer_exog=StandardScaler(),
    )

    cv = TimeSeriesFold(
             initial_train_size = len(series_dict_nans_train['id_1000']),
             steps              = 24,
             refit              = False
         )
    
    metrics, predictions = backtesting_forecaster_multiseries(
        forecaster              = forecaster,
        series                  = series_dict_nans,
        exog                    = exog_dict_nans,
        cv                      = cv,
        metric                  = ['mean_absolute_error', 'mean_absolute_scaled_error'],
        interval                = "bootstrapping",
        interval_method         = "bootstrapping",
        n_boot                  = 5,
        use_in_sample_residuals = True,
        use_binned_residuals    = False,
        n_jobs                  = 'auto',
        verbose                 = False,
        show_progress           = True,
        suppress_warnings       = True
    )

    expected_metrics = pd.DataFrame(
        {
            "levels": {
                0: "id_1000",
                1: "id_1001",
                2: "id_1002",
                3: "id_1003",
                4: "id_1004",
                5: "average",
                6: "weighted_average",
                7: "pooling",
            },
            "mean_absolute_error": {
                0: 177.94640447766702,
                1: 1451.3480109896332,
                2: np.nan,
                3: 277.78113362955673,
                4: 993.6769068120083,
                5: 725.1881139772163,
                6: 724.9604804988818,
                7: 724.960480498882,
            },
            "mean_absolute_scaled_error": {
                0: 0.776892896759616,
                1: 3.9755045416149426,
                2: np.nan,
                3: 1.1527267335756342,
                4: 0.8266384360851871,
                5: 1.682940652008845,
                6: 2.026284744067144,
                7: 2.0262847440671434,
            },
        }
    )
    expected_predictions = pd.DataFrame(
        {
            "level": [
                "id_1000",
                "id_1001",
                "id_1003",
                "id_1004",
                "id_1000",
                "id_1001",
                "id_1003",
                "id_1004",
                "id_1000",
                "id_1001",
            ],
            "fold": [
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0
            ],
            "pred": [
                1559.6918278739745,
                2934.363291873329,
                3392.6095502790795,
                7097.054479229451,
                1572.8044765344362,
                3503.7475024125847,
                3118.0493908325134,
                8301.53364484904,
                1537.6749468304602,
                3354.2752034001587,
            ],
            "pred_boot_0": [
                1244.2487779414616,
                3249.3099580454227,
                3026.660773746065,
                7283.009034196002,
                1379.325669602402,
                2700.01667124113,
                3034.5049394996236,
                8133.9504544000665,
                1645.746552367544,
                2161.096995835602,
            ],
            "pred_boot_1": [
                1465.818251789675,
                1749.4308557013514,
                3209.353725050357,
                7596.364313849582,
                1549.9990717200433,
                2456.5235020742034,
                2727.686547196392,
                7934.2179814613755,
                1482.0354924313588,
                2118.013348030759,
            ],
            "pred_boot_2": [
                1426.9105599999878,
                2154.9574614057674,
                3300.752739211812,
                8581.874365472368,
                1472.404037564884,
                2138.1376247083017,
                2965.978799872021,
                9417.261118654871,
                1504.0231525311342,
                1838.1870081278496,
            ],
            "pred_boot_3": [
                1694.8630142768532,
                2630.418618988223,
                3433.808066331928,
                8810.79839032039,
                1704.69978628218,
                3090.1184264796143,
                3208.1917726246043,
                7948.341186101785,
                1460.1402826616131,
                2169.342767228181,
            ],
            "pred_boot_4": [
                1366.5475543161697,
                2562.3887885124836,
                3316.595598427939,
                7283.009034196002,
                1487.411991726873,
                2138.1376247083017,
                3225.084699103416,
                7880.217194939906,
                1504.0231525311342,
                2150.5287792591175,
            ],
        },
        index=pd.DatetimeIndex(
            [
                "2016-08-01",
                "2016-08-01",
                "2016-08-01",
                "2016-08-01",
                "2016-08-02",
                "2016-08-02",
                "2016-08-02",
                "2016-08-02",
                "2016-08-03",
                "2016-08-03",
            ],
            dtype="datetime64[ns]",
            freq=None,
        ),
        columns=['level', 'fold', 'pred', 'pred_boot_0', 'pred_boot_1', 
                 'pred_boot_2', 'pred_boot_3', 'pred_boot_4'],
    )

    expected_metrics.insert(3, 'n_evaluated', [153, 153, 0, 80, 31, 417, 417, 417])
    pd.testing.assert_frame_equal(metrics, expected_metrics)
    expected_predictions.insert(2, 'step', [1, 1, 1, 1, 2, 2, 2, 2, 3, 3])
    expected_predictions.insert(3, 'y_true', [
        1555.5007934570312, 2844.0, 2618.750099182129, 8768.003021240234,
        1477.7504959106443, 2312.000595092773, 1972.2502937316888, 9399.0,
        1414.2501983642578, 37.000099182128906
    ])
    pd.testing.assert_frame_equal(predictions.head(10), expected_predictions)


def test_output_backtesting_forecaster_multiseries_ForecasterRecursiveMultiSeries_series_and_exog_dict_interval_quantiles():
    """
    Test output of backtesting_forecaster_multiseries in ForecasterRecursiveMultiSeries 
    when series and exog are dictionaries, encoding='ordinal', and interval as quantiles.
    (mocked done in Skforecast v0.15.0).
    """
    forecaster = ForecasterRecursiveMultiSeries(
        estimator=LGBMRegressor(
            n_estimators=30, random_state=123, verbose=-1, max_depth=4
        ),
        lags=[1, 7, 14],
        encoding='ordinal',
        dropna_from_series=False,
        transformer_series=None,
        transformer_exog=StandardScaler(),
    )

    cv = TimeSeriesFold(
             initial_train_size = len(series_dict_nans_train['id_1000']),
             steps              = 24,
             refit              = False
         )
    
    metrics, predictions = backtesting_forecaster_multiseries(
        forecaster              = forecaster,
        series                  = series_dict_nans,
        exog                    = exog_dict_nans,
        cv                      = cv,
        metric                  = ['mean_absolute_error', 'mean_absolute_scaled_error'],
        interval                = [0.1, 0.5, 0.9],
        interval_method         = "bootstrapping",
        n_boot                  = 25,
        use_in_sample_residuals = True,
        use_binned_residuals    = False,
        n_jobs                  = 'auto',
        verbose                 = False,
        show_progress           = True,
        suppress_warnings       = True
    )

    expected_metrics = pd.DataFrame(
        {
            "levels": {
                0: "id_1000",
                1: "id_1001",
                2: "id_1002",
                3: "id_1003",
                4: "id_1004",
                5: "average",
                6: "weighted_average",
                7: "pooling",
            },
            "mean_absolute_error": {
                0: 177.94640447766702,
                1: 1451.3480109896332,
                2: np.nan,
                3: 277.78113362955673,
                4: 993.6769068120083,
                5: 725.1881139772163,
                6: 724.9604804988818,
                7: 724.960480498882,
            },
            "mean_absolute_scaled_error": {
                0: 0.776892896759616,
                1: 3.9755045416149426,
                2: np.nan,
                3: 1.1527267335756342,
                4: 0.8266384360851871,
                5: 1.682940652008845,
                6: 2.026284744067144,
                7: 2.0262847440671434,
            },
        }
    )
    expected_metrics["coverage"] = [
        0.5228758169934641, 0.19607843137254902, np.nan,
        0.75, 0.5806451612903226, 0.5123998524140839,
        0.45083932853717024, 0.45083932853717024,
    ]
    expected_metrics["interval_width"] = [
        282.7962665860667, 1302.6992038367125, np.nan,
        742.9224908390433, 2133.858039833906, 1115.569000273932,
        882.8877829176492, 882.8877829176492,
    ]
    expected_predictions = pd.DataFrame(
        {
            "level": [
                "id_1000",
                "id_1001",
                "id_1003",
                "id_1004",
                "id_1000",
                "id_1001",
                "id_1003",
                "id_1004",
                "id_1000",
                "id_1001",
            ],
            "fold": [
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0
            ],
            "pred": [
                1559.6918278739745,
                2934.363291873329,
                3392.6095502790795,
                7097.054479229451,
                1572.8044765344362,
                3503.7475024125847,
                3118.0493908325134,
                8301.53364484904,
                1537.6749468304602,
                3354.2752034001587,
            ],
            "q_0.1": [
                1254.3937600463285,
                2250.0470173812155,
                2985.320707618097,
                5354.055089308734,
                1403.5717169677177,
                1951.5020122145777,
                2632.727668573485,
                6939.072959904811,
                1366.3621900495914,
                1932.690821216753,
            ],
            "q_0.5": [
                1467.3747504982232,
                2677.246109137839,
                3329.152734925742,
                6929.471288780478,
                1484.163094840302,
                2700.01667124113,
                2959.318453557907,
                7973.74849672378,
                1456.154435701382,
                2669.958928908045,
            ],
            "q_0.9": [
                1662.1929830180393,
                3379.480213187932,
                3507.050519419739,
                7765.275126610016,
                1554.52561973504,
                3358.054988829244,
                3257.4005331397716,
                8875.197956517535,
                1544.7755982424908,
                3799.3921247147614,
            ],
        },
        index=pd.DatetimeIndex(
            [
                "2016-08-01",
                "2016-08-01",
                "2016-08-01",
                "2016-08-01",
                "2016-08-02",
                "2016-08-02",
                "2016-08-02",
                "2016-08-02",
                "2016-08-03",
                "2016-08-03",
            ],
            dtype="datetime64[ns]",
            freq=None,
        )
    )

    expected_metrics.insert(5, 'n_evaluated', [153, 153, 0, 80, 31, 417, 417, 417])
    pd.testing.assert_frame_equal(metrics, expected_metrics)
    expected_predictions.insert(2, 'step', [1, 1, 1, 1, 2, 2, 2, 2, 3, 3])
    expected_predictions.insert(3, 'y_true', [
        1555.5007934570312, 2844.0, 2618.750099182129, 8768.003021240234,
        1477.7504959106443, 2312.000595092773, 1972.2502937316888, 9399.0,
        1414.2501983642578, 37.000099182128906
    ])
    pd.testing.assert_frame_equal(predictions.head(10), expected_predictions)


def test_output_backtesting_forecaster_multiseries_ForecasterRecursiveMultiSeries_series_and_exog_dict_interval_distribution():
    """
    Test output of backtesting_forecaster_multiseries in ForecasterRecursiveMultiSeries 
    when series and exog are dictionaries, encoding='ordinal', and interval as a
    scipy.stats norm distribution. (mocked done in Skforecast v0.15.0).
    """
    forecaster = ForecasterRecursiveMultiSeries(
        estimator=LGBMRegressor(
            n_estimators=30, random_state=123, verbose=-1, max_depth=4
        ),
        lags=[1, 7, 14],
        encoding='ordinal',
        dropna_from_series=False,
        transformer_series=None,
        transformer_exog=StandardScaler(),
    )

    cv = TimeSeriesFold(
             initial_train_size = len(series_dict_nans_train['id_1000']),
             steps              = 24,
             refit              = False
         )
    
    metrics, predictions = backtesting_forecaster_multiseries(
        forecaster              = forecaster,
        series                  = series_dict_nans,
        exog                    = exog_dict_nans,
        cv                      = cv,
        metric                  = ['mean_absolute_error', 'mean_absolute_scaled_error'],
        interval                = norm,
        interval_method         = "bootstrapping",
        n_boot                  = 25,
        use_in_sample_residuals = True,
        use_binned_residuals    = False,
        n_jobs                  = 'auto',
        verbose                 = False,
        show_progress           = True,
        suppress_warnings       = True
    )

    expected_metrics = pd.DataFrame(
        {
            "levels": {
                0: "id_1000",
                1: "id_1001",
                2: "id_1002",
                3: "id_1003",
                4: "id_1004",
                5: "average",
                6: "weighted_average",
                7: "pooling",
            },
            "mean_absolute_error": {
                0: 177.94640447766702,
                1: 1451.3480109896332,
                2: np.nan,
                3: 277.78113362955673,
                4: 993.6769068120083,
                5: 725.1881139772163,
                6: 724.9604804988818,
                7: 724.960480498882,
            },
            "mean_absolute_scaled_error": {
                0: 0.776892896759616,
                1: 3.9755045416149426,
                2: np.nan,
                3: 1.1527267335756342,
                4: 0.8266384360851871,
                5: 1.682940652008845,
                6: 2.026284744067144,
                7: 2.0262847440671434,
            },
        }
    )
    expected_predictions = pd.DataFrame(
        {
            "level": [
                "id_1000",
                "id_1001",
                "id_1003",
                "id_1004",
                "id_1000",
                "id_1001",
                "id_1003",
                "id_1004",
                "id_1000",
                "id_1001",
            ],
            "fold": [
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0
            ],
            "pred": [
                1559.6918278739745,
                2934.363291873329,
                3392.6095502790795,
                7097.054479229451,
                1572.8044765344362,
                3503.7475024125847,
                3118.0493908325134,
                8301.53364484904,
                1537.6749468304602,
                3354.2752034001587,
            ],
            "loc": [
                1446.9358198599687,
                2738.992298449951,
                3285.495122563763,
                6901.155995994967,
                1481.355117305214,
                2676.9190965330286,
                2945.420322544557,
                8004.388241447931,
                1453.751765541335,
                2732.5658183877763,
            ],
            "scale": [
                171.66343357536252,
                476.1301874517562,
                254.33164031416072,
                930.8659121040267,
                75.0170147519068,
                595.8040735431155,
                434.0324080210821,
                905.0370379547618,
                84.72947549974545,
                678.2575115584594,
            ],
        },
        index=pd.DatetimeIndex(
            [
                "2016-08-01",
                "2016-08-01",
                "2016-08-01",
                "2016-08-01",
                "2016-08-02",
                "2016-08-02",
                "2016-08-02",
                "2016-08-02",
                "2016-08-03",
                "2016-08-03",
            ],
            dtype="datetime64[ns]",
            freq=None,
        )
    )

    expected_metrics.insert(3, 'n_evaluated', [153, 153, 0, 80, 31, 417, 417, 417])
    pd.testing.assert_frame_equal(metrics, expected_metrics)
    expected_predictions.insert(2, 'step', [1, 1, 1, 1, 2, 2, 2, 2, 3, 3])
    expected_predictions.insert(3, 'y_true', [
        1555.5007934570312, 2844.0, 2618.750099182129, 8768.003021240234,
        1477.7504959106443, 2312.000595092773, 1972.2502937316888, 9399.0,
        1414.2501983642578, 37.000099182128906
    ])
    pd.testing.assert_frame_equal(predictions.head(10), expected_predictions)


@pytest.mark.parametrize("interval", 
                         [0.90, (0.05, 0.95)], 
                         ids = lambda value: f'interval: {value}')
def test_output_backtesting_forecaster_multiseries_ForecasterRecursiveMultiSeries_series_and_exog_dict_interval_conformal(interval):
    """
    Test output of backtesting_forecaster_multiseries in ForecasterRecursiveMultiSeries 
    when series and exog are dictionaries, encoding='ordinal', and interval as 
    conformal with binned residuals (mocked done in Skforecast v0.15.0).
    """
    forecaster = ForecasterRecursiveMultiSeries(
        estimator=LGBMRegressor(
            n_estimators=30, random_state=123, verbose=-1, max_depth=4
        ),
        lags=[1, 7, 14],
        encoding='ordinal',
        dropna_from_series=False,
        transformer_series=None,
        transformer_exog=StandardScaler(),
    )

    cv = TimeSeriesFold(
             initial_train_size = len(series_dict_nans_train['id_1000']),
             steps              = 24,
             refit              = False
         )

    metrics, predictions = backtesting_forecaster_multiseries(
        forecaster              = forecaster,
        series                  = series_dict_nans,
        exog                    = exog_dict_nans,
        cv                      = cv,
        metric                  = ['mean_absolute_error', 'mean_absolute_scaled_error'],
        interval                = interval,
        interval_method         = "conformal",
        use_in_sample_residuals = True,
        use_binned_residuals    = True,
        n_jobs                  = 'auto',
        verbose                 = False,
        show_progress           = True,
        suppress_warnings       = True
    )

    expected_metrics = pd.DataFrame(
        {
            "levels": {
                0: "id_1000",
                1: "id_1001",
                2: "id_1002",
                3: "id_1003",
                4: "id_1004",
                5: "average",
                6: "weighted_average",
                7: "pooling",
            },
            "mean_absolute_error": {
                0: 177.94640447766702,
                1: 1451.3480109896332,
                2: np.nan,
                3: 277.78113362955673,
                4: 993.6769068120083,
                5: 725.1881139772163,
                6: 724.9604804988818,
                7: 724.960480498882,
            },
            "mean_absolute_scaled_error": {
                0: 0.776892896759616,
                1: 3.9755045416149426,
                2: np.nan,
                3: 1.1527267335756342,
                4: 0.8266384360851871,
                5: 1.682940652008845,
                6: 2.026284744067144,
                7: 2.0262847440671434,
            },
        }
    )
    expected_metrics["coverage"] = [
        0.5620915032679739, 0.16339869281045752, np.nan,
        0.725, 0.6774193548387096, 0.5319773877292853,
        0.4556354916067146, 0.4556354916067146,
    ]
    expected_metrics["interval_width"] = [
        364.18711940646875, 1538.77459256165, np.nan,
        839.5203370819634, 2616.1515178238615, 1339.658391718486,
        1053.7541149885346, 1053.7541149885346,
    ]
    expected_predictions = pd.DataFrame(
        {
            "level": [
                "id_1000",
                "id_1001",
                "id_1003",
                "id_1004",
                "id_1000",
                "id_1001",
                "id_1003",
                "id_1004",
                "id_1000",
                "id_1001",
            ],
            "fold": [
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0
            ],
            "pred": [
                1559.6918278739745,
                2934.363291873329,
                3392.6095502790795,
                7097.054479229451,
                1572.8044765344362,
                3503.7475024125847,
                3118.0493908325134,
                8301.53364484904,
                1537.6749468304602,
                3354.2752034001587,
            ],
            "lower_bound": [
                1336.857463880777,
                2569.1917715600575,
                2556.6487812039504,
                5093.465893848657,
                1349.9701125412387,
                3138.575982099313,
                2282.0886217573843,
                7895.559245312443,
                1314.8405828372627,
                2989.103683086887,
            ],
            "upper_bound": [
                1782.526191867172,
                3299.534812186601,
                4228.570319354209,
                9100.643064610245,
                1795.6388405276336,
                3868.9190227258564,
                3954.0101599076424,
                8707.508044385637,
                1760.5093108236576,
                3719.4467237134304,
            ],
        },
        index=pd.DatetimeIndex(
            [
                "2016-08-01",
                "2016-08-01",
                "2016-08-01",
                "2016-08-01",
                "2016-08-02",
                "2016-08-02",
                "2016-08-02",
                "2016-08-02",
                "2016-08-03",
                "2016-08-03",
            ],
            dtype="datetime64[ns]",
            freq=None,
        )
    )

    expected_metrics.insert(5, 'n_evaluated', [153, 153, 0, 80, 31, 417, 417, 417])
    pd.testing.assert_frame_equal(metrics, expected_metrics)
    expected_predictions.insert(2, 'step', [1, 1, 1, 1, 2, 2, 2, 2, 3, 3])
    expected_predictions.insert(3, 'y_true', [
        1555.5007934570312, 2844.0, 2618.750099182129, 8768.003021240234,
        1477.7504959106443, 2312.000595092773, 1972.2502937316888, 9399.0,
        1414.2501983642578, 37.000099182128906
    ])
    pd.testing.assert_frame_equal(predictions.head(10), expected_predictions)


@pytest.mark.parametrize(
    "interval_method",
    ["conformal", "bootstrapping"],
    ids=lambda x: f"interval_method: {x}"
)
def test_backtesting_forecaster_multiseries_output_when_interval_is_numpy_float32(
    interval_method
):
    """
    Test backtesting_forecaster_multiseries with `interval` as a numpy float32
    gives the same metrics and predictions as the equivalent Python float.
    """
    cv = TimeSeriesFold(steps=4, initial_train_size=38)
    kwargs = {
        "series": series_wide_range,
        "cv": cv,
        "metric": "mean_absolute_error",
        "interval_method": interval_method,
        "n_boot": 50,
        "random_state": 123,
        "show_progress": False,
    }
    interval = np.float32(0.8)
    metrics, backtest_predictions = backtesting_forecaster_multiseries(
        forecaster=ForecasterRecursiveMultiSeries(estimator=Ridge(), lags=3),
        interval=interval,
        **kwargs
    )
    expected_metrics, expected_predictions = backtesting_forecaster_multiseries(
        forecaster=ForecasterRecursiveMultiSeries(estimator=Ridge(), lags=3),
        interval=float(interval),
        **kwargs
    )

    pd.testing.assert_frame_equal(metrics, expected_metrics)
    pd.testing.assert_frame_equal(backtest_predictions, expected_predictions)
    assert list(backtest_predictions.columns[-2:]) == ["lower_bound", "upper_bound"]


# ******************************************************************************
# * Out sample residuals                                                       *
# ******************************************************************************

def test_output_backtesting_forecaster_multiseries_ForecasterRecursiveMultiSeries_out_sample_residuals_not_binned_with_mocked():
    """
    Test output of backtesting_forecaster_multiseries in ForecasterRecursiveMultiSeries
    with refit, out of sample residuals and use_binned_residuals=False.
    Out sample residuals are set using set_out_sample_residuals method.
    """
    forecaster = ForecasterRecursiveMultiSeries(
        estimator=Ridge(random_state=123), lags=2, transformer_series=None,
        encoding='onehot', binner_kwargs={'n_bins': 10}
    )
    forecaster.fit(series=series_dict_range)

    rng = np.random.default_rng(42)
    n_residuals = 50
    y_pred_dict = {}
    y_true_dict = {}
    for level in ['l1', 'l2']:
        y_pred_level = rng.uniform(0.2, 0.8, size=n_residuals)
        residuals = rng.uniform(-0.3, 0.5, size=n_residuals)
        y_true_level = y_pred_level + residuals
        y_pred_dict[level] = y_pred_level
        y_true_dict[level] = y_true_level
    forecaster.set_out_sample_residuals(
        y_true=y_true_dict, y_pred=y_pred_dict
    )

    cv = TimeSeriesFold(
            initial_train_size = len(series_dict_range['l1']) - 12,
            steps              = 4,
            refit              = True,
        )

    metrics_levels, backtest_predictions = backtesting_forecaster_multiseries(
                                               forecaster              = forecaster,
                                               series                  = series_dict_range,
                                               cv                      = cv,
                                               levels                  = 'l1',
                                               metric                  = 'mean_absolute_error',
                                               add_aggregated_metric   = False,
                                               interval                = [0.05, 0.95],
                                               interval_method         = 'bootstrapping',
                                               n_boot                  = 500,
                                               random_state            = 123,
                                               use_in_sample_residuals = False,
                                               use_binned_residuals    = False,
                                               n_jobs                  = 1,
                                               verbose                 = False,
                                               show_progress           = False,
                                               suppress_warnings       = True
                                           )

    expected_metric = pd.DataFrame({'levels': ['l1'],
                                    'mean_absolute_error': [0.2126428594686577]})
    expected_metric['coverage'] = [0.6666666666666666]
    expected_metric['interval_width'] = [0.6217525835997278]
    expected_predictions = pd.DataFrame(
                               data = np.array([[0.4978839 , 0.22253806, 0.84910042],
                                                [0.46288427, 0.19593158, 0.81468311],
                                                [0.48433446, 0.21235808, 0.82532489],
                                                [0.48677605, 0.22005107, 0.84833058],
                                                [0.46487551, 0.18953084, 0.81609259],
                                                [0.49811831, 0.24363003, 0.85274362],
                                                [0.49368425, 0.22772781, 0.84426077],
                                                [0.49274964, 0.22870535, 0.86093179],
                                                [0.46698305, 0.19163672, 0.81819988],
                                                [0.47580279, 0.20710006, 0.82748006],
                                                [0.47419019, 0.19750013, 0.81120622],
                                                [0.47409035, 0.20106148, 0.83044522]]),
                               columns = ['l1', 'l1_lower_bound', 'l1_upper_bound'],
                               index = pd.RangeIndex(start=38, stop=50, step=1)
                           )
    expected_predictions.insert(1, 'fold', [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2])
    expected_predictions = expected_df_to_long_format(
        expected_predictions, method='backtesting-interval'
    )

    expected_metric.insert(4, 'n_evaluated', [12])
    pd.testing.assert_frame_equal(expected_metric, metrics_levels)
    expected_predictions.insert(2, 'step', [1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4])
    expected_predictions.insert(3, 'y_true', [
        0.94416002, 0.50183668, 0.62395295, 0.1156184, 0.31728548, 0.41482621,
        0.86630916, 0.25045537, 0.48303426, 0.98555979, 0.51948512, 0.61289453
    ])
    pd.testing.assert_frame_equal(expected_predictions, backtest_predictions)


def test_output_backtesting_forecaster_multiseries_ForecasterRecursiveMultiSeries_out_sample_residuals_binned_with_mocked():
    """
    Test output of backtesting_forecaster_multiseries in ForecasterRecursiveMultiSeries
    with refit, out of sample residuals and use_binned_residuals=True.
    Out sample residuals are set using set_out_sample_residuals method. The
    binners of the user's forecaster are used in every fold, not the ones
    refitted in each fold.
    """
    forecaster = ForecasterRecursiveMultiSeries(
        estimator=Ridge(random_state=123), lags=2, transformer_series=None,
        encoding='onehot', binner_kwargs={'n_bins': 10}
    )
    forecaster.fit(series=series_dict_range)

    rng = np.random.default_rng(42)
    n_residuals = 50
    y_pred_dict = {}
    y_true_dict = {}
    for level in ['l1', 'l2']:
        y_pred_level = rng.uniform(0.2, 0.8, size=n_residuals)
        residuals = rng.uniform(-0.3, 0.5, size=n_residuals)
        y_true_level = y_pred_level + residuals
        y_pred_dict[level] = y_pred_level
        y_true_dict[level] = y_true_level
    forecaster.set_out_sample_residuals(
        y_true=y_true_dict, y_pred=y_pred_dict
    )

    cv = TimeSeriesFold(
            initial_train_size = len(series_dict_range['l1']) - 12,
            steps              = 4,
            refit              = True,
        )

    metrics_levels, backtest_predictions = backtesting_forecaster_multiseries(
                                               forecaster              = forecaster,
                                               series                  = series_dict_range,
                                               cv                      = cv,
                                               levels                  = 'l1',
                                               metric                  = 'mean_absolute_error',
                                               add_aggregated_metric   = False,
                                               interval                = [0.05, 0.95],
                                               interval_method         = 'bootstrapping',
                                               n_boot                  = 500,
                                               random_state            = 123,
                                               use_in_sample_residuals = False,
                                               use_binned_residuals    = True,
                                               n_jobs                  = 1,
                                               verbose                 = False,
                                               show_progress           = False,
                                               suppress_warnings       = True
                                           )

    expected_metric = pd.DataFrame({'levels': ['l1'],
                                    'mean_absolute_error': [0.2126428594686577]})
    expected_metric['coverage'] = [0.6666666666666666]
    expected_metric['interval_width'] = [0.6352843778179694]
    expected_predictions = pd.DataFrame(
                               data = np.array([[0.4978839 , 0.22253817, 0.84910021],
                                                [0.46288427, 0.18267593, 0.82100705],
                                                [0.48433446, 0.20117412, 0.8265987 ],
                                                [0.48677605, 0.22316781, 0.83456277],
                                                [0.46487634, 0.17076616, 0.81609265],
                                                [0.49811788, 0.25448608, 0.84181162],
                                                [0.49368404, 0.24458349, 0.84168662],
                                                [0.49275019, 0.2232682 , 0.83401313],
                                                [0.4669832 , 0.17287302, 0.81819951],
                                                [0.47580305, 0.19063986, 0.8296743 ],
                                                [0.47419026, 0.18891891, 0.83504697],
                                                [0.47409002, 0.18824333, 0.93895408]]),
                               columns = ['l1', 'l1_lower_bound', 'l1_upper_bound'],
                               index = pd.RangeIndex(start=38, stop=50, step=1)
                           )
    expected_predictions.insert(1, 'fold', [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2])
    expected_predictions = expected_df_to_long_format(
        expected_predictions, method='backtesting-interval'
    )

    expected_metric.insert(4, 'n_evaluated', [12])
    pd.testing.assert_frame_equal(expected_metric, metrics_levels)
    expected_predictions.insert(2, 'step', [1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4])
    expected_predictions.insert(3, 'y_true', [
        0.94416002, 0.50183668, 0.62395295, 0.1156184, 0.31728548, 0.41482621,
        0.86630916, 0.25045537, 0.48303426, 0.98555979, 0.51948512, 0.61289453
    ])
    pd.testing.assert_frame_equal(expected_predictions, backtest_predictions)


@pytest.mark.parametrize(
    "forecaster_kwargs, levels, interval_method, expected",
    [
        (
            {'encoding': 'ordinal'},
            ['l1', 'l2'],
            'bootstrapping',
            np.array([[ 1.39991083, -2.75283484,  5.77812476],
                      [10.50835539,  5.80670309, 14.97384604],
                      [ 1.2698104 , -1.92277235,  5.75171751],
                      [10.45318453,  5.93122119, 14.99479959],
                      [ 1.23030339, -2.10627481,  5.49099801],
                      [10.43278123,  5.69956089, 14.68639987],
                      [ 1.14685671, -2.37849557,  5.77643112],
                      [10.3785417 ,  5.77721346, 15.12596747],
                      [ 1.16460992, -2.69624424,  5.65290742],
                      [10.3879568 ,  5.71974032, 15.0123012 ],
                      [-5.01167583, -9.65004872, -0.80110385],
                      [11.10512465,  6.46355217, 15.73723689],
                      [-0.95424011, -5.67839599,  3.52130683],
                      [10.30651377,  5.60725699, 14.82958679],
                      [-3.22109126, -7.87339028,  1.36374853],
                      [10.39000529,  5.74180574, 15.06078993],
                      [ 3.61793128, -0.71384735,  8.45703606],
                      [10.02867385,  5.21462987, 14.42940349],
                      [ 2.35031514, -2.13092211,  6.74927293],
                      [10.16726273,  5.57565778, 14.37575579],
                      [ 4.90816745,  0.75542178,  9.28638138],
                      [10.54206157,  5.84040927, 15.00755222],
                      [ 0.26568271, -4.43586661,  4.90419346],
                      [10.12314398,  5.53665352, 14.39748719],
                      [ 3.31050338, -1.0302293 ,  7.93180301],
                      [10.24821526,  5.65630197, 14.76966816],
                      [ 2.39677378, -1.79452814,  7.09497764],
                      [10.15189305,  5.45566899, 14.97561399],
                      [ 3.011216  , -1.40162977,  7.33861607],
                      [10.19948514,  5.65232657, 14.64866946],
                      [ 3.0671824 , -1.08556327,  7.44539633],
                      [ 9.888003  ,  5.1863507 , 14.60099689],
                      [ 2.7569238 , -1.91706566,  6.89716438],
                      [ 9.79955855,  5.07749201, 14.23742006],
                      [ 2.84756052, -1.50713263,  7.40617294],
                      [ 9.93596046,  5.21414554, 14.37848961],
                      [ 2.95431105, -1.47603553,  7.67698726],
                      [ 9.93720204,  5.21897254, 14.56844982],
                      [ 2.93293176, -1.60935948,  7.24110174],
                      [ 9.93619607,  5.15801345, 14.64257754]])
        ),
        (
            {'encoding': 'ordinal'},
            ['l1', 'l2'],
            'conformal',
            np.array([[ 1.39991083, -3.02982886,  5.82965051],
                      [10.50835539,  5.87788071, 15.13883007],
                      [ 1.2698104 , -1.1908422 ,  3.730463  ],
                      [10.45318453,  5.82270985, 15.08365921],
                      [ 1.23030339, -1.23034921,  3.69095599],
                      [10.43278123,  5.80230655, 15.06325591],
                      [ 1.14685671, -1.31379589,  3.60750931],
                      [10.3785417 ,  5.74806702, 15.00901638],
                      [ 1.16460992, -1.29604268,  3.62526252],
                      [10.3879568 ,  5.75748212, 15.01843148],
                      [-5.01167583, -9.59128924, -0.43206241],
                      [11.10512465,  6.47464997, 15.73559933],
                      [-0.95424011, -5.53385352,  3.6253733 ],
                      [10.30651377,  5.67603909, 14.93698845],
                      [-3.22109126, -7.80070467,  1.35852215],
                      [10.39000529,  5.75953061, 15.02047997],
                      [ 3.61793128, -0.8118084 ,  8.04767097],
                      [10.02867385,  5.39819917, 14.65914853],
                      [ 2.35031514, -2.07942455,  6.78005482],
                      [10.16726273,  5.53678805, 14.7977374 ],
                      [ 4.90816745,  0.47842776,  9.33790713],
                      [10.54206157,  5.91158689, 15.17253625],
                      [ 0.26568271, -4.3139307 ,  4.84529613],
                      [10.12314398,  5.4926693 , 14.75361866],
                      [ 3.31050338, -1.1192363 ,  7.74024306],
                      [10.24821526,  5.61774058, 14.87868994],
                      [ 2.39677378, -2.0329659 ,  6.82651347],
                      [10.15189305,  5.52141837, 14.78236773],
                      [ 3.011216  , -1.41852368,  7.44095569],
                      [10.19948514,  5.56901046, 14.82995982],
                      [ 3.0671824 , -1.36255728,  7.49692208],
                      [ 9.888003  ,  5.25752832, 14.51847768],
                      [ 2.7569238 , -1.67281588,  7.18666349],
                      [ 9.79955855,  5.16908388, 14.43003323],
                      [ 2.84756052, -1.58217916,  7.27730021],
                      [ 9.93596046,  5.30548579, 14.56643514],
                      [ 2.95431105, -1.47542863,  7.38405073],
                      [ 9.93720204,  5.30672737, 14.56767672],
                      [ 2.93293176, -1.49680792,  7.36267144],
                      [ 9.93619607,  5.30572139, 14.56667075]])
        ),
        (
            {'level': 'l1', 'steps': 5},
            ['l1'],
            'bootstrapping',
            np.array([[  1.49626187,  -3.29225797,   6.21452613],
                      [  1.17606891,   1.53041681,   1.53041681],
                      [  1.33022544,   1.68457333,   1.68457333],
                      [  0.9740685 ,  -2.27951679,  -2.21094741],
                      [  1.12862098,  -2.12496431,  -2.05639493],
                      [ -3.61822034,  -8.4398525 ,   0.37193387],
                      [ -6.33230882, -10.98492717,  -2.01994647],
                      [ -5.24441814,  -9.64022853,  -0.93205578],
                      [ -2.6899293 ,  -7.51156146,   1.62243306],
                      [ -7.95135271, -12.28576414,  -3.70326842],
                      [ -0.65904162,  -5.48067378,   3.33111259],
                      [  0.71520709,  -3.29366149,   1.74627866],
                      [ -2.64562399,  -7.04143438,   1.66673837],
                      [  0.65497585,  -0.15894114,   5.45068266],
                      [  5.28981541,   1.24077289,   9.65121528],
                      [  5.48886391,   1.00848257,   9.81166531],
                      [  3.87992105,  -0.58625962,   8.08962578],
                      [  5.44813403,   1.29306622,   9.63703772],
                      [  0.67509883,  -3.33376975,   1.70617041],
                      [  7.06639013,   3.01734761,  11.42779   ]])
        ),
        (
            {'level': 'l1', 'steps': 5},
            ['l1'],
            'conformal',
            np.array([[  1.49626187,  -3.23605351,   6.22857724],
                      [  1.17606891,   0.82172101,   1.53041681],
                      [  1.33022544,   0.97587754,   1.68457333],
                      [  0.9740685 ,  -2.27265986,   4.22079685],
                      [  1.12862098,  -2.11810737,   4.37534933],
                      [ -3.61822034,  -7.94822195,   0.71178128],
                      [ -6.33230882, -10.66231044,  -2.00230721],
                      [ -5.24441814,  -9.57441975,  -0.91441652],
                      [ -2.6899293 ,  -7.01993091,   1.64007232],
                      [ -7.95135271, -12.28135432,  -3.62135109],
                      [ -0.65904162,  -4.98904323,   3.67096   ],
                      [  0.71520709,  -2.99588179,   4.42629597],
                      [ -2.64562399,  -6.9756256 ,   1.68437763],
                      [  0.65497585,  -2.83167873,   4.14163044],
                      [  5.28981541,   1.08473314,   9.49489768],
                      [  5.48886391,   1.28378163,   9.69394618],
                      [  3.87992105,  -0.32516122,   8.08500332],
                      [  5.44813403,   1.24305176,   9.6532163 ],
                      [  0.67509883,  -3.03599005,   4.38618772],
                      [  7.06639013,   2.86130786,  11.2714724 ]])
        ),
    ],
    ids=[
        'ForecasterRecursiveMultiSeries_bootstrapping',
        'ForecasterRecursiveMultiSeries_conformal',
        'ForecasterDirectMultiVariate_bootstrapping',
        'ForecasterDirectMultiVariate_conformal'
    ]
)
def test_output_backtesting_forecaster_multiseries_out_sample_residuals_binned_uses_user_binner_when_refit(
    forecaster_kwargs, levels, interval_method, expected
):
    """
    Test output of backtesting_forecaster_multiseries with refit=True,
    use_in_sample_residuals=False and use_binned_residuals=True when the binners
    refitted in each fold learn a different number of bins than the binners of
    the user's forecaster. Series 'l1' is intermittent, so its binner learns
    fewer than the 10 requested bins and the binners of the folds learn a
    different number. The out-of-sample residuals of each bin must be used with
    the binner that created them, so the predictions are the same as fitting the
    forecaster on each fold and restoring the binners and residuals of the user's
    forecaster before predicting. The user's forecaster must not be modified.
    """
    forecaster_class = (
        ForecasterDirectMultiVariate if 'level' in forecaster_kwargs
        else ForecasterRecursiveMultiSeries
    )
    forecaster = forecaster_class(
        estimator=LinearRegression(), lags=3, transformer_series=None,
        binner_kwargs={'n_bins': 10}, **forecaster_kwargs
    )
    forecaster.fit(series=series_wide_dt_intermittent.iloc[:40], suppress_warnings=True)
    n_bins_user = {level: binner.n_bins_ for level, binner in forecaster.binner.items()}

    rng = np.random.default_rng(42)
    y_pred_residuals = {level: rng.uniform(-5, 10, size=200) for level in levels}
    y_true_residuals = {
        level: y_pred_residuals[level] + rng.uniform(-5, 5, size=200) for level in levels
    }
    forecaster.set_out_sample_residuals(
        y_true=y_true_residuals, y_pred=y_pred_residuals
    )

    cv = TimeSeriesFold(
            steps              = 5,
            initial_train_size = 60,
            refit              = True,
        )
    _, backtest_predictions = backtesting_forecaster_multiseries(
                                  forecaster              = forecaster,
                                  series                  = series_wide_dt_intermittent,
                                  cv                      = cv,
                                  levels                  = levels,
                                  metric                  = 'mean_absolute_error',
                                  add_aggregated_metric   = False,
                                  interval                = [0.05, 0.95],
                                  interval_method         = interval_method,
                                  n_boot                  = 250,
                                  random_state            = 123,
                                  use_in_sample_residuals = False,
                                  use_binned_residuals    = True,
                                  n_jobs                  = 1,
                                  verbose                 = False,
                                  show_progress           = False,
                                  suppress_warnings       = True
                              )

    n_levels = len(levels)
    expected_index = pd.date_range(start='2020-03-01', periods=20, freq='D')
    if n_levels > 1:
        expected_index = expected_index.repeat(n_levels)
    expected_predictions = pd.DataFrame(
        data    = expected,
        columns = ['pred', 'lower_bound', 'upper_bound'],
        index   = expected_index
    )
    expected_predictions.insert(0, 'fold', np.repeat([0, 1, 2, 3], 5 * n_levels))
    expected_predictions.insert(0, 'level', levels * 20)
    expected_predictions.insert(
        2, 'step', np.tile(np.repeat(np.arange(1, 6), n_levels), 4)
    )
    expected_predictions.insert(
        3, 'y_true',
        [series_wide_dt_intermittent.loc[idx, level]
         for idx, level in zip(expected_index, levels * 20)]
    )

    # Same predictions fitting each fold and restoring the user's binners and residuals
    kwargs_levels = {'levels': levels} if forecaster_class is ForecasterRecursiveMultiSeries else {}
    kwargs_predict = {
        'steps': 5, 'n_boot': 250, 'random_state': 123,
        'use_in_sample_residuals': False, 'use_binned_residuals': True,
        'suppress_warnings': True, **kwargs_levels
    }
    manual_predictions = []
    for fold_start in range(0, 20, 5):
        forecaster_fold = forecaster_class(
            estimator=LinearRegression(), lags=3, transformer_series=None,
            binner_kwargs={'n_bins': 10}, **forecaster_kwargs
        )
        forecaster_fold.fit(
            series=series_wide_dt_intermittent.iloc[fold_start:fold_start + 60],
            suppress_warnings=True
        )
        forecaster_fold.binner = forecaster.binner
        forecaster_fold.binner_intervals_ = forecaster.binner_intervals_
        forecaster_fold.out_sample_residuals_ = forecaster.out_sample_residuals_
        forecaster_fold.out_sample_residuals_by_bin_ = forecaster.out_sample_residuals_by_bin_
        if interval_method == 'bootstrapping':
            pred = forecaster_fold.predict_quantiles(quantiles=[0.05, 0.95], **kwargs_predict)
            pred = pred.rename(columns={'q_0.05': 'lower_bound', 'q_0.95': 'upper_bound'})
            pred.insert(
                1, 'pred',
                forecaster_fold.predict(steps=5, suppress_warnings=True, **kwargs_levels)['pred']
            )
        else:
            pred = forecaster_fold.predict_interval(
                method='conformal', interval=[0.05, 0.95], **kwargs_predict
            )
        manual_predictions.append(pred)
    manual_predictions = pd.concat(manual_predictions)

    assert {level: binner.n_bins_ for level, binner in forecaster.binner.items()} == n_bins_user
    pd.testing.assert_frame_equal(expected_predictions, backtest_predictions)
    pd.testing.assert_frame_equal(
        backtest_predictions.drop(columns=['fold', 'step', 'y_true']).reset_index(drop=True),
        manual_predictions.reset_index(drop=True),
        check_names=False
    )


@pytest.mark.parametrize(
    "interval_method, expected",
    [
        (
            'bootstrapping',
            np.array([[  1.49626187,  -2.59361718,   5.74468056],
                      [  1.17606891,  -3.07763789,   5.49825969],
                      [  1.33022544,  -3.00418599,   5.59360788],
                      [  0.9740685 ,  -3.03480009,   5.33546836],
                      [  1.12862098,  -3.32849905,   5.48989561],
                      [ -3.61822034,  -7.70809938,   0.63019835],
                      [ -6.33230882, -10.58601563,  -2.01011805],
                      [ -5.24441814,  -9.57882957,  -0.9810357 ],
                      [ -2.6899293 ,  -6.69879788,   1.67147057],
                      [ -7.95135271, -12.40847274,  -3.59007808],
                      [ -0.65904162,  -4.74892066,   3.58937707],
                      [  0.71520709,  -3.53849971,   5.03739787],
                      [ -2.64562399,  -6.98003542,   1.61775845],
                      [  0.65497585,  -3.35389273,   5.01637572],
                      [  5.28981541,   0.83269538,   9.65109005],
                      [  5.48886391,   1.39898486,   9.7372826 ],
                      [  3.87992105,  -0.37378575,   8.20211183],
                      [  5.44813403,   1.1137226 ,   9.71151647],
                      [  0.67509883,  -3.33376975,   5.0364987 ],
                      [  7.06639013,   2.6092701 ,  11.42766476]])
        ),
        (
            'conformal',
            np.array([[  1.49626187,  -2.86502529,   5.85754902],
                      [  1.17606891,  -3.18521825,   5.53735607],
                      [  1.33022544,  -3.03106172,   5.69151259],
                      [  0.9740685 ,  -3.38721866,   5.33535565],
                      [  1.12862098,  -3.23266618,   5.48990814],
                      [ -3.61822034,  -7.97950749,   0.74306682],
                      [ -6.33230882, -10.69359598,  -1.97102167],
                      [ -5.24441814,  -9.6057053 ,  -0.88313098],
                      [ -2.6899293 ,  -7.05121646,   1.67135786],
                      [ -7.95135271, -12.31263987,  -3.59006555],
                      [ -0.65904162,  -5.02032877,   3.70224554],
                      [  0.71520709,  -3.64608007,   5.07649425],
                      [ -2.64562399,  -7.00691114,   1.71566317],
                      [  0.65497585,  -3.7063113 ,   5.01626301],
                      [  5.28981541,   0.92852826,   9.65110257],
                      [  5.48886391,   1.12757675,   9.85015106],
                      [  3.87992105,  -0.48136611,   8.24120821],
                      [  5.44813403,   1.08684687,   9.80942119],
                      [  0.67509883,  -3.68618832,   5.03638599],
                      [  7.06639013,   2.70510297,  11.42767729]])
        ),
    ],
    ids=['bootstrapping', 'conformal']
)
def test_output_backtesting_forecaster_multiseries_ForecasterDirectMultiVariate_out_sample_residuals_not_binned_when_refit(
    interval_method, expected
):
    """
    Test output of backtesting_forecaster_multiseries in ForecasterDirectMultiVariate
    with refit=True, use_in_sample_residuals=False and use_binned_residuals=False.
    ForecasterDirectMultiVariate accesses both `out_sample_residuals_` and
    `out_sample_residuals_by_bin_` when predicting, so both of them must be
    restored after each fit regardless of `use_binned_residuals`. Otherwise, a
    TypeError is raised because one of them is None.
    """
    forecaster = ForecasterDirectMultiVariate(
                     estimator          = LinearRegression(),
                     level              = 'l1',
                     steps              = 5,
                     lags               = 3,
                     transformer_series = None
                 )
    forecaster.fit(series=series_wide_dt_intermittent.iloc[:40], suppress_warnings=True)

    rng = np.random.default_rng(42)
    y_pred_residuals = {'l1': rng.uniform(-5, 10, size=200)}
    y_true_residuals = {'l1': y_pred_residuals['l1'] + rng.uniform(-5, 5, size=200)}
    forecaster.set_out_sample_residuals(
        y_true=y_true_residuals, y_pred=y_pred_residuals
    )

    cv = TimeSeriesFold(
            steps              = 5,
            initial_train_size = 60,
            refit              = True,
        )
    _, backtest_predictions = backtesting_forecaster_multiseries(
                                  forecaster              = forecaster,
                                  series                  = series_wide_dt_intermittent,
                                  cv                      = cv,
                                  levels                  = ['l1'],
                                  metric                  = 'mean_absolute_error',
                                  add_aggregated_metric   = False,
                                  interval                = [0.05, 0.95],
                                  interval_method         = interval_method,
                                  n_boot                  = 250,
                                  random_state            = 123,
                                  use_in_sample_residuals = False,
                                  use_binned_residuals    = False,
                                  n_jobs                  = 1,
                                  verbose                 = False,
                                  show_progress           = False,
                                  suppress_warnings       = True
                              )

    expected_predictions = pd.DataFrame(
        data    = expected,
        columns = ['pred', 'lower_bound', 'upper_bound'],
        index   = pd.date_range(start='2020-03-01', periods=20, freq='D')
    )
    expected_predictions.insert(0, 'fold', np.repeat([0, 1, 2, 3], 5))
    expected_predictions.insert(0, 'level', ['l1'] * 20)

    expected_predictions.insert(2, 'step', [
        1, 2, 3, 4, 5, 1, 2, 3, 4, 5, 1, 2, 3, 4, 5, 1, 2, 3, 4, 5
    ])
    expected_predictions.insert(3, 'y_true', [
        0.0, 0.0, 0.0, 0.0, 53.06600568, 0.0, 6.83466037, 0.0, 30.98107668, 0.0, 0.0,
        21.61404194, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 25.21279117
    ])
    pd.testing.assert_frame_equal(expected_predictions, backtest_predictions)


@pytest.mark.parametrize(
    "use_in_sample_residuals, use_binned_residuals, expected_mode",
    [
        (True, True, 'binned'),
        (True, False, 'no_binned'),
        (False, True, None),
        (False, False, None),
    ],
    ids=[
        'in_sample_binned', 'in_sample_not_binned',
        'out_sample_binned', 'out_sample_not_binned'
    ]
)
@pytest.mark.parametrize(
    "forecaster_class, forecaster_kwargs, levels, n_binnings_per_fit",
    [
        (
            ForecasterRecursiveMultiSeries,
            {'estimator': LinearRegression(), 'lags': 3, 'encoding': 'ordinal'},
            ['l1', 'l2'],
            3
        ),
        (
            ForecasterDirectMultiVariate,
            {'estimator': LinearRegression(), 'lags': 3, 'level': 'l1', 'steps': 5},
            ['l1'],
            1
        ),
    ],
    ids=['ForecasterRecursiveMultiSeries', 'ForecasterDirectMultiVariate']
)
def test_backtesting_forecaster_multiseries_refit_bins_in_sample_residuals_only_when_used(
    forecaster_class, forecaster_kwargs, levels, n_binnings_per_fit,
    use_in_sample_residuals, use_binned_residuals, expected_mode, monkeypatch
):
    """
    Test that the fits of backtesting_forecaster_multiseries with refit=True and
    an interval bin the in-sample residuals, which requires predicting over the
    training data, only when they are used (`use_in_sample_residuals=True`).
    With out-of-sample residuals, the binners of the user's forecaster are
    restored after each fit, so that work is skipped. There are 4 folds, so 4
    fits. ForecasterRecursiveMultiSeries bins the residuals of each series and
    of '_unknown_level' in each fit.
    """
    forecaster = forecaster_class(transformer_series=None, **forecaster_kwargs)
    forecaster.fit(series=series_wide_dt_intermittent.iloc[:40], suppress_warnings=True)

    rng = np.random.default_rng(42)
    y_pred_residuals = {level: rng.uniform(-5, 10, size=200) for level in levels}
    y_true_residuals = {
        level: y_pred_residuals[level] + rng.uniform(-5, 5, size=200) for level in levels
    }
    forecaster.set_out_sample_residuals(
        y_true=y_true_residuals, y_pred=y_pred_residuals
    )

    modes = []
    original_binning = forecaster_class._binning_in_sample_residuals

    def recording_binning(self, *args, **kwargs):
        modes.append(self._probabilistic_mode)
        return original_binning(self, *args, **kwargs)

    monkeypatch.setattr(
        forecaster_class, "_binning_in_sample_residuals", recording_binning
    )

    cv = TimeSeriesFold(
            steps              = 5,
            initial_train_size = 60,
            refit              = True,
        )
    backtesting_forecaster_multiseries(
        forecaster              = forecaster,
        series                  = series_wide_dt_intermittent,
        cv                      = cv,
        levels                  = levels,
        metric                  = 'mean_absolute_error',
        add_aggregated_metric   = False,
        interval                = [0.05, 0.95],
        interval_method         = 'conformal',
        use_in_sample_residuals = use_in_sample_residuals,
        use_binned_residuals    = use_binned_residuals,
        n_jobs                  = 1,
        verbose                 = False,
        show_progress           = False,
        suppress_warnings       = True
    )

    expected_modes = (
        [expected_mode] * 4 * n_binnings_per_fit if use_in_sample_residuals else []
    )
    assert modes == expected_modes


def test_output_backtesting_forecaster_multiseries_ForecasterRecursiveMultiSeries_return_predictors_same_predictions_as_predict():
    """
    Test output of backtesting_forecaster_multiseries in ForecasterRecursiveMultiSeries 
    when series and exog are dictionaries, predictions from 
    _backtesting_forecaster predictors are the same as predictions from 
    predict method.
    """
    forecaster = ForecasterRecursiveMultiSeries(
        estimator=LGBMRegressor(
            n_estimators=30, random_state=123, verbose=-1, max_depth=4
        ),
        lags=[1, 7, 14],
        encoding='ordinal',
        dropna_from_series=False,
        transformer_series=None,
        transformer_exog=StandardScaler(),
    )

    cv = TimeSeriesFold(
             initial_train_size = len(series_dict_nans_train['id_1000']),
             steps              = 24,
             refit              = False
         )

    metrics, predictions = backtesting_forecaster_multiseries(
        forecaster        = forecaster,
        series            = series_dict_nans,
        exog              = exog_dict_nans,
        cv                = cv,
        metric            = ['mean_absolute_error', 'mean_absolute_scaled_error'],
        return_predictors = True,
        n_jobs            = 'auto',
        verbose           = False,
        show_progress     = True,
        suppress_warnings = True
    )

    expected_metrics = pd.DataFrame(
        {
            "levels": {
                0: "id_1000",
                1: "id_1001",
                2: "id_1002",
                3: "id_1003",
                4: "id_1004",
                5: "average",
                6: "weighted_average",
                7: "pooling",
            },
            "mean_absolute_error": {
                0: 177.94640447766702,
                1: 1451.3480109896332,
                2: np.nan,
                3: 277.78113362955673,
                4: 993.6769068120083,
                5: 725.1881139772163,
                6: 724.9604804988818,
                7: 724.960480498882,
            },
            "mean_absolute_scaled_error": {
                0: 0.776892896759616,
                1: 3.9755045416149426,
                2: np.nan,
                3: 1.1527267335756342,
                4: 0.8266384360851871,
                5: 1.682940652008845,
                6: 2.026284744067144,
                7: 2.0262847440671434,
            },
        }
    )

    forecaster.fit(series=series_dict_nans_train, exog=exog_dict_nans_train)
    expected_predictions = forecaster.estimator.predict(
        predictions[forecaster.X_train_features_names_out_]
    )
    nan_predictions_index = predictions['pred'].isna()
    expected_predictions[nan_predictions_index] = np.nan

    expected_metrics.insert(3, 'n_evaluated', [153, 153, 0, 80, 31, 417, 417, 417])
    pd.testing.assert_frame_equal(metrics, expected_metrics)
    np.testing.assert_array_almost_equal(
        expected_predictions, 
        predictions['pred'].to_numpy()
    )


def test_output_backtesting_forecaster_multiseries_ForecasterRecursiveMultiSeries_series_and_exog_dict_fold_stride():
    """
    Test output of backtesting_forecaster_multiseries in ForecasterRecursiveMultiSeries 
    when series and exog are dictionaries, encoding='ordinal', and fold_stride is used.
    """
    forecaster = ForecasterRecursiveMultiSeries(
        estimator=LGBMRegressor(
            n_estimators=100, random_state=123, verbose=-1, max_depth=4
        ),
        lags=[1, 7, 14],
        encoding='ordinal',
        dropna_from_series=False,
        transformer_series=None,
        transformer_exog=StandardScaler(),
    )

    cv = TimeSeriesFold(
             initial_train_size = len(series_dict_nans_train['id_1000']),
             steps              = 6,
             fold_stride        = 3,
             refit              = False
         )

    metrics, predictions = backtesting_forecaster_multiseries(
        forecaster        = forecaster,
        series            = series_dict_nans,
        exog              = exog_dict_nans,
        cv                = cv,
        metric            = ['mean_absolute_error', 'mean_absolute_scaled_error'],
        n_jobs            = 'auto',
        verbose           = False,
        show_progress     = True,
        suppress_warnings = True
    )

    expected_metrics = pd.DataFrame(
        {
            "levels": {
                0: "id_1000",
                1: "id_1001",
                2: "id_1002",
                3: "id_1003",
                4: "id_1004",
                5: "average",
                6: "weighted_average",
                7: "pooling",
            },
            "mean_absolute_error": {
                0: 137.63640920084475,
                1: 1125.7738019343692,
                2: np.nan,
                3: 271.59479275890055,
                4: 684.2844296219656,
                5: 554.82235837902,
                6: 566.5279689272918,
                7: 566.527968927292,
            },
            "mean_absolute_scaled_error": {
                0: 0.5975509862233241,
                1: 3.155230458120042,
                2: np.nan,
                3: 1.1231100649152466,
                4: 0.5686161325957416,
                5: 1.3611269104635888,
                6: 1.6346557944561695,
                7: 1.6346557944561695,
            },
        }
    )
    expected_predictions = pd.DataFrame(
        {
            "level": [
                "id_1000",
                "id_1001",
                "id_1003",
                "id_1004",
                "id_1000",
                "id_1001",
                "id_1003",
                "id_1004",
                "id_1000",
                "id_1001",
                "id_1003",
                "id_1004",
                "id_1000",
                "id_1001",
                "id_1003",
                "id_1004",
                "id_1000",
                "id_1001",
                "id_1003",
                "id_1004",
                "id_1000",
                "id_1001",
                "id_1003",
                "id_1004",
                "id_1000",
                "id_1001",
                "id_1003",
                "id_1004",
                "id_1000",
                "id_1001",
                "id_1003",
                "id_1004",
                "id_1000",
                "id_1001",
                "id_1003",
                "id_1004",
                "id_1000",
                "id_1001",
                "id_1003",
                "id_1004",
                "id_1000",
                "id_1001",
                "id_1003",
                "id_1004",
                "id_1000",
                "id_1001",
                "id_1003",
                "id_1004",
                "id_1000",
                "id_1001",
                "id_1003",
                "id_1004",
                "id_1000",
                "id_1001",
                "id_1003",
                "id_1004",
                "id_1000",
                "id_1001",
                "id_1003",
                "id_1004",
            ],
            "fold": [
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                1,
                1,
                1,
                1,
                1,
                1,
                1,
                1,
                1,
                1,
                1,
                1,
                1,
                1,
                1,
                1,
                1,
                1,
                1,
                1,
                1,
                1,
                1,
                1,
                2,
                2,
                2,
                2,
                2,
                2,
                2,
                2,
                2,
                2,
                2,
                2,
            ],
            "pred": [
                1496.6826971645523,
                3072.3764982469875,
                3299.191522356802,
                7072.533812609552,
                1487.9714641896444,
                3426.4972780704393,
                3053.711435102844,
                8601.965836378662,
                1452.8419344856684,
                3252.2993473033084,
                3004.6608026442464,
                8885.898621753877,
                1396.5202568353473,
                3642.356885360602,
                2659.034134670032,
                8808.775425272173,
                1396.5202568353473,
                3290.0239566848713,
                1864.6225324730788,
                8934.33149885238,
                1107.9667392445235,
                2484.4858907270695,
                2071.549356973606,
                6347.631033092048,
                1396.5202568353473,
                2741.458201980781,
                1885.108314225759,
                8808.775425272173,
                1396.5202568353473,
                2732.557991608278,
                1928.4526199581364,
                8934.33149885238,
                1107.9667392445235,
                2808.4765752368116,
                2152.478850510751,
                6347.631033092048,
                999.3757166023669,
                1996.2149991056203,
                np.nan,
                5049.975665851924,
                1394.6081500274586,
                3313.4205475549293,
                np.nan,
                7082.0444371062185,
                1456.8667963770772,
                3278.088830635534,
                np.nan,
                8669.715220549642,
                999.3757166023669,
                1996.2149991056203,
                np.nan,
                5979.040595708178,
                1394.6081500274586,
                3313.4205475549293,
                np.nan,
                6727.9915808740325,
                1456.8667963770772,
                3278.088830635534,
                np.nan,
                7496.565716814842,
            ],
        },
        index=pd.DatetimeIndex(
            [
                "2016-08-01",
                "2016-08-01",
                "2016-08-01",
                "2016-08-01",
                "2016-08-02",
                "2016-08-02",
                "2016-08-02",
                "2016-08-02",
                "2016-08-03",
                "2016-08-03",
                "2016-08-03",
                "2016-08-03",
                "2016-08-04",
                "2016-08-04",
                "2016-08-04",
                "2016-08-04",
                "2016-08-05",
                "2016-08-05",
                "2016-08-05",
                "2016-08-05",
                "2016-08-06",
                "2016-08-06",
                "2016-08-06",
                "2016-08-06",
                "2016-08-04",
                "2016-08-04",
                "2016-08-04",
                "2016-08-04",
                "2016-08-05",
                "2016-08-05",
                "2016-08-05",
                "2016-08-05",
                "2016-08-06",
                "2016-08-06",
                "2016-08-06",
                "2016-08-06",
                "2016-08-07",
                "2016-08-07",
                "2016-08-07",
                "2016-08-07",
                "2016-08-08",
                "2016-08-08",
                "2016-08-08",
                "2016-08-08",
                "2016-08-09",
                "2016-08-09",
                "2016-08-09",
                "2016-08-09",
                "2016-08-07",
                "2016-08-07",
                "2016-08-07",
                "2016-08-07",
                "2016-08-08",
                "2016-08-08",
                "2016-08-08",
                "2016-08-08",
                "2016-08-09",
                "2016-08-09",
                "2016-08-09",
                "2016-08-09",
            ],
            dtype="datetime64[ns]",
            freq=None,
        ),
    )

    expected_metrics.insert(3, 'n_evaluated', [153, 153, 0, 80, 31, 417, 417, 417])
    pd.testing.assert_frame_equal(metrics, expected_metrics)
    expected_predictions.insert(2, 'step', [
        1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 6, 6, 6, 6, 1, 1,
        1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 6, 6, 6, 6, 1, 1, 1, 1,
        2, 2, 2, 2, 3, 3, 3, 3
    ])
    expected_predictions.insert(3, 'y_true', [
        1555.5007934570312, 2844.0, 2618.750099182129, 8768.003021240234,
        1477.7504959106443, 2312.000595092773, 1972.2502937316888, 9399.0,
        1414.2501983642578, 37.000099182128906, 1866.8709907531736, 8851.002014160156,
        1339.7501983642578, 1009.0006942749023, 1693.0003967285156, 8814.0,
        1264.5002975463867, 1739.0004959106443, 1643.130500793457, 8437.0,
        1133.0007934570312, 2754.0, 1625.7508926391602, 6979.001007080078,
        1339.7501983642578, 1009.0006942749023, 1693.0003967285156, 8814.0,
        1264.5002975463867, 1739.0004959106443, 1643.130500793457, 8437.0,
        1133.0007934570312, 2754.0, 1625.7508926391602, 6979.001007080078,
        906.7504959106444, 2744.0, np.nan, 4741.0, 1502.7508926391602,
        2111.0000009536743, np.nan, 6516.0, 1503.7505950927734, 1466.9996042251587,
        np.nan, 7385.001007080078, 906.7504959106444, 2744.0, np.nan, 4741.0,
        1502.7508926391602, 2111.0000009536743, np.nan, 6516.0, 1503.7505950927734,
        1466.9996042251587, np.nan, 7385.001007080078
    ])
    pd.testing.assert_frame_equal(predictions.head(60), expected_predictions)


def test_output_backtesting_forecaster_multiseries_ForecasterRecursiveMultiSeries_series_and_exog_dict_fold_stride_greater_than_steps():
    """
    Test output of backtesting_forecaster_multiseries in ForecasterRecursiveMultiSeries 
    when series and exog are dictionaries, encoding='ordinal', and fold_stride is used 
    and greater than steps.
    """
    forecaster = ForecasterRecursiveMultiSeries(
        estimator=LGBMRegressor(
            n_estimators=100, random_state=123, verbose=-1, max_depth=4
        ),
        lags=[1, 7, 14],
        encoding='ordinal',
        dropna_from_series=False,
        transformer_series=None,
        transformer_exog=StandardScaler(),
    )

    cv = TimeSeriesFold(
             initial_train_size = len(series_dict_nans_train['id_1000']),
             steps              = 6,
             fold_stride        = 9,
             refit              = False
         )

    metrics, predictions = backtesting_forecaster_multiseries(
        forecaster        = forecaster,
        series            = series_dict_nans,
        exog              = exog_dict_nans,
        cv                = cv,
        metric            = ['mean_absolute_error', 'mean_absolute_scaled_error'],
        n_jobs            = 'auto',
        verbose           = False,
        show_progress     = True,
        suppress_warnings = True
    )

    expected_metrics = pd.DataFrame(
        {
            "levels": {
                0: "id_1000",
                1: "id_1001",
                2: "id_1002",
                3: "id_1003",
                4: "id_1004",
                5: "average",
                6: "weighted_average",
                7: "pooling",
            },
            "mean_absolute_error": {
                0: 148.6020332440131,
                1: 1227.9321998720077,
                2: np.nan,
                3: 328.265097171603,
                4: 811.1618005336145,
                5: 628.9902827053096,
                6: 628.4941665601436,
                7: 628.4941665601435,
            },
            "mean_absolute_scaled_error": {
                0: 0.6460365477958757,
                1: 3.3751442016303335,
                2: np.nan,
                3: 1.3603065486221655,
                4: 0.6762294571526116,
                5: 1.5144291888002468,
                6: 1.7803358504443847,
                7: 1.7803358504443845,
            },
        }
    )
    expected_predictions = pd.DataFrame(
        {
            "level": [
                "id_1000",
                "id_1001",
                "id_1003",
                "id_1004",
                "id_1000",
                "id_1001",
                "id_1003",
                "id_1004",
                "id_1000",
                "id_1001",
                "id_1003",
                "id_1004",
                "id_1000",
                "id_1001",
                "id_1003",
                "id_1004",
                "id_1000",
                "id_1001",
                "id_1003",
                "id_1004",
                "id_1000",
                "id_1001",
                "id_1003",
                "id_1004",
                "id_1000",
                "id_1001",
                "id_1003",
                "id_1004",
                "id_1000",
                "id_1001",
                "id_1003",
                "id_1004",
                "id_1000",
                "id_1001",
                "id_1003",
                "id_1004",
                "id_1000",
                "id_1001",
                "id_1003",
                "id_1004",
                "id_1000",
                "id_1001",
                "id_1003",
                "id_1004",
                "id_1000",
                "id_1001",
                "id_1003",
                "id_1004",
                "id_1000",
                "id_1001",
                "id_1003",
                "id_1004",
                "id_1000",
                "id_1001",
                "id_1003",
                "id_1004",
                "id_1000",
                "id_1001",
                "id_1003",
                "id_1004",
            ],
            "fold": [
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                1,
                1,
                1,
                1,
                1,
                1,
                1,
                1,
                1,
                1,
                1,
                1,
                1,
                1,
                1,
                1,
                1,
                1,
                1,
                1,
                1,
                1,
                1,
                1,
                2,
                2,
                2,
                2,
                2,
                2,
                2,
                2,
                2,
                2,
                2,
                2,
            ],
            "pred": [
                1496.6826971645523,
                3072.3764982469875,
                3299.191522356802,
                7072.533812609552,
                1487.9714641896444,
                3426.4972780704393,
                3053.711435102844,
                8601.965836378662,
                1452.8419344856684,
                3252.2993473033084,
                3004.6608026442464,
                8885.898621753877,
                1396.5202568353473,
                3642.356885360602,
                2659.034134670032,
                8808.775425272173,
                1396.5202568353473,
                3290.0239566848713,
                1864.6225324730788,
                8934.33149885238,
                1107.9667392445235,
                2484.4858907270695,
                2071.549356973606,
                6347.631033092048,
                1414.8753525505379,
                1970.7895327686674,
                np.nan,
                8576.324768078144,
                1396.5202568353473,
                2371.7852605492076,
                np.nan,
                8715.720335897213,
                1298.5494009891943,
                2850.6145922844453,
                np.nan,
                8909.95666176813,
                1089.7553408426302,
                2849.631084588996,
                np.nan,
                6093.69986064051,
                999.3757166023669,
                2632.2649665399126,
                np.nan,
                4431.156825796141,
                1486.7183596300656,
                2724.5824532737747,
                np.nan,
                6780.925854683978,
                1415.5343547988482,
                2014.8866860318237,
                np.nan,
                8409.993066869763,
                1107.9667392445235,
                2585.9232047473556,
                np.nan,
                6520.869613289696,
                999.3757166023669,
                2878.480311718611,
                np.nan,
                5821.115715072534,
            ],
        },
        index=pd.DatetimeIndex(
            [
                "2016-08-01",
                "2016-08-01",
                "2016-08-01",
                "2016-08-01",
                "2016-08-02",
                "2016-08-02",
                "2016-08-02",
                "2016-08-02",
                "2016-08-03",
                "2016-08-03",
                "2016-08-03",
                "2016-08-03",
                "2016-08-04",
                "2016-08-04",
                "2016-08-04",
                "2016-08-04",
                "2016-08-05",
                "2016-08-05",
                "2016-08-05",
                "2016-08-05",
                "2016-08-06",
                "2016-08-06",
                "2016-08-06",
                "2016-08-06",
                "2016-08-10",
                "2016-08-10",
                "2016-08-10",
                "2016-08-10",
                "2016-08-11",
                "2016-08-11",
                "2016-08-11",
                "2016-08-11",
                "2016-08-12",
                "2016-08-12",
                "2016-08-12",
                "2016-08-12",
                "2016-08-13",
                "2016-08-13",
                "2016-08-13",
                "2016-08-13",
                "2016-08-14",
                "2016-08-14",
                "2016-08-14",
                "2016-08-14",
                "2016-08-15",
                "2016-08-15",
                "2016-08-15",
                "2016-08-15",
                "2016-08-19",
                "2016-08-19",
                "2016-08-19",
                "2016-08-19",
                "2016-08-20",
                "2016-08-20",
                "2016-08-20",
                "2016-08-20",
                "2016-08-21",
                "2016-08-21",
                "2016-08-21",
                "2016-08-21",
            ],
            dtype="datetime64[ns]",
            freq=None,
        ),
    )

    expected_metrics.insert(3, 'n_evaluated', [102, 102, 0, 54, 22, 280, 280, 280])
    pd.testing.assert_frame_equal(metrics, expected_metrics)
    expected_predictions.insert(2, 'step', [
        1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 6, 6, 6, 6, 1, 1,
        1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 6, 6, 6, 6, 1, 1, 1, 1,
        2, 2, 2, 2, 3, 3, 3, 3
    ])
    expected_predictions.insert(3, 'y_true', [
        1555.5007934570312, 2844.0, 2618.750099182129, 8768.003021240234,
        1477.7504959106443, 2312.000595092773, 1972.2502937316888, 9399.0,
        1414.2501983642578, 37.000099182128906, 1866.8709907531736, 8851.002014160156,
        1339.7501983642578, 1009.0006942749023, 1693.0003967285156, 8814.0,
        1264.5002975463867, 1739.0004959106443, 1643.130500793457, 8437.0,
        1133.0007934570312, 2754.0, 1625.7508926391602, 6979.001007080078,
        1485.2506942749023, 1118.0001010894775, np.nan, 8510.002990722656,
        1397.2504959106443, 1614.0004997253418, np.nan, 8898.001007080078,
        1319.0006942749023, 785.9998998641968, np.nan, 8158.001007080078,
        1113.7501983642578, 1370.999800682068, np.nan, 5799.001007080078,
        924.7502975463868, 1505.0003967285156, np.nan, 4030.0, 1506.7504959106443,
        113.0, np.nan, 7653.003021240234, 1408.0004959106443, 2271.001792907715,
        np.nan, 7638.004028320312, 1133.0002975463867, 1662.0002975463867, np.nan,
        5556.001007080078, 896.7504959106445, 1644.0014877319336, np.nan, 3808.0
    ])
    pd.testing.assert_frame_equal(predictions.head(60), expected_predictions)


# ======================================================================================================================
# ======================================================================================================================
# ForecasterDirectMultiVariate
# ======================================================================================================================
# ======================================================================================================================


@pytest.mark.parametrize("n_jobs", [1, -1, 'auto'],
                         ids=lambda n: f'n_jobs: {n}')
def test_output_backtesting_forecaster_multiseries_ForecasterDirectMultiVariate_not_refit_with_mocked(n_jobs):
    """
    Test output of backtesting_forecaster_multiseries in ForecasterDirectMultiVariate without refit
    with mocked (mocked done in Skforecast v0.6.0).
    """

    forecaster = ForecasterDirectMultiVariate(
                     estimator          = Ridge(random_state=123),
                     level              = 'l1',
                     lags               = 2,
                     steps              = 3,
                     transformer_series = None
                 )
    cv = TimeSeriesFold(
             initial_train_size = len(series_wide_range) - 12,
             steps              = 3,
             refit              = False,
             fixed_train_size   = False,
         )

    metrics_levels, backtest_predictions = backtesting_forecaster_multiseries(
                                               forecaster            = forecaster,
                                               series                = series_wide_range,
                                               cv                    = cv,
                                               levels                = 'l1',
                                               metric                = 'mean_absolute_error',
                                               add_aggregated_metric = False,
                                               exog                  = None,
                                               n_jobs                = n_jobs,
                                               verbose               = True
                                           )
    
    expected_metric = pd.DataFrame({'levels': ['l1'],
                                    'mean_absolute_error': [0.2056686186667702]})
    expected_predictions = pd.DataFrame({
                               'l1': np.array([0.55397908, 0.48026456, 0.52368724,
                                               0.48490132, 0.46928502, 0.52511441, 
                                               0.46529858, 0.45430583, 0.51706306, 
                                               0.50561424, 0.47109786, 0.45568319])},
                               index=pd.RangeIndex(start=38, stop=50, step=1)
                           )
    expected_predictions.insert(1, 'fold', [0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3])
    expected_predictions = expected_df_to_long_format(
        expected_predictions, method='backtesting-predict'
    )
                                   
    expected_metric.insert(2, 'n_evaluated', [12])
    pd.testing.assert_frame_equal(expected_metric, metrics_levels)
    expected_predictions.insert(2, 'step', [1, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2, 3])
    expected_predictions.insert(3, 'y_true', [
        0.94416002, 0.50183668, 0.62395295, 0.1156184, 0.31728548, 0.41482621,
        0.86630916, 0.25045537, 0.48303426, 0.98555979, 0.51948512, 0.61289453
    ])
    pd.testing.assert_frame_equal(expected_predictions, backtest_predictions)


def test_output_backtesting_forecaster_multiseries_ForecasterDirectMultiVariate_not_refit_not_initial_train_size_with_mocked():
    """
    Test output of backtesting_forecaster_multiseries in ForecasterDirectMultiVariate 
    without refit and initial_train_size is None with mocked, forecaster must be fitted,
    (mocked done in Skforecast v0.6.0).
    """

    forecaster = ForecasterDirectMultiVariate(
                     estimator          = Ridge(random_state=123),
                     level              = 'l1',
                     lags               = 2,
                     steps              = 3,
                     transformer_series = None
                 )
    forecaster.fit(series=series_wide_range)
    cv = TimeSeriesFold(
             initial_train_size = None,
             steps              = 1,
             refit              = False,
             fixed_train_size   = False,
         )
    metrics_levels, backtest_predictions = backtesting_forecaster_multiseries(
                                               forecaster            = forecaster,
                                               series                = series_wide_range,
                                               cv                    = cv,
                                               levels                = ['l1'],
                                               metric                = mean_absolute_error,
                                               add_aggregated_metric = False,
                                               exog                  = None,
                                               verbose               = False
                                           )
    
    expected_metric = pd.DataFrame({'levels': ['l1'],
                                    'mean_absolute_error': [0.17959810844511925]})
    expected_predictions = pd.DataFrame({
        'l1': np.array([0.42102839, 0.47138953, 0.52252844, 0.54594276, 0.51253167,
                        0.57557448, 0.45455673, 0.42240387, 0.48555804, 0.46974027,
                        0.52264755, 0.45674877, 0.43440543, 0.47187135, 0.59653789,
                        0.41804686, 0.53408781, 0.58853203, 0.49880785, 0.57834799,
                        0.47345798, 0.46890693, 0.45765737, 0.59034503, 0.46198262,
                        0.49384858, 0.54212837, 0.56867955, 0.5095804 , 0.47751184,
                        0.50402253, 0.48993588, 0.52583999, 0.4306855 , 0.42782129,
                        0.52841356, 0.62570147, 0.55585762, 0.48719966, 0.48508799,
                        0.37122115, 0.53115279, 0.47119561, 0.52734455, 0.41557646,
                        0.57546277, 0.57700474, 0.50898628])},
        index=pd.RangeIndex(start=2, stop=50, step=1)
    )
    expected_predictions.insert(1, 'fold', np.arange(0, 48))
    expected_predictions = expected_df_to_long_format(
        expected_predictions, method='backtesting-predict'
    )
                                   
    expected_metric.insert(2, 'n_evaluated', [48])
    pd.testing.assert_frame_equal(expected_metric, metrics_levels)
    expected_predictions.insert(2, 'step', [
        1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
        1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1
    ])
    expected_predictions.insert(3, 'y_true', [
        0.22685145, 0.55131477, 0.71946897, 0.42310646, 0.9807642, 0.68482974,
        0.4809319, 0.39211752, 0.34317802, 0.72904971, 0.43857224, 0.0596779,
        0.39804426, 0.73799541, 0.18249173, 0.17545176, 0.53155137, 0.53182759,
        0.63440096, 0.84943179, 0.72445532, 0.61102351, 0.72244338, 0.32295891,
        0.36178866, 0.22826323, 0.29371405, 0.63097612, 0.09210494, 0.43370117,
        0.43086276, 0.4936851, 0.42583029, 0.31226122, 0.42635131, 0.89338916,
        0.94416002, 0.50183668, 0.62395295, 0.1156184, 0.31728548, 0.41482621,
        0.86630916, 0.25045537, 0.48303426, 0.98555979, 0.51948512, 0.61289453
    ])
    pd.testing.assert_frame_equal(expected_predictions, backtest_predictions)


@pytest.mark.parametrize("n_jobs", [1, -1, 'auto'],
                         ids=lambda n: f'n_jobs: {n}')
def test_output_backtesting_forecaster_multiseries_ForecasterDirectMultiVariate_refit_fixed_train_size_with_mocked(n_jobs):
    """
    Test output of backtesting_forecaster_multiseries in ForecasterDirectMultiVariate with refit,
    fixed_train_size and custom metric with mocked (mocked done in Skforecast v0.6.0).
    """

    forecaster = ForecasterDirectMultiVariate(
                     estimator          = Ridge(random_state=123),
                     level              = 'l2',
                     lags               = 2,
                     steps              = 3,
                     transformer_series = None
                 )
    cv = TimeSeriesFold(
             initial_train_size = len(series_wide_range) - 12,
             steps              = 3,
             refit              = True,
             fixed_train_size   = True,
         )

    metrics_levels, backtest_predictions = backtesting_forecaster_multiseries(
                                               forecaster            = forecaster,
                                               series                = series_wide_range,
                                               cv                    = cv,
                                               levels                = None,
                                               metric                = custom_metric,
                                               add_aggregated_metric = False,
                                               exog                  = None,
                                               n_jobs                = n_jobs,
                                               verbose               = True
                                           )
    
    expected_metric = pd.DataFrame({'levels': ['l2'],
                                    'custom_metric': [0.2326510995879597]})
    expected_predictions = pd.DataFrame({
                               'l2': np.array([0.58478895, 0.56729494, 0.54469663,
                                               0.50326485, 0.53339207, 0.50892268, 
                                               0.46841857, 0.48498214, 0.52778775,
                                               0.51476103, 0.48480385, 0.53470992])},
                               index=pd.RangeIndex(start=38, stop=50, step=1)
                           )
    expected_predictions.insert(1, 'fold', [0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3])
    expected_predictions = expected_df_to_long_format(
        expected_predictions, method='backtesting-predict'
    )
                                   
    expected_metric.insert(2, 'n_evaluated', [12])
    pd.testing.assert_frame_equal(expected_metric, metrics_levels)
    expected_predictions.insert(2, 'step', [1, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2, 3])
    expected_predictions.insert(3, 'y_true', [
        0.30476807, 0.39818568, 0.70495883, 0.99535848, 0.35591487, 0.76254781,
        0.59317692, 0.6917018, 0.15112745, 0.39887629, 0.2408559, 0.34345601
    ])
    pd.testing.assert_frame_equal(expected_predictions, backtest_predictions)


@pytest.mark.parametrize("n_jobs", [1, -1, 'auto'],
                         ids=lambda n: f'n_jobs: {n}')
@pytest.mark.parametrize("initial_train_size", [38, '2020-02-07 00:00:00'],
                         ids=lambda init: f'initial_train_size: {init}')
def test_output_backtesting_forecaster_multiseries_ForecasterDirectMultiVariate_window_features(n_jobs, initial_train_size):
    """
    Test output of backtesting_forecaster_multiseries in ForecasterDirectMultiVariate with refit,
    fixed_train_size with window features with mocked 
    (mocked done in Skforecast v0.14.0).
    """

    calendar_features = CalendarFeatures(features=None, encoding='cyclical')
    window_features = RollingFeatures(
        stats = ['mean', 'std', 'min', 'max', 'sum', 'median', 'ratio_min_max', 'coef_variation'],
        window_sizes = 3,
    )
    forecaster = ForecasterDirectMultiVariate(
                     estimator          = Ridge(random_state=123),
                     steps              = 3,
                     level              = 'l2',
                     lags               = 2,
                     window_features    = window_features,
                     calendar_features  = calendar_features,
                     transformer_series = None
                 )
    cv = TimeSeriesFold(
             initial_train_size = initial_train_size,
             steps              = 3,
             refit              = True,
             fixed_train_size   = True,
         )

    metrics_levels, backtest_predictions = backtesting_forecaster_multiseries(
                                               forecaster            = forecaster,
                                               series                = series_wide_dt,
                                               cv                    = cv,
                                               levels                = None,
                                               metric                = 'mean_absolute_error',
                                               add_aggregated_metric = False,
                                               exog                  = None,
                                               n_jobs                = n_jobs,
                                               verbose               = True
                                           )
    
    expected_metric = pd.DataFrame({'levels': ['l2'],
                                    'mean_absolute_error': [0.31695055796593363]})
    expected_predictions = pd.DataFrame({
        'l2': np.array([0.97201136233334  , 0.5480159798840707, 0.48061614124414953,
                        0.6962089185493014, 0.5829518264030495, 0.5115582045625912 ,
                        0.27862886639702594, 0.24355861627925168, 0.38162616955441964,
                        0.6443413896298333, 0.6400506761184649 , 0.6904204687003446 ])},
        index=pd.DatetimeIndex(
                    ['2020-02-08', '2020-02-09', '2020-02-10', '2020-02-11', 
                     '2020-02-12', '2020-02-13', '2020-02-14', '2020-02-15', 
                     '2020-02-16', '2020-02-17', '2020-02-18', '2020-02-19'],
                    freq=None)
    )
    expected_predictions.insert(1, 'fold', [0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3])
    expected_predictions = expected_df_to_long_format(
        expected_predictions, method='backtesting-predict'
    )
    expected_predictions.insert(2, 'step', [1, 2, 3] * 4)
    expected_predictions.insert(
        3, 'y_true', series_wide_dt['l2'].loc[expected_predictions.index].to_numpy()
    )
                                   
    expected_metric.insert(2, 'n_evaluated', [12])
    pd.testing.assert_frame_equal(expected_metric, metrics_levels)
    pd.testing.assert_frame_equal(expected_predictions.asfreq('D'), backtest_predictions)


@pytest.mark.parametrize("n_jobs", [1, -1, 'auto'],
                         ids=lambda n: f'n_jobs: {n}')
def test_output_backtesting_forecaster_multiseries_ForecasterDirectMultiVariate_refit_with_mocked(n_jobs):
    """
    Test output of backtesting_forecaster_multiseries in ForecasterDirectMultiVariate 
    with refit with mocked (mocked done in Skforecast v0.6.0).
    """

    forecaster = ForecasterDirectMultiVariate(
                     estimator          = Ridge(random_state=123),
                     level              = 'l1',
                     lags               = 2,
                     steps              = 3,
                     transformer_series = None
                 )
    cv = TimeSeriesFold(
            initial_train_size = len(series_wide_range) - 12,
            steps              = 3,
            refit              = True,
            fixed_train_size   = False,
        )

    metrics_levels, backtest_predictions = backtesting_forecaster_multiseries(
                                               forecaster            = forecaster,
                                               series                = series_wide_range,
                                               cv                    = cv,
                                               levels                = 'l1',
                                               metric                = 'mean_absolute_error',
                                               add_aggregated_metric = False,
                                               exog                  = None,
                                               n_jobs                = n_jobs,
                                               verbose               = False
                                           )
    
    expected_metric = pd.DataFrame({'levels': ['l1'], 
                                    'mean_absolute_error': [0.20733067815663564]})
    expected_predictions = pd.DataFrame({
                               'l1': np.array([0.55397908, 0.48026456, 0.52368724, 
                                               0.49816586, 0.48470807, 0.54162611,
                                               0.45270749, 0.47194035, 0.53386908,
                                               0.55296942, 0.53498642, 0.44772825])},
                               index=pd.RangeIndex(start=38, stop=50, step=1)
                           )
    expected_predictions.insert(1, 'fold', [0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3])
    expected_predictions = expected_df_to_long_format(
        expected_predictions, method='backtesting-predict'
    )
                                   
    expected_metric.insert(2, 'n_evaluated', [12])
    pd.testing.assert_frame_equal(expected_metric, metrics_levels)
    expected_predictions.insert(2, 'step', [1, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2, 3])
    expected_predictions.insert(3, 'y_true', [
        0.94416002, 0.50183668, 0.62395295, 0.1156184, 0.31728548, 0.41482621,
        0.86630916, 0.25045537, 0.48303426, 0.98555979, 0.51948512, 0.61289453
    ])
    pd.testing.assert_frame_equal(expected_predictions, backtest_predictions)


def test_output_backtesting_forecaster_multiseries_ForecasterDirectMultiVariate_refit_list_metrics_with_mocked_metrics():
    """
    Test output of backtesting_forecaster_multiseries in ForecasterDirectMultiVariate 
    with refit and list of metrics with mocked and list of metrics 
    (mocked done in Skforecast v0.6.0).
    """

    forecaster = ForecasterDirectMultiVariate(
                     estimator          = Ridge(random_state=123),
                     level              = 'l1',
                     lags               = 2,
                     steps              = 3,
                     transformer_series = None
                 )
    cv = TimeSeriesFold(
            initial_train_size = len(series_wide_range) - 12,
            steps              = 3,
            refit              = True,
            fixed_train_size   = False,
        )

    metrics_levels, backtest_predictions = backtesting_forecaster_multiseries(
                                               forecaster            = forecaster,
                                               series                = series_wide_range,
                                               cv                    = cv,
                                               levels                = 'l1',
                                               metric                = ['mean_absolute_error', custom_metric],
                                               add_aggregated_metric = False,
                                               exog                  = None,
                                               verbose               = False
                                           )
    
    expected_metric = pd.DataFrame(
        data    = [['l1', 0.20733067815663564, 0.20733067815663564]],
        columns = ['levels', 'mean_absolute_error', 'custom_metric']
    )
    expected_predictions = pd.DataFrame({
                               'l1': np.array([0.55397908, 0.48026456, 0.52368724, 
                                               0.49816586, 0.48470807, 0.54162611, 
                                               0.45270749, 0.47194035, 0.53386908, 
                                               0.55296942, 0.53498642, 0.44772825])},
                               index=pd.RangeIndex(start=38, stop=50, step=1)
                           )
    expected_predictions.insert(1, 'fold', [0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3])
    expected_predictions = expected_df_to_long_format(
        expected_predictions, method='backtesting-predict'
    )
                                   
    expected_metric.insert(3, 'n_evaluated', [12])
    pd.testing.assert_frame_equal(expected_metric, metrics_levels)
    expected_predictions.insert(2, 'step', [1, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2, 3])
    expected_predictions.insert(3, 'y_true', [
        0.94416002, 0.50183668, 0.62395295, 0.1156184, 0.31728548, 0.41482621,
        0.86630916, 0.25045537, 0.48303426, 0.98555979, 0.51948512, 0.61289453
    ])
    pd.testing.assert_frame_equal(expected_predictions, backtest_predictions)


def test_output_backtesting_forecaster_multiseries_ForecasterDirectMultiVariate_not_refit_exog_interval_with_mocked():
    """
    Test output of backtesting_forecaster_multiseries in ForecasterDirectMultiVariate 
    without refit with mocked using exog and intervals 
    (mocked done in Skforecast v0.7.0).
    """

    forecaster = ForecasterDirectMultiVariate(
                     estimator          = Ridge(random_state=123),
                     level              = 'l1',
                     lags               = {'l1': 3, 'l2': None},
                     steps              = 3,
                     transformer_series = None
                 )

    cv = TimeSeriesFold(
            initial_train_size = len(series_wide_range) - 12,
            steps              = 3,
            refit              = False,
            fixed_train_size   = False,
        )

    metrics_levels, backtest_predictions = backtesting_forecaster_multiseries(
                                               forecaster              = forecaster,
                                               series                  = series_wide_range,
                                               cv                      = cv,
                                               levels                  = ['l1'],
                                               metric                  = 'mean_absolute_error',
                                               add_aggregated_metric   = False,
                                               exog                    = series_wide_range['l1'].rename('exog_1'),
                                               interval                = [0.05, 0.95],
                                               interval_method         = "bootstrapping",
                                               n_boot                  = 500,
                                               random_state            = 123,
                                               use_in_sample_residuals = True,
                                               use_binned_residuals    = False,
                                               verbose                 = False
                                           )
    
    expected_metric = pd.DataFrame({'levels': ['l1'], 
                                    'mean_absolute_error': [0.0849883385916299]})
    expected_metric['coverage'] = [0.6666666666666666]
    expected_metric['interval_width'] = [0.2867944058422353]
    expected_predictions = pd.DataFrame(
        data = np.array([[0.76991301, 0.62064319, 0.88703848],
                        [0.4856994 , 0.33642958, 0.63146337],
                        [0.59391504, 0.43575145, 0.73470559],
                        [0.2924861 , 0.14321628, 0.40961157],
                        [0.37961054, 0.23034071, 0.5253745 ],
                        [0.42813627, 0.26997268, 0.56892681],
                        [0.69375682, 0.544487  , 0.81088229],
                        [0.3375219 , 0.18825207, 0.48328587],
                        [0.49705665, 0.33889306, 0.63784719],
                        [0.80370716, 0.65443734, 0.92083262],
                        [0.49265658, 0.34338675, 0.63842054],
                        [0.5482819 , 0.39011831, 0.68907245]]),
        columns = ['l1', 'l1_lower_bound', 'l1_upper_bound'],
        index = pd.RangeIndex(start=38, stop=50, step=1)
    )
    expected_predictions.insert(1, 'fold', [0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3])
    expected_predictions = expected_df_to_long_format(
        expected_predictions, method='backtesting-interval'
    )
                                   
    expected_metric.insert(4, 'n_evaluated', [12])
    pd.testing.assert_frame_equal(expected_metric, metrics_levels)
    expected_predictions.insert(2, 'step', [1, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2, 3])
    expected_predictions.insert(3, 'y_true', [
        0.94416002, 0.50183668, 0.62395295, 0.1156184, 0.31728548, 0.41482621,
        0.86630916, 0.25045537, 0.48303426, 0.98555979, 0.51948512, 0.61289453
    ])
    pd.testing.assert_frame_equal(expected_predictions, backtest_predictions)


def test_output_backtesting_forecaster_multiseries_ForecasterDirectMultiVariate_refit_fixed_train_size_exog_interval_with_mocked():
    """
    Test output of backtesting_forecaster_multiseries in ForecasterDirectMultiVariate 
    with refit and fixed_train_size with mocked using exog and intervals 
    (mocked done in Skforecast v0.7.0).
    """

    forecaster = ForecasterDirectMultiVariate(
                     estimator          = Ridge(random_state=123),
                     level              = 'l1',
                     lags               = {'l1': None, 'l2': [1, 3]},
                     steps              = 3,
                     transformer_series = None
                 )
    cv = TimeSeriesFold(
            initial_train_size = len(series_wide_range) - 12,
            steps              = 3,
            refit              = True,
            fixed_train_size   = True,
        )

    metrics_levels, backtest_predictions = backtesting_forecaster_multiseries(
                                               forecaster              = forecaster,
                                               series                  = series_wide_range,
                                               cv                      = cv,
                                               levels                  = 'l1',
                                               metric                  = 'mean_absolute_error',
                                               add_aggregated_metric   = False,
                                               exog                    = series_wide_range['l1'].rename('exog_1'),
                                               interval                = [0.05, 0.95],
                                               interval_method         = "bootstrapping",
                                               n_boot                  = 500,
                                               random_state            = 123,
                                               use_in_sample_residuals = True,
                                               use_binned_residuals    = False,
                                               verbose                 = False
                                           )
    
    expected_metric = pd.DataFrame({'levels': ['l1'], 
                                    'mean_absolute_error': [0.08191170312799796]})
    expected_metric['coverage'] = [0.8333333333333334]
    expected_metric['interval_width'] = [0.2805702960406427]
    expected_predictions = pd.DataFrame(
        data = np.array([[0.76727126, 0.62448381, 0.87733835],
                        [0.48402505, 0.33143897, 0.63172374],
                        [0.55855356, 0.40055037, 0.70625225],
                        [0.23916462, 0.10047205, 0.37521533],
                        [0.38545642, 0.24278893, 0.53781831],
                        [0.45551238, 0.31681981, 0.61066531],
                        [0.72213794, 0.58748583, 0.86890672],
                        [0.33389321, 0.1992411 , 0.4778306 ],
                        [0.4767024 , 0.34677964, 0.62049076],
                        [0.81570257, 0.683558  , 0.95545438],
                        [0.5040059 , 0.37137789, 0.64264426],
                        [0.54173456, 0.40958998, 0.6770899 ]]),
        columns = ['l1', 'l1_lower_bound', 'l1_upper_bound'],
        index = pd.RangeIndex(start=38, stop=50, step=1)
    )
    expected_predictions.insert(1, 'fold', [0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3])
    expected_predictions = expected_df_to_long_format(
        expected_predictions, method='backtesting-interval'
    )
                                   
    expected_metric.insert(4, 'n_evaluated', [12])
    pd.testing.assert_frame_equal(expected_metric, metrics_levels)
    expected_predictions.insert(2, 'step', [1, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2, 3])
    expected_predictions.insert(3, 'y_true', [
        0.94416002, 0.50183668, 0.62395295, 0.1156184, 0.31728548, 0.41482621,
        0.86630916, 0.25045537, 0.48303426, 0.98555979, 0.51948512, 0.61289453
    ])
    pd.testing.assert_frame_equal(expected_predictions, backtest_predictions)


def test_output_backtesting_forecaster_multiseries_ForecasterDirectMultiVariate_no_refit_exog_interval_gap_with_mocked():
    """
    Test output of backtesting_forecaster_multiseries in ForecasterDirectMultiVariate 
    with no refit and gap with mocked using exog and intervals 
    (mocked done in Skforecast v0.5.0).
    """
    forecaster = ForecasterDirectMultiVariate(
                     estimator          = Ridge(random_state=123),
                     level              = 'l1',
                     lags               = {'l1': 2, 'l2': [1, 3]},
                     steps              = 8,
                     transformer_series = None
                 )
    
    cv = TimeSeriesFold(
            initial_train_size = len(series_wide_range) - 20,
            steps              = 5,
            gap                = 3,
            refit              = False,
            fixed_train_size   = False,
        )

    metrics_levels, backtest_predictions = backtesting_forecaster_multiseries(
                                               forecaster              = forecaster,
                                               series                  = series_wide_range,
                                               cv                      = cv,
                                               levels                  = 'l1',
                                               metric                  = 'mean_absolute_error',
                                               add_aggregated_metric   = False,
                                               exog                    = series_wide_range['l1'].rename('exog_1'),
                                               interval                = [0.05, 0.95],
                                               interval_method         = "bootstrapping",
                                               n_boot                  = 150,
                                               random_state            = 123,
                                               use_in_sample_residuals = True,
                                               use_binned_residuals    = False,
                                               verbose                 = False
                                           )
    
    expected_metric = pd.DataFrame({'levels': ['l1'], 
                                    'mean_absolute_error': [0.11791887332493929]})
    expected_metric['coverage'] = [0.7647058823529411]
    expected_metric['interval_width'] = [0.3590986036470171]
    expected_predictions = pd.DataFrame(
        data = np.array([[0.55880533, 0.38060874, 0.73874531],
                        [0.46285725, 0.25809849, 0.62184013],
                        [0.35358667, 0.17182584, 0.50598197],
                        [0.44404948, 0.23582063, 0.59338206],
                        [0.64659616, 0.46058367, 0.84125392],
                        [0.70306475, 0.52486815, 0.88300472],
                        [0.48677757, 0.28201881, 0.64576044],
                        [0.49848981, 0.31672898, 0.65088511],
                        [0.31544893, 0.10722008, 0.46478151],
                        [0.4450306 , 0.25901811, 0.63968836],
                        [0.50164877, 0.32345217, 0.68158874],
                        [0.62883248, 0.42407372, 0.78781535],
                        [0.33387601, 0.15211518, 0.48627131],
                        [0.45961408, 0.25138523, 0.60894666],
                        [0.63726975, 0.45125726, 0.83192751],
                        [0.54013414, 0.36193754, 0.72007411],
                        [0.52550978, 0.32075102, 0.68449266]]),
        columns = ['l1', 'l1_lower_bound', 'l1_upper_bound'],
        index = pd.RangeIndex(start=33, stop=50, step=1)
    )
    expected_predictions.insert(1, 'fold', [0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 3, 3])
    expected_predictions = expected_df_to_long_format(
        expected_predictions, method='backtesting-interval'
    )
                                   
    expected_metric.insert(4, 'n_evaluated', [17])
    pd.testing.assert_frame_equal(expected_metric, metrics_levels)
    expected_predictions.insert(2, 'step', [
        4, 5, 6, 7, 8, 4, 5, 6, 7, 8, 4, 5, 6, 7, 8, 4, 5
    ])
    expected_predictions.insert(3, 'y_true', [
        0.4936851, 0.42583029, 0.31226122, 0.42635131, 0.89338916, 0.94416002,
        0.50183668, 0.62395295, 0.1156184, 0.31728548, 0.41482621, 0.86630916,
        0.25045537, 0.48303426, 0.98555979, 0.51948512, 0.61289453
    ])
    pd.testing.assert_frame_equal(expected_predictions, backtest_predictions)


def test_output_backtesting_forecaster_multiseries_ForecasterDirectMultiVariate_refit_exog_interval_gap_with_mocked():
    """
    Test output of backtesting_forecaster_multiseries in ForecasterDirectMultiVariate 
    with refit, gap, allow_incomplete_fold False with mocked using exog and 
    intervals (mocked done in Skforecast v0.5.0).
    """
    forecaster = ForecasterDirectMultiVariate(
                     estimator          = Ridge(random_state=123),
                     level              = 'l1',
                     lags               = 2,
                     steps              = 8,
                     transformer_series = None
                 )
    cv = TimeSeriesFold(
            initial_train_size    = len(series_wide_range) - 20,
            steps                 = 5,
            refit                 = True,
            fixed_train_size      = False,
            allow_incomplete_fold = False,
            gap                   = 3,
        )

    metrics_levels, backtest_predictions = backtesting_forecaster_multiseries(
                                               forecaster              = forecaster,
                                               series                  = series_wide_range,
                                               cv                      = cv,
                                               levels                  = 'l1',
                                               metric                  = 'mean_absolute_error',
                                               add_aggregated_metric   = False,
                                               exog                    = series_wide_range['l1'].rename('exog_1'),
                                               interval                = [0.05, 0.95],
                                               interval_method         = "bootstrapping",
                                               n_boot                  = 150,
                                               random_state            = 123,
                                               use_in_sample_residuals = True,
                                               use_binned_residuals    = False,
                                               verbose                 = False
                                           )
    
    expected_metric = pd.DataFrame({'levels': ['l1'], 
                                    'mean_absolute_error': [0.09906557188440204]})
    expected_metric['coverage'] = [0.6666666666666666]
    expected_metric['interval_width'] = [0.31394641616263175]
    expected_predictions = pd.DataFrame(
                               data = np.array([[0.5137416 , 0.33718724, 0.66241188],
                                                [0.51578881, 0.33778405, 0.68539556],
                                                [0.38569703, 0.20626662, 0.59274175],
                                                [0.41784889, 0.23032996, 0.59483184],
                                                [0.69352545, 0.50694426, 0.86815556],
                                                [0.73709708, 0.56225855, 0.88218337],
                                                [0.49379408, 0.31947225, 0.62537925],
                                                [0.54129634, 0.38926854, 0.70779241],
                                                [0.2889167 , 0.14435288, 0.43658242],
                                                [0.41762991, 0.26652975, 0.59977787],
                                                [0.4281944 , 0.2903754 , 0.56310062],
                                                [0.6800295 , 0.5437135 , 0.82824156],
                                                [0.3198172 , 0.18103062, 0.45765294],
                                                [0.45269985, 0.33388826, 0.57987974],
                                                [0.76214215, 0.61792676, 0.89239812]]),
                               columns = ['l1', 'l1_lower_bound', 'l1_upper_bound'],
                               index = pd.RangeIndex(start=33, stop=48, step=1)
                           )
    expected_predictions.insert(1, 'fold', [0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2])
    expected_predictions = expected_df_to_long_format(
        expected_predictions, method='backtesting-interval'
    )
                                   
    expected_metric.insert(4, 'n_evaluated', [15])
    pd.testing.assert_frame_equal(expected_metric, metrics_levels)
    expected_predictions.insert(2, 'step', [
        4, 5, 6, 7, 8, 4, 5, 6, 7, 8, 4, 5, 6, 7, 8
    ])
    expected_predictions.insert(3, 'y_true', [
        0.4936851, 0.42583029, 0.31226122, 0.42635131, 0.89338916, 0.94416002,
        0.50183668, 0.62395295, 0.1156184, 0.31728548, 0.41482621, 0.86630916,
        0.25045537, 0.48303426, 0.98555979
    ])
    pd.testing.assert_frame_equal(expected_predictions, backtest_predictions)


def test_output_backtesting_forecaster_multiseries_ForecasterDirectMultiVariate_refit_fixed_train_size_exog_interval_gap_with_mocked():
    """
    Test output of backtesting_forecaster_multiseries in ForecasterDirectMultiVariate 
    with refit, fixed_train_size, gap, with mocked using exog and intervals 
    (mocked done in Skforecast v0.5.0).
    """
    forecaster = ForecasterDirectMultiVariate(
                     estimator          = Ridge(random_state=123),
                     level              = 'l1',
                     lags               = 2,
                     steps              = 10,
                     transformer_series = None
                 )
    cv = TimeSeriesFold(
             initial_train_size    = len(series_wide_dt) - 20,
             steps                 = 5,
             refit                 = True,
             fixed_train_size      = True,
             allow_incomplete_fold = False,
             gap                   = 5,
         )

    metrics_levels, backtest_predictions = backtesting_forecaster_multiseries(
                                               forecaster              = forecaster,
                                               series                  = series_wide_dt,
                                               cv                      = cv,
                                               levels                  = 'l1',
                                               metric                  = 'mean_absolute_error',
                                               add_aggregated_metric   = False,
                                               exog                    = series_wide_dt['l1'].rename('exog_1'),
                                               interval                = [0.05, 0.95],
                                               interval_method         = "bootstrapping",
                                               n_boot                  = 150,
                                               random_state            = 123,
                                               use_in_sample_residuals = True,
                                               use_binned_residuals    = False,
                                               verbose                 = False
                                           )
    
    expected_metric = pd.DataFrame({'levels': ['l1'], 
                                    'mean_absolute_error': [0.12073089072357064]})
    expected_metric['coverage'] = [0.6666666666666666]
    expected_metric['interval_width'] = [0.3476439165265743]
    expected_predictions = pd.DataFrame(
        data = np.array([[0.40010139, 0.20836912, 0.57962111],
                        [0.42717215, 0.25573292, 0.55497709],
                        [0.68150611, 0.51006688, 0.85585729],
                        [0.66167269, 0.47474991, 0.82699029],
                        [0.48946946, 0.29338102, 0.6346203 ],
                        [0.52955424, 0.35505547, 0.71187994],
                        [0.30621348, 0.13348582, 0.43983428],
                        [0.44140106, 0.25814985, 0.61072336],
                        [0.41294246, 0.25914736, 0.58112186],
                        [0.66798745, 0.4936962 , 0.84638439],
                        [0.35206832, 0.20487179, 0.54023327],
                        [0.41828203, 0.23993991, 0.61293962],
                        [0.6605119 , 0.492704  , 0.84794069],
                        [0.49225437, 0.31519742, 0.68294248],
                        [0.52528842, 0.33889897, 0.7220394 ]]),
        columns = ['l1', 'l1_lower_bound', 'l1_upper_bound'],
        index = pd.date_range(start='2020-02-05', periods=15, freq='D')
    )
    expected_predictions.insert(1, 'fold', [0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2])
    expected_predictions = expected_df_to_long_format(
        expected_predictions, method='backtesting-interval'
    )
    expected_predictions = expected_predictions.asfreq('D')
                                   
    expected_metric.insert(4, 'n_evaluated', [15])
    pd.testing.assert_frame_equal(expected_metric, metrics_levels)
    expected_predictions.insert(2, 'step', [
        6, 7, 8, 9, 10, 6, 7, 8, 9, 10, 6, 7, 8, 9, 10
    ])
    expected_predictions.insert(3, 'y_true', [
        0.31226122, 0.42635131, 0.89338916, 0.94416002, 0.50183668, 0.62395295,
        0.1156184, 0.31728548, 0.41482621, 0.86630916, 0.25045537, 0.48303426,
        0.98555979, 0.51948512, 0.61289453
    ])
    pd.testing.assert_frame_equal(expected_predictions, backtest_predictions)


def test_output_backtesting_forecaster_multiseries_ForecasterDirectMultiVariate_no_refit_differentiation_gap_with_mocked():
    """
    Test output of backtesting_forecaster_multiseries in ForecasterDirectMultiVariate
    with no refit, differentiation=1 and gap=2. Each fold predicts the steps 3 to
    5, so the differentiation is reverted with the predictions of the steps 1 to
    5: the predictions are the last 3 values of `predict(steps=5)` from the origin
    of each fold.
    """
    forecaster = ForecasterDirectMultiVariate(
                     estimator          = LinearRegression(),
                     level              = 'l1',
                     lags               = 3,
                     steps              = 5,
                     transformer_series = None,
                     differentiation    = 1
                 )
    cv = TimeSeriesFold(
             initial_train_size = len(series_wide_range) - 12,
             steps              = 3,
             gap                = 2,
             refit              = False,
             fixed_train_size   = False
         )

    metrics_levels, backtest_predictions = backtesting_forecaster_multiseries(
                                               forecaster            = forecaster,
                                               series                = series_wide_range,
                                               cv                    = cv,
                                               levels                = 'l1',
                                               metric                = 'mean_absolute_error',
                                               add_aggregated_metric = False,
                                               exog                  = None,
                                               verbose               = False
                                           )

    expected_metric = pd.DataFrame({'levels': ['l1'],
                                    'mean_absolute_error': [0.28259064132339545]})
    expected_predictions = pd.DataFrame({
                               'l1': np.array([0.67319311, 0.73646909, 0.79885584,
                                               0.65523291, 0.54385914, 0.55851699,
                                               0.33780407, 0.45076754, 0.5263479 ,
                                               0.49645289])},
                               index=pd.RangeIndex(start=40, stop=50, step=1)
                           )
    expected_predictions.insert(1, 'fold', [0, 0, 0, 1, 1, 1, 2, 2, 2, 3])
    expected_predictions = expected_df_to_long_format(
        expected_predictions, method='backtesting-predict'
    )

    expected_metric.insert(2, 'n_evaluated', [10])
    pd.testing.assert_frame_equal(expected_metric, metrics_levels)
    expected_predictions.insert(2, 'step', [3, 4, 5, 3, 4, 5, 3, 4, 5, 3])
    expected_predictions.insert(3, 'y_true', [
        0.62395295, 0.1156184, 0.31728548, 0.41482621, 0.86630916, 0.25045537,
        0.48303426, 0.98555979, 0.51948512, 0.61289453
    ])
    pd.testing.assert_frame_equal(expected_predictions, backtest_predictions)


def test_output_backtesting_forecaster_multiseries_ForecasterDirectMultiVariate_refit_int_interval_yes_exog_yes_remainder_with_mocked():
    """
    Test output of backtesting_forecaster_multiseries in ForecasterDirectMultiVariate 
    with refit int, interval, gap, with mocked using exog and intervals 
    (mocked done in Skforecast v0.9.0).
    """
    forecaster = ForecasterDirectMultiVariate(
                     estimator          = Ridge(random_state=123),
                     level              = 'l1',
                     lags               = 2,
                     steps              = 2,
                     transformer_series = None
                 )
    cv = TimeSeriesFold(
             initial_train_size    = len(series_wide_range) - 20,
             steps                 = 2,
             refit                 = 2,
             fixed_train_size      = True,
             allow_incomplete_fold = False,
             gap                   = 0,
         )

    warn_msg = re.escape(
        "If `refit` is an integer other than 1 (intermittent refit). `n_jobs` "
        "is set to 1 to avoid unexpected results during parallelization."
    )
    with pytest.warns(IgnoredArgumentWarning, match = warn_msg):
        metrics_levels, backtest_predictions = backtesting_forecaster_multiseries(
                                                   forecaster              = forecaster,
                                                   series                  = series_wide_range,
                                                   cv                      = cv,
                                                   levels                  = 'l1',
                                                   metric                  = 'mean_absolute_error',
                                                   add_aggregated_metric   = False,                                            
                                                   exog                    = series_wide_range['l1'].rename('exog_1'),
                                                   interval                = [0.05, 0.95],
                                                   interval_method         = "bootstrapping",
                                                   n_boot                  = 100,
                                                   random_state            = 123,
                                                   use_in_sample_residuals = True,
                                                   use_binned_residuals    = False,
                                                   verbose                 = False,
                                                   n_jobs                  = 2
                                               )
    
    expected_metric = pd.DataFrame(
        {'levels': ['l1'], 
         'mean_absolute_error': [0.09237017311770493]}
    )
    expected_metric['coverage'] = [0.75]
    expected_metric['interval_width'] = [0.29641168339234725]
    expected_predictions = pd.DataFrame(
        data = np.array([[0.2983264 , 0.14944839, 0.40498101],
                        [0.45367569, 0.33634679, 0.60319301],
                        [0.4802857 , 0.33140768, 0.58694031],
                        [0.48384823, 0.36651933, 0.63336556],
                        [0.44991269, 0.27875359, 0.62870524],
                        [0.38062305, 0.24498469, 0.52404441],
                        [0.42817363, 0.25701453, 0.60696618],
                        [0.68209515, 0.54645679, 0.82551651],
                        [0.72786565, 0.58678633, 0.86276723],
                        [0.45147711, 0.27887235, 0.56756344],
                        [0.52904599, 0.38796667, 0.66394758],
                        [0.28657426, 0.1139695 , 0.40266059],
                        [0.36296117, 0.21805307, 0.52321437],
                        [0.46902166, 0.32411356, 0.63850226],
                        [0.68519422, 0.54028611, 0.84544742],
                        [0.35197602, 0.20706791, 0.52145662],
                        [0.47338638, 0.33907898, 0.63357264],
                        [0.74059646, 0.56765939, 0.90167033],
                        [0.55112717, 0.41681977, 0.71131344],
                        [0.55778417, 0.3848471 , 0.71885804]]),
        columns = ['l1', 'l1_lower_bound', 'l1_upper_bound'],
        index = pd.RangeIndex(start=30, stop=50, step=1)
    )
    expected_predictions.insert(1, 'fold', [
        0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9
    ])
    expected_predictions = expected_df_to_long_format(
        expected_predictions, method='backtesting-interval'
    )
                                   
    expected_metric.insert(4, 'n_evaluated', [20])
    pd.testing.assert_frame_equal(expected_metric, metrics_levels)
    expected_predictions.insert(2, 'step', [
        1, 2, 1, 2, 1, 2, 1, 2, 1, 2, 1, 2, 1, 2, 1, 2, 1, 2, 1, 2
    ])
    expected_predictions.insert(3, 'y_true', [
        0.09210494, 0.43370117, 0.43086276, 0.4936851, 0.42583029, 0.31226122,
        0.42635131, 0.89338916, 0.94416002, 0.50183668, 0.62395295, 0.1156184,
        0.31728548, 0.41482621, 0.86630916, 0.25045537, 0.48303426, 0.98555979,
        0.51948512, 0.61289453
    ])
    pd.testing.assert_frame_equal(expected_predictions, backtest_predictions)


def test_output_backtesting_forecaster_multiseries_ForecasterDirectMultiVariate_refit_int_interval_yes_exog_not_allow_remainder_gap_with_mocked():
    """
    Test output of backtesting_forecaster_multiseries in ForecasterDirectMultiVariate 
    with refit int, interval, gap, with mocked using exog and intervals 
    (mocked done in Skforecast v0.9.0).
    """
    forecaster = ForecasterDirectMultiVariate(
                     estimator          = Ridge(random_state=123),
                     level              = 'l1',
                     lags               = 2,
                     steps              = 7,
                     transformer_series = None
                 )
    cv = TimeSeriesFold(
             initial_train_size    = len(series_wide_dt) - 30,
             steps                 = 4,
             refit                 = 3,
             fixed_train_size      = False,
             allow_incomplete_fold = False,
             gap                   = 3,
         )

    metrics_levels, backtest_predictions = backtesting_forecaster_multiseries(
                                               forecaster              = forecaster,
                                               series                  = series_wide_dt,
                                               cv                      = cv,
                                               levels                  = ['l1'],
                                               metric                  = 'mean_absolute_error',
                                               add_aggregated_metric   = False,                                            
                                               exog                    = series_wide_dt['l1'].rename('exog_1'),
                                               interval                = 0.90,
                                               interval_method         = "bootstrapping",
                                               n_boot                  = 100,
                                               random_state            = 123,
                                               use_in_sample_residuals = True,
                                               use_binned_residuals    = False,
                                               verbose                 = False
                                           )
    
    expected_metric = pd.DataFrame(
        {'levels': ['l1'], 
         'mean_absolute_error': [0.10066454067329249]}
    )
    expected_metric['coverage'] = [0.875]
    expected_metric['interval_width'] = [0.4086514071303449]
    expected_predictions = pd.DataFrame(
        data = np.array([[0.53203113, 0.30246275, 0.80217901],
                        [0.62129188, 0.36244991, 0.86033622],
                        [0.40145922, 0.18215073, 0.67365328],
                        [0.38821275, 0.13409599, 0.58621711],
                        [0.37636995, 0.14680156, 0.64651783],
                        [0.36599243, 0.10715046, 0.60503677],
                        [0.47654862, 0.25724013, 0.74874268],
                        [0.33725755, 0.08314079, 0.53526191],
                        [0.46122163, 0.23165324, 0.73136951],
                        [0.47541934, 0.21657737, 0.71446368],
                        [0.50601999, 0.28671151, 0.77821406],
                        [0.39293452, 0.13881776, 0.59093888],
                        [0.43793405, 0.29094361, 0.63929639],
                        [0.52600886, 0.37014241, 0.7224745 ],
                        [0.70882239, 0.55311365, 0.8623405 ],
                        [0.70063755, 0.51906805, 0.83714135],
                        [0.48631217, 0.33932174, 0.68767451],
                        [0.52248417, 0.36661772, 0.71894981],
                        [0.30010035, 0.1443916 , 0.45361845],
                        [0.43342987, 0.25186036, 0.56993366],
                        [0.42479569, 0.27780526, 0.62615803],
                        [0.68566159, 0.52979514, 0.88212723],
                        [0.34632377, 0.19061503, 0.49984188],
                        [0.44695116, 0.26538166, 0.58345495]]),
        columns = ['l1', 'l1_lower_bound', 'l1_upper_bound'],
        index = pd.date_range(start='2020-01-24', periods=24, freq='D')
    )
    expected_predictions.insert(1, 'fold', [
        0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5])
    expected_predictions = expected_df_to_long_format(
        expected_predictions, method='backtesting-interval'
    )
    expected_predictions = expected_predictions.asfreq('D')
                                   
    expected_metric.insert(4, 'n_evaluated', [24])
    pd.testing.assert_frame_equal(expected_metric, metrics_levels)
    expected_predictions.insert(2, 'step', [
        4, 5, 6, 7, 4, 5, 6, 7, 4, 5, 6, 7, 4, 5, 6, 7, 4, 5, 6, 7, 4, 5, 6, 7
    ])
    expected_predictions.insert(3, 'y_true', [
        0.61102351, 0.72244338, 0.32295891, 0.36178866, 0.22826323, 0.29371405,
        0.63097612, 0.09210494, 0.43370117, 0.43086276, 0.4936851, 0.42583029,
        0.31226122, 0.42635131, 0.89338916, 0.94416002, 0.50183668, 0.62395295,
        0.1156184, 0.31728548, 0.41482621, 0.86630916, 0.25045537, 0.48303426
    ])
    pd.testing.assert_frame_equal(expected_predictions, backtest_predictions)


def test_output_backtesting_forecaster_multiseries_ForecasterDirectMultiVariate_no_refit_exog_interval_quantiles_with_mocked():
    """
    Test output of backtesting_forecaster_multiseries in ForecasterDirectMultiVariate 
    with no refit and gap with mocked using exog and intervals as quantiles
    (mocked done in Skforecast v0.15.0).
    """
    forecaster = ForecasterDirectMultiVariate(
                     estimator          = Ridge(random_state=123),
                     level              = 'l1',
                     lags               = {'l1': 2, 'l2': [1, 3]},
                     steps              = 8,
                     transformer_series = None
                 )
    
    cv = TimeSeriesFold(
            initial_train_size = len(series_wide_range) - 20,
            steps              = 5,
            gap                = 3,
            refit              = False
        )

    metrics_levels, backtest_predictions = backtesting_forecaster_multiseries(
                                               forecaster              = forecaster,
                                               series                  = series_wide_range,
                                               cv                      = cv,
                                               levels                  = 'l1',
                                               metric                  = 'mean_absolute_error',
                                               add_aggregated_metric   = False,
                                               exog                    = series_wide_range['l1'].rename('exog_1'),
                                               interval                = [0.05, 0.5, 0.95],
                                               interval_method         = "bootstrapping",
                                               n_boot                  = 150,
                                               random_state            = 123,
                                               use_in_sample_residuals = True,
                                               use_binned_residuals    = False,
                                               verbose                 = False
                                           )
    
    expected_metric = pd.DataFrame({'levels': ['l1'], 
                                    'mean_absolute_error': [0.11791887332493929]})
    expected_metric['coverage'] = [0.7647058823529411]
    expected_metric['interval_width'] = [0.3590986036470171]
    expected_predictions = pd.DataFrame(
        data = np.array([[0.55880533, 0.38060874, 0.5629389 , 0.73874531],
                        [0.46285725, 0.25809849, 0.4598901 , 0.62184013],
                        [0.35358667, 0.17182584, 0.35061952, 0.50598197],
                        [0.44404948, 0.23582063, 0.43595463, 0.59338206],
                        [0.64659616, 0.46058367, 0.63092664, 0.84125392],
                        [0.70306475, 0.52486815, 0.70719832, 0.88300472],
                        [0.48677757, 0.28201881, 0.48381042, 0.64576044],
                        [0.49848981, 0.31672898, 0.49552265, 0.65088511],
                        [0.31544893, 0.10722008, 0.30735409, 0.46478151],
                        [0.4450306 , 0.25901811, 0.42936108, 0.63968836],
                        [0.50164877, 0.32345217, 0.50578234, 0.68158874],
                        [0.62883248, 0.42407372, 0.62586533, 0.78781535],
                        [0.33387601, 0.15211518, 0.33090885, 0.48627131],
                        [0.45961408, 0.25138523, 0.45151923, 0.60894666],
                        [0.63726975, 0.45125726, 0.62160023, 0.83192751],
                        [0.54013414, 0.36193754, 0.54426771, 0.72007411],
                        [0.52550978, 0.32075102, 0.52254263, 0.68449266]]),
        columns = ['pred', 'q_0.05', 'q_0.5', 'q_0.95'],
        index = pd.RangeIndex(start=33, stop=50, step=1)
    )
    expected_predictions.insert(0, 'level', np.tile(['l1'], len(expected_predictions)))
    expected_predictions.insert(1, 'fold', [0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 3, 3])
                                   
    expected_metric.insert(4, 'n_evaluated', [17])
    pd.testing.assert_frame_equal(expected_metric, metrics_levels)
    expected_predictions.insert(2, 'step', [
        4, 5, 6, 7, 8, 4, 5, 6, 7, 8, 4, 5, 6, 7, 8, 4, 5
    ])
    expected_predictions.insert(3, 'y_true', [
        0.4936851, 0.42583029, 0.31226122, 0.42635131, 0.89338916, 0.94416002,
        0.50183668, 0.62395295, 0.1156184, 0.31728548, 0.41482621, 0.86630916,
        0.25045537, 0.48303426, 0.98555979, 0.51948512, 0.61289453
    ])
    pd.testing.assert_frame_equal(expected_predictions, backtest_predictions)


def test_output_backtesting_forecaster_multiseries_ForecasterDirectMultiVariate_no_refit_exog_interval_distribution_with_mocked():
    """
    Test output of backtesting_forecaster_multiseries in ForecasterDirectMultiVariate 
    with no refit and gap with mocked using exog and intervals as scipy.stats.norm 
    distribution (mocked done in Skforecast v0.15.0).
    """
    forecaster = ForecasterDirectMultiVariate(
                     estimator          = Ridge(random_state=123),
                     level              = 'l1',
                     lags               = {'l1': 2, 'l2': [1, 3]},
                     steps              = 8,
                     transformer_series = None
                 )
    
    cv = TimeSeriesFold(
            initial_train_size = len(series_wide_range) - 20,
            steps              = 5,
            gap                = 3,
            refit              = False
        )

    metrics_levels, backtest_predictions = backtesting_forecaster_multiseries(
                                               forecaster              = forecaster,
                                               series                  = series_wide_range,
                                               cv                      = cv,
                                               levels                  = 'l1',
                                               metric                  = 'mean_absolute_error',
                                               add_aggregated_metric   = False,
                                               exog                    = series_wide_range['l1'].rename('exog_1'),
                                               interval                = norm,
                                               interval_method         = "bootstrapping",
                                               n_boot                  = 150,
                                               random_state            = 123,
                                               use_in_sample_residuals = True,
                                               use_binned_residuals    = False,
                                               verbose                 = False
                                           )
    
    expected_metric = pd.DataFrame({'levels': ['l1'], 
                                    'mean_absolute_error': [0.11791887332493929]})
    expected_predictions = pd.DataFrame(
        data = np.array([[0.55880533, 0.57494787, 0.10929407],
                        [0.46285725, 0.45630135, 0.1044358 ],
                        [0.35358667, 0.34987494, 0.10721041],
                        [0.44404948, 0.43109115, 0.11140753],
                        [0.64659616, 0.64976095, 0.11444684],
                        [0.70306475, 0.71920729, 0.10929407],
                        [0.48677757, 0.48022166, 0.1044358 ],
                        [0.49848981, 0.49477808, 0.10721041],
                        [0.31544893, 0.30249061, 0.11140753],
                        [0.4450306 , 0.44819539, 0.11444684],
                        [0.50164877, 0.51779131, 0.10929407],
                        [0.62883248, 0.62227657, 0.1044358 ],
                        [0.33387601, 0.33016428, 0.10721041],
                        [0.45961408, 0.44665575, 0.11140753],
                        [0.63726975, 0.64043454, 0.11444684],
                        [0.54013414, 0.55627668, 0.10929407],
                        [0.52550978, 0.51895388, 0.1044358 ]]),
        columns = ['pred', 'loc', 'scale'],
        index = pd.RangeIndex(start=33, stop=50, step=1)
    )
    expected_predictions.insert(0, 'level', np.tile(['l1'], len(expected_predictions)))
    expected_predictions.insert(1, 'fold', [0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 3, 3])

    expected_metric.insert(2, 'n_evaluated', [17])
    pd.testing.assert_frame_equal(expected_metric, metrics_levels)
    expected_predictions.insert(2, 'step', [
        4, 5, 6, 7, 8, 4, 5, 6, 7, 8, 4, 5, 6, 7, 8, 4, 5
    ])
    expected_predictions.insert(3, 'y_true', [
        0.4936851, 0.42583029, 0.31226122, 0.42635131, 0.89338916, 0.94416002,
        0.50183668, 0.62395295, 0.1156184, 0.31728548, 0.41482621, 0.86630916,
        0.25045537, 0.48303426, 0.98555979, 0.51948512, 0.61289453
    ])
    pd.testing.assert_frame_equal(expected_predictions, backtest_predictions)


@pytest.mark.parametrize("interval", 
                         [0.90, (0.05, 0.95)], 
                         ids = lambda value: f'interval: {value}')
def test_output_backtesting_forecaster_interval_conformal_and_binned_with_mocked_ForecasterDirectMultiVariate(interval):
    """
    Test output of backtesting_forecaster_multiseries in ForecasterDirectMultiVariate 
    with no refit with mocked using exog and binned conformal intervals 
    (mocked done in Skforecast v0.15.0).
    """
    forecaster = ForecasterDirectMultiVariate(
                     estimator          = Ridge(random_state=123),
                     level              = 'l1',
                     lags               = 3,
                     steps              = 5,
                     transformer_series = None,
                     binner_kwargs      = {'n_bins': 10}
                 )
    
    cv = TimeSeriesFold(
             initial_train_size = len(series_wide_range) - 20,
             steps              = 5,
             refit              = False
         )

    metrics_levels, backtest_predictions = backtesting_forecaster_multiseries(
                                               forecaster              = forecaster,
                                               series                  = series_wide_range,
                                               cv                      = cv,
                                               levels                  = 'l1',
                                               metric                  = 'mean_absolute_error',
                                               add_aggregated_metric   = False,
                                               exog                    = series_wide_range['l1'].rename('exog_1'),
                                               interval                = interval,
                                               interval_method         = 'conformal',
                                               use_in_sample_residuals = True,
                                               use_binned_residuals    = True,
                                               random_state            = 123,
                                               verbose                 = False
                                           )
    
    expected_metric = pd.DataFrame({'levels': ['l1'], 
                                    'mean_absolute_error': [0.11916192143057436]})
    expected_metric['coverage'] = [0.6]
    expected_metric['interval_width'] = [0.23813269386675837]
    expected_predictions = pd.DataFrame(
        data = np.array([[0.36268205, 0.20433986, 0.52102424],
                         [0.51787041, 0.43620381, 0.599537  ],
                         [0.52472422, 0.42645324, 0.6229952 ],
                         [0.59903598, 0.46654146, 0.7315305 ],
                         [0.50738853, 0.42572194, 0.58905513],
                         [0.42622724, 0.3313424 , 0.52111209],
                         [0.47163992, 0.38997332, 0.55330651],
                         [0.70873165, 0.48281375, 0.93464954],
                         [0.71565768, 0.48973979, 0.94157557],
                         [0.49000773, 0.40834113, 0.57167433],
                         [0.61296286, 0.48046834, 0.74545738],
                         [0.4031027 , 0.30821786, 0.49798755],
                         [0.39728743, 0.30240258, 0.49217227],
                         [0.46010284, 0.37843624, 0.54176944],
                         [0.63022554, 0.49773102, 0.76272006],
                         [0.39528807, 0.30040323, 0.49017292],
                         [0.47347775, 0.39181115, 0.55514435],
                         [0.76236728, 0.53644939, 0.98828517],
                         [0.53407054, 0.43579957, 0.63234152],
                         [0.5014202 , 0.4197536 , 0.5830868 ]]),
        columns = ['pred', 'lower_bound', 'upper_bound'],
        index = pd.RangeIndex(start=30, stop=50, step=1)
    )
    expected_predictions.insert(0, 'level', np.tile(['l1'], len(expected_predictions)))
    expected_predictions.insert(1, 'fold', [0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3])

    expected_metric.insert(4, 'n_evaluated', [20])
    pd.testing.assert_frame_equal(expected_metric, metrics_levels)
    expected_predictions.insert(2, 'step', [
        1, 2, 3, 4, 5, 1, 2, 3, 4, 5, 1, 2, 3, 4, 5, 1, 2, 3, 4, 5
    ])
    expected_predictions.insert(3, 'y_true', [
        0.09210494, 0.43370117, 0.43086276, 0.4936851, 0.42583029, 0.31226122,
        0.42635131, 0.89338916, 0.94416002, 0.50183668, 0.62395295, 0.1156184,
        0.31728548, 0.41482621, 0.86630916, 0.25045537, 0.48303426, 0.98555979,
        0.51948512, 0.61289453
    ])
    pd.testing.assert_frame_equal(expected_predictions, backtest_predictions)


def test_output_backtesting_forecaster_multiseries_ForecasterDirectMultiVariate_return_predictors_same_predictions_as_predict():
    """
    Test output of backtesting_forecaster_multiseries in ForecasterDirectMultiVariate 
    when series and exog are dictionaries, predictions from 
    _backtesting_forecaster predictors are the same as predictions from 
    predict method.
    """
    forecaster = ForecasterDirectMultiVariate(
                     estimator          = Ridge(random_state=123),
                     level              = 'l1',
                     lags               = 2,
                     steps              = 3,
                     transformer_series = None
                 )
    cv = TimeSeriesFold(
             initial_train_size = len(series_wide_range) - 12,
             steps              = 3,
             refit              = False,
             fixed_train_size   = False,
         )

    metrics_levels, backtest_predictions = backtesting_forecaster_multiseries(
                                               forecaster         = forecaster,
                                               series             = series_wide_range,
                                               exog               = series_wide_range['l1'].rename('exog_1'),
                                               cv                 = cv,
                                               levels             = 'l1',
                                               metric             = 'mean_absolute_error',
                                               return_predictors  = True,
                                               verbose            = True
                                           )
    
    expected_metric = pd.DataFrame({'levels': ['l1'],
                                    'mean_absolute_error': [0.080981301131163]})
    
    forecaster.fit(
        series = series_wide_range.iloc[:len(series_wide_range) - 12],
        exog   = series_wide_range.iloc[:len(series_wide_range) - 12]['l1'].rename('exog_1')
    )
    estimators = [1, 2, 3] * 4
    len_predictions = len(backtest_predictions)
    results = np.full(shape=len_predictions, fill_value=np.nan, dtype=float)
    for i, step in enumerate(estimators):
        results[i] = forecaster.estimators_[step].predict(
            backtest_predictions.iloc[[i]][
                ['l1_lag_1', 'l1_lag_2', 'l2_lag_1', 'l2_lag_2', 'exog_1']
            ]
        ).item()
                                   
    expected_metric.insert(2, 'n_evaluated', [12])
    pd.testing.assert_frame_equal(expected_metric, metrics_levels)
    np.testing.assert_array_almost_equal(results, backtest_predictions['pred'].to_numpy())


def test_output_backtesting_forecaster_ForecasterDirectMultiVariate_fold_stride():
    """
    Test output of backtesting_forecaster_multiseries in ForecasterDirectMultiVariate 
    with no refit with mocked using fold stride.
    (mocked done in Skforecast v0.18.0).
    """
    forecaster = ForecasterDirectMultiVariate(
                     estimator          = Ridge(random_state=123),
                     level              = 'l1',
                     lags               = 3,
                     steps              = 5,
                     transformer_series = None,
                 )
    
    cv = TimeSeriesFold(
             initial_train_size = len(series_wide_range) - 20,
             steps              = 5,
             fold_stride        = 3,
             refit              = False
         )

    metrics_levels, backtest_predictions = backtesting_forecaster_multiseries(
                                               forecaster            = forecaster,
                                               series                = series_wide_range,
                                               cv                    = cv,
                                               levels                = 'l1',
                                               metric                = 'mean_absolute_error',
                                               add_aggregated_metric = False,
                                               exog                  = series_wide_range['l1'].rename('exog_1'),
                                               random_state          = 123,
                                               verbose               = False
                                           )
    
    expected_metric = pd.DataFrame({'levels': ['l1'], 
                                    'mean_absolute_error': [0.1110500102960009]})
    expected_predictions = pd.DataFrame(
        data = np.array([
            [0.        , 0.36268205],
            [0.        , 0.51787041],
            [0.        , 0.52472422],
            [0.        , 0.59903598],
            [0.        , 0.50738853],
            [1.        , 0.48881923],
            [1.        , 0.48843457],
            [1.        , 0.43042214],
            [1.        , 0.53517054],
            [1.        , 0.67818829],
            [2.        , 0.45435034],
            [2.        , 0.68926351],
            [2.        , 0.69673039],
            [2.        , 0.51511   ],
            [2.        , 0.51222045],
            [3.        , 0.55179877],
            [3.        , 0.62436174],
            [3.        , 0.35535408],
            [3.        , 0.41023648],
            [3.        , 0.44663944],
            [4.        , 0.39436005],
            [4.        , 0.47991353],
            [4.        , 0.65933721],
            [4.        , 0.38570842],
            [4.        , 0.45739258],
            [5.        , 0.39528807],
            [5.        , 0.47347775],
            [5.        , 0.76236728],
            [5.        , 0.53407054],
            [5.        , 0.5014202 ],
            [6.        , 0.55466973],
            [6.        , 0.55769425]]),
        columns = ['fold', 'pred'],
        index = pd.Index([
                    30, 31, 32, 33, 34, 33, 34, 35, 36, 37, 36, 37, 38, 39, 40, 39, 40, 41,
                    42, 43, 42, 43, 44, 45, 46, 45, 46, 47, 48, 49, 48, 49
                ])
    ).astype({'fold': int})
    expected_predictions.insert(0, 'level', np.tile(['l1'], len(expected_predictions)))
                                   
    expected_metric.insert(2, 'n_evaluated', [20])
    pd.testing.assert_frame_equal(expected_metric, metrics_levels)
    expected_predictions.insert(2, 'step', [
        1, 2, 3, 4, 5, 1, 2, 3, 4, 5, 1, 2, 3, 4, 5, 1, 2, 3, 4, 5, 1, 2, 3, 4, 5, 1,
        2, 3, 4, 5, 1, 2
    ])
    expected_predictions.insert(3, 'y_true', [
        0.09210494, 0.43370117, 0.43086276, 0.4936851, 0.42583029, 0.4936851,
        0.42583029, 0.31226122, 0.42635131, 0.89338916, 0.42635131, 0.89338916,
        0.94416002, 0.50183668, 0.62395295, 0.50183668, 0.62395295, 0.1156184,
        0.31728548, 0.41482621, 0.31728548, 0.41482621, 0.86630916, 0.25045537,
        0.48303426, 0.25045537, 0.48303426, 0.98555979, 0.51948512, 0.61289453,
        0.51948512, 0.61289453
    ])
    pd.testing.assert_frame_equal(expected_predictions, backtest_predictions)


def test_output_backtesting_forecaster_ForecasterDirectMultiVariate_fold_stride_greater_than_steps():
    """
    Test output of backtesting_forecaster_multiseries in ForecasterDirectMultiVariate 
    with no refit with mocked using fold stride greater than steps.
    (mocked done in Skforecast v0.18.0).
    """
    forecaster = ForecasterDirectMultiVariate(
                     estimator          = Ridge(random_state=123),
                     level              = 'l1',
                     lags               = 3,
                     steps              = 5,
                     transformer_series = None,
                 )
    
    cv = TimeSeriesFold(
             initial_train_size = len(series_wide_range) - 20,
             steps              = 5,
             fold_stride        = 10,
             refit              = False
         )

    metrics_levels, backtest_predictions = backtesting_forecaster_multiseries(
                                               forecaster            = forecaster,
                                               series                = series_wide_range,
                                               cv                    = cv,
                                               levels                = 'l1',
                                               metric                = 'mean_absolute_error',
                                               add_aggregated_metric = False,
                                               exog                  = series_wide_range['l1'].rename('exog_1'),
                                               random_state          = 123,
                                               verbose               = False
                                           )
    
    expected_metric = pd.DataFrame({'levels': ['l1'], 
                                    'mean_absolute_error': [0.12953535188286774]})
    expected_predictions = pd.DataFrame(
        data = np.array([
            [0.        , 0.36268205],
            [0.        , 0.51787041],
            [0.        , 0.52472422],
            [0.        , 0.59903598],
            [0.        , 0.50738853],
            [1.        , 0.61296286],
            [1.        , 0.4031027 ],
            [1.        , 0.39728743],
            [1.        , 0.46010284],
            [1.        , 0.63022554]]),
        columns = ['fold', 'pred'],
        index = pd.Index([
                    30, 31, 32, 33, 34, 40, 41, 42, 43, 44
                ])
    ).astype({'fold': int})
    expected_predictions.insert(0, 'level', np.tile(['l1'], len(expected_predictions)))
                                   
    expected_metric.insert(2, 'n_evaluated', [10])
    pd.testing.assert_frame_equal(expected_metric, metrics_levels)
    expected_predictions.insert(2, 'step', [1, 2, 3, 4, 5, 1, 2, 3, 4, 5])
    expected_predictions.insert(3, 'y_true', [
        0.09210494, 0.43370117, 0.43086276, 0.4936851, 0.42583029, 0.62395295,
        0.1156184, 0.31728548, 0.41482621, 0.86630916
    ])
    pd.testing.assert_frame_equal(expected_predictions, backtest_predictions)


# ******************************************************************************
# * Categorical features                                                       *
# ******************************************************************************
def test_output_backtesting_forecaster_multiseries_ForecasterRecursiveMultiSeries_no_refit_categorical_features_auto_with_mocked():
    """
    Test output of backtesting_forecaster_multiseries in
    ForecasterRecursiveMultiSeries with no refit,
    categorical_features='auto', transformer_exog with StandardScaler for
    numeric columns, and exog with string and numeric columns.
    Estimator is HistGradientBoostingRegressor.
    """
    rng = np.random.default_rng(42)
    exog_cat = pd.DataFrame({
        'exog_num_1': rng.random(50),
        'exog_num_2': rng.random(50),
        'exog_cat_1': ['a', 'b', 'c'] * 16 + ['a', 'b'],
        'exog_cat_2': pd.Categorical(['X', 'Y'] * 25)
    })

    transformer_exog = make_column_transformer(
                           (StandardScaler(), make_column_selector(dtype_include=np.number)),
                           remainder='passthrough',
                           verbose_feature_names_out=False,
                       ).set_output(transform='pandas')

    expected_metric = pd.DataFrame(
        data    = [['l1', 0.24365815227401977],
                   ['l2', 0.19527980897358788]],
        columns = ['levels', 'mean_absolute_error']
    )
    expected_predictions = pd.DataFrame({
        'l1': np.array([
            0.4585004, 0.55136151, 0.56366294, 0.70218157,
            0.60312407, 0.51909777, 0.45212952, 0.46178819,
            0.52327531, 0.48410623, 0.39759812, 0.55023856,
        ]),
        'l2': np.array([
            0.36939255, 0.58356746, 0.55363474, 0.59851332,
            0.47777808, 0.38234516, 0.53561326, 0.65388352,
            0.57183009, 0.4324733, 0.48820272, 0.58954394,
        ])},
        index=pd.RangeIndex(start=38, stop=50, step=1)
    )
    expected_predictions.insert(1, 'fold', [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2])
    expected_predictions = expected_df_to_long_format(
        expected_predictions, method='backtesting-predict'
    )

    forecaster = ForecasterRecursiveMultiSeries(
                     estimator            = HistGradientBoostingRegressor(random_state=123),
                     lags                 = 3,
                     encoding             = 'ordinal',
                     transformer_series   = None,
                     transformer_exog     = transformer_exog,
                     categorical_features = 'auto'
                 )

    cv = TimeSeriesFold(
            steps                 = 4,
            initial_train_size    = len(series_dict_range['l1']) - 12,
            window_size           = None,
            refit                 = False,
            fixed_train_size      = True,
            gap                   = 0,
            skip_folds            = None,
            allow_incomplete_fold = True,
            return_all_indexes    = False,
        )
    metrics_levels, backtest_predictions = backtesting_forecaster_multiseries(
                                               forecaster            = forecaster,
                                               series                = series_dict_range,
                                               cv                    = cv,
                                               levels                = None,
                                               metric                = 'mean_absolute_error',
                                               add_aggregated_metric = False,
                                               exog                  = exog_cat,
                                               verbose               = False
                                           )

    expected_metric.insert(2, 'n_evaluated', [12, 12])
    pd.testing.assert_frame_equal(expected_metric, metrics_levels)
    expected_predictions.insert(2, 'step', [
        1, 1, 2, 2, 3, 3, 4, 4, 1, 1, 2, 2, 3, 3, 4, 4, 1, 1, 2, 2, 3, 3, 4, 4
    ])
    expected_predictions.insert(3, 'y_true', [
        0.94416002, 0.30476807, 0.50183668, 0.39818568, 0.62395295, 0.70495883,
        0.1156184, 0.99535848, 0.31728548, 0.35591487, 0.41482621, 0.76254781,
        0.86630916, 0.59317692, 0.25045537, 0.6917018, 0.48303426, 0.15112745,
        0.98555979, 0.39887629, 0.51948512, 0.2408559, 0.61289453, 0.34345601
    ])
    pd.testing.assert_frame_equal(expected_predictions, backtest_predictions)


def test_output_backtesting_forecaster_multiseries_ForecasterDirectMultiVariate_no_refit_categorical_features_auto_with_mocked():
    """
    Test output of backtesting_forecaster_multiseries in
    ForecasterDirectMultiVariate with no refit,
    categorical_features='auto', transformer_exog with StandardScaler for
    numeric columns, and exog with string and numeric columns.
    Estimator is CatBoostRegressor.
    """
    rng = np.random.default_rng(42)
    exog_cat = pd.DataFrame({
        'exog_num_1': rng.random(50),
        'exog_num_2': rng.random(50),
        'exog_cat_1': ['a', 'b', 'c'] * 16 + ['a', 'b'],
        'exog_cat_2': pd.Categorical(['X', 'Y'] * 25)
    })

    transformer_exog = make_column_transformer(
                           (StandardScaler(), make_column_selector(dtype_include=np.number)),
                           remainder='passthrough',
                           verbose_feature_names_out=False,
                       ).set_output(transform='pandas')

    expected_metric = pd.DataFrame(
        data    = [['l1', 0.23700085444331465]],
        columns = ['levels', 'mean_absolute_error']
    )
    expected_predictions = pd.DataFrame({
        'l1': np.array([
            0.47568264, 0.47802318, 0.53233797, 0.64214284,
            0.56794786, 0.48509545, 0.52069729, 0.44968413,
            0.41865123, 0.4266115, 0.45018425, 0.43771902,
        ])},
        index=pd.RangeIndex(start=38, stop=50, step=1)
    )
    expected_predictions.insert(1, 'fold', [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2])
    expected_predictions = expected_df_to_long_format(
        expected_predictions, method='backtesting-predict'
    )

    forecaster = ForecasterDirectMultiVariate(
                     estimator            = CatBoostRegressor(
                         random_state=123, silent=True, allow_writing_files=False
                     ),
                     level                = 'l1',
                     lags                 = 3,
                     steps                = 4,
                     transformer_series   = None,
                     transformer_exog     = transformer_exog,
                     categorical_features = 'auto'
                 )

    cv = TimeSeriesFold(
            steps                 = 4,
            initial_train_size    = len(series_wide_range) - 12,
            window_size           = None,
            refit                 = False,
            fixed_train_size      = True,
            gap                   = 0,
            skip_folds            = None,
            allow_incomplete_fold = True,
            return_all_indexes    = False,
        )
    metrics_levels, backtest_predictions = backtesting_forecaster_multiseries(
                                               forecaster            = forecaster,
                                               series                = series_wide_range,
                                               cv                    = cv,
                                               levels                = 'l1',
                                               metric                = 'mean_absolute_error',
                                               add_aggregated_metric = False,
                                               exog                  = exog_cat,
                                               verbose               = False
                                           )

    expected_metric.insert(2, 'n_evaluated', [12])
    pd.testing.assert_frame_equal(expected_metric, metrics_levels)
    expected_predictions.insert(2, 'step', [1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4])
    expected_predictions.insert(3, 'y_true', [
        0.94416002, 0.50183668, 0.62395295, 0.1156184, 0.31728548, 0.41482621,
        0.86630916, 0.25045537, 0.48303426, 0.98555979, 0.51948512, 0.61289453
    ])
    pd.testing.assert_frame_equal(expected_predictions, backtest_predictions)


def test_output_backtesting_forecaster_multiseries_ForecasterRecursiveMultiSeries_refit_categorical_features_auto_with_mocked():
    """
    Test output of backtesting_forecaster_multiseries in
    ForecasterRecursiveMultiSeries with refit,
    categorical_features='auto', transformer_exog with StandardScaler for
    numeric columns, and exog with string and numeric columns.
    Estimator is XGBRegressor.
    """
    rng = np.random.default_rng(42)
    exog_cat = pd.DataFrame({
        'exog_num_1': rng.random(50),
        'exog_num_2': rng.random(50),
        'exog_cat_1': ['a', 'b', 'c'] * 16 + ['a', 'b'],
        'exog_cat_2': pd.Categorical(['X', 'Y'] * 25)
    })

    transformer_exog = make_column_transformer(
                           (StandardScaler(), make_column_selector(dtype_include=np.number)),
                           remainder='passthrough',
                           verbose_feature_names_out=False,
                       ).set_output(transform='pandas')

    expected_metric = pd.DataFrame(
        data    = [['l1', 0.269493279720122],
                   ['l2', 0.22613762662190753]],
        columns = ['levels', 'mean_absolute_error']
    )
    expected_predictions = pd.DataFrame({
        'l1': np.array([
            0.49824333, 0.67105716, 0.29293954, 0.58406109,
            0.57625026, 0.52408481, 0.57591301, 0.54558569,
            0.66793805, 0.48831999, 0.52280551, 0.43278226,
        ]),
        'l2': np.array([
            0.49705872, 0.52662873, 0.38692382, 0.58406109,
            0.59533119, 0.59411466, 0.37257951, 0.52243179,
            0.48343539, 0.52800667, 0.51363569, 0.47510642,
        ])},
        index=pd.RangeIndex(start=38, stop=50, step=1)
    )
    expected_predictions.insert(1, 'fold', [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2])
    expected_predictions = expected_df_to_long_format(
        expected_predictions, method='backtesting-predict'
    )

    forecaster = ForecasterRecursiveMultiSeries(
                     estimator            = XGBRegressor(
                                              n_estimators = 10,
                                              max_depth    = 2,
                                              random_state = 123,
                                              verbosity    = 0
                                          ),
                     lags                 = 3,
                     encoding             = 'ordinal',
                     transformer_series   = None,
                     transformer_exog     = transformer_exog,
                     categorical_features = 'auto'
                 )

    cv = TimeSeriesFold(
            steps                 = 4,
            initial_train_size    = len(series_dict_range['l1']) - 12,
            window_size           = None,
            refit                 = True,
            fixed_train_size      = False,
            gap                   = 0,
            skip_folds            = None,
            allow_incomplete_fold = True,
            return_all_indexes    = False,
        )

    metrics_levels, backtest_predictions = backtesting_forecaster_multiseries(
                                               forecaster            = forecaster,
                                               series                = series_dict_range,
                                               cv                    = cv,
                                               levels                = None,
                                               metric                = 'mean_absolute_error',
                                               add_aggregated_metric = False,
                                               exog                  = exog_cat,
                                               verbose               = False,
                                               suppress_warnings     = True
                                           )

    expected_metric.insert(2, 'n_evaluated', [12, 12])
    pd.testing.assert_frame_equal(expected_metric, metrics_levels)
    expected_predictions.insert(2, 'step', [
        1, 1, 2, 2, 3, 3, 4, 4, 1, 1, 2, 2, 3, 3, 4, 4, 1, 1, 2, 2, 3, 3, 4, 4
    ])
    expected_predictions.insert(3, 'y_true', [
        0.94416002, 0.30476807, 0.50183668, 0.39818568, 0.62395295, 0.70495883,
        0.1156184, 0.99535848, 0.31728548, 0.35591487, 0.41482621, 0.76254781,
        0.86630916, 0.59317692, 0.25045537, 0.6917018, 0.48303426, 0.15112745,
        0.98555979, 0.39887629, 0.51948512, 0.2408559, 0.61289453, 0.34345601
    ])
    pd.testing.assert_frame_equal(expected_predictions, backtest_predictions)


def test_output_backtesting_forecaster_multiseries_ForecasterDirectMultiVariate_refit_categorical_features_auto_with_mocked():
    """
    Test output of backtesting_forecaster_multiseries in
    ForecasterDirectMultiVariate with refit,
    categorical_features='auto', transformer_exog with StandardScaler for
    numeric columns, and exog with string and numeric columns.
    Estimator is LGBMRegressor.
    """
    rng = np.random.default_rng(42)
    exog_cat = pd.DataFrame({
        'exog_num_1': rng.random(50),
        'exog_num_2': rng.random(50),
        'exog_cat_1': ['a', 'b', 'c'] * 16 + ['a', 'b'],
        'exog_cat_2': pd.Categorical(['X', 'Y'] * 25)
    })

    transformer_exog = make_column_transformer(
                           (StandardScaler(), make_column_selector(dtype_include=np.number)),
                           remainder='passthrough',
                           verbose_feature_names_out=False,
                       ).set_output(transform='pandas')

    expected_metric = pd.DataFrame(
        data    = [['l1', 0.21879851179885978]],
        columns = ['levels', 'mean_absolute_error']
    )
    expected_predictions = pd.DataFrame({
        'l1': np.array([
            0.48800043, 0.48053, 0.47137008, 0.48606641,
            0.50533821, 0.50396381, 0.50131059, 0.49276926,
            0.55077197, 0.47710173, 0.52735778, 0.45638077,
        ])},
        index=pd.RangeIndex(start=38, stop=50, step=1)
    )
    expected_predictions.insert(1, 'fold', [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2])
    expected_predictions = expected_df_to_long_format(
        expected_predictions, method='backtesting-predict'
    )

    forecaster = ForecasterDirectMultiVariate(
                     estimator            = LGBMRegressor(random_state=123, verbose=-1),
                     level                = 'l1',
                     lags                 = 3,
                     steps                = 4,
                     transformer_series   = None,
                     transformer_exog     = transformer_exog,
                     categorical_features = 'auto'
                 )

    cv = TimeSeriesFold(
            steps                 = 4,
            initial_train_size    = len(series_wide_range) - 12,
            window_size           = None,
            refit                 = True,
            fixed_train_size      = False,
            gap                   = 0,
            skip_folds            = None,
            allow_incomplete_fold = True,
            return_all_indexes    = False,
        )
    metrics_levels, backtest_predictions = backtesting_forecaster_multiseries(
                                               forecaster            = forecaster,
                                               series                = series_wide_range,
                                               cv                    = cv,
                                               levels                = 'l1',
                                               metric                = 'mean_absolute_error',
                                               add_aggregated_metric = False,
                                               exog                  = exog_cat,
                                               verbose               = False
                                           )

    expected_metric.insert(2, 'n_evaluated', [12])
    pd.testing.assert_frame_equal(expected_metric, metrics_levels)
    expected_predictions.insert(2, 'step', [1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4])
    expected_predictions.insert(3, 'y_true', [
        0.94416002, 0.50183668, 0.62395295, 0.1156184, 0.31728548, 0.41482621,
        0.86630916, 0.25045537, 0.48303426, 0.98555979, 0.51948512, 0.61289453
    ])
    pd.testing.assert_frame_equal(expected_predictions, backtest_predictions)


# ******************************************************************************
# * Test backtesting ForecasterRecursiveMultiSeries with NaN values            *
# ******************************************************************************

@pytest.mark.parametrize(
    'n_jobs', [1, 2], ids=lambda n_jobs: f'n_jobs: {n_jobs}'
)
def test_output_backtesting_forecaster_multiseries_ForecasterRecursiveMultiSeries_fold_skipped_when_no_levels_to_predict(n_jobs):
    """
    Test output of backtesting_forecaster_multiseries for
    ForecasterRecursiveMultiSeries when the last window of a fold has NaN
    values in every level to predict. Since the estimator does not natively
    support NaN, the levels are dropped from the last window, the fold is
    skipped and a MissingValuesWarning is raised. The warning is raised after
    the backtesting, so it is not lost when the folds run in parallel.
    """

    series_nan = series_wide_range.copy()
    series_nan.loc[44, 'l1'] = np.nan

    forecaster = ForecasterRecursiveMultiSeries(
                     estimator          = Ridge(random_state=123),
                     lags               = 3,
                     encoding           = 'ordinal',
                     transformer_series = None
                 )
    cv = TimeSeriesFold(
             steps              = 4,
             initial_train_size = len(series_nan) - 12,
             refit              = False,
             fixed_train_size   = False
         )

    warn_msg = re.escape(
        "  - Missing values in the last window, Ridge does not support them: "
        "'l1' (folds 2)."
    )
    with pytest.warns(MissingValuesWarning, match=warn_msg):
        metrics_levels, backtest_predictions = backtesting_forecaster_multiseries(
                                                   forecaster            = forecaster,
                                                   series                = series_nan,
                                                   cv                    = cv,
                                                   levels                = 'l1',
                                                   metric                = 'mean_absolute_error',
                                                   add_aggregated_metric = False,
                                                   exog                  = None,
                                                   n_jobs                = n_jobs,
                                                   verbose               = False
                                               )

    expected_metric = pd.DataFrame(
        data    = [['l1', 0.21148867432147175]],
        columns = ['levels', 'mean_absolute_error'],
    )
    expected_predictions = pd.DataFrame({
        'l1': np.array([
            0.4961012894532394, 0.4762514905324425,
            0.4970258308636784, 0.4932044610880632,
            0.4845186054377790, 0.5085629486010284,
            np.nan,             0.4917491259727923,
        ])},
        index = pd.RangeIndex(start=38, stop=46, step=1),
    )
    expected_predictions.insert(1, 'fold', [0, 0, 0, 0, 1, 1, 1, 1])
    expected_predictions = expected_df_to_long_format(
        expected_predictions, method='backtesting-predict'
    )

    expected_metric.insert(2, 'n_evaluated', [7])
    pd.testing.assert_frame_equal(expected_metric, metrics_levels)
    expected_predictions.insert(2, 'step', [1, 2, 3, 4, 1, 2, 3, 4])
    expected_predictions.insert(3, 'y_true', [
        0.94416002, 0.50183668, 0.62395295, 0.1156184, 0.31728548, 0.41482621, np.nan,
        0.25045537
    ])
    pd.testing.assert_frame_equal(expected_predictions, backtest_predictions)
    assert 2 not in backtest_predictions['fold'].to_numpy()


@pytest.mark.parametrize(
    'suppress_warnings', [False, True], ids=lambda sw: f'suppress_warnings: {sw}'
)
def test_output_backtesting_forecaster_multiseries_ForecasterRecursiveMultiSeries_MissingValuesWarning_when_level_never_predicted(suppress_warnings):
    """
    Test backtesting_forecaster_multiseries for ForecasterRecursiveMultiSeries
    when a series is shorter than the window size, so it is never predicted.
    A MissingValuesWarning names it (unless `suppress_warnings=True`), its
    metrics are NaN and the aggregated metrics are computed without it.
    """

    series = {
        'l1': series_dict_range['l1'],
        'l2': series_dict_range['l2'].iloc[-4:],
    }
    forecaster = ForecasterRecursiveMultiSeries(
                     estimator          = Ridge(random_state=123),
                     lags               = 3,
                     window_features    = RollingFeatures(stats='mean', window_sizes=5),
                     encoding           = 'ordinal',
                     transformer_series = None
                 )
    cv = TimeSeriesFold(
             steps              = 4,
             initial_train_size = len(series['l1']) - 12,
             refit              = True
         )

    warn_msg = re.escape(
        "  - Too short for the `window_size` (5) in the training set: "
        "'l2' (never predicted)."
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        metrics_levels, backtest_predictions = backtesting_forecaster_multiseries(
                                                   forecaster        = forecaster,
                                                   series            = series,
                                                   cv                = cv,
                                                   metric            = 'mean_absolute_error',
                                                   n_jobs            = 1,
                                                   show_progress     = False,
                                                   suppress_warnings = suppress_warnings
                                               )
    caught = [
        str(w.message) for w in caught if issubclass(w.category, MissingValuesWarning)
    ]
    if suppress_warnings:
        assert caught == []
    else:
        assert len(caught) == 1
        assert re.search(warn_msg, caught[0])

    assert metrics_levels['levels'].tolist() == [
        'l1', 'l2', 'average', 'weighted_average', 'pooling'
    ]
    assert np.isnan(metrics_levels.loc[1, 'mean_absolute_error'])
    np.testing.assert_allclose(
        metrics_levels.loc[2:, 'mean_absolute_error'].to_numpy(),
        np.repeat(metrics_levels.loc[0, 'mean_absolute_error'], 3)
    )
    assert backtest_predictions['level'].unique().tolist() == ['l1']


@pytest.mark.parametrize(
    'series_type', ['dict', 'DataFrame'], ids=lambda st: f'series_type: {st}'
)
def test_output_backtesting_forecaster_multiseries_ForecasterRecursiveMultiSeries_series_with_window_size_values_in_train(series_type):
    """
    Test backtesting_forecaster_multiseries for ForecasterRecursiveMultiSeries
    when a series has exactly `window_size` values in the training set of a
    fold. It is left out of that fold, as `fit` needs more than `window_size`
    values, and a MissingValuesWarning names it. 'l2' starts at position 35,
    so it has 3 values (`window_size`) in the training set of fold 0.
    """

    series = {
        'l1': series_dict_range['l1'],
        'l2': series_dict_range['l2'].iloc[-15:],
    }
    if series_type == 'DataFrame':
        series = pd.DataFrame(series)
    forecaster = ForecasterRecursiveMultiSeries(
                     estimator          = Ridge(random_state=123),
                     lags               = 3,
                     encoding           = 'ordinal',
                     transformer_series = None
                 )
    cv = TimeSeriesFold(
             steps              = 4,
             initial_train_size = 38,
             refit              = True
         )

    warn_msg = re.escape(
        "  - Too short for the `window_size` (3) in the training set: "
        "'l2' (folds 0)."
    )
    with pytest.warns(MissingValuesWarning, match=warn_msg):
        metrics_levels, backtest_predictions = backtesting_forecaster_multiseries(
                                                   forecaster    = forecaster,
                                                   series        = series,
                                                   cv            = cv,
                                                   metric        = 'mean_absolute_error',
                                                   n_jobs        = 1,
                                                   show_progress = False
                                               )

    expected_metric = pd.DataFrame(
        data = {
            'levels': ['l1', 'l2', 'average', 'weighted_average', 'pooling'],
            'mean_absolute_error': [
                0.19938932460999484, 0.2283967486471236, 0.2138930366285592,
                0.21099229422484633, 0.21099229422484633
            ]
        }
    )
    expected_predictions = pd.DataFrame(
        data = {
            'level': ['l1', 'l1', 'l1', 'l1'] + ['l1', 'l2'] * 8,
            'fold': [0, 0, 0, 0] + [1] * 8 + [2] * 8,
            'pred': [
                0.527352157729845, 0.4611455074452208, 0.530859515656855,
                0.5051073113947905, 0.38377517831780966, 0.6936077075649952,
                0.4748045253920008, 0.5964029171300466, 0.4934104486336531,
                0.5846510900908921, 0.4843959809635463, 0.5966003633890359,
                0.4489844872817164, 0.5928812629546099, 0.46106455277509606,
                0.5879478033668082, 0.48919093602201746, 0.5843272729969948,
                0.4824505452038054, 0.5888683029035551
            ]
        },
        index = pd.Index(
            [38, 39, 40, 41, 42, 42, 43, 43, 44, 44, 45, 45, 46, 46, 47, 47,
             48, 48, 49, 49]
        )
    )

    expected_metric.insert(2, 'n_evaluated', [12, 8, 20, 20, 20])
    pd.testing.assert_frame_equal(expected_metric, metrics_levels)
    expected_predictions.insert(2, 'step', [
        1, 2, 3, 4, 1, 1, 2, 2, 3, 3, 4, 4, 1, 1, 2, 2, 3, 3, 4, 4
    ])
    expected_predictions.insert(3, 'y_true', [
        0.94416002, 0.50183668, 0.62395295, 0.1156184, 0.31728548, 0.35591487,
        0.41482621, 0.76254781, 0.86630916, 0.59317692, 0.25045537, 0.6917018,
        0.48303426, 0.15112745, 0.98555979, 0.39887629, 0.51948512, 0.2408559,
        0.61289453, 0.34345601
    ])
    pd.testing.assert_frame_equal(expected_predictions, backtest_predictions)


@pytest.mark.parametrize(
    'refit, expected_mae, expected_pred',
    [
        (
            False,
            0.23058579677470523,
            [
                0.5111685415023672, 0.4576320880057068, 0.5028940906700193,
                0.48951366694397264, 0.4840673484803482, 0.47386562047358355,
                0.48278929675931237, 0.4828753603381954, 0.48568433023101965,
                0.4861758512165585, 0.46858792622859635, 0.4914694579546538,
                0.49205222588666714, 0.485298516839881, 0.4860152229125711
            ]
        ),
        (
            True,
            0.23523349990681713,
            [
                0.5111685415023672, 0.4576320880057068, 0.5028940906700193,
                0.48951366694397264, 0.4840673484803482, 0.47670848582087594,
                0.4708052692196205, 0.45984718810917186, 0.4583735769695982,
                0.45956880210695206, 0.4903597399065393, 0.4898175896808835,
                0.503596577052183, 0.5069762968907888, 0.5059015282951356
            ]
        ),
    ],
    ids=['refit: False', 'refit: True']
)
@pytest.mark.parametrize(
    'series_type', ['dict', 'long'], ids=lambda st: f'series_type: {st}'
)
def test_output_backtesting_forecaster_multiseries_ForecasterRecursiveMultiSeries_initial_train_size_greater_than_longest_series(series_type, refit, expected_mae, expected_pred):
    """
    Test backtesting_forecaster_multiseries for ForecasterRecursiveMultiSeries
    when the series do not cover the same period and `initial_train_size` (35)
    is greater than the length of the longest series (30) but smaller than the
    span of the series (50), over which the folds are built. 'l1' ends before
    the end of the training set, so it is never predicted and its metric is
    NaN. The long format DataFrame without missing values is converted to the
    same dict of series.
    """

    series = series_dict_dt_different_periods
    if series_type == 'long':
        series = reshape_series_wide_to_long(pd.DataFrame(series)).dropna()
    forecaster = ForecasterRecursiveMultiSeries(
                     estimator          = Ridge(random_state=123),
                     lags               = 3,
                     encoding           = 'ordinal',
                     transformer_series = None
                 )
    cv = TimeSeriesFold(
             steps              = 5,
             initial_train_size = 35,
             refit              = refit
         )

    metrics_levels, backtest_predictions = backtesting_forecaster_multiseries(
                                               forecaster        = forecaster,
                                               series            = series,
                                               cv                = cv,
                                               metric            = 'mean_absolute_error',
                                               n_jobs            = 1,
                                               show_progress     = False,
                                               suppress_warnings = True
                                           )

    expected_metric = pd.DataFrame(
        data = {
            'levels': ['l1', 'l2', 'average', 'weighted_average', 'pooling'],
            'mean_absolute_error': [np.nan] + [expected_mae] * 4
        }
    )
    expected_predictions = pd.DataFrame(
        data = {
            'level': ['l2'] * 15,
            'fold': [0] * 5 + [1] * 5 + [2] * 5,
            'pred': expected_pred
        },
        index = pd.DatetimeIndex(
                    pd.date_range(start='2020-02-05', periods=15, freq='D'),
                    freq=None
                )
    )

    expected_metric.insert(2, 'n_evaluated', [0, 15, 15, 15, 15])
    pd.testing.assert_frame_equal(expected_metric, metrics_levels)
    expected_predictions.insert(2, 'step', [
        1, 2, 3, 4, 5, 1, 2, 3, 4, 5, 1, 2, 3, 4, 5
    ])
    expected_predictions.insert(3, 'y_true', [
        0.84167, 0.35739757, 0.04359146, 0.30476807, 0.39818568, 0.70495883,
        0.99535848, 0.35591487, 0.76254781, 0.59317692, 0.6917018, 0.15112745,
        0.39887629, 0.2408559, 0.34345601
    ])
    pd.testing.assert_frame_equal(expected_predictions, backtest_predictions)


@pytest.mark.parametrize(
    "estimator",
    [LinearRegression(), HistGradientBoostingRegressor(max_iter=5, random_state=123)],
    ids=lambda estimator: f"estimator: {type(estimator).__name__}"
)
def test_backtesting_forecaster_multiseries_ForecasterRecursiveMultiSeries_MissingValuesWarning_when_NaN_last_window_and_differentiation(
    estimator
):
    """
    Test backtesting_forecaster_multiseries for ForecasterRecursiveMultiSeries
    with differentiation when the last value of the last window of a fold has
    a missing value, from which the differentiation is reverted. The level is
    dropped from that fold even if the estimator supports NaN natively, the
    MissingValuesWarning gives differentiation as the reason, and the other
    levels are predicted. The backtesting does not raise, although `predict`
    with that last window would.
    """

    series = {
        'l1': series_dict_range['l1'].copy(),
        'l2': series_dict_range['l2'],
    }
    series['l1'].iloc[44] = np.nan
    forecaster = ForecasterRecursiveMultiSeries(
                     estimator          = estimator,
                     lags               = 3,
                     differentiation    = 1,
                     encoding           = 'ordinal',
                     transformer_series = None
                 )
    cv = TimeSeriesFold(
             steps              = 4,
             initial_train_size = len(series['l1']) - 12,
             refit              = False
         )

    warn_msg = re.escape(
        "  - Missing values in the last window, they are not allowed with "
        "differentiation: 'l1' (folds 2)."
    )
    with pytest.warns(MissingValuesWarning, match=warn_msg):
        _, backtest_predictions = backtesting_forecaster_multiseries(
                                      forecaster    = forecaster,
                                      series        = series,
                                      cv            = cv,
                                      metric        = 'mean_absolute_error',
                                      n_jobs        = 1,
                                      show_progress = False
                                  )

    folds_l1 = backtest_predictions.loc[backtest_predictions['level'] == 'l1', 'fold']
    folds_l2 = backtest_predictions.loc[backtest_predictions['level'] == 'l2', 'fold']
    assert 2 not in folds_l1.to_numpy()
    assert 2 in folds_l2.to_numpy()


# ******************************************************************************
# * Test backtesting ForecasterDirectMultiVariate with NaN values              *
# ******************************************************************************

@pytest.mark.parametrize(
    "estimator",
    [Ridge(random_state=123), HistGradientBoostingRegressor(max_iter=5, random_state=123)],
    ids=lambda estimator: f"estimator: {type(estimator).__name__}"
)
def test_backtesting_forecaster_multiseries_ForecasterDirectMultiVariate_NaN_last_value_before_fold_and_differentiation(
    estimator
):
    """
    Test backtesting_forecaster_multiseries for ForecasterDirectMultiVariate
    with differentiation when the last value of the level before a fold is
    NaN. No predictor reads it (`lags=[3]`), but the differentiation is
    reverted from it, so the predictions of that fold are NaN, with any
    estimator. The backtesting does not raise, although `predict` would: they
    are left out of the metric with a MissingValuesWarning and the other folds
    are evaluated.
    """

    series_nan = series_wide_range.copy()
    series_nan.loc[41, 'l1'] = np.nan

    forecaster = ForecasterDirectMultiVariate(
                     estimator          = estimator,
                     level              = 'l1',
                     lags               = [3],
                     steps              = 4,
                     differentiation    = 1,
                     transformer_series = None
                 )
    cv = TimeSeriesFold(
             steps              = 4,
             initial_train_size = len(series_nan) - 12,
             refit              = False
         )

    warn_msg = re.escape(
        "Some predictions are NaN at dates with observed values, so the "
        "metrics leave them out. NaN predictions per series: "
        "{'l1': 4} (4 in total)."
    )
    with pytest.warns(MissingValuesWarning, match=warn_msg):
        metrics_levels, backtest_predictions = backtesting_forecaster_multiseries(
                                                   forecaster    = forecaster,
                                                   series        = series_nan,
                                                   cv            = cv,
                                                   metric        = 'mean_absolute_error',
                                                   n_jobs        = 1,
                                                   show_progress = False
                                               )

    is_nan_fold = backtest_predictions.groupby('fold')['pred'].apply(
        lambda pred: pred.isna().all()
    )
    np.testing.assert_array_equal(is_nan_fold.to_numpy(), [False, True, False])
    assert not metrics_levels['mean_absolute_error'].isna().any()
    assert forecaster._allow_nan_predictions is False



def test_output_backtesting_forecaster_multiseries_ForecasterDirectMultiVariate_no_refit_y_with_NaN_dropna_False():
    """
    Test output of backtesting_forecaster_multiseries for
    ForecasterDirectMultiVariate with refit=False, series containing NaN
    values, and dropna_from_series=False.
    """

    series_nan = series_wide_range.copy()
    series_nan.loc[5, 'l1'] = np.nan
    series_nan.loc[15, 'l1'] = np.nan
    series_nan.loc[25, 'l1'] = np.nan
    series_nan.loc[10, 'l2'] = np.nan
    series_nan.loc[20, 'l2'] = np.nan
    series_nan.loc[30, 'l2'] = np.nan

    forecaster = ForecasterDirectMultiVariate(
                     estimator          = HistGradientBoostingRegressor(random_state=123),
                     level              = 'l1',
                     lags               = 3,
                     steps              = 4,
                     transformer_series = None,
                     dropna_from_series = False,
                 )
    cv = TimeSeriesFold(
             steps              = 4,
             initial_train_size = len(series_nan) - 12,
             refit              = False,
             fixed_train_size   = True,
         )

    with pytest.warns(MissingValuesWarning):
        metrics_levels, backtest_predictions = backtesting_forecaster_multiseries(
                                                   forecaster            = forecaster,
                                                   series                = series_nan,
                                                   cv                    = cv,
                                                   levels                = 'l1',
                                                   metric                = 'mean_absolute_error',
                                                   add_aggregated_metric = False,
                                                   exog                  = None,
                                                   verbose               = False,
                                               )

    expected_metric = pd.DataFrame(
        data    = [['l1', 0.21312112322701152]],
        columns = ['levels', 'mean_absolute_error'],
    )
    expected_predictions = pd.DataFrame({
        'l1': np.array([
            0.4873087227586208, 0.4790654968965517,
            0.4689579913793103, 0.483105697,
            0.4873087227586208, 0.4790654968965517,
            0.4689579913793103, 0.483105697,
            0.4873087227586208, 0.4790654968965517,
            0.4689579913793103, 0.483105697,
        ])},
        index = pd.RangeIndex(start=38, stop=50, step=1),
    )
    expected_predictions.insert(1, 'fold', [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2])
    expected_predictions = expected_df_to_long_format(
        expected_predictions, method='backtesting-predict'
    )

    expected_metric.insert(2, 'n_evaluated', [12])
    pd.testing.assert_frame_equal(expected_metric, metrics_levels)
    expected_predictions.insert(2, 'step', [1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4])
    expected_predictions.insert(3, 'y_true', [
        0.94416002, 0.50183668, 0.62395295, 0.1156184, 0.31728548, 0.41482621,
        0.86630916, 0.25045537, 0.48303426, 0.98555979, 0.51948512, 0.61289453
    ])
    pd.testing.assert_frame_equal(expected_predictions, backtest_predictions)


def test_output_backtesting_forecaster_multiseries_ForecasterDirectMultiVariate_refit_y_with_NaN_dropna_True():
    """
    Test output of backtesting_forecaster_multiseries for
    ForecasterDirectMultiVariate with refit=True, series containing NaN
    values, and dropna_from_series=True.
    """

    series_nan = series_wide_range.copy()
    series_nan.loc[5, 'l1'] = np.nan
    series_nan.loc[15, 'l1'] = np.nan
    series_nan.loc[25, 'l1'] = np.nan
    series_nan.loc[10, 'l2'] = np.nan
    series_nan.loc[20, 'l2'] = np.nan
    series_nan.loc[30, 'l2'] = np.nan

    forecaster = ForecasterDirectMultiVariate(
                     estimator          = HistGradientBoostingRegressor(random_state=123),
                     level              = 'l1',
                     lags               = 3,
                     steps              = 4,
                     transformer_series = None,
                     dropna_from_series = True,
                 )
    cv = TimeSeriesFold(
             steps              = 4,
             initial_train_size = len(series_nan) - 12,
             refit              = True,
             fixed_train_size   = False,
         )

    with pytest.warns(MissingValuesWarning):
        metrics_levels, backtest_predictions = backtesting_forecaster_multiseries(
                                                   forecaster            = forecaster,
                                                   series                = series_nan,
                                                   cv                    = cv,
                                                   levels                = 'l1',
                                                   metric                = 'mean_absolute_error',
                                                   add_aggregated_metric = False,
                                                   exog                  = None,
                                                   verbose               = False,
                                               )

    expected_metric = pd.DataFrame(
        data    = [['l1', 0.20841431023260296]],
        columns = ['levels', 'mean_absolute_error'],
    )
    expected_predictions = pd.DataFrame({
        'l1': np.array([
            0.4947006199999999, 0.5126037609090908,
            0.511231816923077, 0.5019408742857142,
            0.5345245686666666, 0.5602919026666665,
            0.5652560252941177, 0.511818905,
            0.5040295810526316, 0.5197927147368421,
            0.5392091276190477, 0.5028007504545454,
        ])},
        index = pd.RangeIndex(start=38, stop=50, step=1),
    )
    expected_predictions.insert(1, 'fold', [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2])
    expected_predictions = expected_df_to_long_format(
        expected_predictions, method='backtesting-predict'
    )

    expected_metric.insert(2, 'n_evaluated', [12])
    pd.testing.assert_frame_equal(expected_metric, metrics_levels)
    expected_predictions.insert(2, 'step', [1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4])
    expected_predictions.insert(3, 'y_true', [
        0.94416002, 0.50183668, 0.62395295, 0.1156184, 0.31728548, 0.41482621,
        0.86630916, 0.25045537, 0.48303426, 0.98555979, 0.51948512, 0.61289453
    ])
    pd.testing.assert_frame_equal(expected_predictions, backtest_predictions)


def test_output_backtesting_forecaster_multiseries_ForecasterDirectMultiVariate_fold_with_NaN_predictions():
    """
    Test output of backtesting_forecaster_multiseries for
    ForecasterDirectMultiVariate when the last window of an intermediate fold
    has NaN values and the estimator does not natively support NaN. All series
    are needed to create the predictors, so no series is dropped from the last
    window, the fold is not skipped and the backtesting completes returning
    NaN predictions for that fold: the linear model does not raise during
    backtesting, although its `predict` would. They are left out of the metric
    with a MissingValuesWarning.
    """

    series_nan = series_wide_range.copy()
    series_nan.loc[40, 'l1'] = np.nan

    forecaster = ForecasterDirectMultiVariate(
                     estimator          = Ridge(random_state=123),
                     level              = 'l1',
                     lags               = 3,
                     steps              = 4,
                     transformer_series = None
                 )
    cv = TimeSeriesFold(
             steps              = 4,
             initial_train_size = len(series_nan) - 16,
             refit              = False,
             fixed_train_size   = False
         )

    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        metrics_levels, backtest_predictions = backtesting_forecaster_multiseries(
                                                   forecaster            = forecaster,
                                                   series                = series_nan,
                                                   cv                    = cv,
                                                   levels                = 'l1',
                                                   metric                = 'mean_absolute_error',
                                                   add_aggregated_metric = False,
                                                   exog                  = None,
                                                   n_jobs                = 1,
                                                   verbose               = False
                                               )

    warnings_raised = [
        str(x.message) for x in w if issubclass(x.category, MissingValuesWarning)
    ]
    assert any(
        message.startswith("`last_window` has missing values.")
        for message in warnings_raised
    )
    assert any(
        message.startswith(
            "Some predictions are NaN at dates with observed values, so the "
            "metrics leave them out. NaN predictions per series: "
            "{'l1': 4} (4 in total)."
        )
        for message in warnings_raised
    )

    expected_metric = pd.DataFrame(
        data    = [['l1', 0.21065943446368085]],
        columns = ['levels', 'mean_absolute_error'],
    )
    expected_predictions = pd.DataFrame({
        'l1': np.array([
            0.4914538253922444, 0.4690761387884539,
            0.4730699903679380, 0.4740563503065898,
            0.5474057777694645, 0.4445022567742973,
            np.nan,             0.4785673459652775,
            np.nan,             np.nan,
            np.nan,             np.nan,
            0.4176191332253270, 0.5212932254208245,
            0.4283422880142777, 0.4219928299026436,
        ])},
        index = pd.RangeIndex(start=34, stop=50, step=1),
    )
    expected_predictions.insert(
        1, 'fold', [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3]
    )
    expected_predictions = expected_df_to_long_format(
        expected_predictions, method='backtesting-predict'
    )

    expected_metric.insert(2, 'n_evaluated', [11])
    pd.testing.assert_frame_equal(expected_metric, metrics_levels)
    expected_predictions.insert(2, 'step', [
        1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4
    ])
    expected_predictions.insert(3, 'y_true', [
        0.42583029, 0.31226122, 0.42635131, 0.89338916, 0.94416002, 0.50183668, np.nan,
        0.1156184, 0.31728548, 0.41482621, 0.86630916, 0.25045537, 0.48303426,
        0.98555979, 0.51948512, 0.61289453
    ])
    pd.testing.assert_frame_equal(expected_predictions, backtest_predictions)



@pytest.mark.parametrize(
    "exog_format",
    ['wide', 'dict'],
    ids=lambda exog_format: f'exog_format: {exog_format}'
)
def test_output_backtesting_forecaster_multiseries_when_exog_index_is_descending(
    exog_format
):
    """
    Test output of backtesting_forecaster_multiseries in ForecasterRecursiveMultiSeries
    when exog has the dates in descending order is the same as with the exog
    sorted. Before, the exog of each fold was empty and the backtesting raised
    a ValueError.
    """
    if exog_format == 'wide':
        series = series_wide_dt
        exog_sorted = pd.DataFrame(
            {'exog_1': np.random.default_rng(123).normal(size=len(series_wide_dt))},
            index=series_wide_dt.index
        )
        exog_descending = exog_sorted.iloc[::-1]
    else:
        series = series_dict_nans
        exog_sorted = exog_dict_nans
        exog_descending = {k: v.iloc[::-1] for k, v in exog_dict_nans.items()}

    cv = TimeSeriesFold(
             initial_train_size = 30 if exog_format == 'wide' else 213,
             steps              = 5 if exog_format == 'wide' else 24,
             refit              = True
         )
    results = []
    for exog_input in [exog_sorted, exog_descending]:
        forecaster = ForecasterRecursiveMultiSeries(
            estimator=LGBMRegressor(
                n_estimators=5, max_depth=2, random_state=123, verbose=-1
            ),
            lags=3
        )
        results.append(
            backtesting_forecaster_multiseries(
                forecaster        = forecaster,
                series            = series,
                exog              = exog_input,
                cv                = cv,
                metric            = 'mean_absolute_error',
                show_progress     = False,
                suppress_warnings = True
            )
        )

    pd.testing.assert_frame_equal(results[1][0], results[0][0])
    pd.testing.assert_frame_equal(results[1][1], results[0][1])


@pytest.mark.parametrize(
    "encoding",
    ['ordinal', 'onehot'],
    ids=lambda encoding: f'encoding: {encoding}'
)
def test_output_backtesting_forecaster_multiseries_when_series_names_are_integers(
    encoding
):
    """
    Test output of backtesting_forecaster_multiseries in ForecasterRecursiveMultiSeries
    when the series names are integers, as the ones created by
    `reshape_series_long_to_dict` from a long DataFrame with numeric ids. The
    metrics and predictions are the same as with the names as strings and the
    names are kept as integers. Before, the backtesting raised a `KeyError`.
    """
    series = {
        1: series_dict_dt['l1'].rename(1),
        2: series_dict_dt['l2'].rename(2)
    }
    forecaster = ForecasterRecursiveMultiSeries(
        LinearRegression(), lags=3, encoding=encoding
    )
    cv = TimeSeriesFold(steps=5, initial_train_size=40, refit=False)

    metrics, predictions = backtesting_forecaster_multiseries(
        forecaster    = forecaster,
        series        = series,
        cv            = cv,
        metric        = 'mean_absolute_error',
        show_progress = False
    )

    expected_metrics = pd.DataFrame({
        'levels': [1, 2, 'average', 'weighted_average', 'pooling'],
        'mean_absolute_error': np.array([
            0.2071456247444594, 0.2242160940398036, 0.2156808593921315,
            0.2156808593921315, 0.2156808593921315
        ])
    })
    expected_predictions = pd.DataFrame(
        {
            'level': [1, 2] * 10,
            'fold': [0] * 10 + [1] * 10,
            'pred': np.array([
                0.4838470062178786, 0.4984020716112409, 0.4985425453945824,
                0.4999841624947072, 0.5048793011305956, 0.4953885607318123,
                0.5050021996178055, 0.4939484472925253, 0.504623511306379,
                0.493993299902761, 0.537836917897548, 0.4931196094888395,
                0.4944517290071737, 0.4875724334903236, 0.4988081780848004,
                0.4926317359825896, 0.5041335497623162, 0.4942550064154284,
                0.5048260302317367, 0.4942474745679556
            ])
        },
        index=pd.date_range('2020-02-10', periods=10, freq='D').repeat(2)
    )

    expected_metrics.insert(2, 'n_evaluated', [10, 10, 20, 20, 20])
    pd.testing.assert_frame_equal(metrics, expected_metrics)
    expected_predictions.insert(2, 'step', [
        1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5
    ])
    expected_predictions.insert(3, 'y_true', [
        0.62395295, 0.70495883, 0.1156184, 0.99535848, 0.31728548, 0.35591487,
        0.41482621, 0.76254781, 0.86630916, 0.59317692, 0.25045537, 0.6917018,
        0.48303426, 0.15112745, 0.98555979, 0.39887629, 0.51948512, 0.2408559,
        0.61289453, 0.34345601
    ])
    pd.testing.assert_frame_equal(predictions, expected_predictions)


def test_backtesting_forecaster_multiseries_cv_differentiation_is_ignored_with_dict_differentiation():
    """
    Test that `differentiation` of the cv has no effect when the forecaster has
    a dict as `differentiation`: a value different from the maximum order gives
    the same output as `None`, and the cv is not modified.
    """
    forecaster = ForecasterRecursiveMultiSeries(
        estimator=Ridge(random_state=123),
        lags=3,
        differentiation={'l1': 1, 'l2': 2, '_unknown_level': 1},
    )
    cv = TimeSeriesFold(steps=5, initial_train_size=30, refit=True, verbose=False)
    with pytest.warns(FutureWarning, match="`differentiation` is deprecated"):
        cv_explicit = TimeSeriesFold(
            steps=5, initial_train_size=30, refit=True, differentiation=1,
            verbose=False
        )

    metrics, predictions = backtesting_forecaster_multiseries(
        forecaster=forecaster, series=series_dict_range, cv=cv,
        metric='mean_absolute_error', show_progress=False
    )
    metrics_explicit, predictions_explicit = backtesting_forecaster_multiseries(
        forecaster=forecaster, series=series_dict_range, cv=cv_explicit,
        metric='mean_absolute_error', show_progress=False
    )

    pd.testing.assert_frame_equal(metrics, metrics_explicit)
    pd.testing.assert_frame_equal(predictions, predictions_explicit)
    assert cv.differentiation is None
    assert cv.window_size is None


# ******************************************************************************
# * Test backtesting multiseries with folds without series to train or predict *
# ******************************************************************************

def make_series_end_start(start):
    """
    Panel where 'l1' and 'l2' end at position 17 (retired products) and 'l3'
    starts at position `start` (a product launched later). With
    `initial_train_size=10`, `steps=5` and `fixed_train_size=True`, the
    training set of fold k covers the positions 5k to 5k + 9 and its test set
    the positions 5k + 10 to 5k + 14.
    """
    return {
        'l1': series_dict_range['l1'].iloc[:18],
        'l2': series_dict_range['l2'].iloc[:18],
        'l3': series_dict_range['l1'].iloc[start:].rename('l3'),
    }


def run_backtesting_counting_fits(series, refit, levels=None):
    """
    Run backtesting_forecaster_multiseries with a ForecasterRecursiveMultiSeries
    and return its output, the number of calls to `fit` and the messages of
    the MissingValuesWarnings raised.
    """
    forecaster = ForecasterRecursiveMultiSeries(
                     estimator          = Ridge(random_state=123),
                     lags               = 3,
                     encoding           = 'ordinal',
                     transformer_series = None
                 )
    cv = TimeSeriesFold(
             steps              = 5,
             initial_train_size = 10,
             refit              = refit,
             fixed_train_size   = True
         )
    fit = ForecasterRecursiveMultiSeries.fit
    with patch.object(
        ForecasterRecursiveMultiSeries, 'fit', autospec=True, side_effect=fit
    ) as mock_fit, warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        metrics_levels, backtest_predictions = backtesting_forecaster_multiseries(
                                                   forecaster    = forecaster,
                                                   series        = series,
                                                   cv            = cv,
                                                   levels        = levels,
                                                   metric        = 'mean_absolute_error',
                                                   n_jobs        = 1,
                                                   show_progress = False
                                               )
    messages = [
        str(w.message) for w in caught if issubclass(w.category, MissingValuesWarning)
    ]

    return metrics_levels, backtest_predictions, mock_fit.call_count, messages


@pytest.mark.parametrize(
    'start, expected_mae, expected_n_evaluated, expected_levels_folds, expected_n_fits, expected_warn',
    [
        # No series to train: the training set of fold 7 (positions 35 to 44)
        # is after the end of 'l1' and 'l2' and before the start of 'l3'.
        (46,
         [0.25541948249719515, 0.24239211060510774, np.nan,
          0.24890579655115144, 0.24890579655115144, 0.24890579655115147],
         [8, 8, 0, 16, 16, 16],
         {0: ['l1', 'l2'], 1: ['l1', 'l2']},
         2,
         "  - Too short for the `window_size` (3) in the training set: "
         "'l3' (never predicted).\n"
         "\nFolds skipped, no level can be predicted in them: 7."),
        # No series to predict: 'l1' and 'l2' are in the training set of fold 2
        # but have no last window, 'l3' starts at the test start of fold 2.
        (20,
         [0.25541948249719515, 0.24239211060510774, 0.22122118084516976,
          0.23967759131582422, 0.23202493331579677, 0.2320249333157968],
         [8, 8, 25, 41, 41, 41],
         {0: ['l1', 'l2'], 1: ['l1', 'l2'], 3: ['l3'], 4: ['l3'], 5: ['l3'],
          6: ['l3'], 7: ['l3']},
         7,
         "  - Too short for the `window_size` (3) in the training set: "
         "'l3' (folds 2).\n"
         "\nFolds skipped, no level can be predicted in them: 2."),
    ],
    ids=['start: 46, no series to train', 'start: 20, no series to predict']
)
def test_output_backtesting_forecaster_multiseries_ForecasterRecursiveMultiSeries_fold_skipped_when_no_series_to_train_or_predict(
    start, expected_mae, expected_n_evaluated,
    expected_levels_folds, expected_n_fits, expected_warn
):
    """
    Test backtesting_forecaster_multiseries for ForecasterRecursiveMultiSeries
    with refit and `fixed_train_size=True` when a fold has no series to train
    (`fit` would receive an empty dict) or no series with a last window to
    predict. The fold is skipped, the forecaster is not fitted in the folds
    without predictions, and a MissingValuesWarning lists the skipped folds
    in which a level has observed values. The metrics of each level and the
    aggregated metrics only include the predicted folds.
    """
    series = make_series_end_start(start)

    metrics_levels, backtest_predictions, n_fits, messages = (
        run_backtesting_counting_fits(series=series, refit=True)
    )

    expected_metric = pd.DataFrame({
        'levels': ['l1', 'l2', 'l3', 'average', 'weighted_average', 'pooling'],
        'mean_absolute_error': expected_mae,
        'n_evaluated': expected_n_evaluated
    })
    levels_folds = {
        fold: levels.tolist()
        for fold, levels in backtest_predictions.groupby('fold')['level'].unique().items()
    }

    pd.testing.assert_frame_equal(expected_metric, metrics_levels)
    assert levels_folds == expected_levels_folds
    assert n_fits == expected_n_fits
    assert len(messages) == 1
    assert re.search(re.escape(expected_warn), messages[0])

    # The metric of each level is the MAE of its predicted values
    for level in ['l1', 'l2', 'l3']:
        pred = backtest_predictions.query("level == @level")['pred'].dropna()
        if not pred.empty:
            np.testing.assert_almost_equal(
                metrics_levels.set_index('levels').loc[level, 'mean_absolute_error'],
                mean_absolute_error(series[level].loc[pred.index], pred)
            )


@pytest.mark.parametrize(
    'refit, expected_mae, expected_n_evaluated, expected_levels_folds, expected_n_fits, expected_warn',
    [
        (True,
         [0.25541948249719515, 0.24239211060510774, 0.23436315432036406,
          0.244058249140889, 0.24186903418141562, 0.24186903418141562],
         [8, 8, 15, 31, 31, 31],
         {0: ['l1', 'l2'], 1: ['l1', 'l2'], 5: ['l3'], 6: ['l3'], 7: ['l3']},
         5,
         "  - Too short for the `window_size` (3) in the training set: "
         "'l3' (folds 4).\n"
         "\nFolds skipped, no level can be predicted in them: 4."),
        # Intermittent refit: the refit folds 2 and 4 are not fitted, so fold
        # 5 is not predicted with the model of fold 0, which has no 'l3'.
        (2,
         [0.2819275854710012, 0.22422588724325793, 0.22354520538973383,
          0.24323289270133097, 0.24171845521582352, 0.2417184552158235],
         [8, 8, 10, 26, 26, 26],
         {0: ['l1', 'l2'], 1: ['l1', 'l2'], 6: ['l3'], 7: ['l3']},
         2,
         "  - Too short for the `window_size` (3) in the training set: "
         "'l3' (folds 4, 5).\n"
         "\nFolds skipped, no level can be predicted in them: 4, 5."),
        (False,
         [0.2819275854710012, 0.22422588724325793, np.nan,
          0.2530767363571296, 0.2530767363571296, 0.2530767363571296],
         [8, 8, 0, 16, 16, 16],
         {0: ['l1', 'l2'], 1: ['l1', 'l2']},
         1,
         "  - Too short for the `window_size` (3) in the training set: "
         "'l3' (never predicted).\n"
         "\nFolds skipped, no level can be predicted in them: 4, 5, 6, 7."),
    ],
    ids=['refit: True', 'refit: 2', 'refit: False']
)
def test_output_backtesting_forecaster_multiseries_ForecasterRecursiveMultiSeries_some_folds_without_series(
    refit, expected_mae, expected_n_evaluated,
    expected_levels_folds, expected_n_fits, expected_warn
):
    """
    Test backtesting_forecaster_multiseries for ForecasterRecursiveMultiSeries
    when only some folds have no series. 'l1' and 'l2' have no last window in
    folds 2 and 3, no fold trains with any series in folds 3 and 4, and 'l3'
    starts at position 31, so it is in the training set from fold 5 on. The
    forecaster is only fitted in a refit fold if its model predicts a level
    (in that fold or in the following folds without refit), and with
    intermittent refit the folds after a skipped refit are not predicted
    until the next refit with series.
    """
    series = make_series_end_start(31)

    metrics_levels, backtest_predictions, n_fits, messages = (
        run_backtesting_counting_fits(series=series, refit=refit)
    )

    expected_metric = pd.DataFrame({
        'levels': ['l1', 'l2', 'l3', 'average', 'weighted_average', 'pooling'],
        'mean_absolute_error': expected_mae,
        'n_evaluated': expected_n_evaluated
    })
    levels_folds = {
        fold: levels.tolist()
        for fold, levels in backtest_predictions.groupby('fold')['level'].unique().items()
    }

    pd.testing.assert_frame_equal(expected_metric, metrics_levels)
    assert levels_folds == expected_levels_folds
    assert n_fits == expected_n_fits
    assert len(messages) == 1
    assert re.search(re.escape(expected_warn), messages[0])


@pytest.mark.parametrize(
    'n_jobs', [1, 2], ids=lambda n_jobs: f'n_jobs: {n_jobs}'
)
def test_output_backtesting_forecaster_multiseries_ForecasterRecursiveMultiSeries_some_folds_without_series_predictions(n_jobs):
    """
    Test the predictions of backtesting_forecaster_multiseries for
    ForecasterRecursiveMultiSeries when folds 2, 3 and 4 have no series to
    predict (see `make_series_end_start`), also when the folds run in
    parallel. The skipped folds have no rows and the other folds keep their
    fold number.
    """
    series = make_series_end_start(31)
    forecaster = ForecasterRecursiveMultiSeries(
                     estimator          = Ridge(random_state=123),
                     lags               = 3,
                     encoding           = 'ordinal',
                     transformer_series = None
                 )
    cv = TimeSeriesFold(
             steps              = 5,
             initial_train_size = 10,
             refit              = True,
             fixed_train_size   = True
         )

    warn_msg = re.escape("\nFolds skipped, no level can be predicted in them: 4.")
    with pytest.warns(MissingValuesWarning, match=warn_msg):
        _, backtest_predictions = backtesting_forecaster_multiseries(
                                      forecaster    = forecaster,
                                      series        = series,
                                      cv            = cv,
                                      metric        = 'mean_absolute_error',
                                      n_jobs        = n_jobs,
                                      show_progress = False
                                  )

    expected_predictions = pd.DataFrame(
        data = {
            'level': ['l1', 'l2'] * 10 + ['l3'] * 15,
            'fold': [0] * 10 + [1] * 10 + [5] * 5 + [6] * 5 + [7] * 5,
            'pred': [
                0.5765327552247788, 0.4791003935251127, 0.6158935540243541,
                0.4822453441973361, 0.6140789566574273, 0.5299743785053955,
                0.5881264724011849, 0.5354745367684511, 0.5823808516978444,
                0.5315878813749515, 0.4814809964610126, 0.6509277269208132,
                0.46169569587674786, 0.6323539366874602, 0.4482864686049449,
                0.6449388289787558, np.nan, np.nan, np.nan, np.nan,
                0.42583029, 0.42583029, 0.42583029, 0.42583029, 0.42583029,
                0.5115595989745081, 0.5511109118432358, 0.5753796065766646,
                0.5738889457525943, 0.5696159713989377, 0.6296379069264187,
                0.5746679844819182, 0.4670417095667662, 0.5123013654483111,
                0.5316863053868477
            ]
        },
        index = pd.Index(
            [10, 10, 11, 11, 12, 12, 13, 13, 14, 14, 15, 15, 16, 16, 17, 17,
             18, 18, 19, 19] + list(range(35, 50))
        )
    )

    expected_predictions.insert(2, 'step', [
        1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 1, 2, 3, 4, 5, 1,
        2, 3, 4, 5, 1, 2, 3, 4, 5
    ])
    expected_predictions.insert(3, 'y_true', [
        0.34317802, 0.66931378, 0.72904971, 0.58593655, 0.43857224, 0.6249035,
        0.0596779, 0.67468905, 0.39804426, 0.84234244, 0.73799541, 0.08319499,
        0.18249173, 0.76368284, 0.17545176, 0.24366637, np.nan, np.nan, np.nan, np.nan,
        0.31226122, 0.42635131, 0.89338916, 0.94416002, 0.50183668, 0.62395295,
        0.1156184, 0.31728548, 0.41482621, 0.86630916, 0.25045537, 0.48303426,
        0.98555979, 0.51948512, 0.61289453
    ])
    pd.testing.assert_frame_equal(expected_predictions, backtest_predictions)


@pytest.mark.parametrize(
    'start, refit',
    [(46, True), (31, False)],
    ids=lambda dt: f'start, refit: {dt}'
)
def test_backtesting_forecaster_multiseries_ForecasterRecursiveMultiSeries_ValueError_when_no_fold_has_levels_to_predict(start, refit):
    """
    Test ValueError is raised in backtesting_forecaster_multiseries when no
    fold has a level to predict: 'l3' is never in the training set of a fold,
    it starts after the last one (refit) or after the initial one (no refit).
    No forecaster is fitted.
    """
    series = make_series_end_start(start)

    err_msg = re.escape(
        "No fold of the backtesting has a level to predict. In every fold, "
        "each level has `window_size` (3) observations or fewer in the "
        "training set, or its last window cannot be used to predict (fewer "
        "than `window_size` observations, or missing values that are not "
        "supported). Folds without levels in the training set: 8 of 8. Review "
        "`initial_train_size`, `fixed_train_size` and `refit` of `cv`, "
        "`levels`, or the span of the series."
    )
    forecaster = ForecasterRecursiveMultiSeries(
                     estimator          = Ridge(random_state=123),
                     lags               = 3,
                     encoding           = 'ordinal',
                     transformer_series = None
                 )
    cv = TimeSeriesFold(
             steps              = 5,
             initial_train_size = 10,
             refit              = refit,
             fixed_train_size   = True
         )
    fit = ForecasterRecursiveMultiSeries.fit
    with patch.object(
        ForecasterRecursiveMultiSeries, 'fit', autospec=True, side_effect=fit
    ) as mock_fit:
        with pytest.raises(ValueError, match=err_msg):
            backtesting_forecaster_multiseries(
                forecaster    = forecaster,
                series        = series,
                cv            = cv,
                levels        = 'l3',
                metric        = 'mean_absolute_error',
                n_jobs        = 1,
                show_progress = False
            )
    assert mock_fit.call_count == 0


@pytest.mark.parametrize(
    'refit', [True, False], ids=lambda refit: f'refit: {refit}'
)
def test_output_backtesting_forecaster_multiseries_ForecasterDirectMultiVariate_folds_skipped_when_level_not_in_train(refit):
    """
    Test backtesting_forecaster_multiseries for ForecasterDirectMultiVariate
    when the level 'l2' starts at position 26. It has no values, or
    `window_size` values, in the training set of folds 0 to 3, so they are
    skipped (with refit) instead of fitting the forecaster without its level.
    Without refit, the forecaster is only trained with the training set of
    fold 0, so no fold can be predicted and a ValueError is raised.
    """
    series = series_wide_range.copy()
    series.iloc[:26, 1] = np.nan
    forecaster = ForecasterDirectMultiVariate(
                     estimator          = HistGradientBoostingRegressor(
                                              random_state=123, max_iter=10, min_samples_leaf=2
                                          ),
                     level              = 'l2',
                     lags               = 3,
                     steps              = 3,
                     transformer_series = None
                 )
    cv = TimeSeriesFold(
             steps              = 3,
             initial_train_size = 20,
             refit              = refit
         )

    if not refit:
        err_msg = re.escape(
            "No fold of the backtesting has a level to predict. "
        )
        with pytest.raises(ValueError, match=err_msg):
            backtesting_forecaster_multiseries(
                forecaster    = forecaster,
                series        = series,
                cv            = cv,
                metric        = 'mean_absolute_error',
                show_progress = False
            )
    else:
        warn_msg = re.escape(
            "  - Too short for the `window_size` (3) in the training set: "
            "'l2' (folds 2, 3).\n"
            "\nFolds skipped, no level can be predicted in them: 2, 3."
        )
        with pytest.warns(MissingValuesWarning, match=warn_msg):
            metrics_levels, backtest_predictions = backtesting_forecaster_multiseries(
                                                       forecaster    = forecaster,
                                                       series        = series,
                                                       cv            = cv,
                                                       metric        = 'mean_absolute_error',
                                                       n_jobs        = 1,
                                                       show_progress = False
                                                   )

        # NOTE: The training matrices of this test have few rows and NaN in
        # the lags of 'l2', and some of the trees have splits with the same
        # gain. Since scikit-learn 1.10, HistGradientBoostingRegressor selects
        # another of them in two of the 18 models (fold 7, step 2 and fold 8,
        # step 3), which changes their predictions and the metric.
        if version.parse(sklearn.__version__) >= version.parse("1.10"):
            expected_mae = 0.2923754393122421
            pred_fold_7_step_2 = 0.598257361963155
            pred_fold_8_step_3 = 0.6180324958721934
        else:
            expected_mae = 0.2939265579010415
            pred_fold_7_step_2 = 0.572392384573581
            pred_fold_8_step_3 = 0.6718176078601567

        expected_metric = pd.DataFrame({
            'levels': ['l2'],
            'mean_absolute_error': [expected_mae]
        })
        expected_predictions = pd.DataFrame(
            data = {
                'level': ['l2'] * 18,
                'fold': np.repeat([4, 5, 6, 7, 8, 9], 3),
                'pred': [
                    0.2379793185778571, 0.2797075235212401, 0.5986018309168295,
                    0.37131399045569347, 0.454442686269131, 0.357411354951168,
                    0.7313360089117927, 0.6042077538124078, 0.4419539208783518,
                    0.6856350399270728, pred_fold_7_step_2, 0.5742304707452792,
                    0.28940499550219034, 0.42042478770545644, pred_fold_8_step_3,
                    0.7595718286300486, 0.684142229994857, 0.4909012154455743
                ]
            },
            index = pd.RangeIndex(start=32, stop=50, step=1)
        )

        expected_metric.insert(2, 'n_evaluated', [18])
        pd.testing.assert_frame_equal(expected_metric, metrics_levels)
        expected_predictions.insert(2, 'step', [
            1, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2, 3
        ])
        expected_predictions.insert(3, 'y_true', [
            0.55438325, 0.38895057, 0.92513249, 0.84167, 0.35739757, 0.04359146,
            0.30476807, 0.39818568, 0.70495883, 0.99535848, 0.35591487, 0.76254781,
            0.59317692, 0.6917018, 0.15112745, 0.39887629, 0.2408559, 0.34345601
        ])
        pd.testing.assert_frame_equal(expected_predictions, backtest_predictions)


def test_output_backtesting_forecaster_multiseries_ForecasterRecursiveMultiSeries_level_predicted_without_observed_values():
    """
    Test backtesting_forecaster_multiseries for ForecasterRecursiveMultiSeries
    when 'l1' ends at the end of the training set (position 29 and
    `initial_train_size` 30). It is predicted in fold 0, as it has a complete
    last window, but it has no observed values to evaluate: its metric is NaN
    and it is left out of the aggregated metrics, also of the weighted average.
    """
    series = {
        'l1': series_dict_range['l1'].iloc[:30],
        'l2': series_dict_range['l2'],
    }
    forecaster = ForecasterRecursiveMultiSeries(
                     estimator          = Ridge(random_state=123),
                     lags               = 3,
                     encoding           = 'ordinal',
                     transformer_series = None
                 )
    cv = TimeSeriesFold(
             steps              = 5,
             initial_train_size = 30,
             refit              = False
         )

    metrics_levels, backtest_predictions = backtesting_forecaster_multiseries(
                                               forecaster        = forecaster,
                                               series            = series,
                                               cv                = cv,
                                               metric            = 'mean_absolute_error',
                                               n_jobs            = 1,
                                               show_progress     = False,
                                               suppress_warnings = True
                                           )

    expected_metric = pd.DataFrame({
        'levels': ['l1', 'l2', 'average', 'weighted_average', 'pooling'],
        'mean_absolute_error': [np.nan] + [0.22275680983818927] * 4
    })
    levels_folds = {
        fold: levels.tolist()
        for fold, levels in backtest_predictions.groupby('fold')['level'].unique().items()
    }

    expected_metric.insert(2, 'n_evaluated', [0, 20, 20, 20, 20])
    pd.testing.assert_frame_equal(expected_metric, metrics_levels)
    assert levels_folds == {0: ['l1', 'l2'], 1: ['l2'], 2: ['l2'], 3: ['l2']}


def test_backtesting_forecaster_multiseries_ForecasterRecursiveMultiSeries_ValueError_when_no_level_predicted_has_observed_values():
    """
    Test ValueError is raised in backtesting_forecaster_multiseries when the
    only level predicted has no observed values in the test set: 'l1' ends at
    the end of the training set and 'l2' starts after it, so it is never in
    the training set. No forecaster is fitted.
    """
    series = {
        'l1': series_dict_range['l1'].iloc[:30],
        'l2': pd.Series(np.arange(45, dtype=float), index=pd.RangeIndex(35, 80)),
    }
    forecaster = ForecasterRecursiveMultiSeries(
                     estimator          = Ridge(random_state=123),
                     lags               = 3,
                     encoding           = 'ordinal',
                     transformer_series = None
                 )
    cv = TimeSeriesFold(
             steps              = 5,
             initial_train_size = 30,
             refit              = False
         )

    err_msg = re.escape(
        "No level predicted in the backtesting has observed values in the "
        "test set of the folds in which it is predicted, so the metrics "
        "cannot be calculated. Review `initial_train_size`, `fixed_train_size` "
        "and `refit` of `cv`, `levels`, or the span of the series."
    )
    fit = ForecasterRecursiveMultiSeries.fit
    with patch.object(
        ForecasterRecursiveMultiSeries, 'fit', autospec=True, side_effect=fit
    ) as mock_fit:
        with pytest.raises(ValueError, match=err_msg):
            backtesting_forecaster_multiseries(
                forecaster    = forecaster,
                series        = series,
                cv            = cv,
                metric        = 'mean_absolute_error',
                n_jobs        = 1,
                show_progress = False
            )
    assert mock_fit.call_count == 0


@pytest.mark.parametrize(
    "estimator",
    [Ridge(), HistGradientBoostingRegressor(max_iter=10, random_state=123)],
    ids=lambda estimator: f"estimator: {type(estimator).__name__}"
)
def test_backtesting_forecaster_multiseries_when_exog_has_NaN_in_test_fold(estimator):
    """
    Test backtesting_forecaster_multiseries when `exog` has a missing value in
    the test set of a fold. With a linear model, which does not accept missing
    values, the backtesting is completed: the dates that cannot be predicted
    (from the missing value on, recursively) have NaN predictions, which are
    left out of the metrics with a MissingValuesWarning that gives their number
    per series. Before, they were left out silently. The forecaster of the user
    keeps `_allow_nan_predictions=False`, so its `predict` still raises. An
    estimator that accepts missing values predicts every date without warning.
    """
    idx = pd.date_range("2020-01-01", periods=120, freq="D")
    rng = np.random.default_rng(0)
    series = {
        "a": pd.Series(rng.normal(100, 5, 120), index=idx, name="a"),
        "b": pd.Series(rng.normal(100, 5, 120), index=idx, name="b"),
    }
    exog_values = pd.Series(rng.normal(0, 1, 120), index=idx, name="x")
    exog_values.iloc[95] = np.nan
    exog = {"a": exog_values.to_frame(), "b": exog_values.to_frame()}
    forecaster = ForecasterRecursiveMultiSeries(
        estimator=estimator, lags=3, encoding="ordinal"
    )
    cv = TimeSeriesFold(steps=10, initial_train_size=60, refit=False)

    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        metrics, predictions = backtesting_forecaster_multiseries(
            forecaster    = forecaster,
            series        = series,
            exog          = exog,
            cv            = cv,
            metric        = "mean_absolute_error",
            n_jobs        = 1,
            show_progress = False
        )
    warnings_nan_predictions = [
        str(x.message) for x in w
        if issubclass(x.category, MissingValuesWarning)
        and "predictions are NaN at dates with observed values" in str(x.message)
    ]

    assert forecaster._allow_nan_predictions is False
    assert len(predictions) == 120
    assert not metrics["mean_absolute_error"].isna().any()
    if isinstance(estimator, Ridge):
        is_nan = predictions["pred"].isna()
        assert is_nan.sum() == 10
        assert predictions.index[is_nan].min() == pd.Timestamp("2020-04-05")
        assert len(warnings_nan_predictions) == 1
        assert warnings_nan_predictions[0].startswith(
            "Some predictions are NaN at dates with observed values, so the "
            "metrics leave them out. NaN predictions per series: "
            "{'a': 5, 'b': 5} (10 in total)."
        )
    else:
        assert not predictions["pred"].isna().any()
        assert warnings_nan_predictions == []


def test_backtesting_forecaster_multiseries_when_forecaster_has_no_allow_nan_predictions_attribute():
    """
    Test backtesting_forecaster_multiseries completes with NaN predictions and
    a MissingValuesWarning, instead of raising, when the forecaster does not
    have the attribute `_allow_nan_predictions` (saved with a previous
    version), a linear model and a missing value in `exog` in a test set.
    """
    idx = pd.date_range("2020-01-01", periods=120, freq="D")
    rng = np.random.default_rng(0)
    series = {
        "a": pd.Series(rng.normal(100, 5, 120), index=idx, name="a"),
        "b": pd.Series(rng.normal(100, 5, 120), index=idx, name="b"),
    }
    exog = pd.Series(rng.normal(0, 1, 120), index=idx, name="x")
    exog.iloc[95] = np.nan
    forecaster = ForecasterRecursiveMultiSeries(Ridge(), lags=3)
    del forecaster._allow_nan_predictions
    cv = TimeSeriesFold(steps=10, initial_train_size=60, refit=False)

    warn_msg = re.escape("NaN predictions per series: {'a': 5, 'b': 5} (10 in total).")
    with pytest.warns(MissingValuesWarning, match=warn_msg):
        _, predictions = backtesting_forecaster_multiseries(
            forecaster    = forecaster,
            series        = series,
            exog          = exog,
            cv            = cv,
            metric        = "mean_absolute_error",
            n_jobs        = 1,
            show_progress = False
        )

    assert predictions["pred"].isna().sum() == 10
    assert not hasattr(forecaster, '_allow_nan_predictions')


@pytest.mark.parametrize(
    "interval, interval_method",
    [(None, "conformal"), ([0.1, 0.9], "conformal"), ([0.1, 0.5, 0.9], "bootstrapping")],
    ids=lambda x: f"{x}"
)
def test_output_backtesting_forecaster_multiseries_step_y_true_and_n_evaluated(
    interval, interval_method
):
    """
    Test the columns `step` and `y_true` of the predictions and `n_evaluated`
    of the metrics with a panel in which a series ends before the end of the
    test set and another has missing values in it, with `gap`, overlapping
    folds (`fold_stride < steps`), an incomplete last fold and
    `return_predictors=True`:

    - `step` goes from `gap + 1` within each fold and level.
    - `y_true` is the value of the series, NaN where it has no value.
    - All the prediction columns are NaN where `y_true` is NaN, the
    predictors are kept.
    - `n_evaluated` counts, per level, the dates with a true value and a
    prediction, each date once (last fold); its aggregated value is the sum,
    and the weighted average is weighted by it.
    """
    rng = np.random.default_rng(123)
    idx = pd.date_range("2020-01-01", periods=40, freq="D")
    series = {
        "a": pd.Series(rng.normal(size=40), index=idx),
        "b": pd.Series(rng.normal(size=40), index=idx),
        "c": pd.Series(rng.normal(size=35), index=idx[:35]),
    }
    series["b"].iloc[[31, 36]] = np.nan
    gap = 1
    forecaster = ForecasterRecursiveMultiSeries(
        estimator=HistGradientBoostingRegressor(max_iter=5, random_state=123),
        lags=3, encoding="ordinal"
    )
    cv = TimeSeriesFold(
        steps=4, initial_train_size=28, fold_stride=3, gap=gap,
        allow_incomplete_fold=True, refit=False
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=MissingValuesWarning)
        metrics_levels, backtest_predictions = backtesting_forecaster_multiseries(
            forecaster        = forecaster,
            series            = series,
            cv                = cv,
            metric            = ["mean_absolute_error", "mean_squared_error"],
            interval          = interval,
            interval_method   = interval_method,
            n_boot            = 20,
            return_predictors = True,
            show_progress     = False
        )

    prediction_columns = (
        ["pred"] if interval is None
        else ["pred", "lower_bound", "upper_bound"] if len(interval) == 2
        else ["pred", "q_0.1", "q_0.5", "q_0.9"]
    )
    assert backtest_predictions.columns.tolist() == [
        "level", "fold", "step", "y_true", *prediction_columns,
        "lag_1", "lag_2", "lag_3", "_level_skforecast"
    ]

    expected_step = (
        backtest_predictions.groupby(["fold", "level"]).cumcount() + gap + 1
    )
    np.testing.assert_array_equal(backtest_predictions["step"], expected_step)
    assert backtest_predictions["step"].max() == gap + 4

    expected_y_true = [
        series[level].get(date, np.nan)
        for date, level in zip(backtest_predictions.index, backtest_predictions["level"])
    ]
    np.testing.assert_array_equal(backtest_predictions["y_true"], expected_y_true)

    is_not_observed = backtest_predictions["y_true"].isna()
    assert is_not_observed.sum() > 0
    assert backtest_predictions.loc[is_not_observed, prediction_columns].isna().all().all()
    assert backtest_predictions.loc[~is_not_observed, prediction_columns].notna().all().all()
    assert backtest_predictions.loc[is_not_observed, "lag_1"].notna().all()

    last_predictions = (
        backtest_predictions
        .set_index("level", append=True)
        .loc[lambda df: ~df.index.duplicated(keep="last")]
        .dropna(subset=["y_true", "pred"])
    )
    expected_n_evaluated = (
        last_predictions.groupby(level="level").size().reindex(["a", "b", "c"]).tolist()
    )
    n_evaluated = metrics_levels.set_index("levels")["n_evaluated"]
    assert n_evaluated[["a", "b", "c"]].tolist() == expected_n_evaluated
    assert n_evaluated[["average", "weighted_average", "pooling"]].tolist() == (
        [sum(expected_n_evaluated)] * 3
    )
    assert metrics_levels["n_evaluated"].dtype == np.int64
    levels_metrics = metrics_levels.set_index("levels").loc[["a", "b", "c"]]
    for metric in ["mean_absolute_error", "mean_squared_error"]:
        assert metrics_levels.set_index("levels").loc["weighted_average", metric] == (
            pytest.approx(np.average(levels_metrics[metric], weights=expected_n_evaluated))
        )


def test_output_backtesting_forecaster_multiseries_pinball_losses_of_several_quantiles():
    """
    Test that the pinball losses of several quantiles are different columns
    of the metrics, named after their quantile, per level and aggregated.
    With the same name, the aggregation raised a TypeError.
    """
    forecaster = ForecasterRecursiveMultiSeries(
        estimator=Ridge(random_state=123), lags=2, encoding="ordinal"
    )
    cv = TimeSeriesFold(steps=5, initial_train_size=40)
    metrics_levels, _ = backtesting_forecaster_multiseries(
        forecaster    = forecaster,
        series        = series_wide_range,
        cv            = cv,
        metric        = [create_mean_pinball_loss(0.1), create_mean_pinball_loss(0.9)],
        show_progress = False
    )

    assert metrics_levels.columns.tolist() == [
        "levels", "mean_pinball_loss_q_0.1", "mean_pinball_loss_q_0.9", "n_evaluated"
    ]
    assert metrics_levels["levels"].tolist() == [
        "l1", "l2", "average", "weighted_average", "pooling"
    ]
    assert metrics_levels[["mean_pinball_loss_q_0.1", "mean_pinball_loss_q_0.9"]].notna().all().all()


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
def test_backtesting_forecaster_multiseries_n_jobs_auto_limited_by_the_workload(
    n_jobs, refit, min_work, expected_n_jobs
):
    """
    Test that, with `n_jobs='auto'`, backtesting_forecaster_multiseries runs the folds with one job
    when the work estimated from the initial fit is below the minimum of the
    platform (`min_work`, patched) or there is no refit, and otherwise with
    the jobs of `select_n_jobs_backtesting` limited to the number of folds
    (4). An integer `n_jobs` (`-1` is all the processors) is only limited to
    the number of folds. `Parallel` is mocked with a sequential one, so no
    workers are started.
    """
    forecaster = ForecasterRecursiveMultiSeries(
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
        patch(
            "skforecast.model_selection._validation.Parallel",
            side_effect=lambda **kwargs: Parallel(n_jobs=1)
        ) as mock_parallel
    ):
        backtesting_forecaster_multiseries(
            forecaster    = forecaster,
            series        = series_wide_range,
            cv            = cv,
            metric        = 'mean_absolute_error',
            n_jobs        = n_jobs,
            show_progress = False
        )

    assert mock_parallel.call_args.kwargs == {'n_jobs': expected_n_jobs}


def test_backtesting_forecaster_multiseries_warnings_of_folds_in_processes_same_as_n_jobs_1():
    """
    Test that the warnings raised in the folds that run in worker processes
    (`n_jobs=2`) reach the main process once each, with the same category,
    text, location and order as with `n_jobs=1`: a missing value of `exog` in
    the test set warns once per series in the folds that use it.
    """
    exog_nan = exog_multiseries[['exog1']].copy()
    exog_nan.iloc[[42, 47]] = np.nan

    def warnings_shown(n_jobs):
        forecaster = ForecasterRecursiveMultiSeries(
            HistGradientBoostingRegressor(max_iter=5, random_state=123), lags=3
        )
        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("always")
            backtesting_forecaster_multiseries(
                forecaster    = forecaster,
                series        = series_wide_range,
                exog          = exog_nan,
                cv            = TimeSeriesFold(steps=2, initial_train_size=40, refit=False),
                metric        = 'mean_absolute_error',
                n_jobs        = n_jobs,
                show_progress = False,
            )

        return [(w.category, str(w.message), w.filename, w.lineno) for w in record]

    expected = warnings_shown(n_jobs=1)
    results = warnings_shown(n_jobs=2)

    assert [category for category, _, _, _ in expected].count(MissingValuesWarning) == 4
    assert results == expected


@pytest.mark.parametrize(
    "refit",
    [True, False],
    ids=lambda refit: f"refit: {refit}",
)
def test_backtesting_forecaster_multiseries_folds_in_processes_same_output_as_n_jobs_1(
    refit
):
    """
    Test that the folds that run in worker processes, which receive the
    forecaster serialized once in the main process, return the same metrics
    and predictions (intervals included) as with `n_jobs=1`. The forecaster
    has a lambda as `weight_func`, which only `cloudpickle` can serialize.
    """
    def run_backtesting(n_jobs):
        forecaster = ForecasterRecursiveMultiSeries(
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

        return backtesting_forecaster_multiseries(
                   forecaster    = forecaster,
                   series        = series_wide_range,
                   exog          = exog_multiseries,
                   cv            = cv,
                   metric        = "mean_absolute_error",
                   interval      = [0.05, 0.95],
                   n_jobs        = n_jobs,
                   show_progress = False
               )

    expected_metrics, expected_predictions = run_backtesting(n_jobs=1)
    metrics, predictions = run_backtesting(n_jobs=2)

    pd.testing.assert_frame_equal(metrics, expected_metrics)
    pd.testing.assert_frame_equal(predictions, expected_predictions)


def test_backtesting_forecaster_multiseries_serializes_once_with_n_jobs_above_1():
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
            backtesting_forecaster_multiseries(
                forecaster    = ForecasterRecursiveMultiSeries(
                                    estimator=Ridge(), lags=3
                                ),
                series        = series_wide_range,
                cv            = cv,
                metric        = "mean_absolute_error",
                n_jobs        = n_jobs,
                show_progress = False
            )

    received_n_jobs_1, received_n_jobs_2 = received[:2], received[2:]
    assert len(received_n_jobs_1) == len(received_n_jobs_2) == 2
    assert all(isinstance(f, ForecasterRecursiveMultiSeries) for f in received_n_jobs_1)
    assert all(isinstance(f, np.ndarray) for f in received_n_jobs_2)
    assert received_n_jobs_2[0] is received_n_jobs_2[1]


@pytest.mark.parametrize(
    "refit",
    [True, False],
    ids=lambda refit: f"refit: {refit}",
)
def test_backtesting_forecaster_multiseries_threading_backend_same_output_as_n_jobs_1(
    refit
):
    """
    Test that, when the active backend of joblib runs the folds in threads,
    they return the same metrics and predictions as with `n_jobs=1`. Each fold
    receives its own copy of the forecaster, so the folds with refit do not fit
    the same forecaster at the same time.
    """
    def run_backtesting(n_jobs):
        forecaster = ForecasterRecursiveMultiSeries(
            estimator=Ridge(random_state=123), lags=3
        )
        cv = TimeSeriesFold(
                 steps              = 5,
                 initial_train_size = 30,
                 refit              = refit,
                 verbose            = False
             )

        return backtesting_forecaster_multiseries(
                   forecaster    = forecaster,
                   series        = series_wide_range,
                   exog          = exog_multiseries,
                   cv            = cv,
                   metric        = "mean_absolute_error",
                   n_jobs        = n_jobs,
                   show_progress = False
               )

    expected_metrics, expected_predictions = run_backtesting(n_jobs=1)
    with parallel_config(backend="threading"):
        metrics, predictions = run_backtesting(n_jobs=4)

    pd.testing.assert_frame_equal(metrics, expected_metrics)
    pd.testing.assert_frame_equal(predictions, expected_predictions)


def test_backtesting_forecaster_multiseries_scaled_metrics_same_with_wide_DataFrame_and_dict():
    """
    Test that a series that starts after the others has the same scaled
    metrics whether `series` is a wide DataFrame (the series padded with NaN
    before its start) or a dict (the series without them), and that each
    error is scaled with the naive forecast of its series over the values
    before its forecast origin (the end of the last window of its fold).
    """
    from skforecast.metrics import (
        mean_absolute_scaled_error,
        root_mean_squared_scaled_error,
    )

    series_wide = series_wide_dt.copy()
    series_wide.iloc[:10, 1] = np.nan
    series_dict = {
        name: series_wide[name].dropna() for name in series_wide.columns
    }
    cv = TimeSeriesFold(steps=5, initial_train_size=30, refit=False)
    metrics = [
        "mean_absolute_error",
        mean_absolute_scaled_error,
        root_mean_squared_scaled_error,
    ]

    results = []
    for data in [series_wide, series_dict]:
        metric, predictions = backtesting_forecaster_multiseries(
            forecaster    = ForecasterRecursiveMultiSeries(
                                Ridge(random_state=123), lags=5, encoding="ordinal"
                            ),
            series        = data,
            cv            = cv,
            metric        = metrics,
            show_progress = False
        )
        results.append((metric, predictions))

    pd.testing.assert_frame_equal(results[0][0], results[1][0])

    metric, predictions = results[0]
    origin_by_fold = {0: 30, 1: 35, 2: 40, 3: 45}
    metric = metric.set_index("levels")
    for level in series_wide.columns:
        values = series_wide[level].to_numpy()
        pred = predictions.loc[predictions["level"] == level]
        errors = (pred["y_true"] - pred["pred"]).to_numpy()
        origins = pred["fold"].map(origin_by_fold).to_numpy()
        scale_abs = np.array([np.nanmean(np.abs(np.diff(values[:o]))) for o in origins])
        scale_sq = np.array([np.nanmean(np.diff(values[:o]) ** 2) for o in origins])
        np.testing.assert_almost_equal(
            metric.loc[level, "mean_absolute_scaled_error"],
            np.mean(np.abs(errors) / scale_abs)
        )
        np.testing.assert_almost_equal(
            metric.loc[level, "root_mean_squared_scaled_error"],
            np.sqrt(np.mean(errors ** 2 / scale_sq))
        )


@pytest.mark.parametrize(
    "n_jobs, refit, expected_n_jobs",
    [(-1, True, 4),
     (-2, True, 3),
     (-10, True, 1),
     (2, 0, 2)],
    ids=['-1', '-2', '-10', 'refit 0']
)
def test_backtesting_forecaster_multiseries_integer_n_jobs_negative_and_refit_0(
    n_jobs, refit, expected_n_jobs
):
    """
    Test that backtesting_forecaster_multiseries, with 4 CPUs
    (`joblib.cpu_count` patched) and 4 folds, resolves a negative `n_jobs`
    with the rule of joblib (`-1` all the CPUs, `-2` all but one, at least 1),
    and that `refit=0` is handled as `refit=False` (folds in parallel, without
    the warning of the intermittent refit). `Parallel` is mocked with a
    sequential one, so no workers are started.
    """
    forecaster = ForecasterRecursiveMultiSeries(
                     estimator=Ridge(random_state=123), lags=3
                 )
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
        backtesting_forecaster_multiseries(
            forecaster    = forecaster,
            series        = series_wide_range,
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
def test_backtesting_forecaster_multiseries_ValueError_when_n_jobs_is_0(refit):
    """
    Test ValueError is raised in backtesting_forecaster_multiseries when
    `n_jobs` is 0, with and without refit, and with intermittent refit (which
    runs with one job).
    """
    forecaster = ForecasterRecursiveMultiSeries(
                     estimator=Ridge(random_state=123), lags=3
                 )
    cv = TimeSeriesFold(
             steps              = 10,
             initial_train_size = 10,
             refit              = refit,
             fixed_train_size   = False,
             verbose            = False
         )

    err_msg = re.escape("`n_jobs` must be a non-zero integer or 'auto'. Got 0.")
    with pytest.raises(ValueError, match=err_msg):
        backtesting_forecaster_multiseries(
            forecaster    = forecaster,
            series        = series_wide_range,
            cv            = cv,
            metric        = 'mean_absolute_error',
            n_jobs        = 0,
            show_progress = False
        )


def test_backtesting_forecaster_multiseries_PicklingError_explained_when_joblib_cannot_write_temp_folder():
    """
    Test that the error raised by joblib when it cannot write the arrays of
    the tasks to its temporary folder explains the cause and how to solve it.
    `Parallel` is mocked with one that raises that error, so no workers are
    started.
    """
    forecaster = ForecasterRecursiveMultiSeries(
                     estimator=Ridge(random_state=123), lags=3
                 )
    cv = TimeSeriesFold(steps=10, initial_train_size=10, refit=False, verbose=False)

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
        backtesting_forecaster_multiseries(
            forecaster    = forecaster,
            series        = series_wide_range,
            cv            = cv,
            metric        = 'mean_absolute_error',
            n_jobs        = 2,
            show_progress = False
        )


def test_output_backtesting_forecaster_multiseries_MissingValuesWarning_when_predicted_dates_not_in_series():
    """
    Test that the predicted dates that are not in any series get NaN in
    `step` (and in `y_true` and `pred`, as any date without an observed value)
    and are left out of the metrics, with a MissingValuesWarning that counts
    each date once. `predict` is patched so that the dates of the last fold
    are one hour later.
    """
    forecaster = ForecasterRecursiveMultiSeries(
        estimator=Ridge(random_state=123), lags=3, encoding='ordinal'
    )
    cv = TimeSeriesFold(steps=5, initial_train_size=35, refit=False)
    start = series_dict_dt['l1'].index[45]

    warn_msg = re.escape(
        "The index of the series does not contain 5 of the predicted "
        "dates (the first is 2020-02-15 01:00:00)"
    )
    with patch.object(
        ForecasterRecursiveMultiSeries, 'predict',
        predict_shifted(ForecasterRecursiveMultiSeries.predict, start=start)
    ):
        with pytest.warns(MissingValuesWarning, match=warn_msg):
            metric, backtest_predictions = backtesting_forecaster_multiseries(
                forecaster    = forecaster,
                series        = series_dict_dt,
                cv            = cv,
                metric        = 'mean_absolute_error',
                n_jobs        = 1,
                verbose       = False,
                show_progress = False
            )

    expected_metric = pd.DataFrame({
        'levels': ['l1', 'l2', 'average', 'weighted_average', 'pooling'],
        'mean_absolute_error': [
            0.22348417179914834, 0.2514591205458897, 0.23747164617251904,
            0.23747164617251904, 0.23747164617251904
        ],
        'n_evaluated': [10, 10, 20, 20, 20]
    })
    expected_step = np.array(
        [1., 1., 2., 2., 3., 3., 4., 4., 5., 5.] * 2 + [np.nan] * 10
    )
    expected_y_true = np.array([
        0.31226122, 0.84167, 0.42635131, 0.35739757, 0.89338916, 0.04359146,
        0.94416002, 0.30476807, 0.50183668, 0.39818568, 0.62395295, 0.70495883,
        0.1156184, 0.99535848, 0.31728548, 0.35591487, 0.41482621, 0.76254781,
        0.86630916, 0.59317692
    ] + [np.nan] * 10)
    expected_pred = np.array([
        0.4880690570546381, 0.4961623353079174, 0.4874283534819746,
        0.5162812785894684, 0.4858891804620617, 0.5299291974830938,
        0.4890808504726032, 0.5083229826041816, 0.4889105458117188,
        0.5103773513669815, 0.5231662547223697, 0.4825971423340156,
        0.5116699554165893, 0.4963323351208758, 0.4901365109017735,
        0.503266799781752, 0.4914845264527012, 0.5077836412311643,
        0.4902052038474398, 0.5085653403726076
    ] + [np.nan] * 10)

    pd.testing.assert_frame_equal(metric, expected_metric)
    np.testing.assert_array_equal(backtest_predictions['step'], expected_step)
    np.testing.assert_array_almost_equal(
        backtest_predictions['y_true'], expected_y_true
    )
    np.testing.assert_array_almost_equal(
        backtest_predictions['pred'], expected_pred
    )
