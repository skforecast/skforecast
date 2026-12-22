# Unit test grid_search_forecaster_multiseries
# ==============================================================================
import re
import warnings
import pytest
from unittest.mock import patch
from joblib import Parallel, cpu_count
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.tree import DecisionTreeRegressor
from skforecast.model_selection import backtesting_forecaster_multiseries
import numpy as np
import pandas as pd
from copy import deepcopy
from sklearn.linear_model import Ridge
from lightgbm import LGBMRegressor
from xgboost import XGBRegressor
from skforecast.recursive import ForecasterRecursive, ForecasterRecursiveMultiSeries
from skforecast.direct import ForecasterDirectMultiVariate
from skforecast.preprocessing import RollingFeatures, reshape_series_wide_to_long
from skforecast.model_selection import grid_search_forecaster_multiseries
from skforecast.model_selection._split import TimeSeriesFold, OneStepAheadFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_percentage_error
from sklearn.metrics import r2_score
from skforecast.metrics import mean_absolute_scaled_error
from skforecast.exceptions import MissingValuesWarning

# Fixtures
from ..fixtures_model_selection_multiseries import (
    series_wide_range,
    series_long_dt_item_sales,
    series_dict_range,
    series_dict_dt,
    series_dict_dt_different_periods,
    series_dict_nans,
    series_wide_dt_item_sales,
    exog_wide_dt_item_sales,
    exog_long_dt_item_sales,
    exog_dict_nans
)
from ..fixtures_model_selection import y_cat_effect, exog_cat_effect

from tqdm import tqdm
from functools import partialmethod
tqdm.__init__ = partialmethod(tqdm.__init__, disable=True)  # hide progress bar


def test_grid_search_forecaster_multiseries_TypeError_when_forecaster_not_accepted():
    """
    Test TypeError is raised before the search when the forecaster is not
    accepted by grid_search_forecaster_multiseries, naming the function to
    use. Before, the error of each candidate was skipped and the results were
    empty.
    """
    forecaster = ForecasterRecursive(estimator=Ridge(), lags=3)
    cv = TimeSeriesFold(steps=3, initial_train_size=len(series_wide_range) - 12)

    err_msg = re.escape(
        "`grid_search_forecaster_multiseries` does not accept a "
        "`ForecasterRecursive`. Use `grid_search_forecaster` instead."
    )
    with pytest.raises(TypeError, match=err_msg):
        grid_search_forecaster_multiseries(
            forecaster = forecaster,
            series     = series_wide_range,
            cv         = cv,
            param_grid = {'alpha': [0.1, 1]},
            metric     = 'mean_absolute_error'
        )


def test_output_grid_search_forecaster_multiseries_ForecasterRecursiveMultiSeries_with_mocked():
    """
    Test output of grid_search_forecaster_multiseries in ForecasterRecursiveMultiSeries 
    with mocked (mocked done in Skforecast v0.5.0)
    """
    forecaster = ForecasterRecursiveMultiSeries(
                     estimator          = Ridge(random_state=123),
                     lags               = 2, 
                     encoding           = 'onehot',
                     transformer_series = None
                 )
    cv = TimeSeriesFold(
            initial_train_size = len(series_dict_dt['l1']) - 12,
            steps              = 3,
            refit              = False,
            fixed_train_size   = False,
         )
    lags_grid = [2, 4]
    param_grid = {'alpha': [0.01, 0.1, 1]}

    results = grid_search_forecaster_multiseries(
                  forecaster          = forecaster,
                  series              = series_dict_dt,
                  param_grid          = param_grid,
                  cv                  = cv,
                  metric              = 'mean_absolute_error',
                  aggregate_metric    = 'weighted_average',
                  levels              = None,
                  exog                = None,
                  lags_grid           = lags_grid,
                  return_best         = False,
                  verbose             = True
              )
    
    expected_results = pd.DataFrame({
        'levels': [['l1', 'l2'], ['l1', 'l2'], ['l1', 'l2'], ['l1', 'l2'], ['l1', 'l2'], ['l1', 'l2']],
        'lags'  : [[1, 2, 3, 4], [1, 2, 3, 4], [1, 2, 3, 4], [1, 2], [1, 2], [1, 2]],
        'lags_label': [[1, 2, 3, 4], [1, 2, 3, 4], [1, 2, 3, 4], [1, 2], [1, 2], [1, 2]],
        'params': [{'alpha': 0.01}, {'alpha': 0.1}, {'alpha': 1}, {'alpha': 1}, {'alpha': 0.1}, {'alpha': 0.01}],
        'mean_absolute_error__weighted_average':  np.array(
            [0.20968100463227382, 0.20969259779858337, 0.20977945312386406, 
             0.21077344827205086, 0.21078653113227208, 0.21078779824759553]
        ),
        'n_evaluated': [24] * 6,
        'alpha' : np.array([0.01, 0.1, 1., 1., 0.1, 0.01])
        },
        index = pd.Index([0, 1, 2, 3, 4, 5], dtype='int64')
    )

    pd.testing.assert_frame_equal(results, expected_results)


def test_output_grid_search_forecaster_multiseries_ForecasterRecursiveMultiSeries_multiple_aggregated_metrics_with_mocked():
    """
    Test output of grid_search_forecaster_multiseries in ForecasterRecursiveMultiSeries 
    with mocked (mocked done in Skforecast v0.5.0)
    """
    forecaster = ForecasterRecursiveMultiSeries(
                     estimator          = Ridge(random_state=123),
                     lags               = 2, 
                     encoding           = 'onehot',
                     transformer_series = None
                 )
    cv = TimeSeriesFold(
            initial_train_size = len(series_dict_range['l1']) - 12,
            steps              = 3,
            refit              = False,
            fixed_train_size   = False,
         )
    lags_grid = [2, 4]
    param_grid = {'alpha': [0.01, 0.1, 1]}

    results = grid_search_forecaster_multiseries(
                  forecaster          = forecaster,
                  series              = series_dict_range,
                  param_grid          = param_grid,
                  cv                  = cv,
                  metric              = ['mean_absolute_error', 'mean_absolute_scaled_error'],
                  aggregate_metric    = ['weighted_average', 'average', 'pooling'],
                  levels              = None,
                  exog                = None,
                  lags_grid           = lags_grid,
                  return_best         = False,
                  verbose             = False,
                  show_progress       = False,
              )
    
    expected_results = pd.DataFrame({
        'levels': {0: ['l1', 'l2'],
        1: ['l1', 'l2'],
        2: ['l1', 'l2'],
        3: ['l1', 'l2'],
        4: ['l1', 'l2'],
        5: ['l1', 'l2']},
        'lags': {0: np.array([1, 2, 3, 4]),
        1: np.array([1, 2, 3, 4]),
        2: np.array([1, 2, 3, 4]),
        3: np.array([1, 2]),
        4: np.array([1, 2]),
        5: np.array([1, 2])},
        'lags_label': {0: np.array([1, 2, 3, 4]),
        1: np.array([1, 2, 3, 4]),
        2: np.array([1, 2, 3, 4]),
        3: np.array([1, 2]),
        4: np.array([1, 2]),
        5: np.array([1, 2])},
        'params': {0: {'alpha': 0.01},
        1: {'alpha': 0.1},
        2: {'alpha': 1},
        3: {'alpha': 1},
        4: {'alpha': 0.1},
        5: {'alpha': 0.01}},
        'mean_absolute_error__weighted_average': {0: 0.20968100547390048,
        1: 0.20969259864077977,
        2: 0.20977945397058564,
        3: 0.21077344921320568,
        4: 0.21078653208835063,
        5: 0.21078779920557153},
        'mean_absolute_error__average': {0: 0.20968100547390048,
        1: 0.20969259864077974,
        2: 0.20977945397058564,
        3: 0.21077344921320565,
        4: 0.21078653208835063,
        5: 0.21078779920557153},
        'mean_absolute_error__pooling': {0: 0.20968100547390045,
        1: 0.2096925986407798,
        2: 0.20977945397058564,
        3: 0.21077344921320565,
        4: 0.21078653208835063,
        5: 0.21078779920557153},
        'mean_absolute_scaled_error__weighted_average': {0: 0.7917739273105381,
        1: 0.7918222682731239,
        2: 0.7921892191351169,
        3: 0.7956979767609758,
        4: 0.7956704843142104,
        5: 0.7956659447267066},
        'mean_absolute_scaled_error__average': {0: 0.7917739273105381,
        1: 0.7918222682731239,
        2: 0.7921892191351169,
        3: 0.7956979767609758,
        4: 0.7956704843142104,
        5: 0.7956659447267066},
        'mean_absolute_scaled_error__pooling': {0: 0.7917739273105381,
        1: 0.7918222682731239,
        2: 0.7921892191351169,
        3: 0.7956979767609759,
        4: 0.7956704843142104,
        5: 0.7956659447267066},
        'n_evaluated': {0: 24, 1: 24, 2: 24, 3: 24, 4: 24, 5: 24},
        'alpha': {0: 0.01, 1: 0.1, 2: 1.0, 3: 1.0, 4: 0.1, 5: 0.01}
    })

    pd.testing.assert_frame_equal(results, expected_results)


def test_output_grid_search_forecaster_multiseries_ForecasterDirectMultiVariate_with_mocked():
    """
    Test output of grid_search_forecaster_multiseries in ForecasterDirectMultiVariate 
    with mocked (mocked done in Skforecast v0.6.0)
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
            fixed_train_size   = False
         )
         
    lags_grid = [2, 4]
    param_grid = {'alpha': [0.01, 0.1, 1]}

    results = grid_search_forecaster_multiseries(
                  forecaster          = forecaster,
                  series              = series_wide_range,
                  param_grid          = param_grid,
                  cv                  = cv,
                  metric              = 'mean_absolute_error',
                  aggregate_metric    = 'weighted_average',
                  levels              = None,
                  exog                = None,
                  lags_grid           = lags_grid,
                  return_best         = False,
                  verbose             = True
              )
    
    expected_results = pd.DataFrame({
        'levels': [['l1'], ['l1'], ['l1'], ['l1'], ['l1'], ['l1']],
        'lags': [[1, 2], [1, 2], [1, 2], [1, 2, 3, 4], [1, 2, 3, 4], [1, 2, 3, 4]],
        'lags_label': [[1, 2], [1, 2], [1, 2], [1, 2, 3, 4], [1, 2, 3, 4], [1, 2, 3, 4]],
        'params': [{'alpha': 0.01}, {'alpha': 0.1}, {'alpha': 1}, {'alpha': 1}, {'alpha': 0.1}, {'alpha': 0.01}],
        'mean_absolute_error':  np.array(
            [0.20115194, 0.20183032, 0.20566862, 0.22224269, 0.22625017, 0.22644284]
        ),
        'n_evaluated': [12] * 6,
        'alpha': np.array([0.01, 0.1, 1., 1., 0.1, 0.01])
        },
        index = pd.Index([0, 1, 2, 3, 4, 5], dtype='int64')
    )

    pd.testing.assert_frame_equal(results, expected_results)


def test_output_grid_search_forecaster_multiseries_ForecasterDirectMultiVariate_lags_dict_with_None_and_window_features():
    """
    Test output of grid_search_forecaster_multiseries in ForecasterDirectMultiVariate
    when `window_features` are used and `lags_grid` has dicts with None for one
    series, the level ('l2': None) or another series ('l1': None). All the
    candidates are evaluated, none is discarded.
    """
    forecaster = ForecasterDirectMultiVariate(
                     estimator          = Ridge(random_state=123),
                     level              = 'l1',
                     lags               = 2,
                     window_features    = RollingFeatures(stats=['mean'], window_sizes=3),
                     steps              = 3,
                     transformer_series = None
                 )
    cv = TimeSeriesFold(
            initial_train_size = len(series_wide_range) - 12,
            steps              = 3,
            refit              = False,
            fixed_train_size   = False
         )
    lags_grid = [{'l1': 2, 'l2': None}, {'l1': None, 'l2': 2}, 2]
    param_grid = {'alpha': [0.1]}

    results = grid_search_forecaster_multiseries(
                  forecaster    = forecaster,
                  series        = series_wide_range,
                  param_grid    = param_grid,
                  cv            = cv,
                  metric        = 'mean_absolute_error',
                  lags_grid     = lags_grid,
                  return_best   = False,
                  verbose       = False,
                  show_progress = False
              )

    expected_results = pd.DataFrame({
        'levels': [['l1'], ['l1'], ['l1']],
        'lags': [{'l1': np.array([1, 2]), 'l2': None},
                 np.array([1, 2]),
                 {'l1': None, 'l2': np.array([1, 2])}],
        'lags_label': [{'l1': np.array([1, 2]), 'l2': None},
                       np.array([1, 2]),
                       {'l1': None, 'l2': np.array([1, 2])}],
        'params': [{'alpha': 0.1}, {'alpha': 0.1}, {'alpha': 0.1}],
        'mean_absolute_error': np.array(
            [0.20149162419120667, 0.20954569170951107, 0.21219224327402056]
        ),
        'n_evaluated': [12] * 3,
        'alpha': np.array([0.1, 0.1, 0.1])
        },
        index = pd.Index([0, 1, 2], dtype='int64')
    )

    pd.testing.assert_frame_equal(results, expected_results)


def test_output_grid_search_forecaster_multiseries_ForecasterRecursiveMultiSeries_one_step_ahead():
    """
    Test output of grid_search_forecaster_multiseries when series and exog are DataFrames,
    forecaster is ForecasterRecursiveMultiSeries and method is one_step_ahead.
    """
    metrics = ['mean_absolute_error', mean_absolute_percentage_error, mean_absolute_scaled_error]
    forecaster = ForecasterRecursiveMultiSeries(
            estimator          = Ridge(random_state=123),
            lags               = 10,
            encoding           = 'ordinal',
            transformer_series = StandardScaler(),
            transformer_exog   = StandardScaler(),
            weight_func        = None,
            series_weights     = None,
            differentiation    = None,
            dropna_from_series = False,
        )
    cv = OneStepAheadFold(
            initial_train_size = 1000,
         )
    levels = ["item_1", "item_2", "item_3"]
    param_grid = {
        "alpha": np.logspace(-1, 1, 3),
    }
    lags_grid = [3, 7]

    results = grid_search_forecaster_multiseries(
        forecaster         = forecaster,
        series             = series_long_dt_item_sales,
        exog               = exog_long_dt_item_sales,
        param_grid         = param_grid,
        lags_grid          = lags_grid,
        cv                 = cv,
        metric             = metrics,
        aggregate_metric   = ["average", "weighted_average", "pooling"],
        levels             = levels,
        return_best        = False,
        n_jobs             = 'auto',
        verbose            = False,
        show_progress      = False
    )
    
    expected_results = pd.DataFrame({
        "levels": [
            ["item_1", "item_2", "item_3"],
            ["item_1", "item_2", "item_3"],
            ["item_1", "item_2", "item_3"],
            ["item_1", "item_2", "item_3"],
            ["item_1", "item_2", "item_3"],
            ["item_1", "item_2", "item_3"],
        ],
        "lags": [
            np.array([1, 2, 3, 4, 5, 6, 7]),
            np.array([1, 2, 3, 4, 5, 6, 7]),
            np.array([1, 2, 3, 4, 5, 6, 7]),
            np.array([1, 2, 3]),
            np.array([1, 2, 3]),
            np.array([1, 2, 3]),
        ],
        "lags_label": [
            np.array([1, 2, 3, 4, 5, 6, 7]),
            np.array([1, 2, 3, 4, 5, 6, 7]),
            np.array([1, 2, 3, 4, 5, 6, 7]),
            np.array([1, 2, 3]),
            np.array([1, 2, 3]),
            np.array([1, 2, 3]),
        ],
        "params": [
            {"alpha": 10.0},
            {"alpha": 1.0},
            {"alpha": 0.1},
            {"alpha": 10.0},
            {"alpha": 1.0},
            {"alpha": 0.1},
        ],
        "mean_absolute_error__average": [
            2.3946101679147835,
            2.396947110515903,
            2.3971835092279474,
            2.601624329202654,
            2.605630817902648,
            2.6060367442128034,
        ],
        "mean_absolute_error__weighted_average": [
            2.3946101679147835,
            2.396947110515903,
            2.3971835092279474,
            2.601624329202654,
            2.605630817902648,
            2.606036744212804,
        ],
        "mean_absolute_error__pooling": [
            2.3946101679147835,
            2.396947110515903,
            2.3971835092279483,
            2.601624329202654,
            2.6056308179026484,
            2.606036744212804,
        ],
        "mean_absolute_percentage_error__average": [
            0.13256162082722348,
            0.13271450150371536,
            0.13272997272758183,
            0.1426513799658221,
            0.14290701426454108,
            0.1429329239957371,
        ],
        "mean_absolute_percentage_error__weighted_average": [
            0.13256162082722348,
            0.13271450150371536,
            0.13272997272758183,
            0.1426513799658221,
            0.14290701426454108,
            0.1429329239957371,
        ],
        "mean_absolute_percentage_error__pooling": [
            0.13256162082722345,
            0.1327145015037154,
            0.13272997272758183,
            0.1426513799658221,
            0.14290701426454108,
            0.14293292399573712,
        ],
        "mean_absolute_scaled_error__average": [
            0.903804904969063,
            0.9042948967585162,
            0.9043444690673287,
            0.9865496806997074,
            0.9875258142950895,
            0.9876248953585223,
        ],
        "mean_absolute_scaled_error__weighted_average": [
            0.903804904969063,
            0.9042948967585162,
            0.9043444690673287,
            0.9865496806997074,
            0.9875258142950895,
            0.9876248953585223,
        ],
        "mean_absolute_scaled_error__pooling": [
            0.903804904969063,
            0.9042948967585163,
            0.9043444690673288,
            0.9865496806997072,
            0.9875258142950895,
            0.9876248953585223,
        ],
        "n_evaluated": [291] * 6,
        "alpha": [10.0, 1.0, 0.1, 10.0, 1.0, 0.1],
    },
    index = pd.RangeIndex(start=0, stop=6, step=1)
    )

    pd.testing.assert_frame_equal(results, expected_results)


def test_output_grid_search_forecaster_multiseries_ForecasterDirectMultiVariate_one_step_ahead():
    """
    Test output of grid_search_forecaster_multiseries when series and exog are DataFrames,
    forecaster is ForecasterDirectMultiVariate and method is one_step_ahead.
    """
    metrics = ['mean_absolute_error', mean_absolute_percentage_error, mean_absolute_scaled_error]
    forecaster = ForecasterDirectMultiVariate(
                    estimator          = Ridge(random_state=123),
                    lags               = 10,
                    steps              = 10,
                    level              = 'item_1',
                    transformer_series = StandardScaler(),
                    transformer_exog   = StandardScaler(),
                )

    cv = OneStepAheadFold(
            initial_train_size = 1000,
        )
    levels = ["item_1", "item_2", "item_3"]
    param_grid = {
        "alpha": np.logspace(-1, 1, 3),
    }
    lags_grid = [3, 7]

    results = grid_search_forecaster_multiseries(
        forecaster         = forecaster,
        series             = series_wide_dt_item_sales,
        exog               = exog_wide_dt_item_sales,
        cv                 = cv,
        param_grid         = param_grid,
        lags_grid          = lags_grid,
        metric             = metrics,
        aggregate_metric   = ["average", "weighted_average", "pooling"],
        levels             = levels,
        return_best        = False,
        verbose            = False,
        show_progress      = False
    )
    
    expected_results = pd.DataFrame(
        {
            "levels": [
                ["item_1"],
                ["item_1"],
                ["item_1"],
                ["item_1"],
                ["item_1"],
                ["item_1"],
            ],
            "lags": [
                np.array([1, 2, 3, 4, 5, 6, 7]),
                np.array([1, 2, 3, 4, 5, 6, 7]),
                np.array([1, 2, 3, 4, 5, 6, 7]),
                np.array([1, 2, 3]),
                np.array([1, 2, 3]),
                np.array([1, 2, 3]),
            ],
            "lags_label": [
                np.array([1, 2, 3, 4, 5, 6, 7]),
                np.array([1, 2, 3, 4, 5, 6, 7]),
                np.array([1, 2, 3, 4, 5, 6, 7]),
                np.array([1, 2, 3]),
                np.array([1, 2, 3]),
                np.array([1, 2, 3]),
            ],
            "params": [
                {"alpha": 10.0},
                {"alpha": 0.1},
                {"alpha": 1.0},
                {"alpha": 0.1},
                {"alpha": 1.0},
                {"alpha": 10.0},
            ],
            "mean_absolute_error": [
                0.7600264544136605,
                0.7605004350225983,
                0.7605129262860596,
                0.8341071957239382,
                0.8343087214360115,
                0.8361431070086648,
            ],
            "mean_absolute_percentage_error": [
                0.036216019829606136,
                0.036195263666298966,
                0.03620014208080423,
                0.03985384408145331,
                0.03987178363288493,
                0.04003870940397041,
            ],
            "mean_absolute_scaled_error": [
                0.49951371724580923,
                0.49985237090680723,
                0.4998579435117348,
                0.5481820999049536,
                0.5483097618209474,
                0.5494702675113005,
            ],
            "n_evaluated": [88] * 6,
            "alpha": [10.0, 0.1, 1.0, 0.1, 1.0, 10.0],
        },
        index=pd.RangeIndex(start=0, stop=6, step=1),
    )

    pd.testing.assert_frame_equal(results, expected_results)


@pytest.mark.parametrize(
    "estimator, expected_metric",
    [
        (
            # NOTE: `max_cat_to_onehot=4` was the default until XGBoost 3.5, which
            # splits the categorical features one category against the rest.
            XGBRegressor(
                n_estimators=10, max_depth=2, max_cat_to_onehot=4,
                random_state=123, verbosity=0
            ),
            [0.2673461097555846, 1.8144019420146484]
        ),
        (
            HistGradientBoostingRegressor(
                max_iter=10, max_depth=2, min_samples_leaf=3, random_state=123
            ),
            [1.7525082708447246, 3.1045279207624294]
        ),
    ],
    ids=['XGBRegressor', 'HistGradientBoostingRegressor']
)
def test_output_grid_search_forecaster_multiseries_one_step_ahead_ForecasterDirectMultiVariate_categorical_set_params(
    estimator, expected_metric
):
    """
    Test output of grid_search_forecaster_multiseries with OneStepAheadFold and
    a ForecasterDirectMultiVariate whose estimator configures the categorical
    features with `set_params` (XGBoost and HistGradientBoosting). The
    `set_params` of each candidate replaces the estimators of the forecaster
    with clones, and the categorical configuration of the split must be
    restored, otherwise the categorical feature is evaluated as numeric. The
    expected metrics are the ones of `backtesting_forecaster_multiseries` with
    `steps=1` and `refit=False` (up to 1e-7 with XGBoost).
    """
    series = pd.DataFrame(
        {'l1': y_cat_effect.to_numpy(), 'l2': y_cat_effect.to_numpy()[::-1]},
        index=y_cat_effect.index
    )
    forecaster = ForecasterDirectMultiVariate(
        estimator=estimator, level='l1', lags=3, steps=1
    )
    cv = OneStepAheadFold(initial_train_size=40)

    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        results = grid_search_forecaster_multiseries(
            forecaster    = forecaster,
            series        = series,
            exog          = exog_cat_effect,
            cv            = cv,
            param_grid    = {'learning_rate': [0.1, 0.3]},
            metric        = 'mean_absolute_error',
            return_best   = False,
            verbose       = False,
            show_progress = False
        )

    expected_results = pd.DataFrame(
        {
            "levels": [['l1'], ['l1']],
            "lags": [[1, 2, 3], [1, 2, 3]],
            "lags_label": [[1, 2, 3], [1, 2, 3]],
            "params": [{'learning_rate': 0.3}, {'learning_rate': 0.1}],
            "mean_absolute_error": np.array(expected_metric),
            "n_evaluated": [20, 20],
            "learning_rate": np.array([0.3, 0.1]),
        },
        index=pd.RangeIndex(start=0, stop=2, step=1),
    )

    pd.testing.assert_frame_equal(results, expected_results)


def test_output_grid_search_forecaster_multiseries_one_step_ahead_categorical_params_of_estimator_in_param_grid():
    """
    Test output of grid_search_forecaster_multiseries with OneStepAheadFold
    when the forecaster has `categorical_features=None` and `param_grid`
    includes the categorical parameter of the estimator (`categorical_features`
    of HistGradientBoosting). The forecaster configures nothing, so each
    candidate must be evaluated with its own value. The expected metrics are
    the ones of `backtesting_forecaster_multiseries` with `steps=1` and
    `refit=False`.
    """
    series = pd.DataFrame(
        {'l1': y_cat_effect.to_numpy(), 'l2': y_cat_effect.to_numpy()[::-1]},
        index=y_cat_effect.index
    )
    exog_codes = (
        exog_cat_effect['exog_cat'].cat.codes.astype(float).to_frame('exog_codes')
    )
    forecaster = ForecasterDirectMultiVariate(
        estimator            = HistGradientBoostingRegressor(
                                   max_iter=10, max_depth=2, min_samples_leaf=3,
                                   learning_rate=0.3, random_state=123
                               ),
        level                = 'l1',
        lags                 = 3,
        steps                = 1,
        categorical_features = None
    )
    cv = OneStepAheadFold(initial_train_size=40)

    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        results = grid_search_forecaster_multiseries(
            forecaster    = forecaster,
            series        = series,
            exog          = exog_codes,
            cv            = cv,
            param_grid    = {'categorical_features': [None, [6]]},
            metric        = 'mean_absolute_error',
            return_best   = False,
            verbose       = False,
            show_progress = False
        )

    expected_results = pd.DataFrame(
        {
            "levels": [['l1'], ['l1']],
            "lags": [[1, 2, 3], [1, 2, 3]],
            "lags_label": [[1, 2, 3], [1, 2, 3]],
            "params": [
                {'categorical_features': [6]}, {'categorical_features': None}
            ],
            "mean_absolute_error": np.array(
                [1.7525082708447246, 2.104037750474501]
            ),
            "n_evaluated": [20, 20],
            "categorical_features": [[6], None],
        },
        index=pd.RangeIndex(start=0, stop=2, step=1),
    )

    pd.testing.assert_frame_equal(results, expected_results)


def test_output_grid_search_forecaster_multiseries_ForecasterRecursiveMultiSeries_one_step_ahead_input_is_dict():
    """
    Test output of grid_search_forecaster_multiseries when series and exog are dictionaries,
    forecaster is ForecasterRecursiveMultiSeries and method is one_step_ahead.
    """
    metrics = ['mean_absolute_error', mean_absolute_percentage_error, mean_absolute_scaled_error]
    forecaster = ForecasterRecursiveMultiSeries(
            estimator          = LGBMRegressor(random_state=678, verbose=-1),
            lags               = 3,
            encoding           = 'ordinal',
            transformer_series = StandardScaler(),
            transformer_exog   = StandardScaler(),
            weight_func        = None,
            series_weights     = None,
            differentiation    = None,
            dropna_from_series = False,
        )
    cv = OneStepAheadFold(
            initial_train_size = 213
         )
    levels = ["id_1000", "id_1001", "id_1002", "id_1003", "id_1004"]
    param_grid = {
            "n_estimators": [5, 10],
            "max_depth": [2, 3]
        }
    lags_grid = [3, 5]

    results = grid_search_forecaster_multiseries(
        forecaster         = forecaster,
        series             = series_dict_nans,
        exog               = exog_dict_nans,
        cv                 = cv,
        param_grid         = param_grid,
        lags_grid          = lags_grid,
        metric             = metrics,
        aggregate_metric   = ["average", "weighted_average", "pooling"],
        levels             = levels,
        return_best        = False,
        verbose            = False,
        show_progress      = False
    )
    
    expected_results = pd.DataFrame({
        "levels": [
            ["id_1000", "id_1001", "id_1002", "id_1003", "id_1004"],
            ["id_1000", "id_1001", "id_1002", "id_1003", "id_1004"],
            ["id_1000", "id_1001", "id_1002", "id_1003", "id_1004"],
            ["id_1000", "id_1001", "id_1002", "id_1003", "id_1004"],
            ["id_1000", "id_1001", "id_1002", "id_1003", "id_1004"],
            ["id_1000", "id_1001", "id_1002", "id_1003", "id_1004"],
            ["id_1000", "id_1001", "id_1002", "id_1003", "id_1004"],
            ["id_1000", "id_1001", "id_1002", "id_1003", "id_1004"],
        ],
        "lags": [
            np.array([1, 2, 3, 4, 5]),
            np.array([1, 2, 3]),
            np.array([1, 2, 3]),
            np.array([1, 2, 3, 4, 5]),
            np.array([1, 2, 3, 4, 5]),
            np.array([1, 2, 3]),
            np.array([1, 2, 3]),
            np.array([1, 2, 3, 4, 5]),
        ],
        "lags_label": [
            np.array([1, 2, 3, 4, 5]),
            np.array([1, 2, 3]),
            np.array([1, 2, 3]),
            np.array([1, 2, 3, 4, 5]),
            np.array([1, 2, 3, 4, 5]),
            np.array([1, 2, 3]),
            np.array([1, 2, 3]),
            np.array([1, 2, 3, 4, 5]),
        ],
        "params": [
            {"max_depth": 3, "n_estimators": 10},
            {"max_depth": 3, "n_estimators": 10},
            {"max_depth": 2, "n_estimators": 10},
            {"max_depth": 2, "n_estimators": 10},
            {"max_depth": 3, "n_estimators": 5},
            {"max_depth": 3, "n_estimators": 5},
            {"max_depth": 2, "n_estimators": 5},
            {"max_depth": 2, "n_estimators": 5},
        ],
        "mean_absolute_error__average": [
            595.4248731239852,
            601.61658409234,
            641.5971327961081,
            643.5830924971917,
            677.9145593017354,
            687.1976066932838,
            709.8383108516048,
            712.5538939535741,
        ],
        "mean_absolute_error__weighted_average": [
            601.0754794775827,
            602.8512611773792,
            637.9906397322952,
            635.3319731010223,
            669.4535161312964,
            674.4638410667131,
            694.4718207943295,
            695.1809840497659,
        ],
        "mean_absolute_error__pooling": [
            601.0754794775827,
            602.8512611773791,
            637.9906397322952,
            635.3319731010222,
            669.4535161312965,
            674.4638410667131,
            694.4718207943295,
            695.1809840497659,
        ],
        "mean_absolute_percentage_error__average": [
            1.13122611897686e16,
            1.1653837498770236e16,
            1.1977069509022024e16,
            1.2092182501085004e16,
            1.2255524771350234e16,
            1.2487020718197592e16,
            1.3255138678699688e16,
            1.320416830274058e16,
        ],
        "mean_absolute_percentage_error__weighted_average": [
            1.6602167501530896e16,
            1.7103473739202362e16,
            1.757785740892441e16,
            1.7746800217419718e16,
            1.7986525563708256e16,
            1.832627501087992e16,
            1.945358482341537e16,
            1.9378779379561716e16,
        ],
        "mean_absolute_percentage_error__pooling": [
            1.6602167501530896e16,
            1.7103473739202362e16,
            1.7577857408924412e16,
            1.7746800217419718e16,
            1.7986525563708258e16,
            1.832627501087992e16,
            1.9453584823415372e16,
            1.9378779379561716e16,
        ],
        "mean_absolute_scaled_error__average": [
            1.417023712724175,
            1.4275505626957525,
            1.5019763039424583,
            1.4996687116806353,
            1.5834518983885666,
            1.6005565393675263,
            1.6406530125774816,
            1.6427107400759815,
        ],
        "mean_absolute_scaled_error__weighted_average": [
            1.7455071884634479,
            1.7503247426667086,
            1.8446657843016798,
            1.835863308186015,
            1.9368626322669988,
            1.9495326400323336,
            2.004325583672197,
            2.004834736270324,
        ],
        "mean_absolute_scaled_error__pooling": [
            1.7455071884634479,
            1.7503247426667086,
            1.8446657843016805,
            1.835863308186015,
            1.9368626322669986,
            1.9495326400323336,
            2.004325583672197,
            2.004834736270324,
        ],
        "n_evaluated": [417] * 8,
        "max_depth": [3, 3, 2, 2, 3, 3, 2, 2],
        "n_estimators": [10, 10, 10, 10, 5, 5, 5, 5],
        },
        index = pd.RangeIndex(start=0, stop=8, step=1)
    )

    pd.testing.assert_frame_equal(results, expected_results)


@pytest.mark.parametrize(
    'series_type', ['dict', 'long'], ids=lambda st: f'series_type: {st}'
)
def test_output_grid_search_forecaster_multiseries_ForecasterRecursiveMultiSeries_one_step_ahead_initial_train_size_greater_than_longest_series(series_type):
    """
    Test output of grid_search_forecaster_multiseries with a OneStepAheadFold
    when the series do not cover the same period and `initial_train_size` (35)
    is greater than the length of the longest series (30) but smaller than the
    span of the series (50), over which the train and test sets are split.
    Only 'l2' has values in the test set, so the three aggregated metrics are
    equal. The best forecaster is refitted on all the observations of both
    series.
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
    cv = OneStepAheadFold(initial_train_size=35)

    results = grid_search_forecaster_multiseries(
                  forecaster        = forecaster,
                  series            = series,
                  cv                = cv,
                  param_grid        = {'alpha': [0.01, 1]},
                  lags_grid         = [3, 5],
                  metric            = 'mean_absolute_error',
                  aggregate_metric  = ['average', 'weighted_average', 'pooling'],
                  return_best       = True,
                  verbose           = False,
                  show_progress     = False,
                  suppress_warnings = True
              )

    expected_mae = [
        0.22297398871870422, 0.22814308884928106, 0.22917458933203,
        0.23035548103646877
    ]
    expected_results = pd.DataFrame({
        'levels': [['l1', 'l2']] * 4,
        'lags': [
            np.array([1, 2, 3, 4, 5]), np.array([1, 2, 3]),
            np.array([1, 2, 3]), np.array([1, 2, 3, 4, 5])
        ],
        'lags_label': [
            np.array([1, 2, 3, 4, 5]), np.array([1, 2, 3]),
            np.array([1, 2, 3]), np.array([1, 2, 3, 4, 5])
        ],
        'params': [{'alpha': 1}, {'alpha': 0.01}, {'alpha': 1}, {'alpha': 0.01}],
        'mean_absolute_error__average': expected_mae,
        'mean_absolute_error__weighted_average': expected_mae,
        'mean_absolute_error__pooling': expected_mae,
        'n_evaluated': [15] * 4,
        'alpha': [1., 0.01, 1., 0.01]
    })

    pd.testing.assert_frame_equal(results, expected_results)
    np.testing.assert_array_equal(forecaster.lags, np.array([1, 2, 3, 4, 5]))
    assert forecaster.estimator.alpha == 1
    assert forecaster.series_names_in_ == ['l1', 'l2']
    assert forecaster.training_range_['l1'][-1] == pd.Timestamp('2020-01-30')
    assert forecaster.training_range_['l2'][-1] == pd.Timestamp('2020-02-19')


def test_output_grid_search_forecaster_multiseries_ForecasterRecursiveMultiSeries_one_step_ahead_series_ends_at_end_of_train():
    """
    Test output of grid_search_forecaster_multiseries with a OneStepAheadFold
    when a series ends at the end of the training set ('l1' ends at position
    29 and `initial_train_size` is 30). It has nothing to evaluate, so it is
    left out of the test set and the candidates are evaluated with 'l2'.
    """
    forecaster = ForecasterRecursiveMultiSeries(
                     estimator          = Ridge(random_state=123),
                     lags               = 3,
                     encoding           = 'ordinal',
                     transformer_series = None
                 )
    cv = OneStepAheadFold(initial_train_size=30)

    results = grid_search_forecaster_multiseries(
                  forecaster        = forecaster,
                  series            = series_dict_dt_different_periods,
                  cv                = cv,
                  param_grid        = {'alpha': [0.01, 1]},
                  lags_grid         = [3, 5],
                  metric            = 'mean_absolute_error',
                  aggregate_metric  = ['average', 'weighted_average', 'pooling'],
                  return_best       = False,
                  verbose           = False,
                  show_progress     = False,
                  suppress_warnings = True
              )

    expected_mae = [
        0.2139719995055757, 0.21511679537252698, 0.2164188294756968,
        0.23456642114215853
    ]
    expected_results = pd.DataFrame({
        'levels': [['l1', 'l2']] * 4,
        'lags': [
            np.array([1, 2, 3, 4, 5]), np.array([1, 2, 3]),
            np.array([1, 2, 3]), np.array([1, 2, 3, 4, 5])
        ],
        'lags_label': [
            np.array([1, 2, 3, 4, 5]), np.array([1, 2, 3]),
            np.array([1, 2, 3]), np.array([1, 2, 3, 4, 5])
        ],
        'params': [{'alpha': 1}, {'alpha': 1}, {'alpha': 0.01}, {'alpha': 0.01}],
        'mean_absolute_error__average': expected_mae,
        'mean_absolute_error__weighted_average': expected_mae,
        'mean_absolute_error__pooling': expected_mae,
        'n_evaluated': [20] * 4,
        'alpha': [1., 1., 0.01, 0.01]
    })

    pd.testing.assert_frame_equal(results, expected_results)


@pytest.mark.parametrize(
    "cv_class", [TimeSeriesFold, OneStepAheadFold], ids=lambda cv: cv.__name__
)
def test_grid_search_forecaster_multiseries_cv_differentiation_is_ignored(cv_class):
    """
    Test that `differentiation` of the cv has no effect in
    grid_search_forecaster_multiseries with a dict as `differentiation`: a value
    different from the maximum order gives the same results as `None`.
    """
    kwargs = {'steps': 4} if cv_class is TimeSeriesFold else {}
    cv = cv_class(initial_train_size=30, verbose=False, **kwargs)
    with pytest.warns(FutureWarning, match="`differentiation` is deprecated"):
        cv_explicit = cv_class(
            initial_train_size=30, differentiation=1, verbose=False, **kwargs
        )

    results = []
    for cv_search in [cv, cv_explicit]:
        forecaster = ForecasterRecursiveMultiSeries(
            estimator=Ridge(random_state=123),
            lags=2,
            differentiation={'l1': 1, 'l2': 2, '_unknown_level': 1},
        )
        results.append(
            grid_search_forecaster_multiseries(
                forecaster=forecaster, series=series_dict_range, cv=cv_search,
                param_grid={'alpha': [0.01, 1]}, metric='mean_absolute_error',
                show_progress=False
            )
        )

    pd.testing.assert_frame_equal(results[0], results[1])
    assert len(results[0]) == 2


@pytest.mark.parametrize(
    "forecaster, metric_name",
    [
        (
            ForecasterRecursiveMultiSeries(estimator=Ridge(random_state=123), lags=2),
            "r2_score__weighted_average",
        ),
        (
            ForecasterDirectMultiVariate(
                estimator=Ridge(random_state=123), level="l1", steps=3, lags=2
            ),
            "r2_score",
        ),
    ],
    ids=lambda dt: f"{type(dt).__name__ if not isinstance(dt, str) else dt}",
)
def test_grid_search_forecaster_multiseries_maximizes_metric_when_greater_is_better(
    forecaster, metric_name
):
    """
    Test that, with a metric in which greater values are better (`r2_score`),
    the results are sorted in descending order by the first metric (with the
    suffix of the aggregation when there are several levels) and
    `return_best` refits the forecaster with the best candidate.
    """
    forecaster = deepcopy(forecaster)
    cv = TimeSeriesFold(
        steps=3, initial_train_size=len(series_wide_range) - 12, refit=False
    )
    results = grid_search_forecaster_multiseries(
        forecaster=forecaster,
        series=series_wide_range,
        cv=cv,
        param_grid={"alpha": [0.01, 1, 100]},
        metric=[r2_score, "mean_absolute_error"],
        aggregate_metric=["weighted_average", "average"],
        return_best=True,
    )

    assert results.columns[4] == metric_name
    assert results[metric_name].nunique() > 1
    assert results[metric_name].is_monotonic_decreasing
    assert forecaster.estimator.alpha == results.loc[0, "alpha"]


def test_grid_search_forecaster_multiseries_when_exog_has_NaN_in_test_fold_and_estimator_is_linear_model():
    """
    Test grid_search_forecaster_multiseries evaluates every candidate when
    `exog` has a missing value in the test set of a fold and the estimator is a
    linear model: the backtesting of each candidate returns NaN predictions for
    the dates that cannot be predicted, which are left out of the metrics with
    a MissingValuesWarning, instead of skipping the candidate.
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
    cv = TimeSeriesFold(steps=10, initial_train_size=60, refit=False)

    warn_msg = re.escape(
        "NaN predictions per series: {'a': 5, 'b': 5} (10 in total)."
    )
    with pytest.warns(MissingValuesWarning, match=warn_msg):
        results = grid_search_forecaster_multiseries(
                      forecaster    = forecaster,
                      series        = series,
                      exog          = exog,
                      cv            = cv,
                      param_grid    = {'alpha': [0.1, 1.]},
                      metric        = 'mean_absolute_error',
                      return_best   = False,
                      n_jobs        = 1,
                      verbose       = False,
                      show_progress = False
                  )

    assert len(results) == 2
    assert sorted(params['alpha'] for params in results['params']) == [0.1, 1.]
    assert not results['mean_absolute_error__average'].isna().any()


@pytest.mark.parametrize(
    "estimator, refit, n_jobs, expected_n_jobs",
    [(Ridge(), True, 'auto', 1),
     (HistGradientBoostingRegressor(max_iter=5), True, 'auto', max(1, cpu_count() - 1)),
     (HistGradientBoostingRegressor(max_iter=5), False, 'auto', max(1, cpu_count() - 1)),
     (DecisionTreeRegressor(max_depth=2), False, 'auto', 1),
     (HistGradientBoostingRegressor(max_iter=5), True, 2, 2),
     (HistGradientBoostingRegressor(max_iter=5), True, 10, 10)],
    ids=[
        'auto, Ridge', 'auto, HistGradientBoostingRegressor',
        'auto, HistGradientBoostingRegressor, no refit',
        'auto, DecisionTreeRegressor, no refit', 'int', 'int above folds'
    ]
)
def test_grid_search_forecaster_multiseries_n_jobs_auto_resolved_with_the_rules_of_each_candidate(
    estimator, refit, n_jobs, expected_n_jobs
):
    """
    Test that grid_search_forecaster_multiseries resolves `n_jobs='auto'` with
    `select_n_jobs_backtesting` for each candidate and passes the integer to
    `backtesting_forecaster_multiseries`, so the work threshold of a single backtesting does not
    reduce it. Without refit, the rules give one job, except with
    `HistGradientBoostingRegressor`. The backtesting starts at most one job
    per fold (4). `Parallel` is mocked with a sequential one, so no workers
    are started.
    """
    forecaster = ForecasterRecursiveMultiSeries(estimator=estimator, lags=3)
    cv = TimeSeriesFold(
             steps              = 10,
             initial_train_size = 10,
             refit              = refit,
             fixed_train_size   = False
         )

    with (
        patch(
            "skforecast.model_selection._search.backtesting_forecaster_multiseries",
            wraps=backtesting_forecaster_multiseries
        ) as mock_backtesting,
        patch(
            "skforecast.model_selection._validation.Parallel",
            side_effect=lambda **kwargs: Parallel(n_jobs=1)
        ) as mock_parallel
    ):
        grid_search_forecaster_multiseries(
            forecaster    = forecaster,
            series        = series_wide_range,
            cv            = cv,
            param_grid    = {'random_state': [1, 2]},
            metric        = 'mean_absolute_error',
            return_best   = False,
            n_jobs        = n_jobs,
            show_progress = False
        )

    assert mock_backtesting.call_count == 2
    for call in mock_backtesting.call_args_list:
        assert call.kwargs['n_jobs'] == expected_n_jobs
    for call in mock_parallel.call_args_list:
        assert call.kwargs == {'n_jobs': min(expected_n_jobs, 4)}
