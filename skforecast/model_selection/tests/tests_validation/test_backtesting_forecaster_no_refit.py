# Unit test _backtesting_forecaster No refit
# ==============================================================================
import pytest
import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import StandardScaler
from sklearn.compose import make_column_transformer, make_column_selector
from sklearn.ensemble import HistGradientBoostingRegressor
from lightgbm import LGBMRegressor
from xgboost import XGBRegressor
from catboost import CatBoostClassifier
from skforecast.recursive import ForecasterRecursive, ForecasterRecursiveClassifier
from skforecast.direct import ForecasterDirect
from skforecast.model_selection._validation import _backtesting_forecaster
from skforecast.model_selection._split import TimeSeriesFold
from skforecast.exceptions import MissingValuesWarning

# Fixtures
from ..fixtures_model_selection import y, y_clf
from ..fixtures_model_selection import exog
from ..fixtures_model_selection import out_sample_residuals


# ******************************************************************************
# * Test _backtesting_forecaster No Interval                                   *
# ******************************************************************************

@pytest.mark.parametrize("n_jobs", [-1, 1, 'auto'],
                         ids=lambda n: f'n_jobs: {n}')
def test_output_backtesting_forecaster_no_exog_no_remainder_ForecasterRecursive_with_mocked(n_jobs):
    """
    Test output of _backtesting_forecaster with backtesting mocked, interval no.
    Estimator is LinearRegression with lags=3, Series y is mocked, no exog, 
    12 observations to backtest, steps=4 (no remainder), metric='mean_squared_error'
    ForecasterRecursive.
    """
    expected_metric = pd.DataFrame({"mean_squared_error": [0.0646438286283131]})
    expected_predictions = pd.DataFrame({
        'pred': np.array([0.55717779, 0.43355138, 0.54969767, 0.52945466, 
                          0.39585199, 0.55935949, 0.45263533, 0.4578669 , 
                          0.36988237, 0.57912951, 0.48686057, 0.45709952])}, 
        index=pd.RangeIndex(start=38, stop=50, step=1)
    )
    expected_predictions.insert(0, 'fold', [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2])

    forecaster = ForecasterRecursive(estimator=LinearRegression(), lags=3)
    n_backtest = 12
    y_train = y[:-n_backtest]

    cv = TimeSeriesFold(
            steps                 = 4,
            initial_train_size    = len(y_train),
            window_size           = None,
            refit                 = False,
            fixed_train_size      = True,
            gap                   = 0,
            skip_folds            = None,
            allow_incomplete_fold = True,
            return_all_indexes    = False,
        )
    
    metric, backtest_predictions = _backtesting_forecaster(
                                       forecaster = forecaster,
                                       y          = y,
                                       cv         = cv,
                                       exog       = None,
                                       metric     = 'mean_squared_error',
                                       n_jobs     = n_jobs,
                                       verbose    = False
                                   )
                                   
    expected_metric.insert(1, 'n_evaluated', [12])
    pd.testing.assert_frame_equal(expected_metric, metric)
    expected_predictions.insert(1, 'step', [1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4])
    expected_predictions.insert(2, 'y_true', [
        0.94416002, 0.50183668, 0.62395295, 0.1156184, 0.31728548, 0.41482621,
        0.86630916, 0.25045537, 0.48303426, 0.98555979, 0.51948512, 0.61289453
    ])
    pd.testing.assert_frame_equal(expected_predictions, backtest_predictions)


@pytest.mark.parametrize("n_jobs", [-1, 1, 'auto'],
                         ids=lambda n: f'n_jobs: {n}')
def test_output_backtesting_forecaster_ForecasterRecursiveClassifier_with_mocked(n_jobs):
    """
    Test output of _backtesting_forecaster with ForecasterRecursiveClassifier.
    """
    expected_metrics = pd.DataFrame(
        data=[[0.5, 0.43333333]],
        columns=['accuracy_score', 'balanced_accuracy_score']
    )
    expected_predictions = pd.DataFrame(
        {
            "fold": [0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 2, 2],
            "pred": [
                "bus",
                "train",
                "bus",
                "train",
                "bus",
                "train",
                "bus",
                "bus",
                "bus",
                "bus",
                "bus",
                "bus",
            ],
            "bus_proba": [
                0.6559317845826198,
                0.3304083470592666,
                0.6559317845826198,
                0.3304083470592666,
                0.6559317845826198,
                0.3208996705045411,
                0.6969423986958484,
                0.5247651958507925,
                0.5982027247322297,
                0.5470565367215161,
                0.627955134919527,
                0.4681797915786577,
            ],
            "car_proba": [
                0.30328326075516504,
                0.06028875855870285,
                0.30328326075516504,
                0.06028875855870285,
                0.30328326075516504,
                0.050707430670005535,
                0.20964127258244775,
                0.11450533050056924,
                0.3688112367764138,
                0.23585075389279955,
                0.3352751590896197,
                0.13131304066617613,
            ],
            "train_proba": [
                0.04078495466221505,
                0.6093028943820306,
                0.04078495466221505,
                0.6093028943820306,
                0.04078495466221505,
                0.6283928988254535,
                0.0934163287217039,
                0.3607294736486382,
                0.03298603849135651,
                0.21709270938568437,
                0.03676970599085324,
                0.40050716775516615,
            ],
        },
        index=pd.RangeIndex(start=38, stop=50, step=1)
    )

    forecaster = ForecasterRecursiveClassifier(
        estimator=LogisticRegression(), lags=3
    )

    cv = TimeSeriesFold(
            steps                 = 5,
            initial_train_size    = len(y_clf) - 12,
            refit                 = False,
            gap                   = 0,
            skip_folds            = None,
            allow_incomplete_fold = True,
        )

    metric, backtest_predictions = _backtesting_forecaster(
                                        forecaster = forecaster,
                                        y          = y_clf,
                                        exog       = None,
                                        cv         = cv,
                                        metric     = ['accuracy_score', 'balanced_accuracy_score'],
                                        n_jobs     = n_jobs,
                                        verbose    = False
                                   )

    expected_metrics.insert(2, 'n_evaluated', [12])
    pd.testing.assert_frame_equal(expected_metrics, metric)
    expected_predictions.insert(1, 'step', [1, 2, 3, 4, 5, 1, 2, 3, 4, 5, 1, 2])
    expected_predictions.insert(2, 'y_true', [
        'bus', 'train', 'bus', 'train', 'car', 'bus', 'train', 'train', 'bus', 'car',
        'car', 'bus'
    ])
    pd.testing.assert_frame_equal(expected_predictions, backtest_predictions)


def test_output_backtesting_forecaster_ForecasterRecursiveClassifier_CatBoostClassifier():
    """
    Test output of _backtesting_forecaster with ForecasterRecursiveClassifier
    and CatBoostClassifier, whose lags are native categorical features
    (`features_encoding='auto'`).
    """
    expected_metrics = pd.DataFrame(
        data=[[0.4166666666666667, 0.42777777777777776]],
        columns=['accuracy_score', 'balanced_accuracy_score']
    )
    expected_predictions = pd.DataFrame(
        {
            "fold": [0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 2, 2],
            "pred": [
                "car", "train", "car", "train", "car", "train",
                "car", "train", "car", "train", "bus", "bus",
            ],
            "bus_proba": [
                0.15262225273284843,
                0.43045932214692756,
                0.29671272467906284,
                0.32889561826105207,
                0.29671272467906284,
                0.43045932214692756,
                0.29671272467906284,
                0.32889561826105207,
                0.29671272467906284,
                0.32889561826105207,
                0.5215101173359493,
                0.6477586483958747,
            ],
            "car_proba": [
                0.8128241758388729,
                0.019976299135345574,
                0.6307982184148794,
                0.026582480581256816,
                0.6307982184148794,
                0.019976299135345574,
                0.6307982184148794,
                0.026582480581256816,
                0.6307982184148794,
                0.026582480581256816,
                0.1883185121480904,
                0.11100625882009661,
            ],
            "train_proba": [
                0.03455357142827862,
                0.5495643787177268,
                0.07248905690605777,
                0.6445219011576911,
                0.07248905690605777,
                0.5495643787177268,
                0.07248905690605777,
                0.6445219011576911,
                0.07248905690605777,
                0.6445219011576911,
                0.2901713705159602,
                0.2412350927840287,
            ],
        },
        index=pd.RangeIndex(start=38, stop=50, step=1)
    )

    forecaster = ForecasterRecursiveClassifier(
        estimator=CatBoostClassifier(
            iterations=100, depth=3, random_seed=123, verbose=0,
            allow_writing_files=False
        ),
        lags=3
    )

    cv = TimeSeriesFold(
            steps                 = 5,
            initial_train_size    = len(y_clf) - 12,
            refit                 = False,
            gap                   = 0,
            skip_folds            = None,
            allow_incomplete_fold = True,
        )

    metric, backtest_predictions = _backtesting_forecaster(
                                        forecaster = forecaster,
                                        y          = y_clf,
                                        exog       = None,
                                        cv         = cv,
                                        metric     = ['accuracy_score', 'balanced_accuracy_score'],
                                        n_jobs     = 1,
                                        verbose    = False
                                   )

    expected_metrics.insert(2, 'n_evaluated', [12])
    pd.testing.assert_frame_equal(expected_metrics, metric)
    expected_predictions.insert(1, 'step', [1, 2, 3, 4, 5, 1, 2, 3, 4, 5, 1, 2])
    expected_predictions.insert(2, 'y_true', [
        'bus', 'train', 'bus', 'train', 'car', 'bus', 'train', 'train', 'bus', 'car',
        'car', 'bus'
    ])
    pd.testing.assert_frame_equal(expected_predictions, backtest_predictions)


def test_output_backtesting_forecaster_no_exog_no_remainder_ForecasterDirect_with_mocked():
    """
    Test output of _backtesting_forecaster with backtesting mocked, interval no.
    Estimator is LinearRegression with lags=3, Series y is mocked, no exog, 
    12 observations to backtest, steps=4 (no remainder), metric='mean_squared_error'
    ForecasterDirect.
    """
    expected_metric = pd.DataFrame({"mean_squared_error": [0.06999891546733726]})
    expected_predictions = pd.DataFrame(
        {
            "pred": np.array(
                [
                    0.5468482,
                    0.44670961,
                    0.57651222,
                    0.52511275,
                    0.39745044,
                    0.53365885,
                    0.39390143,
                    0.47002119,
                    0.38080838,
                    0.56987255,
                    0.42302249,
                    0.45580163,
                ]
            )
        },
        index=pd.RangeIndex(start=38, stop=50, step=1),
    )
    expected_predictions.insert(0, 'fold', [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2])

    forecaster = ForecasterDirect(
                     estimator = LinearRegression(), 
                     lags      = 3,
                     steps     = 4
                 )
    n_backtest = 12
    y_train = y[:-n_backtest]
    cv = TimeSeriesFold(
            steps                 = 4,
            initial_train_size    = len(y_train),
            window_size           = None,
            refit                 = False,
            fixed_train_size      = True,
            gap                   = 0,
            skip_folds            = None,
            allow_incomplete_fold = True,
            return_all_indexes    = False,
        )
    metric, backtest_predictions = _backtesting_forecaster(
                                        forecaster = forecaster,
                                        y          = y,
                                        exog       = None,
                                        cv         = cv,
                                        metric     = 'mean_squared_error',
                                        verbose    = False
                                   )
                                   
    expected_metric.insert(1, 'n_evaluated', [12])
    pd.testing.assert_frame_equal(expected_metric, metric)
    expected_predictions.insert(1, 'step', [1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4])
    expected_predictions.insert(2, 'y_true', [
        0.94416002, 0.50183668, 0.62395295, 0.1156184, 0.31728548, 0.41482621,
        0.86630916, 0.25045537, 0.48303426, 0.98555979, 0.51948512, 0.61289453
    ])
    pd.testing.assert_frame_equal(expected_predictions, backtest_predictions)


def test_output_backtesting_forecaster_no_exog_no_initial_train_size_with_mocked():
    """
    Test output of _backtesting_forecaster with backtesting mocked, interval no.
    Estimator is LinearRegression with lags=3, Series y is mocked, no exog, 
    no initial_train_size, steps=1, ForecasterRecursive.
    """
    expected_metric = pd.DataFrame({"mean_squared_error": [0.05194702533929101]})
    expected_predictions = pd.DataFrame({
        'pred': np.array([
                    0.50394528, 0.53092847, 0.51638165, 0.47382814, 0.61996956,
                    0.47685471, 0.52565717, 0.50842469, 0.4925563 , 0.55717972,
                    0.45707228, 0.45990822, 0.53762873, 0.5230163 , 0.41661072,
                    0.51097738, 0.52448483, 0.48179537, 0.5307759 , 0.55580453,
                    0.51780297, 0.53189442, 0.55356883, 0.46142853, 0.52517734,
                    0.46241276, 0.49292214, 0.53169102, 0.40448875, 0.55686226,
                    0.46860633, 0.5098154 , 0.49041677, 0.48435035, 0.51152271,
                    0.56870534, 0.53226143, 0.49091506, 0.56878395, 0.42767269,
                    0.53335856, 0.48167273, 0.5658333 , 0.41464667, 0.56733702,
                    0.5724869 , 0.45299923]
                )
        }, 
        index=pd.RangeIndex(start=3, stop=50, step=1)
    )
    expected_predictions.insert(0, 'fold', np.arange(len(expected_predictions)))

    forecaster = ForecasterRecursive(estimator=LinearRegression(), lags=3)
    forecaster.fit(y=y)
    
    cv = TimeSeriesFold(
            steps                 = 1,
            initial_train_size    = None,
            window_size           = None,
            refit                 = False,
            fixed_train_size      = True,
            gap                   = 0,
            skip_folds            = None,
            allow_incomplete_fold = True,
            return_all_indexes    = False,
        )
    
    metric, backtest_predictions = _backtesting_forecaster(
                                        forecaster = forecaster,
                                        y          = y,
                                        cv         = cv,
                                        exog       = None,                                      
                                        metric     = 'mean_squared_error',
                                        verbose    = False
                                   )
                 
    expected_metric.insert(1, 'n_evaluated', [47])
    pd.testing.assert_frame_equal(expected_metric, metric)
    expected_predictions.insert(1, 'step', [
        1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
        1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1
    ])
    expected_predictions.insert(2, 'y_true', [
        0.55131477, 0.71946897, 0.42310646, 0.9807642, 0.68482974, 0.4809319,
        0.39211752, 0.34317802, 0.72904971, 0.43857224, 0.0596779, 0.39804426,
        0.73799541, 0.18249173, 0.17545176, 0.53155137, 0.53182759, 0.63440096,
        0.84943179, 0.72445532, 0.61102351, 0.72244338, 0.32295891, 0.36178866,
        0.22826323, 0.29371405, 0.63097612, 0.09210494, 0.43370117, 0.43086276,
        0.4936851, 0.42583029, 0.31226122, 0.42635131, 0.89338916, 0.94416002,
        0.50183668, 0.62395295, 0.1156184, 0.31728548, 0.41482621, 0.86630916,
        0.25045537, 0.48303426, 0.98555979, 0.51948512, 0.61289453
    ])
    pd.testing.assert_frame_equal(expected_predictions, backtest_predictions)


def test_output_backtesting_forecaster_no_exog_yes_remainder_with_mocked():
    """
    Test output of _backtesting_forecaster with backtesting mocked, interval no.
    Estimator is LinearRegression with lags=3, Series y is mocked, no exog, 
    12 observations to backtest, steps=5 (2 remainder), metric='mean_squared_error'
    """
    expected_metric = pd.DataFrame({"mean_squared_error": [0.07085869503962372]})
    expected_predictions = pd.DataFrame(
        {
            "pred": np.array(
                [
                    0.55717779,
                    0.43355138,
                    0.54969767,
                    0.52945466,
                    0.48308861,
                    0.54252612,
                    0.46139434,
                    0.44730047,
                    0.50031862,
                    0.49831103,
                    0.55613172,
                    0.42970914,
                ]
            )
        },
        index=pd.RangeIndex(start=38, stop=50, step=1),
    )
    expected_predictions.insert(0, 'fold', [0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 2, 2])

    forecaster = ForecasterRecursive(estimator=LinearRegression(), lags=3)
    n_backtest = 12
    y_train = y[:-n_backtest]
    cv = TimeSeriesFold(
            steps                 = 5,
            initial_train_size    = len(y_train),
            window_size           = None,
            refit                 = False,
            fixed_train_size      = True,
            gap                   = 0,
            skip_folds            = None,
            allow_incomplete_fold = True,
            return_all_indexes    = False,
        )
    metric, backtest_predictions = _backtesting_forecaster(
                                        forecaster = forecaster,
                                        y          = y,
                                        cv         = cv,
                                        metric     = 'mean_squared_error',
                                        verbose    = False
                                   )         
    expected_metric.insert(1, 'n_evaluated', [12])
    pd.testing.assert_frame_equal(expected_metric, metric)
    expected_predictions.insert(1, 'step', [1, 2, 3, 4, 5, 1, 2, 3, 4, 5, 1, 2])
    expected_predictions.insert(2, 'y_true', [
        0.94416002, 0.50183668, 0.62395295, 0.1156184, 0.31728548, 0.41482621,
        0.86630916, 0.25045537, 0.48303426, 0.98555979, 0.51948512, 0.61289453
    ])
    pd.testing.assert_frame_equal(expected_predictions, backtest_predictions)


def test_output_backtesting_forecaster_yes_exog_no_remainder_with_mocked():
    """
    Test output of _backtesting_forecaster with backtesting mocked, interval no.
    Estimator is LinearRegression with lags=3, Series y is mocked, exog is mocked, 
    12 observations to backtest, steps=4 (no remainder), metric='mean_squared_error'
    """
    expected_metric = pd.DataFrame({"mean_squared_error": [0.05585411566592716]})
    expected_predictions = pd.DataFrame(
        {
            "pred": np.array(
                [
                    0.59059622,
                    0.47257504,
                    0.53024098,
                    0.46163343,
                    0.41316188,
                    0.51416101,
                    0.42705363,
                    0.4384041,
                    0.42611891,
                    0.59547291,
                    0.5170294,
                    0.4982889,
                ]
            )
        },
        index=pd.RangeIndex(start=38, stop=50, step=1),
    )
    expected_predictions.insert(0, 'fold', [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2])

    forecaster = ForecasterRecursive(estimator=LinearRegression(), lags=3)
    n_backtest = 12
    y_train = y[:-n_backtest]
    cv = TimeSeriesFold(
            steps                 = 4,
            initial_train_size    = len(y_train),
            window_size           = None,
            refit                 = False,
            fixed_train_size      = True,
            gap                   = 0,
            skip_folds            = None,
            allow_incomplete_fold = True,
            return_all_indexes    = False,
        )
    metric, backtest_predictions = _backtesting_forecaster(
                                        forecaster = forecaster,
                                        y          = y,
                                        exog       = exog,
                                        cv         = cv,
                                        metric     = 'mean_squared_error',
                                        verbose    = False
                                   )

    expected_metric.insert(1, 'n_evaluated', [12])
    pd.testing.assert_frame_equal(expected_metric, metric)
    expected_predictions.insert(1, 'step', [1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4])
    expected_predictions.insert(2, 'y_true', [
        0.94416002, 0.50183668, 0.62395295, 0.1156184, 0.31728548, 0.41482621,
        0.86630916, 0.25045537, 0.48303426, 0.98555979, 0.51948512, 0.61289453
    ])
    pd.testing.assert_frame_equal(expected_predictions, backtest_predictions)


def test_output_backtesting_forecaster_yes_exog_yes_remainder_with_mocked():
    """
    Test output of _backtesting_forecaster with backtesting mocked, interval no.
    Estimator is LinearRegression with lags=3, Series y is mocked, exog is mocked, 
    12 observations to backtest, steps=5 (2 remainder), metric='mean_squared_error'
    """
    expected_metric = pd.DataFrame({"mean_squared_error": [0.06313056651237414]})
    expected_predictions = pd.DataFrame(
        {
            "pred": np.array(
                [
                    0.59059622,
                    0.47257504,
                    0.53024098,
                    0.46163343,
                    0.50035119,
                    0.49157332,
                    0.43327346,
                    0.42420804,
                    0.53389427,
                    0.51693094,
                    0.60207937,
                    0.48227974,
                ]
            )
        },
        index=pd.RangeIndex(start=38, stop=50, step=1),
    )
    expected_predictions.insert(0, 'fold', [0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 2, 2])

    forecaster = ForecasterRecursive(estimator=LinearRegression(), lags=3)
    n_backtest = 12
    y_train = y[:-n_backtest]
    cv = TimeSeriesFold(
            steps                 = 5,
            initial_train_size    = len(y_train),
            window_size           = None,
            refit                 = False,
            fixed_train_size      = True,
            gap                   = 0,
            skip_folds            = None,
            allow_incomplete_fold = True,
            return_all_indexes    = False,
        )
    metric, backtest_predictions = _backtesting_forecaster(
                                        forecaster         = forecaster,
                                        y                  = y,
                                        exog               = exog,
                                        cv                 = cv,
                                        metric             = 'mean_squared_error',
                                        verbose            = False
                                   )
    expected_metric.insert(1, 'n_evaluated', [12])
    pd.testing.assert_frame_equal(expected_metric, metric)
    expected_predictions.insert(1, 'step', [1, 2, 3, 4, 5, 1, 2, 3, 4, 5, 1, 2])
    expected_predictions.insert(2, 'y_true', [
        0.94416002, 0.50183668, 0.62395295, 0.1156184, 0.31728548, 0.41482621,
        0.86630916, 0.25045537, 0.48303426, 0.98555979, 0.51948512, 0.61289453
    ])
    pd.testing.assert_frame_equal(expected_predictions, backtest_predictions)


def test_output_backtesting_forecaster_yes_exog_yes_remainder_skip_folds_with_mocked():
    """
    Test output of _backtesting_forecaster with backtesting mocked, interval no.
    Estimator is LinearRegression with lags=3, Series y is mocked, exog is mocked,
    12 observations to backtest, steps=5 (2 remainder), metric='mean_squared_error'
    """
    expected_metric = pd.DataFrame({"mean_squared_error": [0.044538146622722964]})
    expected_predictions = pd.DataFrame(
        {
            "fold": [0, 0, 0, 0, 0, 2, 2],
            "pred": [
                0.590596217638621,
                0.47257503863519656,
                0.5302409766813725,
                0.46163343193846784,
                0.5003511853456513,
                0.6020793655316975,
                0.4822797443738659,
            ],
            "lag_1": [
                0.89338916,
                0.590596217638621,
                0.47257503863519656,
                0.5302409766813725,
                0.46163343193846784,
                0.98555979,
                0.6020793655316975,
            ],
            "lag_2": [
                0.42635131,
                0.89338916,
                0.590596217638621,
                0.47257503863519656,
                0.5302409766813725,
                0.48303426,
                0.98555979,
            ],
            "lag_3": [
                0.31226122,
                0.42635131,
                0.89338916,
                0.590596217638621,
                0.47257503863519656,
                0.25045537,
                0.48303426,
            ],
            "exog": [
                0.30476807,
                0.39818568,
                0.70495883,
                0.99535848,
                0.35591487,
                0.2408559,
                0.34345601,
            ],
        },
        index=pd.Index([38, 39, 40, 41, 42, 48, 49], dtype="int64"),
    )

    forecaster = ForecasterRecursive(estimator=LinearRegression(), lags=3)
    n_backtest = 12

    y_train = y[:-n_backtest]
    cv = TimeSeriesFold(
            steps                 = 5,
            initial_train_size    = len(y_train),
            window_size           = None,
            refit                 = False,
            fixed_train_size      = True,
            gap                   = 0,
            skip_folds            = 2,
            allow_incomplete_fold = True,
            return_all_indexes    = False,
        )
    metric, backtest_predictions = _backtesting_forecaster(
        forecaster        = forecaster,
        y                 = y,
        exog              = exog,
        cv                = cv,
        metric            = "mean_squared_error",
        return_predictors = True,
        verbose           = True,
    )

    expected_metric.insert(1, 'n_evaluated', [7])
    pd.testing.assert_frame_equal(expected_metric, metric)
    expected_predictions.insert(1, 'step', [1, 2, 3, 4, 5, 1, 2])
    expected_predictions.insert(2, 'y_true', [
        0.94416002, 0.50183668, 0.62395295, 0.1156184, 0.31728548, 0.51948512,
        0.61289453
    ])
    pd.testing.assert_frame_equal(expected_predictions, backtest_predictions)


def test_output_backtesting_forecaster_yes_exog_yes_remainder_fold_stride_with_mocked():
    """
    Test output of _backtesting_forecaster with backtesting mocked, interval no.
    Estimator is LinearRegression with lags=3, Series y is mocked, exog is mocked,
    12 observations to backtest, steps=5 (2 remainder), metric='mean_squared_error'
    and fold_stride=3.
    """
    expected_metric = pd.DataFrame({"mean_squared_error": [0.075087442372782]})
    expected_predictions = pd.DataFrame(
        data = np.array([
                [0.        , 0.59059622, 0.89338916, 0.42635131, 0.31226122,
                 0.30476807],
                [0.        , 0.47257504, 0.59059622, 0.89338916, 0.42635131,
                 0.39818568],
                [0.        , 0.53024098, 0.47257504, 0.59059622, 0.89338916,
                 0.70495883],
                [0.        , 0.46163343, 0.53024098, 0.47257504, 0.59059622,
                 0.99535848],
                [0.        , 0.50035119, 0.46163343, 0.53024098, 0.47257504,
                 0.35591487],
                [2.        , 0.41519247, 0.41482621, 0.31728548, 0.1156184 ,
                 0.59317692],
                [2.        , 0.42918689, 0.41519247, 0.41482621, 0.31728548,
                 0.6917018 ],
                [2.        , 0.52253062, 0.42918689, 0.41519247, 0.41482621,
                 0.15112745],
                [2.        , 0.51018811, 0.52253062, 0.42918689, 0.41519247,
                 0.39887629],
                [2.        , 0.51959583, 0.51018811, 0.52253062, 0.42918689,
                 0.2408559 ]]),
                columns = ['fold', 'pred', 'lag_1', 'lag_2', 'lag_3', 'exog'],
        index = pd.Index([38, 39, 40, 41, 42, 44, 45, 46, 47, 48])
    ).astype({'fold': int})

    forecaster = ForecasterRecursive(estimator=LinearRegression(), lags=3)
    n_backtest = 12

    y_train = y[:-n_backtest]
    cv = TimeSeriesFold(
            steps                 = 5,
            initial_train_size    = len(y_train),
            fold_stride           = 3,
            window_size           = None,
            refit                 = False,
            fixed_train_size      = True,
            gap                   = 0,
            skip_folds            = 2,
            allow_incomplete_fold = True,
            return_all_indexes    = False,
        )
    metric, backtest_predictions = _backtesting_forecaster(
        forecaster        = forecaster,
        y                 = y,
        exog              = exog,
        cv                = cv,
        metric            = "mean_squared_error",
        return_predictors = True,
        verbose           = True,
    )

    expected_metric.insert(1, 'n_evaluated', [10])
    pd.testing.assert_frame_equal(expected_metric, metric)
    expected_predictions.insert(1, 'step', [1, 2, 3, 4, 5, 1, 2, 3, 4, 5])
    expected_predictions.insert(2, 'y_true', [
        0.94416002, 0.50183668, 0.62395295, 0.1156184, 0.31728548, 0.86630916,
        0.25045537, 0.48303426, 0.98555979, 0.51948512
    ])
    pd.testing.assert_frame_equal(expected_predictions, backtest_predictions)


# ******************************************************************************
# * Test _backtesting_forecaster Interval                                      *
# ******************************************************************************

def test_output_backtesting_forecaster_interval_no_exog_no_remainder_with_mocked():
    """
    Test output of _backtesting_forecaster with backtesting mocked, interval yes.
    Estimator is LinearRegression with lags=3, Series y is mocked, no exog, 
    12 observations to backtest, steps=4 (no remainder), metric='mean_squared_error',
    'use_in_sample_residuals = True'
    """
    expected_metric = pd.DataFrame({"mean_squared_error": [0.06464382862831312]})
    expected_metric["coverage"] = [0.8333333333333334]
    expected_metric["interval_width"] = [0.7474812737151848]
    expected_predictions = pd.DataFrame(
        data = np.array([
            [0.55717779, 0.19882822, 0.87939731],
            [0.43355138, 0.08976463, 0.86652665],
            [0.54969767, 0.20849403, 0.98096724],
            [0.52945466, 0.16705061, 0.92717139],
            [0.39585199, 0.03750242, 0.71807151],
            [0.55935949, 0.21557274, 0.99233476],
            [0.45263533, 0.11143169, 0.8839049 ],
            [0.4578669 , 0.09546285, 0.85558363],
            [0.36988237, 0.01153279, 0.69210188],
            [0.57912951, 0.23534276, 1.01210478],
            [0.48686057, 0.14565693, 0.91813015],
            [0.45709952, 0.09469547, 0.85481624]]),
        columns=['pred', 'lower_bound', 'upper_bound'],
        index=pd.RangeIndex(start=38, stop=50, step=1)
    )
    expected_predictions.insert(0, 'fold', [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2])
    
    forecaster = ForecasterRecursive(estimator=LinearRegression(), lags=3)
    n_backtest = 12
    y_train = y[:-n_backtest]
    cv = TimeSeriesFold(
            steps                 = 4,
            initial_train_size    = len(y_train),
            window_size           = None,
            refit                 = False,
            fixed_train_size      = True,
            gap                   = 0,
            skip_folds            = None,
            allow_incomplete_fold = True,
            return_all_indexes    = False,
        )
    metric, backtest_predictions = _backtesting_forecaster(
                                       forecaster              = forecaster,
                                       y                       = y,
                                       exog                    = None,
                                       cv                      = cv,
                                       metric                  = 'mean_squared_error',
                                       interval                = [0.05, 0.95],
                                       interval_method         = 'bootstrapping',
                                       n_boot                  = 500,
                                       random_state            = 123,
                                       use_in_sample_residuals = True,
                                       use_binned_residuals    = False,
                                       verbose                 = False,
                                       show_progress           = False
                                   )
                            
    expected_metric.insert(3, 'n_evaluated', [12])
    pd.testing.assert_frame_equal(expected_metric, metric)
    expected_predictions.insert(1, 'step', [1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4])
    expected_predictions.insert(2, 'y_true', [
        0.94416002, 0.50183668, 0.62395295, 0.1156184, 0.31728548, 0.41482621,
        0.86630916, 0.25045537, 0.48303426, 0.98555979, 0.51948512, 0.61289453
    ])
    pd.testing.assert_frame_equal(expected_predictions, backtest_predictions)


def test_output_backtesting_forecaster_interval_no_exog_yes_remainder_with_mocked():
    """
    Test output of _backtesting_forecaster with backtesting mocked, interval yes. 
    Estimator is LinearRegression with lags=3, Series y is mocked, no exog, 
    12 observations to backtest, steps=5 (2 remainder), metric='mean_squared_error',
    'use_in_sample_residuals = True'
    """
    expected_metric = pd.DataFrame({"mean_squared_error": [0.07085869503962372]})
    expected_metric["coverage"] = [0.75]
    expected_metric["interval_width"] = [0.7470977809517679]
    expected_predictions = pd.DataFrame(
        data = np.array([
            [0.55717779, 0.19882822, 0.87939731],
            [0.43355138, 0.08976463, 0.86652665],
            [0.54969767, 0.20849403, 0.98096724],
            [0.52945466, 0.16705061, 0.92717139],
            [0.48308861, 0.12658912, 0.89058516],
            [0.54252612, 0.18417655, 0.86474563],
            [0.46139434, 0.11760759, 0.89436961],
            [0.44730047, 0.10609683, 0.87857004],
            [0.50031862, 0.13791457, 0.89803535],
            [0.49831103, 0.14181154, 0.90580758],
            [0.55613172, 0.19778215, 0.87835123],
            [0.42970914, 0.08592239, 0.86268441]]),
        columns=['pred', 'lower_bound', 'upper_bound'],
        index=pd.RangeIndex(start=38, stop=50, step=1)
    )
    expected_predictions.insert(0, 'fold', [0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 2, 2])

    forecaster = ForecasterRecursive(estimator=LinearRegression(), lags=3)
    n_backtest = 12
    y_train = y[:-n_backtest]
    cv = TimeSeriesFold(
            steps                 = 5,
            initial_train_size    = len(y_train),
            window_size           = None,
            refit                 = False,
            fixed_train_size      = True,
            gap                   = 0,
            skip_folds            = None,
            allow_incomplete_fold = True,
            return_all_indexes    = False,
        )
    metric, backtest_predictions = _backtesting_forecaster(
                                       forecaster              = forecaster,
                                       y                       = y,
                                       exog                    = None,
                                       cv                      = cv,
                                       metric                  = 'mean_squared_error',
                                       interval                = [0.05, 0.95],
                                       interval_method         = 'bootstrapping',
                                       n_boot                  = 500,
                                       random_state            = 123,
                                       use_in_sample_residuals = True,
                                       use_binned_residuals    = False,
                                       verbose                 = False
                                   )
    
    expected_metric.insert(3, 'n_evaluated', [12])
    pd.testing.assert_frame_equal(expected_metric, metric)
    expected_predictions.insert(1, 'step', [1, 2, 3, 4, 5, 1, 2, 3, 4, 5, 1, 2])
    expected_predictions.insert(2, 'y_true', [
        0.94416002, 0.50183668, 0.62395295, 0.1156184, 0.31728548, 0.41482621,
        0.86630916, 0.25045537, 0.48303426, 0.98555979, 0.51948512, 0.61289453
    ])
    pd.testing.assert_frame_equal(expected_predictions, backtest_predictions)


def test_output_backtesting_forecaster_interval_yes_exog_no_remainder_with_mocked():
    """
    Test output of _backtesting_forecaster with backtesting mocked, interval yes.
    Estimator is LinearRegression with lags=3, Series y is mocked, exog is mocked, 
    12 observations to backtest, steps=4 (no remainder), metric='mean_squared_error',
    'use_in_sample_residuals = True'
    """
    expected_metric = pd.DataFrame({"mean_squared_error": [0.05585411566592716]})
    expected_metric["coverage"] = [0.8333333333333334]
    expected_metric["interval_width"] = [0.7314648071673182]
    expected_predictions = pd.DataFrame(
    data = np.array([
            [0.59059622, 0.24316567, 0.93342085],
            [0.47257504, 0.12485033, 0.87643834],
            [0.53024098, 0.18273747, 0.93078198],
            [0.46163343, 0.10256219, 0.83853371],
            [0.41316188, 0.06573133, 0.75598651],
            [0.51416101, 0.16643631, 0.91802432],
            [0.42705363, 0.07955012, 0.82759464],
            [0.4384041 , 0.07933286, 0.81530438],
            [0.42611891, 0.07868836, 0.76894354],
            [0.59547291, 0.24774821, 0.99933622],
            [0.5170294 , 0.16952589, 0.91757041],
            [0.4982889 , 0.13921766, 0.87518918]]
        ),
        columns=['pred', 'lower_bound', 'upper_bound'],
        index=pd.RangeIndex(start=38, stop=50, step=1)
    )
    expected_predictions.insert(0, 'fold', [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2])

    forecaster = ForecasterRecursive(estimator=LinearRegression(), lags=3)
    n_backtest = 12
    y_train = y[:-n_backtest]
    cv = TimeSeriesFold(
            steps                 = 4,
            initial_train_size    = len(y_train),
            window_size           = None,
            refit                 = False,
            fixed_train_size      = True,
            gap                   = 0,
            skip_folds            = None,
            allow_incomplete_fold = True,
            return_all_indexes    = False,
        )
    metric, backtest_predictions = _backtesting_forecaster(
                                       forecaster              = forecaster,
                                       y                       = y,
                                       exog                    = exog,
                                       cv                      = cv,
                                       metric                  = 'mean_squared_error',
                                       interval                = [0.05, 0.95],
                                       interval_method         = 'bootstrapping',
                                       n_boot                  = 500,
                                       random_state            = 123,
                                       use_in_sample_residuals = True,
                                       use_binned_residuals    = False,
                                       verbose                 = False
                                   )

    expected_metric.insert(3, 'n_evaluated', [12])
    pd.testing.assert_frame_equal(expected_metric, metric)
    expected_predictions.insert(1, 'step', [1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4])
    expected_predictions.insert(2, 'y_true', [
        0.94416002, 0.50183668, 0.62395295, 0.1156184, 0.31728548, 0.41482621,
        0.86630916, 0.25045537, 0.48303426, 0.98555979, 0.51948512, 0.61289453
    ])
    pd.testing.assert_frame_equal(expected_predictions, backtest_predictions)


def test_output_backtesting_forecaster_interval_yes_exog_yes_remainder_with_mocked():
    """
    Test output of _backtesting_forecaster with backtesting mocked, interval yes. 
    Estimator is LinearRegression with lags=3, Series y is mocked, exog is mocked, 
    12 observations to backtest, steps=5 (2 remainder), metric='mean_squared_error',
    'use_in_sample_residuals = True'
    """
    expected_metric = pd.DataFrame({"mean_squared_error": [0.06313056651237414]})
    expected_metric["coverage"] = [0.75]
    expected_metric["interval_width"] = [0.7312480487974929]
    expected_predictions = pd.DataFrame(
        data = np.array([
            [0.59059622, 0.24316567, 0.93342085],
            [0.47257504, 0.12485033, 0.87643834],
            [0.53024098, 0.18273747, 0.93078198],
            [0.46163343, 0.10256219, 0.83853371],
            [0.50035119, 0.14089436, 0.88160183],
            [0.49157332, 0.14414278, 0.83439795],
            [0.43327346, 0.08554876, 0.83713677],
            [0.42420804, 0.07670453, 0.82474905],
            [0.53389427, 0.17482303, 0.91079456],
            [0.51693094, 0.15747411, 0.89818158],
            [0.60207937, 0.25464882, 0.944904  ],
            [0.48227974, 0.13455504, 0.88614305]]),
        columns=['pred', 'lower_bound', 'upper_bound'],
        index=pd.RangeIndex(start=38, stop=50, step=1)
    )
    expected_predictions.insert(0, 'fold', [0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 2, 2])
    
    forecaster = ForecasterRecursive(estimator=LinearRegression(), lags=3)
    n_backtest = 12
    y_train = y[:-n_backtest]
    cv = TimeSeriesFold(
            steps                 = 5,
            initial_train_size    = len(y_train),
            window_size           = None,
            refit                 = False,
            fixed_train_size      = True,
            gap                   = 0,
            skip_folds            = None,
            allow_incomplete_fold = True,
            return_all_indexes    = False,
        )
    metric, backtest_predictions = _backtesting_forecaster(
                                       forecaster              = forecaster,
                                       y                       = y,
                                       exog                    = exog,
                                       cv                      = cv,
                                       metric                  = 'mean_squared_error',
                                       interval                = (0.05, 0.95),
                                       interval_method         = 'bootstrapping',
                                       n_boot                  = 500,
                                       random_state            = 123,
                                       use_in_sample_residuals = True,
                                       use_binned_residuals    = False,
                                       verbose                 = False,
                                       show_progress           = False
                                   )
    
    expected_metric.insert(3, 'n_evaluated', [12])
    pd.testing.assert_frame_equal(expected_metric, metric)
    expected_predictions.insert(1, 'step', [1, 2, 3, 4, 5, 1, 2, 3, 4, 5, 1, 2])
    expected_predictions.insert(2, 'y_true', [
        0.94416002, 0.50183668, 0.62395295, 0.1156184, 0.31728548, 0.41482621,
        0.86630916, 0.25045537, 0.48303426, 0.98555979, 0.51948512, 0.61289453
    ])
    pd.testing.assert_frame_equal(expected_predictions, backtest_predictions)


@pytest.mark.parametrize("initial_train_size", 
                         [len(y) - 20, "2022-01-30 00:00:00"],
                         ids=lambda init: f'initial_train_size: {init}')
def test_output_backtesting_forecaster_no_refit_interval_yes_exog_bootstrapping(initial_train_size):
    """
    Test output of _backtesting_forecaster with predicted intervals as bootstrapping.
    """
    y_with_index = y.copy()
    y_with_index.index = pd.date_range(start='2022-01-01', periods=50, freq='D')
    exog_with_index = exog.copy()
    exog_with_index.index = pd.date_range(start='2022-01-01', periods=50, freq='D')

    expected_metric = pd.DataFrame({"mean_squared_error": [0.06392277343002713]})
    expected_predictions = pd.DataFrame(
        data = np.array([
                [0.55538506, 0.60367643, 0.88152611, 0.5634774 , 0.72025328,
                    0.2137087 , 0.6199332 , 0.3945439 , 0.52863287, 0.40661365,
                    0.52863287],
                [0.44124674, 0.30814369, 0.67552661, 0.59094798, 0.1530626 ,
                    0.47746399, 0.30400363, 0.5175231 , 0.16374181, 0.33787653,
                    0.09089052],
                [0.49752366, 0.49160155, 0.17901185, 0.3860609 , 0.20553126,
                    0.42645717, 0.16942951, 0.68746286, 0.47814313, 0.49592495,
                    0.48960277],
                [0.53822797, 0.54949064, 0.60649888, 0.46744448, 0.39636506,
                    0.57650316, 0.31502897, 0.28183223, 0.71848603, 0.59646825,
                    0.29032951],
                [0.4793552 , 0.58652515, 0.45968808, 0.35057928, 0.41631354,
                    0.56344941, 0.13469427, 0.41615485, 0.4767692 , 0.47616   ,
                    0.30475643],
                [0.4474213 , 0.49571267, 0.77356235, 0.45551363, 0.61228952,
                    0.10574494, 0.51196944, 0.28658014, 0.42066911, 0.29864989,
                    0.42066911],
                [0.51546009, 0.38235704, 0.74973996, 0.66516132, 0.22727595,
                    0.55167734, 0.37821697, 0.59173645, 0.23795516, 0.41208988,
                    0.16510387],
                [0.54066381, 0.53474169, 0.22215199, 0.42920105, 0.24867141,
                    0.46959732, 0.21256965, 0.73060301, 0.52128328, 0.53906509,
                    0.53274291],
                [0.51970475, 0.53096742, 0.58797566, 0.44892126, 0.37784183,
                    0.55797994, 0.29650575, 0.26330901, 0.69996281, 0.57794502,
                    0.27180629],
                [0.51420212, 0.62137208, 0.494535  , 0.38542621, 0.45116047,
                    0.59829634, 0.1695412 , 0.45100177, 0.51161613, 0.51100693,
                    0.33960336],
                [0.4699511 , 0.51824248, 0.79609215, 0.47804344, 0.63481932,
                    0.12827474, 0.53449924, 0.30910994, 0.44319891, 0.3211797 ,
                    0.44319891],
                [0.55077981, 0.41767676, 0.78505967, 0.70048104, 0.26259567,
                    0.58699706, 0.41353669, 0.62705617, 0.27327487, 0.4474096 ,
                    0.20042359],
                [0.54063198, 0.53470987, 0.22212017, 0.42916922, 0.24863958,
                    0.46956549, 0.21253783, 0.73057119, 0.52125146, 0.53903327,
                    0.53271109],
                [0.48476663, 0.49602931, 0.55303754, 0.41398315, 0.34290372,
                    0.52304182, 0.26156764, 0.2283709 , 0.66502469, 0.54300691,
                    0.23686818],
                [0.49651396, 0.60368391, 0.47684684, 0.36773805, 0.43347231,
                    0.58060818, 0.15185304, 0.43331361, 0.49392796, 0.49331876,
                    0.32191519],
                [0.59616217, 0.64445355, 0.92230322, 0.60425451, 0.76103039,
                    0.25448581, 0.66071031, 0.43532101, 0.56940998, 0.44739077,
                    0.56940998],
                [0.46166238, 0.32855932, 0.69594224, 0.61136361, 0.17347823,
                    0.49787962, 0.32441926, 0.53793873, 0.18415744, 0.35829216,
                    0.11130615],
                [0.55197041, 0.54604829, 0.23345859, 0.44050765, 0.25997801,
                    0.48090392, 0.22387625, 0.74190961, 0.53258988, 0.55037169,
                    0.54404951],
                [0.5694184 , 0.58068107, 0.63768931, 0.49863492, 0.42755549,
                    0.60769359, 0.34621941, 0.31302266, 0.74967646, 0.62765868,
                    0.32151994],
                [0.52086432, 0.62803427, 0.5011972 , 0.39208841, 0.45782267,
                    0.60495854, 0.1762034 , 0.45766397, 0.51827832, 0.51766912,
                    0.34626555]]),
        columns = ['pred'] + [f'pred_boot_{i}' for i in range(10)],
        index = pd.date_range(start='2022-01-31', periods=20, freq='D')
    )
    expected_predictions.insert(0, 'fold', [0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3])

    forecaster = ForecasterRecursive(estimator=LinearRegression(), lags=3)
    cv = TimeSeriesFold(
             steps              = 5,
             initial_train_size = initial_train_size,
             refit              = False
         )
    metric, backtest_predictions = _backtesting_forecaster(
                                       forecaster              = forecaster,
                                       y                       = y_with_index,
                                       exog                    = exog_with_index,
                                       cv                      = cv,
                                       metric                  = 'mean_squared_error',
                                       interval                = 'bootstrapping',
                                       interval_method         = 'bootstrapping', 
                                       n_boot                  = 10,
                                       random_state            = 123,
                                       use_in_sample_residuals = True,
                                       use_binned_residuals    = False,
                                       verbose                 = False
                                   )

    expected_metric.insert(1, 'n_evaluated', [20])
    pd.testing.assert_frame_equal(expected_metric, metric)
    expected_predictions.insert(1, 'step', [
        1, 2, 3, 4, 5, 1, 2, 3, 4, 5, 1, 2, 3, 4, 5, 1, 2, 3, 4, 5
    ])
    expected_predictions.insert(2, 'y_true', [
        0.09210494, 0.43370117, 0.43086276, 0.4936851, 0.42583029, 0.31226122,
        0.42635131, 0.89338916, 0.94416002, 0.50183668, 0.62395295, 0.1156184,
        0.31728548, 0.41482621, 0.86630916, 0.25045537, 0.48303426, 0.98555979,
        0.51948512, 0.61289453
    ])
    pd.testing.assert_frame_equal(expected_predictions, backtest_predictions)


def test_output_backtesting_forecaster_no_refit_interval_distribution_yes_exog():
    """
    Test output of _backtesting_forecaster with predicted intervals as distribution.
    """
    y_with_index = y.copy()
    y_with_index.index = pd.date_range(start='2022-01-01', periods=50, freq='D')
    exog_with_index = exog.copy()
    exog_with_index.index = pd.date_range(start='2022-01-01', periods=50, freq='D')

    expected_metric = pd.DataFrame({"mean_absolute_error": [0.19221231167961977]})
    expected_predictions = pd.DataFrame(
        data = np.array([
            [0.55538506, 0.5265697 , 0.19122853],
            [0.44124674, 0.45485962, 0.21296327],
            [0.49752366, 0.48702575, 0.20938072],
            [0.53822797, 0.51715637, 0.21511474],
            [0.4793552 , 0.4814511 , 0.20866791],
            [0.4474213 , 0.41860594, 0.19122853],
            [0.51546009, 0.52907297, 0.21296327],
            [0.54066381, 0.5301659 , 0.20938072],
            [0.51970475, 0.49863315, 0.21511474],
            [0.51420212, 0.51629803, 0.20866791],
            [0.4699511 , 0.44113574, 0.19122853],
            [0.55077981, 0.56439269, 0.21296327],
            [0.54063198, 0.53013407, 0.20938072],
            [0.48476663, 0.46369504, 0.21511474],
            [0.49651396, 0.49860986, 0.20866791],
            [0.59616217, 0.56734681, 0.19122853],
            [0.46166238, 0.47527525, 0.21296327],
            [0.55197041, 0.5414725 , 0.20938072],
            [0.5694184 , 0.5483468 , 0.21511474],
            [0.52086432, 0.52296022, 0.20866791]]),
        columns = ['pred', 'loc', 'scale'],
        index = pd.date_range(start='2022-01-31', periods=20, freq='D')
    )
    expected_predictions.insert(0, 'fold', [0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3])

    forecaster = ForecasterRecursive(estimator=LinearRegression(), lags=3)
    cv = TimeSeriesFold(
             steps              = 5,
             initial_train_size = len(y_with_index) - 20,
             refit              = False
         )
    metric, backtest_predictions = _backtesting_forecaster(
                                       forecaster              = forecaster,
                                       y                       = y_with_index,
                                       exog                    = exog_with_index,
                                       cv                      = cv,
                                       metric                  = 'mean_absolute_error',
                                       interval                = norm,
                                       interval_method         = 'bootstrapping',
                                       n_boot                  = 250,
                                       random_state            = 123,
                                       use_in_sample_residuals = True,
                                       use_binned_residuals    = False,
                                       verbose                 = False
                                   )

    expected_metric.insert(1, 'n_evaluated', [20])
    pd.testing.assert_frame_equal(expected_metric, metric)
    expected_predictions.insert(1, 'step', [
        1, 2, 3, 4, 5, 1, 2, 3, 4, 5, 1, 2, 3, 4, 5, 1, 2, 3, 4, 5
    ])
    expected_predictions.insert(2, 'y_true', [
        0.09210494, 0.43370117, 0.43086276, 0.4936851, 0.42583029, 0.31226122,
        0.42635131, 0.89338916, 0.94416002, 0.50183668, 0.62395295, 0.1156184,
        0.31728548, 0.41482621, 0.86630916, 0.25045537, 0.48303426, 0.98555979,
        0.51948512, 0.61289453
    ])
    pd.testing.assert_frame_equal(expected_predictions, backtest_predictions)


@pytest.mark.parametrize("interval", 
                         [0.90, (0.05, 0.95)], 
                         ids = lambda value: f'interval: {value}')
def test_output_backtesting_forecaster_interval_conformal_and_binned_with_mocked(interval):
    """
    Test output of _backtesting_forecaster with backtesting mocked, interval yes. 
    Estimator is LinearRegression with lags=3, Series y is mocked, exog is mocked, 
    12 observations to backtest, steps=5 (2 remainder), conformal=True, binned=True.
    """
    expected_metric = pd.DataFrame({"mean_squared_error": [0.063130566512374]})
    expected_metric["coverage"] = [0.5]
    expected_metric["interval_width"] = [0.5415038251185561]
    expected_predictions = pd.DataFrame(
        data = np.array([
            [0.59059622, 0.2974502 , 0.88374223],
            [0.47257504, 0.22356317, 0.72158691],
            [0.53024098, 0.14339956, 0.91708239],
            [0.46163343, 0.21262156, 0.7106453 ],
            [0.50035119, 0.35604735, 0.64465502],
            [0.49157332, 0.34726949, 0.63587716],
            [0.43327346, 0.18718506, 0.67936186],
            [0.42420804, 0.32142927, 0.52698681],
            [0.53389427, 0.2579754 , 0.80981315],
            [0.51693094, 0.13008952, 0.90377235],
            [0.60207937, 0.30893335, 0.89522538],
            [0.48227974, 0.0046491 , 0.95991039]]),
        columns=['pred', 'lower_bound', 'upper_bound'],
        index=pd.RangeIndex(start=38, stop=50, step=1)
    )
    expected_predictions.insert(0, 'fold', [0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 2, 2])
    
    forecaster = ForecasterRecursive(
        estimator=LinearRegression(), lags=3, binner_kwargs={'n_bins': 10}
    )
    n_backtest = 12
    y_train = y[:-n_backtest]
    cv = TimeSeriesFold(
             steps                 = 5,
             initial_train_size    = len(y_train),
             window_size           = None,
             refit                 = False,
             fixed_train_size      = True,
             gap                   = 0,
             skip_folds            = None,
             allow_incomplete_fold = True,
             return_all_indexes    = False,
         )
    metric, backtest_predictions = _backtesting_forecaster(
                                        forecaster              = forecaster,
                                        y                       = y,
                                        exog                    = exog,
                                        cv                      = cv,
                                        metric                  = 'mean_squared_error',
                                        interval                = interval,
                                        interval_method         = 'conformal',
                                        use_in_sample_residuals = True,
                                        use_binned_residuals    = True,
                                        random_state            = 123,
                                        verbose                 = False,
                                        show_progress           = False
                                   )
    
    expected_metric.insert(3, 'n_evaluated', [12])
    pd.testing.assert_frame_equal(expected_metric, metric)
    expected_predictions.insert(1, 'step', [1, 2, 3, 4, 5, 1, 2, 3, 4, 5, 1, 2])
    expected_predictions.insert(2, 'y_true', [
        0.94416002, 0.50183668, 0.62395295, 0.1156184, 0.31728548, 0.41482621,
        0.86630916, 0.25045537, 0.48303426, 0.98555979, 0.51948512, 0.61289453
    ])
    pd.testing.assert_frame_equal(expected_predictions, backtest_predictions)


@pytest.mark.parametrize("interval", 
                         [0.90, (0.05, 0.95)], 
                         ids = lambda value: f'interval: {value}')
def test_output_backtesting_forecaster_interval_conformal_and_binned_with_mocked_ForecasterDirect(interval):
    """
    Test output of _backtesting_forecaster with backtesting mocked, interval yes. 
    Estimator is LinearRegression with lags=3, Series y is mocked, exog is mocked, 
    12 observations to backtest, steps=5 (2 remainder), conformal=True, binned=True.
    """
    expected_metric = pd.DataFrame({"mean_squared_error": [0.061964730085838]})
    expected_metric["coverage"] = [0.75]
    expected_metric["interval_width"] = [0.5825684213412612]
    expected_predictions = pd.DataFrame(
        data = np.array([
            [0.55584775, 0.37659309, 0.73510242],
            [0.45718425, 0.08077419, 0.83359431],
            [0.57242372, 0.36697393, 0.77787352],
            [0.47236513, 0.10146645, 0.84326382],
            [0.50476389, 0.16013181, 0.84939597],
            [0.51445718, 0.1698251 , 0.85908926],
            [0.42759863, 0.14064966, 0.71454759],
            [0.42937664, 0.14242768, 0.71632561],
            [0.51632981, 0.17169773, 0.86096189],
            [0.57758034, 0.37213055, 0.78303014],
            [0.55914632, 0.37989165, 0.73840098],
            [0.46393165, 0.09303296, 0.83483033]]),
        columns=['pred', 'lower_bound', 'upper_bound'],
        index=pd.RangeIndex(start=38, stop=50, step=1)
    )
    expected_predictions.insert(0, 'fold', [0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 2, 2])
    
    forecaster = ForecasterDirect(
        estimator=LinearRegression(), steps=5, lags=3, binner_kwargs={'n_bins': 10}
    )
    n_backtest = 12
    y_train = y[:-n_backtest]
    cv = TimeSeriesFold(
             steps                 = 5,
             initial_train_size    = len(y_train),
             window_size           = None,
             refit                 = False,
             fixed_train_size      = True,
             gap                   = 0,
             skip_folds            = None,
             allow_incomplete_fold = True,
             return_all_indexes    = False,
         )
    
    metric, backtest_predictions = _backtesting_forecaster(
                                        forecaster              = forecaster,
                                        y                       = y,
                                        exog                    = exog,
                                        cv                      = cv,
                                        metric                  = 'mean_squared_error',
                                        interval                = interval,
                                        interval_method         = 'conformal',
                                        use_in_sample_residuals = True,
                                        use_binned_residuals    = True,
                                        random_state            = 123,
                                        verbose                 = False,
                                        show_progress           = False
                                   )
    
    expected_metric.insert(3, 'n_evaluated', [12])
    pd.testing.assert_frame_equal(expected_metric, metric)
    expected_predictions.insert(1, 'step', [1, 2, 3, 4, 5, 1, 2, 3, 4, 5, 1, 2])
    expected_predictions.insert(2, 'y_true', [
        0.94416002, 0.50183668, 0.62395295, 0.1156184, 0.31728548, 0.41482621,
        0.86630916, 0.25045537, 0.48303426, 0.98555979, 0.51948512, 0.61289453
    ])
    pd.testing.assert_frame_equal(expected_predictions, backtest_predictions)


# ******************************************************************************
# * Out sample residuals                                                       *
# ******************************************************************************

def test_output_backtesting_forecaster_interval_out_sample_residuals_no_exog_no_remainder_with_mocked():
    """
    Test output of _backtesting_forecaster with backtesting mocked, interval yes.
    Estimator is LinearRegression with lags=3, Series y is mocked, no exog, 
    12 observations to backtest, steps=4 (no remainder), metric='mean_squared_error',
    'use_in_sample_residuals = False'
    """
    expected_metric = pd.DataFrame({"mean_squared_error": [0.0646438286283131]})
    expected_metric["coverage"] = [0.3333333333333333]
    expected_metric["interval_width"] = [0.9242189113778497]
    expected_predictions = pd.DataFrame(
        data = np.array([
            [0.55717779, 0.63654358, 1.5406994 ],
            [0.43355138, 0.5760887 , 1.53342317],
            [0.54969767, 0.68344933, 1.57809559],
            [0.52945466, 0.69548679, 1.63622589],
            [0.39585199, 0.47521778, 1.3793736 ],
            [0.55935949, 0.70189681, 1.65923128],
            [0.45263533, 0.58638699, 1.48103325],
            [0.4578669 , 0.62389903, 1.56463813],
            [0.36988237, 0.44924816, 1.35340398],
            [0.57912951, 0.72166684, 1.67900131],
            [0.48686057, 0.62061223, 1.51525849],
            [0.45709952, 0.62313165, 1.56387074]]),
        columns=['pred', 'lower_bound', 'upper_bound'],
        index=pd.RangeIndex(start=38, stop=50, step=1)
    )
    expected_predictions.insert(0, 'fold', [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2])

    n_backtest = 12
    y_train = y[:-n_backtest]

    forecaster = ForecasterRecursive(estimator=LinearRegression(), lags=3)
    forecaster.fit(y=y_train)

    rng = np.random.default_rng(42)
    y_pred_residuals = rng.uniform(0.2, 0.8, size=len(out_sample_residuals))
    y_true_residuals = y_pred_residuals + out_sample_residuals
    forecaster.set_out_sample_residuals(
        y_true=y_true_residuals,
        y_pred=y_pred_residuals
    )

    cv = TimeSeriesFold(
            steps                 = 4,
            initial_train_size    = len(y_train),
            window_size           = None,
            refit                 = False,
            fixed_train_size      = True,
            gap                   = 0,
            skip_folds            = None,
            allow_incomplete_fold = True,
            return_all_indexes    = False,
        )
    metric, backtest_predictions = _backtesting_forecaster(
                                       forecaster              = forecaster,
                                       y                       = y,
                                       exog                    = None,
                                       cv                      = cv,
                                       metric                  = 'mean_squared_error',
                                       interval                = [0.05, 0.95],
                                       interval_method         = 'bootstrapping',
                                       n_boot                  = 500,
                                       random_state            = 123,
                                       use_in_sample_residuals = False,
                                       use_binned_residuals    = False,
                                       n_jobs                  = 1,
                                       verbose                 = False
                                   )

    expected_metric.insert(3, 'n_evaluated', [12])
    pd.testing.assert_frame_equal(expected_metric, metric)
    expected_predictions.insert(1, 'step', [1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4])
    expected_predictions.insert(2, 'y_true', [
        0.94416002, 0.50183668, 0.62395295, 0.1156184, 0.31728548, 0.41482621,
        0.86630916, 0.25045537, 0.48303426, 0.98555979, 0.51948512, 0.61289453
    ])
    pd.testing.assert_frame_equal(expected_predictions, backtest_predictions)


def test_output_backtesting_forecaster_interval_out_sample_residuals_binned_no_exog_no_remainder_with_mocked():
    """
    Test output of _backtesting_forecaster with backtesting mocked, interval yes.
    Estimator is LinearRegression with lags=3, Series y is mocked, no exog,
    12 observations to backtest, steps=4 (no remainder), metric='mean_squared_error',
    'use_in_sample_residuals = False', 'use_binned_residuals = True'.
    Out sample residuals are set using set_out_sample_residuals method.
    """
    expected_metric = pd.DataFrame({"mean_squared_error": [0.06464382841082142]})
    expected_metric["coverage"] = [0.3333333333333333]
    expected_metric["interval_width"] = [0.9214527208722357]
    expected_predictions = pd.DataFrame(
        data = np.array([
            [0.55717779, 0.55986585, 1.48476203],
            [0.43355138, 0.59287643, 1.53420349],
            [0.54969767, 0.69506682, 1.5627216 ],
            [0.52945466, 0.68942089, 1.64953697],
            [0.39585199, 0.44443102, 1.37948287],
            [0.55935949, 0.72978278, 1.66605366],
            [0.45263533, 0.59259201, 1.49042262],
            [0.4578669 , 0.67110791, 1.56060057],
            [0.36988237, 0.4184614 , 1.35351325],
            [0.57912951, 0.7495528 , 1.68582369],
            [0.48686057, 0.56771792, 1.53436391],
            [0.45709952, 0.68130678, 1.54813061]]),
        columns=['pred', 'lower_bound', 'upper_bound'],
        index=pd.RangeIndex(start=38, stop=50, step=1)
    )
    expected_predictions.insert(0, 'fold', [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2])

    n_backtest = 12
    y_train = y[:-n_backtest]

    forecaster = ForecasterRecursive(
        estimator=LinearRegression(), lags=3, binner_kwargs={'n_bins': 10}
    )
    forecaster.fit(y=y_train)

    rng = np.random.default_rng(42)
    y_pred_residuals = rng.uniform(0.2, 0.8, size=len(out_sample_residuals))
    y_true_residuals = y_pred_residuals + out_sample_residuals
    forecaster.set_out_sample_residuals(
        y_true=y_true_residuals,
        y_pred=y_pred_residuals
    )

    cv = TimeSeriesFold(
            steps              = 4,
            initial_train_size = len(y_train),
            refit              = False,
        )
    metric, backtest_predictions = _backtesting_forecaster(
                                       forecaster              = forecaster,
                                       y                       = y,
                                       exog                    = None,
                                       cv                      = cv,
                                       metric                  = 'mean_squared_error',
                                       interval                = [0.05, 0.95],
                                       interval_method         = 'bootstrapping',
                                       n_boot                  = 500,
                                       random_state            = 123,
                                       use_in_sample_residuals = False,
                                       use_binned_residuals    = True,
                                       n_jobs                  = 1,
                                       verbose                 = False,
                                       show_progress           = False
                                   )

    expected_metric.insert(3, 'n_evaluated', [12])
    pd.testing.assert_frame_equal(expected_metric, metric)
    expected_predictions.insert(1, 'step', [1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4])
    expected_predictions.insert(2, 'y_true', [
        0.94416002, 0.50183668, 0.62395295, 0.1156184, 0.31728548, 0.41482621,
        0.86630916, 0.25045537, 0.48303426, 0.98555979, 0.51948512, 0.61289453
    ])
    pd.testing.assert_frame_equal(expected_predictions, backtest_predictions)


# ******************************************************************************
# * Callable metric                                                           *
# ******************************************************************************

def my_metric(y_true, y_pred):  # pragma: no cover
    """
    Callable metric
    """
    metric = ((y_true - y_pred) / len(y_true)).mean()
    
    return metric


def test_callable_metric_backtesting_forecaster_no_exog_no_remainder_with_mocked():
    """
    Test callable metric in _backtesting_forecaster with backtesting mocked, interval no. 
    Estimator is LinearRegression with lags=3, Series y is mocked, no exog, 
    12 observations to backtest, steps=4 (no remainder), metric='mean_squared_error'
    """
    expected_metric = pd.DataFrame({"my_metric": [0.005603130564222017]})
    expected_predictions = pd.DataFrame(
        {
            "pred": np.array(
                [
                    0.55717779,
                    0.43355138,
                    0.54969767,
                    0.52945466,
                    0.39585199,
                    0.55935949,
                    0.45263533,
                    0.4578669,
                    0.36988237,
                    0.57912951,
                    0.48686057,
                    0.45709952,
                ]
            )
        },
        index=pd.RangeIndex(start=38, stop=50, step=1),
    )
    expected_predictions.insert(0, 'fold', [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2])

    forecaster = ForecasterRecursive(estimator=LinearRegression(), lags=3)
    n_backtest = 12
    y_train = y[:-n_backtest]
    cv = TimeSeriesFold(
            steps                 = 4,
            initial_train_size    = len(y_train),
            window_size           = None,
            refit                 = False,
            fixed_train_size      = True,
            gap                   = 0,
            skip_folds            = None,
            allow_incomplete_fold = True,
            return_all_indexes    = False,
        )
    metric, backtest_predictions = _backtesting_forecaster(
                                       forecaster = forecaster,
                                       y          = y,
                                       exog       = None,
                                       cv         = cv,
                                       metric     = my_metric,
                                       verbose    = False
                                   )

    expected_metric.insert(1, 'n_evaluated', [12])
    pd.testing.assert_frame_equal(expected_metric, metric)
    expected_predictions.insert(1, 'step', [1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4])
    expected_predictions.insert(2, 'y_true', [
        0.94416002, 0.50183668, 0.62395295, 0.1156184, 0.31728548, 0.41482621,
        0.86630916, 0.25045537, 0.48303426, 0.98555979, 0.51948512, 0.61289453
    ])
    pd.testing.assert_frame_equal(expected_predictions, backtest_predictions)


def test_list_metrics_backtesting_forecaster_no_exog_no_remainder_with_mocked():
    """
    Test list of metrics in _backtesting_forecaster with backtesting mocked, interval no. 
    Estimator is LinearRegression with lags=3, Series y is mocked, no exog, 
    12 observations to backtest, steps=4 (no remainder), metric='mean_squared_error'
    """
    expected_metrics = pd.DataFrame(
        {
            "mean_absolute_error": [0.20796216],
            "mean_squared_error": [0.0646438286283131],
        }
    )
    expected_predictions = pd.DataFrame(
        {
            "pred": np.array(
                [
                    0.55717779,
                    0.43355138,
                    0.54969767,
                    0.52945466,
                    0.39585199,
                    0.55935949,
                    0.45263533,
                    0.4578669,
                    0.36988237,
                    0.57912951,
                    0.48686057,
                    0.45709952,
                ]
            )
        },
        index=pd.RangeIndex(start=38, stop=50, step=1),
    )
    expected_predictions.insert(0, 'fold', [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2])

    forecaster = ForecasterRecursive(estimator=LinearRegression(), lags=3)
    n_backtest = 12
    y_train = y[:-n_backtest]
    cv = TimeSeriesFold(
            steps                 = 4,
            initial_train_size    = len(y_train),
            window_size           = None,
            refit                 = False,
            fixed_train_size      = True,
            gap                   = 0,
            skip_folds            = None,
            allow_incomplete_fold = True,
            return_all_indexes    = False,
        )
    metrics, backtest_predictions = _backtesting_forecaster(
                                        forecaster = forecaster,
                                        y          = y,
                                        exog       = None,
                                        cv         = cv,
                                        metric     = ['mean_absolute_error', mean_squared_error],
                                        verbose    = False
                                    )

    expected_metrics.insert(2, 'n_evaluated', [12])
    pd.testing.assert_frame_equal(expected_metrics, metrics)
    expected_predictions.insert(1, 'step', [1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4])
    expected_predictions.insert(2, 'y_true', [
        0.94416002, 0.50183668, 0.62395295, 0.1156184, 0.31728548, 0.41482621,
        0.86630916, 0.25045537, 0.48303426, 0.98555979, 0.51948512, 0.61289453
    ])
    pd.testing.assert_frame_equal(expected_predictions, backtest_predictions)


# ******************************************************************************
# * Gap                                                                        *
# ******************************************************************************


def test_output_backtesting_forecaster_interval_yes_exog_yes_remainder_gap_with_mocked():
    """
    Test output of _backtesting_forecaster with backtesting mocked, interval yes. 
    Estimator is LinearRegression with lags=3, Series y is mocked, exog is mocked, 
    20 observations to backtest, steps=5 and gap=3, metric='mean_squared_error',
    'use_in_sample_residuals = True'
    """
    expected_metric = pd.DataFrame({"mean_squared_error": [0.07965887934114284]})
    expected_metric["coverage"] = [0.7058823529411765]
    expected_metric["interval_width"] = [0.6885674818609466]
    expected_predictions = pd.DataFrame(
        data = np.array(
            [[ 0.65022999,  0.32111688,  1.0092382 ],
            [ 0.52364637,  0.17891138,  0.88265459],
            [ 0.46809256,  0.14156566,  0.82710077],
            [ 0.48759732,  0.16107043,  0.84202181],
            [ 0.47172445,  0.1418827 ,  0.82145924],
            [ 0.57585845,  0.24674534,  0.93486666],
            [ 0.53592933,  0.19119434,  0.89493754],
            [ 0.48995122,  0.16342433,  0.84895943],
            [ 0.45271317,  0.12618628,  0.80713767],
            [ 0.49519413,  0.16535238,  0.84492892],
            [ 0.27167824, -0.05743487,  0.63068646],
            [ 0.27813822, -0.06659677,  0.63714644],
            [ 0.31569424, -0.01083265,  0.67470245],
            [ 0.3983224 ,  0.07179551,  0.75274689],
            [ 0.34822681,  0.01838506,  0.69796159],
            [ 0.62098686,  0.29187374,  0.97999507],
            [ 0.47190757,  0.12717257,  0.83091578]]),
        columns=['pred', 'lower_bound', 'upper_bound'],
        index=pd.RangeIndex(start=33, stop=50, step=1)
    )
    expected_predictions.insert(0, 'fold', [0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 3, 3])

    forecaster = ForecasterDirect(
                     estimator = LinearRegression(), 
                     lags      = 3,
                     steps     = 8
                 )
    n_backtest = 20
    y_train = y[:-n_backtest]
    cv = TimeSeriesFold(
            steps                 = 5,
            initial_train_size    = len(y_train),
            window_size           = None,
            refit                 = False,
            fixed_train_size      = True,
            gap                   = 3,
            skip_folds            = None,
            allow_incomplete_fold = True,
            return_all_indexes    = False,
        )
    metric, backtest_predictions = _backtesting_forecaster(
                                       forecaster              = forecaster,
                                       y                       = y,
                                       exog                    = exog,
                                       cv                      = cv,
                                       metric                  = 'mean_squared_error',
                                       interval                = [0.05, 0.95],
                                       interval_method         = 'bootstrapping',
                                       n_boot                  = 500,
                                       random_state            = 123,
                                       use_in_sample_residuals = True,
                                       use_binned_residuals    = False,
                                       verbose                 = False
                                   )
    
    expected_metric.insert(3, 'n_evaluated', [17])
    pd.testing.assert_frame_equal(expected_metric, metric)
    expected_predictions.insert(1, 'step', [
        4, 5, 6, 7, 8, 4, 5, 6, 7, 8, 4, 5, 6, 7, 8, 4, 5
    ])
    expected_predictions.insert(2, 'y_true', [
        0.4936851, 0.42583029, 0.31226122, 0.42635131, 0.89338916, 0.94416002,
        0.50183668, 0.62395295, 0.1156184, 0.31728548, 0.41482621, 0.86630916,
        0.25045537, 0.48303426, 0.98555979, 0.51948512, 0.61289453
    ])
    pd.testing.assert_frame_equal(expected_predictions, backtest_predictions)


def test_output_backtesting_forecaster_interval_yes_exog_not_allow_remainder_gap_with_mocked():
    """
    Test output of _backtesting_forecaster with backtesting mocked, interval yes. 
    Estimator is LinearRegression with lags=3, Series y is mocked, exog is mocked, 
    20 observations to backtest, steps=5 and gap=3, metric='mean_squared_error',
    'use_in_sample_residuals = True', allow_incomplete_fold = False
    """
    y_with_index = y.copy()
    y_with_index.index = pd.date_range(start='2022-01-01', periods=50, freq='D')
    exog_with_index = exog.copy()
    exog_with_index.index = pd.date_range(start='2022-01-01', periods=50, freq='D')

    expected_metric = pd.DataFrame({"mean_squared_error": [0.08826806818628832]})
    expected_metric["coverage"] = [0.6666666666666666]
    expected_metric["interval_width"] = [0.6875855105779679]
    expected_predictions = pd.DataFrame(
        data = np.array([[ 0.65022999,  0.32111688,  1.0092382 ],
                        [ 0.52364637,  0.17891138,  0.88265459],
                        [ 0.46809256,  0.14156566,  0.82710077],
                        [ 0.48759732,  0.16107043,  0.84202181],
                        [ 0.47172445,  0.1418827 ,  0.82145924],
                        [ 0.57585845,  0.24674534,  0.93486666],
                        [ 0.53592933,  0.19119434,  0.89493754],
                        [ 0.48995122,  0.16342433,  0.84895943],
                        [ 0.45271317,  0.12618628,  0.80713767],
                        [ 0.49519413,  0.16535238,  0.84492892],
                        [ 0.27167824, -0.05743487,  0.63068646],
                        [ 0.27813822, -0.06659677,  0.63714644],
                        [ 0.31569424, -0.01083265,  0.67470245],
                        [ 0.3983224 ,  0.07179551,  0.75274689],
                        [ 0.34822681,  0.01838506,  0.69796159]]),
        columns = ['pred', 'lower_bound', 'upper_bound'],
        index = pd.date_range(start='2022-02-03', periods=15, freq='D')
    )
    expected_predictions.insert(0, 'fold', [0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2])

    forecaster = ForecasterDirect(
                     estimator = LinearRegression(), 
                     lags      = 3,
                     steps     = 8
                 )
    cv = TimeSeriesFold(
            steps                 = 5,
            initial_train_size    = len(y_with_index) - 20,
            window_size           = None,
            refit                 = False,
            fixed_train_size      = True,
            gap                   = 3,
            skip_folds            = None,
            allow_incomplete_fold = False,
            return_all_indexes    = False,
        )
    metric, backtest_predictions = _backtesting_forecaster(
                                       forecaster              = forecaster,
                                       y                       = y_with_index,
                                       exog                    = exog_with_index,
                                       cv                      = cv,
                                       metric                  = 'mean_squared_error',
                                       interval                = 0.90,
                                       interval_method         = 'bootstrapping',
                                       n_boot                  = 500,
                                       random_state            = 123,
                                       use_in_sample_residuals = True,
                                       use_binned_residuals    = False,
                                       verbose                 = False
                                   )
    backtest_predictions = backtest_predictions.asfreq('D')

    expected_metric.insert(3, 'n_evaluated', [15])
    pd.testing.assert_frame_equal(expected_metric, metric)
    expected_predictions.insert(1, 'step', [
        4, 5, 6, 7, 8, 4, 5, 6, 7, 8, 4, 5, 6, 7, 8
    ])
    expected_predictions.insert(2, 'y_true', [
        0.4936851, 0.42583029, 0.31226122, 0.42635131, 0.89338916, 0.94416002,
        0.50183668, 0.62395295, 0.1156184, 0.31728548, 0.41482621, 0.86630916,
        0.25045537, 0.48303426, 0.98555979
    ])
    pd.testing.assert_frame_equal(expected_predictions, backtest_predictions)


def test_output_backtesting_forecaster_ForecasterDirect_differentiation_gap_with_mocked():
    """
    Test output of _backtesting_forecaster with backtesting mocked, interval no.
    Estimator is LinearRegression with lags=3 and differentiation=1, Series y is
    mocked, exog is mocked, 12 observations to backtest, steps=3 and gap=2,
    metric='mean_squared_error', ForecasterDirect. Each fold predicts the steps
    3 to 5, so the differentiation is reverted with the predictions of the steps
    1 to 5: the predictions are the last 3 values of `predict(steps=5)` from the
    origin of each fold.
    """
    expected_metric = pd.DataFrame({"mean_squared_error": [0.07181106860770173]})
    expected_predictions = pd.DataFrame(
        {
            "pred": np.array(
                [
                    0.69697363,
                    0.51119036,
                    0.50012072,
                    0.539775,
                    0.50483889,
                    0.5671958,
                    0.36586845,
                    0.47880951,
                    0.59479147,
                    0.60391747,
                ]
            )
        },
        index=pd.RangeIndex(start=40, stop=50, step=1),
    )
    expected_predictions.insert(0, 'fold', [0, 0, 0, 1, 1, 1, 2, 2, 2, 3])

    forecaster = ForecasterDirect(
                     estimator       = LinearRegression(),
                     lags            = 3,
                     steps           = 5,
                     differentiation = 1
                 )
    n_backtest = 12
    y_train = y[:-n_backtest]
    cv = TimeSeriesFold(
            steps                 = 3,
            initial_train_size    = len(y_train),
            window_size           = None,
            refit                 = False,
            fixed_train_size      = True,
            gap                   = 2,
            skip_folds            = None,
            allow_incomplete_fold = True,
            return_all_indexes    = False,
        )
    metric, backtest_predictions = _backtesting_forecaster(
                                       forecaster = forecaster,
                                       y          = y,
                                       exog       = exog,
                                       cv         = cv,
                                       metric     = 'mean_squared_error',
                                       verbose    = False
                                   )

    expected_metric.insert(1, 'n_evaluated', [10])
    pd.testing.assert_frame_equal(expected_metric, metric)
    expected_predictions.insert(1, 'step', [3, 4, 5, 3, 4, 5, 3, 4, 5, 3])
    expected_predictions.insert(2, 'y_true', [
        0.62395295, 0.1156184, 0.31728548, 0.41482621, 0.86630916, 0.25045537,
        0.48303426, 0.98555979, 0.51948512, 0.61289453
    ])
    pd.testing.assert_frame_equal(expected_predictions, backtest_predictions)


# ******************************************************************************
# * Return predictors                                                          *
# ******************************************************************************


def test_output_backtesting_forecaster_return_predictors_same_predictions_as_predict_ForecasterRecursive():
    """
    Test predictions from _backtesting_forecaster predictors are the same as
    predictions from predict method.
    """
    expected_metric = pd.DataFrame({"mean_squared_error": [0.05585411566592716]})
    
    forecaster = ForecasterRecursive(estimator=LinearRegression(), lags=3)
    n_backtest = 12
    y_train = y[:-n_backtest]
    cv = TimeSeriesFold(
            steps              = 4,
            initial_train_size = len(y_train),
            refit              = False,
        )
    metric, backtest_predictions = _backtesting_forecaster(
                                        forecaster        = forecaster,
                                        y                 = y,
                                        exog              = exog,
                                        cv                = cv,
                                        metric            = 'mean_squared_error',
                                        return_predictors = True,
                                        verbose           = False
                                   )
    
    forecaster.fit(y=y_train, exog=exog[:len(y_train)])
    expected_predictions = forecaster.estimator.predict(
        backtest_predictions[forecaster.X_train_features_names_out_]
    )

    expected_metric.insert(1, 'n_evaluated', [12])
    pd.testing.assert_frame_equal(expected_metric, metric)
    np.testing.assert_array_almost_equal(
        expected_predictions, 
        backtest_predictions['pred'].to_numpy()
    )


def test_output_backtesting_forecaster_return_predictors_same_predictions_as_predict_ForecasterDirect():
    """
    Test predictions from _backtesting_forecaster predictors are the same as
    predictions from predict method.
    """
    expected_metric = pd.DataFrame({"mean_squared_error": [0.061964730085838]})
    
    forecaster = ForecasterDirect(estimator=LinearRegression(), steps=5, lags=3)
    n_backtest = 12
    y_train = y[:-n_backtest]

    cv = TimeSeriesFold(
             steps              = 5,
             initial_train_size = len(y_train)
         )
    metric, backtest_predictions = _backtesting_forecaster(
                                        forecaster        = forecaster,
                                        y                 = y,
                                        exog              = exog,
                                        cv                = cv,
                                        metric            = 'mean_squared_error',
                                        return_predictors = True,
                                        verbose           = False
                                   )
    
    forecaster.fit(y=y_train, exog=exog[:len(y_train)])
    estimators = [1, 2, 3, 4, 5, 1, 2, 3, 4, 5, 1, 2]
    len_predictions = len(backtest_predictions)
    results = np.full(shape=len_predictions, fill_value=np.nan, dtype=float)
    for i, step in enumerate(estimators):
        results[i] = forecaster.estimators_[step].predict(
            backtest_predictions.iloc[[i]][
                ['lag_1', 'lag_2', 'lag_3', 'exog']
            ]
        ).item()
    
    expected_metric.insert(1, 'n_evaluated', [12])
    pd.testing.assert_frame_equal(expected_metric, metric)
    np.testing.assert_array_almost_equal(results, backtest_predictions['pred'].to_numpy())


# ******************************************************************************
# * Categorical features                                                       *
# ******************************************************************************


def test_output_backtesting_forecaster_no_refit_ForecasterRecursive_categorical_features_auto_with_mocked():
    """
    Test output of _backtesting_forecaster with no refit, ForecasterRecursive,
    categorical_features='auto', transformer_exog with StandardScaler for
    numeric columns, and exog with string and numeric columns.
    Estimator is LGBMRegressor.
    """
    rng = np.random.default_rng(42)
    exog_cat = pd.DataFrame({
        'exog_num_1': exog.to_numpy(),
        'exog_num_2': rng.random(50),
        'exog_cat_1': ['a', 'b', 'c'] * 16 + ['a', 'b'],
        'exog_cat_2': pd.Categorical(['X', 'Y'] * 25)
    })

    transformer_exog = make_column_transformer(
                           (StandardScaler(), make_column_selector(dtype_include=np.number)),
                           remainder='passthrough',
                           verbose_feature_names_out=False,
                       ).set_output(transform='pandas')

    expected_metric = pd.DataFrame({'mean_squared_error': [0.07137013286994542]})
    expected_predictions = pd.DataFrame(
        {
            'pred': np.array([
                0.49280044, 0.49280044, 0.49280044, 0.49280044,
                0.49280044, 0.49280044, 0.49280044, 0.49280044,
                0.49280044, 0.49280044, 0.49280044, 0.49280044,
            ])
        },
        index=pd.RangeIndex(start=38, stop=50, step=1),
    )
    expected_predictions.insert(0, 'fold', [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2])

    forecaster = ForecasterRecursive(
                     estimator            = LGBMRegressor(random_state=123, verbose=-1),
                     lags                 = 3,
                     transformer_exog     = transformer_exog,
                     categorical_features = 'auto'
                 )

    n_backtest = 12
    y_train = y[:-n_backtest]
    cv = TimeSeriesFold(
            steps                 = 4,
            initial_train_size    = len(y_train),
            window_size           = None,
            refit                 = False,
            fixed_train_size      = True,
            gap                   = 0,
            skip_folds            = None,
            allow_incomplete_fold = True,
            return_all_indexes    = False,
        )
    metric, backtest_predictions = _backtesting_forecaster(
                                        forecaster = forecaster,
                                        y          = y,
                                        exog       = exog_cat,
                                        cv         = cv,
                                        metric     = 'mean_squared_error',
                                        verbose    = False
                                   )

    expected_metric.insert(1, 'n_evaluated', [12])
    pd.testing.assert_frame_equal(expected_metric, metric)
    expected_predictions.insert(1, 'step', [1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4])
    expected_predictions.insert(2, 'y_true', [
        0.94416002, 0.50183668, 0.62395295, 0.1156184, 0.31728548, 0.41482621,
        0.86630916, 0.25045537, 0.48303426, 0.98555979, 0.51948512, 0.61289453
    ])
    pd.testing.assert_frame_equal(expected_predictions, backtest_predictions)


def test_output_backtesting_forecaster_no_refit_ForecasterDirect_categorical_features_auto_with_mocked():
    """
    Test output of _backtesting_forecaster with no refit, ForecasterDirect,
    categorical_features='auto', transformer_exog with StandardScaler for
    numeric columns, and exog with string and numeric columns.
    Estimator is XGBRegressor.
    """
    rng = np.random.default_rng(42)
    exog_cat = pd.DataFrame({
        'exog_num_1': exog.to_numpy(),
        'exog_num_2': rng.random(50),
        'exog_cat_1': ['a', 'b', 'c'] * 16 + ['a', 'b'],
        'exog_cat_2': pd.Categorical(['X', 'Y'] * 25)
    })

    transformer_exog = make_column_transformer(
                           (StandardScaler(), make_column_selector(dtype_include=np.number)),
                           remainder='passthrough',
                           verbose_feature_names_out=False,
                       ).set_output(transform='pandas')

    expected_metric = pd.DataFrame({'mean_squared_error': [0.11416458650630523]})
    expected_predictions = pd.DataFrame(
        {
            'pred': np.array([
                0.34478861, 0.41506115, 0.44332263, 0.56854039,
                0.56741524, 0.47418189, 0.38799593, 0.55159479,
                0.40565598, 0.44919571, 0.37745404, 0.35593116,
            ])
        },
        index=pd.Index([38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49], dtype='int64'),
    )
    expected_predictions.insert(0, 'fold', [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2])

    forecaster = ForecasterDirect(
                     estimator            = XGBRegressor(
                                              n_estimators = 10,
                                              max_depth    = 2,
                                              random_state = 123,
                                              verbosity    = 0
                                          ),
                     lags                 = 3,
                     steps                = 4,
                     transformer_exog     = transformer_exog,
                     categorical_features = 'auto'
                 )

    n_backtest = 12
    y_train = y[:-n_backtest]
    cv = TimeSeriesFold(
            steps                 = 4,
            initial_train_size    = len(y_train),
            window_size           = None,
            refit                 = False,
            fixed_train_size      = True,
            gap                   = 0,
            skip_folds            = None,
            allow_incomplete_fold = True,
            return_all_indexes    = False,
        )
    metric, backtest_predictions = _backtesting_forecaster(
                                        forecaster = forecaster,
                                        y          = y,
                                        exog       = exog_cat,
                                        cv         = cv,
                                        metric     = 'mean_squared_error',
                                        verbose    = False
                                   )

    expected_metric.insert(1, 'n_evaluated', [12])
    pd.testing.assert_frame_equal(expected_metric, metric)
    expected_predictions.insert(1, 'step', [1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4])
    expected_predictions.insert(2, 'y_true', [
        0.94416002, 0.50183668, 0.62395295, 0.1156184, 0.31728548, 0.41482621,
        0.86630916, 0.25045537, 0.48303426, 0.98555979, 0.51948512, 0.61289453
    ])
    pd.testing.assert_frame_equal(expected_predictions, backtest_predictions)


# ******************************************************************************
# * Test _backtesting_forecaster No Refit with NaN values                      *
# ******************************************************************************

def test_output_backtesting_forecaster_ForecasterRecursive_no_refit_y_exog_with_NaN_dropna_True():
    """
    Test output of _backtesting_forecaster for ForecasterRecursive with
    refit=False, y and exog containing NaN values, and dropna_from_series=True.
    """

    y_nan = y.copy()
    y_nan.iloc[5] = np.nan
    y_nan.iloc[15] = np.nan
    y_nan.iloc[25] = np.nan
    exog_nan = exog.copy()
    exog_nan.iloc[10] = np.nan
    exog_nan.iloc[20] = np.nan
    exog_nan.iloc[30] = np.nan

    forecaster = ForecasterRecursive(
                     estimator          = HistGradientBoostingRegressor(random_state=123),
                     lags               = 3,
                     dropna_from_series = True,
                 )
    cv = TimeSeriesFold(
             steps              = 4,
             initial_train_size = len(y_nan) - 12,
             refit              = False,
             fixed_train_size   = True,
         )

    with pytest.warns(MissingValuesWarning):
        metric, backtest_predictions = _backtesting_forecaster(
                                            forecaster = forecaster,
                                            y          = y_nan,
                                            exog       = exog_nan,
                                            cv         = cv,
                                            metric     = 'mean_squared_error',
                                            verbose    = False,
                                       )

    expected_metric = pd.DataFrame(
        {'mean_squared_error': [0.06795439887691111]}
    )
    expected_predictions = pd.DataFrame(
        data = {
            'fold': np.array([0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2]),
            'pred': np.array([
                0.5387242045, 0.5387242045, 0.5387242045, 0.5387242045,
                0.5387242045, 0.5387242045, 0.5387242045, 0.5387242045,
                0.5387242045, 0.5387242045, 0.5387242045, 0.5387242045,
            ]),
        },
        index = pd.RangeIndex(start=38, stop=50, step=1),
    )

    expected_metric.insert(1, 'n_evaluated', [12])
    pd.testing.assert_frame_equal(expected_metric, metric)
    expected_predictions.insert(1, 'step', [1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4])
    expected_predictions.insert(2, 'y_true', [
        0.94416002, 0.50183668, 0.62395295, 0.1156184, 0.31728548, 0.41482621,
        0.86630916, 0.25045537, 0.48303426, 0.98555979, 0.51948512, 0.61289453
    ])
    pd.testing.assert_frame_equal(expected_predictions, backtest_predictions)


def test_output_backtesting_forecaster_ForecasterRecursive_no_refit_y_exog_with_NaN_dropna_False():
    """
    Test output of _backtesting_forecaster for ForecasterRecursive with
    refit=False, y and exog containing NaN values, and dropna_from_series=False.
    """

    y_nan = y.copy()
    y_nan.iloc[5] = np.nan
    y_nan.iloc[15] = np.nan
    y_nan.iloc[25] = np.nan
    exog_nan = exog.copy()
    exog_nan.iloc[10] = np.nan
    exog_nan.iloc[20] = np.nan
    exog_nan.iloc[30] = np.nan

    forecaster = ForecasterRecursive(
                     estimator          = HistGradientBoostingRegressor(random_state=123),
                     lags               = 3,
                     dropna_from_series = False,
                 )
    cv = TimeSeriesFold(
             steps              = 4,
             initial_train_size = len(y_nan) - 12,
             refit              = False,
             fixed_train_size   = True,
         )

    with pytest.warns(MissingValuesWarning):
        metric, backtest_predictions = _backtesting_forecaster(
                                            forecaster = forecaster,
                                            y          = y_nan,
                                            exog       = exog_nan,
                                            cv         = cv,
                                            metric     = 'mean_squared_error',
                                            verbose    = False,
                                       )

    expected_metric = pd.DataFrame(
        {'mean_squared_error': [0.07139144030134555]}
    )
    expected_predictions = pd.DataFrame(
        data = {
            'fold': np.array([0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2]),
            'pred': np.array([
                0.4926235828125, 0.4926235828125, 0.4926235828125, 0.4926235828125,
                0.4926235828125, 0.4926235828125, 0.4926235828125, 0.4926235828125,
                0.4926235828125, 0.4926235828125, 0.4926235828125, 0.4926235828125,
            ]),
        },
        index = pd.RangeIndex(start=38, stop=50, step=1),
    )

    expected_metric.insert(1, 'n_evaluated', [12])
    pd.testing.assert_frame_equal(expected_metric, metric)
    expected_predictions.insert(1, 'step', [1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4])
    expected_predictions.insert(2, 'y_true', [
        0.94416002, 0.50183668, 0.62395295, 0.1156184, 0.31728548, 0.41482621,
        0.86630916, 0.25045537, 0.48303426, 0.98555979, 0.51948512, 0.61289453
    ])
    pd.testing.assert_frame_equal(expected_predictions, backtest_predictions)


def test_output_backtesting_forecaster_ForecasterDirect_no_refit_y_exog_with_NaN_dropna_True():
    """
    Test output of _backtesting_forecaster for ForecasterDirect with
    refit=False, y and exog containing NaN values, and dropna_from_series=True.
    """

    y_nan = y.copy()
    y_nan.iloc[5] = np.nan
    y_nan.iloc[15] = np.nan
    y_nan.iloc[25] = np.nan
    exog_nan = exog.copy()
    exog_nan.iloc[10] = np.nan
    exog_nan.iloc[20] = np.nan
    exog_nan.iloc[30] = np.nan

    forecaster = ForecasterDirect(
                     estimator          = HistGradientBoostingRegressor(random_state=123),
                     lags               = 3,
                     steps              = 4,
                     dropna_from_series = True,
                 )
    cv = TimeSeriesFold(
             steps              = 4,
             initial_train_size = len(y_nan) - 12,
             refit              = False,
             fixed_train_size   = True,
         )

    with pytest.warns(MissingValuesWarning):
        metric, backtest_predictions = _backtesting_forecaster(
                                            forecaster = forecaster,
                                            y          = y_nan,
                                            exog       = exog_nan,
                                            cv         = cv,
                                            metric     = 'mean_squared_error',
                                            verbose    = False,
                                       )

    expected_metric = pd.DataFrame(
        {'mean_squared_error': [0.06706863218058497]}
    )
    expected_predictions = pd.DataFrame(
        data = {
            'fold': np.array([0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2]),
            'pred': np.array([
                0.5377930823529412, 0.5219736594117647,
                0.48344896400000004, 0.4693515757142857,
                0.5377930823529412, 0.5219736594117647,
                0.48344896400000004, 0.4693515757142857,
                0.5377930823529412, 0.5219736594117647,
                0.48344896400000004, 0.4693515757142857,
            ]),
        },
        index = pd.RangeIndex(start=38, stop=50, step=1),
    )

    expected_metric.insert(1, 'n_evaluated', [12])
    pd.testing.assert_frame_equal(expected_metric, metric)
    expected_predictions.insert(1, 'step', [1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4])
    expected_predictions.insert(2, 'y_true', [
        0.94416002, 0.50183668, 0.62395295, 0.1156184, 0.31728548, 0.41482621,
        0.86630916, 0.25045537, 0.48303426, 0.98555979, 0.51948512, 0.61289453
    ])
    pd.testing.assert_frame_equal(expected_predictions, backtest_predictions)


def test_output_backtesting_forecaster_ForecasterDirect_no_refit_y_exog_with_NaN_dropna_False():
    """
    Test output of _backtesting_forecaster for ForecasterDirect with
    refit=False, y and exog containing NaN values, and dropna_from_series=False.
    """

    y_nan = y.copy()
    y_nan.iloc[5] = np.nan
    y_nan.iloc[15] = np.nan
    y_nan.iloc[25] = np.nan
    exog_nan = exog.copy()
    exog_nan.iloc[10] = np.nan
    exog_nan.iloc[20] = np.nan
    exog_nan.iloc[30] = np.nan

    forecaster = ForecasterDirect(
                     estimator          = HistGradientBoostingRegressor(random_state=123),
                     lags               = 3,
                     steps              = 4,
                     dropna_from_series = False,
                 )
    cv = TimeSeriesFold(
             steps              = 4,
             initial_train_size = len(y_nan) - 12,
             refit              = False,
             fixed_train_size   = True,
         )

    with pytest.warns(MissingValuesWarning):
        metric, backtest_predictions = _backtesting_forecaster(
                                            forecaster = forecaster,
                                            y          = y_nan,
                                            exog       = exog_nan,
                                            cv         = cv,
                                            metric     = 'mean_squared_error',
                                            verbose    = False,
                                       )

    expected_metric = pd.DataFrame(
        {'mean_squared_error': [0.07410863100151806]}
    )
    expected_predictions = pd.DataFrame(
        data = {
            'fold': np.array([0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2]),
            'pred': np.array([
                0.4873087227586208, 0.4790654968965517,
                0.4689579913793103, 0.483105697,
                0.4873087227586208, 0.4790654968965517,
                0.4689579913793103, 0.483105697,
                0.4873087227586208, 0.4790654968965517,
                0.4689579913793103, 0.483105697,
            ]),
        },
        index = pd.RangeIndex(start=38, stop=50, step=1),
    )

    expected_metric.insert(1, 'n_evaluated', [12])
    pd.testing.assert_frame_equal(expected_metric, metric)
    expected_predictions.insert(1, 'step', [1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4])
    expected_predictions.insert(2, 'y_true', [
        0.94416002, 0.50183668, 0.62395295, 0.1156184, 0.31728548, 0.41482621,
        0.86630916, 0.25045537, 0.48303426, 0.98555979, 0.51948512, 0.61289453
    ])
    pd.testing.assert_frame_equal(expected_predictions, backtest_predictions)
