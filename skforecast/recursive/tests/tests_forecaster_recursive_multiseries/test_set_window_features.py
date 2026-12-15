# Unit test set_window_features ForecasterRecursiveMultiSeries
# ==============================================================================
import re
import pytest
import numpy as np
import pandas as pd
from sklearn.exceptions import NotFittedError
from sklearn.linear_model import LinearRegression
from skforecast.preprocessing import RollingFeatures
from ....recursive import ForecasterRecursiveMultiSeries

# Fixtures
from .fixtures_forecaster_recursive_multiseries import series_wide_range


def test_set_window_features_ValueError_when_window_features_set_to_None_and_lags_is_None():
    """
    Test ValueError is raised when window_features is set to None and lags is None.
    """
    rolling = RollingFeatures(stats='mean', window_sizes=6)
    forecaster = ForecasterRecursiveMultiSeries(
        LinearRegression(), lags=None, window_features=rolling
    )

    err_msg = re.escape(
        "At least one of the arguments `lags` or `window_features` "
        "must be different from None. This is required to create the "
        "predictors used in training the forecaster."
    )
    with pytest.raises(ValueError, match = err_msg):
        forecaster.set_window_features(window_features=None)


@pytest.mark.parametrize("wf", 
                         [RollingFeatures(stats='mean', window_sizes=6),
                          [RollingFeatures(stats='mean', window_sizes=6)]],
                         ids = lambda wf: f'window_features: {type(wf)}')
def test_set_window_features_with_different_inputs(wf):
    """
    Test how attributes change with window_features argument.
    """
    forecaster = ForecasterRecursiveMultiSeries(LinearRegression(), lags=5)
    forecaster.set_window_features(window_features=wf)

    assert forecaster.lags_names == ['lag_1', 'lag_2', 'lag_3', 'lag_4', 'lag_5']
    assert forecaster.max_lag == 5
    assert forecaster.max_size_window_features == 6
    assert forecaster.window_features_names == ['roll_mean_6']
    assert forecaster.window_features_class_names == ['RollingFeatures']
    assert forecaster.window_size == 6


def test_set_window_features_when_differentiation_is_integer():
    """
    Test how `window_size` is also updated when the forecaster includes 
    differentiation as integer.
    """
    forecaster = ForecasterRecursiveMultiSeries(
                     estimator       = LinearRegression(),
                     lags            = 3,
                     window_features = RollingFeatures(stats='median', window_sizes=2),
                     differentiation = 1
                 )
    
    assert forecaster.max_size_window_features == 2
    assert forecaster.window_features_names == ['roll_median_2']
    assert forecaster.window_features_class_names == ['RollingFeatures']
    assert forecaster.window_size == 3 + 1
    assert forecaster.differentiation_max == 1
    assert forecaster.differentiator.window_size == 3 + 1
    
    rolling = RollingFeatures(stats='mean', window_sizes=6)
    forecaster.set_window_features(window_features=rolling)

    assert forecaster.lags_names == ['lag_1', 'lag_2', 'lag_3']
    assert forecaster.max_lag == 3
    assert forecaster.max_size_window_features == 6
    assert forecaster.window_features_names == ['roll_mean_6']
    assert forecaster.window_features_class_names == ['RollingFeatures']
    assert forecaster.window_size == 6 + 1
    assert forecaster.differentiation_max == 1
    assert forecaster.differentiator.window_size == 6 + 1


def test_set_window_features_when_differentiation_is_dict():
    """
    Test how `window_size` is also updated when the forecaster includes 
    differentiation as dict.
    """
    forecaster = ForecasterRecursiveMultiSeries(
                     estimator       = LinearRegression(),
                     lags            = 3,
                     window_features = RollingFeatures(stats='median', window_sizes=2),
                     differentiation = {'l1': 1, 'l2': 2, 'l3': None, '_unknown_level': 1}
                 )
    
    assert forecaster.max_size_window_features == 2
    assert forecaster.window_features_names == ['roll_median_2']
    assert forecaster.window_features_class_names == ['RollingFeatures']
    assert forecaster.window_size == 3 + 2
    assert forecaster.differentiation_max == 2
    assert forecaster.differentiator['l1'].window_size == 3 + 2
    assert forecaster.differentiator['l2'].window_size == 3 + 2
    assert forecaster.differentiator['l3'] is None
    assert forecaster.differentiator['_unknown_level'].window_size == 3 + 2
    
    rolling = RollingFeatures(stats='mean', window_sizes=6)
    forecaster.set_window_features(window_features=rolling)

    assert forecaster.lags_names == ['lag_1', 'lag_2', 'lag_3']
    assert forecaster.max_lag == 3
    assert forecaster.max_size_window_features == 6
    assert forecaster.window_features_names == ['roll_mean_6']
    assert forecaster.window_features_class_names == ['RollingFeatures']
    assert forecaster.window_size == 6 + 2
    assert forecaster.differentiation_max == 2
    assert forecaster.differentiator['l1'].window_size == 6 + 2
    assert forecaster.differentiator['l2'].window_size == 6 + 2
    assert forecaster.differentiator['l3'] is None
    assert forecaster.differentiator['_unknown_level'].window_size == 6 + 2


def test_set_window_features_when_lags():
    """
    Test how `window_size` is also updated when the forecaster includes
    lags.
    """
    rolling = RollingFeatures(stats='mean', window_sizes=10)
    forecaster = ForecasterRecursiveMultiSeries(
                     estimator       = LinearRegression(),
                     lags            = 9,
                     window_features = rolling
                 )
    
    rolling = RollingFeatures(stats='median', window_sizes=5)
    forecaster.set_window_features(window_features=rolling)

    assert forecaster.lags_names == ['lag_1', 'lag_2', 'lag_3', 'lag_4', 'lag_5',
                                     'lag_6', 'lag_7', 'lag_8', 'lag_9']
    assert forecaster.max_lag == 9
    assert forecaster.max_size_window_features == 5
    assert forecaster.window_features_names == ['roll_median_5']
    assert forecaster.window_features_class_names == ['RollingFeatures']
    assert forecaster.window_size == 9


def test_set_window_features_to_None():
    """
    Test how attributes change when window_features is set to None.
    """
    rolling = RollingFeatures(stats='mean', window_sizes=6)
    forecaster = ForecasterRecursiveMultiSeries(
                     estimator       = LinearRegression(),
                     lags            = 5,
                     window_features = rolling
                 )
    
    forecaster.set_window_features(window_features=None)
    
    assert forecaster.lags_names == ['lag_1', 'lag_2', 'lag_3', 'lag_4', 'lag_5']
    assert forecaster.max_lag == 5
    assert forecaster.max_size_window_features is None
    assert forecaster.window_features_names is None
    assert forecaster.window_features_class_names is None
    assert forecaster.window_size == 5


def test_set_window_features_resets_is_fitted_and_predictions_after_refit():
    """
    Test that `set_window_features` leaves a fitted forecaster as not fitted, so
    `predict` raises a NotFittedError instead of applying the coefficients of the
    old window features (the number of predictors does not change). A call that
    raises an error keeps the forecaster fitted. After fitting again, the
    predictions are equal to those of a forecaster created with the new window
    features.
    """
    forecaster = ForecasterRecursiveMultiSeries(
                     LinearRegression(), lags=None,
                     window_features=RollingFeatures(stats='mean', window_sizes=4)
                 )
    forecaster.fit(series=series_wide_range)

    err_msg = re.escape(
        "At least one of the arguments `lags` or `window_features` "
        "must be different from None. This is required to create the "
        "predictors used in training the forecaster."
    )
    with pytest.raises(ValueError, match = err_msg):
        forecaster.set_window_features(window_features=None)
    assert forecaster.is_fitted

    forecaster.set_window_features(
        window_features=RollingFeatures(stats='max', window_sizes=4)
    )
    assert not forecaster.is_fitted
    err_msg = re.escape(
        "This Forecaster instance is not fitted yet. Call `fit` with "
        "appropriate arguments before using predict."
    )
    with pytest.raises(NotFittedError, match = err_msg):
        forecaster.predict(steps=3)

    forecaster.fit(series=series_wide_range)
    results = forecaster.predict(steps=3)

    # Expected values: ForecasterRecursiveMultiSeries(LinearRegression(), lags=None,
    # window_features=RollingFeatures(stats='max', window_sizes=4))
    expected = pd.DataFrame(
                   data = {
                       'level': ['1', '2', '1', '2', '1', '2'],
                       'pred': np.array([0.4680972068126034, 0.5638476377360668,
                                         0.4680972068126034, 0.5359511413974523,
                                         0.5311145440883542, 0.5359511413974523])
                   },
                   index = pd.Index([50, 50, 51, 51, 52, 52])
               )

    pd.testing.assert_frame_equal(results, expected)
