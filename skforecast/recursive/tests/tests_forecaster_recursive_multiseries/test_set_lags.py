# Unit test set_lags ForecasterRecursiveMultiSeries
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


def test_set_lags_ValueError_when_lags_set_to_None_and_window_features_is_None():
    """
    Test ValueError is raised when lags is set to None and window_features is None.
    """
    forecaster = ForecasterRecursiveMultiSeries(
        LinearRegression(), lags=3, window_features=None
    )

    err_msg = re.escape(
        "At least one of the arguments `lags` or `window_features` "
        "must be different from None. This is required to create the "
        "predictors used in training the forecaster."
    )
    with pytest.raises(ValueError, match = err_msg):
        forecaster.set_lags(lags=None)


@pytest.mark.parametrize("lags", 
                         [3, [1, 2, 3], np.array([1, 2, 3]), range(1, 4)],
                         ids = lambda lags: f'lags: {lags}')
def test_set_lags_with_different_inputs(lags):
    """
    Test how lags and max_lag attributes change with lags argument of different types.
    """
    forecaster = ForecasterRecursiveMultiSeries(LinearRegression(), lags=5)
    forecaster.set_lags(lags=lags)

    np.testing.assert_array_almost_equal(forecaster.lags, np.array([1, 2, 3]))
    assert forecaster.lags_names == ['lag_1', 'lag_2', 'lag_3']
    assert forecaster.max_lag == 3
    assert forecaster.window_size == 3


def test_set_lags_when_differentiation_is_integer():
    """
    Test how `window_size` is also updated when the forecaster includes 
    differentiation as integer.
    """
    forecaster = ForecasterRecursiveMultiSeries(
                     estimator       = LinearRegression(),
                     lags            = 3,
                     differentiation = 1
                 )
    
    np.testing.assert_array_almost_equal(forecaster.lags, np.array([1, 2, 3]))
    assert forecaster.lags_names == ['lag_1', 'lag_2', 'lag_3']
    assert forecaster.max_lag == 3
    assert forecaster.window_size == 3 + 1
    assert forecaster.differentiation_max == 1
    assert forecaster.differentiator.window_size == 3 + 1
    
    forecaster.set_lags(lags=5)

    np.testing.assert_array_almost_equal(forecaster.lags, np.array([1, 2, 3, 4, 5]))
    assert forecaster.lags_names == ['lag_1', 'lag_2', 'lag_3', 'lag_4', 'lag_5']
    assert forecaster.max_lag == 5
    assert forecaster.window_size == 5 + 1
    assert forecaster.differentiation_max == 1
    assert forecaster.differentiator.window_size == 5 + 1


def test_set_lags_when_differentiation_is_dict():
    """
    Test how `window_size` is also updated when the forecaster includes 
    differentiation as dict.
    """
    forecaster = ForecasterRecursiveMultiSeries(
                     estimator       = LinearRegression(),
                     lags            = 3,
                     differentiation = {'l1': 1, 'l2': 2, 'l3': None, '_unknown_level': 1}
                 )
    
    np.testing.assert_array_almost_equal(forecaster.lags, np.array([1, 2, 3]))
    assert forecaster.lags_names == ['lag_1', 'lag_2', 'lag_3']
    assert forecaster.max_lag == 3
    assert forecaster.window_size == 3 + 2
    assert forecaster.differentiation_max == 2
    assert forecaster.differentiator['l1'].window_size == 3 + 2
    assert forecaster.differentiator['l2'].window_size == 3 + 2
    assert forecaster.differentiator['l3'] is None
    assert forecaster.differentiator['_unknown_level'].window_size == 3 + 2
    
    forecaster.set_lags(lags=5)

    np.testing.assert_array_almost_equal(forecaster.lags, np.array([1, 2, 3, 4, 5]))
    assert forecaster.lags_names == ['lag_1', 'lag_2', 'lag_3', 'lag_4', 'lag_5']
    assert forecaster.max_lag == 5
    assert forecaster.window_size == 5 + 2
    assert forecaster.differentiation_max == 2
    assert forecaster.differentiator['l1'].window_size == 5 + 2
    assert forecaster.differentiator['l2'].window_size == 5 + 2
    assert forecaster.differentiator['l3'] is None
    assert forecaster.differentiator['_unknown_level'].window_size == 5 + 2


@pytest.mark.parametrize("lags", 
                         [None, []],
                         ids = lambda lags: f'lags: {lags}')
def test_set_lags_to_None(lags):
    """
    Test how lags and max_lag attributes change when lags is set to None.
    """
    rolling = RollingFeatures(stats='mean', window_sizes=3)
    forecaster = ForecasterRecursiveMultiSeries(
                     estimator       = LinearRegression(),
                     lags            = 5,
                     window_features = rolling
                 )
    
    forecaster.set_lags(lags=lags)

    assert forecaster.lags is None
    assert forecaster.lags_names is None
    assert forecaster.max_lag is None
    assert forecaster.max_size_window_features == 3
    assert forecaster.window_size == 3


def test_set_lags_resets_is_fitted_and_predictions_after_refit():
    """
    Test that `set_lags` leaves a fitted forecaster as not fitted, so `predict`
    raises a NotFittedError instead of applying the coefficients of the old lags
    (the number of predictors does not change). A call that raises an error keeps
    the forecaster fitted. After fitting again, the predictions are equal to
    those of a forecaster created with the new lags.
    """
    forecaster = ForecasterRecursiveMultiSeries(LinearRegression(), lags=[1, 2, 7])
    forecaster.fit(series=series_wide_range)

    err_msg = re.escape(
        "At least one of the arguments `lags` or `window_features` "
        "must be different from None. This is required to create the "
        "predictors used in training the forecaster."
    )
    with pytest.raises(ValueError, match = err_msg):
        forecaster.set_lags(lags=None)
    assert forecaster.is_fitted

    forecaster.set_lags(lags=[1, 2, 3])
    assert not forecaster.is_fitted
    err_msg = re.escape(
        "This Forecaster instance is not fitted yet. Call `fit` with "
        "appropriate arguments before using predict."
    )
    with pytest.raises(NotFittedError, match = err_msg):
        forecaster.predict(steps=3)

    forecaster.fit(series=series_wide_range)
    results = forecaster.predict(steps=3)

    # Expected values: ForecasterRecursiveMultiSeries(
    # LinearRegression(), lags=[1, 2, 3])
    expected = pd.DataFrame(
                   data = {
                       'level': ['1', '2', '1', '2', '1', '2'],
                       'pred': np.array([0.4868126323074294, 0.5024650068615650,
                                         0.5038157647694669, 0.5174295272142598,
                                         0.5018148258854199, 0.5099601037013929])
                   },
                   index = pd.Index([50, 50, 51, 51, 52, 52])
               )

    pd.testing.assert_frame_equal(results, expected)
