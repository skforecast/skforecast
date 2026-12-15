# Unit test set_lags ForecasterRecursiveClassifier
# ==============================================================================
import re
import pytest
import numpy as np
import pandas as pd
from sklearn.exceptions import NotFittedError
from sklearn.linear_model import LogisticRegression 
from skforecast.preprocessing import RollingFeaturesClassification
from skforecast.recursive import ForecasterRecursiveClassifier

# Fixtures
from .fixtures_forecaster_recursive_classifier import y


def test_set_lags_ValueError_when_lags_set_to_None_and_window_features_is_None():
    """
    Test ValueError is raised when lags is set to None and window_features is None.
    """
    forecaster = ForecasterRecursiveClassifier(
        LogisticRegression(), lags=3, window_features=None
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
    forecaster = ForecasterRecursiveClassifier(LogisticRegression(), lags=5)
    forecaster.set_lags(lags=lags)

    np.testing.assert_array_almost_equal(forecaster.lags, np.array([1, 2, 3]))
    assert forecaster.lags_names == ['lag_1', 'lag_2', 'lag_3']
    assert forecaster.max_lag == 3
    assert forecaster.window_size == 3


def test_set_lags_when_window_features():
    """
    Test how `window_size` is also updated when the forecaster includes
    window_features.
    """
    rolling = RollingFeaturesClassification(stats='mode', window_sizes=6)
    forecaster = ForecasterRecursiveClassifier(
                     estimator       = LogisticRegression(),
                     lags            = 9,
                     window_features = rolling
                 )
    
    forecaster.set_lags(lags=5)

    np.testing.assert_array_almost_equal(forecaster.lags, np.array([1, 2, 3, 4, 5]))
    assert forecaster.lags_names == ['lag_1', 'lag_2', 'lag_3', 'lag_4', 'lag_5']
    assert forecaster.max_lag == 5
    assert forecaster.max_size_window_features == 6
    assert forecaster.window_size == 6


@pytest.mark.parametrize("lags", 
                         [None, []],
                         ids = lambda lags: f'lags: {lags}')
def test_set_lags_to_None(lags):
    """
    Test how lags and max_lag attributes change when lags is set to None.
    """
    rolling = RollingFeaturesClassification(stats='mode', window_sizes=3)
    forecaster = ForecasterRecursiveClassifier(
                     estimator       = LogisticRegression(),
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
    forecaster = ForecasterRecursiveClassifier(LogisticRegression(), lags=[1, 2, 7])
    forecaster.fit(y=y)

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
        forecaster.predict_proba(steps=3)

    forecaster.fit(y=y)
    results = forecaster.predict_proba(steps=3)

    # Expected values: ForecasterRecursiveClassifier(
    # LogisticRegression(), lags=[1, 2, 3])
    expected = pd.DataFrame(
                   data    = np.array([[0.2955067354363604, 0.5250702814802938, 0.1794229830833458],
                                       [0.1770318337621398, 0.4170032364567469, 0.4059649297811132],
                                       [0.2279967092704247, 0.4870725876083226, 0.2849307031212527]]),
                   columns = ['1_proba', '2_proba', '3_proba'],
                   index   = pd.RangeIndex(start=50, stop=53, step=1)
               )

    pd.testing.assert_frame_equal(results, expected)
