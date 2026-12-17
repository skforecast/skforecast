# Unit test set_window_features ForecasterRecursiveClassifier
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


def test_set_window_features_ValueError_when_window_features_set_to_None_and_lags_is_None():
    """
    Test ValueError is raised when window_features is set to None and lags is None.
    """
    rolling = RollingFeaturesClassification(stats='mode', window_sizes=6)
    forecaster = ForecasterRecursiveClassifier(
        LogisticRegression(), lags=None, window_features=rolling
    )

    err_msg = re.escape(
        "At least one of the arguments `lags` or `window_features` "
        "must be different from None. This is required to create the "
        "predictors used in training the forecaster."
    )
    with pytest.raises(ValueError, match = err_msg):
        forecaster.set_window_features(window_features=None)


@pytest.mark.parametrize("wf", 
                         [RollingFeaturesClassification(stats='mode', window_sizes=6),
                          [RollingFeaturesClassification(stats='mode', window_sizes=6)]],
                         ids = lambda wf: f'window_features: {type(wf)}')
def test_set_window_features_with_different_inputs(wf):
    """
    Test how attributes change with window_features argument.
    """
    forecaster = ForecasterRecursiveClassifier(LogisticRegression(), lags=5)
    forecaster.set_window_features(window_features=wf)

    assert forecaster.lags_names == ['lag_1', 'lag_2', 'lag_3', 'lag_4', 'lag_5']
    assert forecaster.max_lag == 5
    assert forecaster.max_size_window_features == 6
    assert forecaster.window_features_names == ['roll_mode_6']
    assert forecaster.window_features_class_names == ['RollingFeaturesClassification']
    assert forecaster.window_size == 6


def test_set_window_features_when_lags():
    """
    Test how `window_size` is also updated when the forecaster includes
    lags.
    """
    rolling = RollingFeaturesClassification(stats='mode', window_sizes=10)
    forecaster = ForecasterRecursiveClassifier(
                     estimator       = LogisticRegression(),
                     lags            = 9,
                     window_features = rolling
                 )
    
    rolling = RollingFeaturesClassification(stats='entropy', window_sizes=5)
    forecaster.set_window_features(window_features=rolling)

    assert forecaster.lags_names == ['lag_1', 'lag_2', 'lag_3', 'lag_4', 'lag_5',
                                     'lag_6', 'lag_7', 'lag_8', 'lag_9']
    assert forecaster.max_lag == 9
    assert forecaster.max_size_window_features == 5
    assert forecaster.window_features_names == ['roll_entropy_5']
    assert forecaster.window_features_class_names == ['RollingFeaturesClassification']
    assert forecaster.window_size == 9


def test_set_window_features_to_None():
    """
    Test how attributes change when window_features is set to None.
    """
    rolling = RollingFeaturesClassification(stats='mode', window_sizes=6)
    forecaster = ForecasterRecursiveClassifier(
                     estimator       = LogisticRegression(),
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
    forecaster = ForecasterRecursiveClassifier(
                     LogisticRegression(), lags=None,
                     window_features=RollingFeaturesClassification(
                         stats='proportion', window_sizes=4
                     )
                 )
    forecaster.fit(y=y)

    err_msg = re.escape(
        "At least one of the arguments `lags` or `window_features` "
        "must be different from None. This is required to create the "
        "predictors used in training the forecaster."
    )
    with pytest.raises(ValueError, match = err_msg):
        forecaster.set_window_features(window_features=None)
    assert forecaster.is_fitted

    forecaster.set_window_features(
        window_features=RollingFeaturesClassification(stats='entropy', window_sizes=4)
    )
    assert not forecaster.is_fitted
    err_msg = re.escape(
        "This Forecaster instance is not fitted yet. Call `fit` with "
        "appropriate arguments before using predict."
    )
    with pytest.raises(NotFittedError, match = err_msg):
        forecaster.predict_proba(steps=3)

    forecaster.fit(y=y)
    results = forecaster.predict_proba(steps=3)

    # Expected values: ForecasterRecursiveClassifier(LogisticRegression(), lags=None,
    # window_features=RollingFeaturesClassification(stats='entropy', window_sizes=4))
    expected = pd.DataFrame(
                   data    = np.array([[0.1824010876843654, 0.4983328144487122, 0.3192660978669224],
                                       [0.1824010876843654, 0.4983328144487122, 0.3192660978669224],
                                       [0.2977951853637880, 0.4138473722731971, 0.2883574423630150]]),
                   columns = ['1_proba', '2_proba', '3_proba'],
                   index   = pd.RangeIndex(start=50, stop=53, step=1)
               )

    pd.testing.assert_frame_equal(results, expected)
