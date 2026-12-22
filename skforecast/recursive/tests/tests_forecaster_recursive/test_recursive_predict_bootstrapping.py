# Unit test _recursive_predict_bootstrapping ForecasterRecursive
# ==============================================================================
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.tree import DecisionTreeRegressor
from lightgbm import LGBMRegressor
from xgboost import XGBRegressor
from skforecast.preprocessing import RollingFeatures, CalendarFeatures
from skforecast.recursive import ForecasterRecursive

# Fixtures
from .fixtures_forecaster_recursive import y
from .fixtures_forecaster_recursive import exog
from .fixtures_forecaster_recursive import exog_predict


# Subclasses with different class names to force the generic `else` prediction
# branch in _recursive_predict_bootstrapping, used as the reference (slow) path.
class _SlowRF(RandomForestRegressor):
    pass


class _SlowDT(DecisionTreeRegressor):
    pass


def test_recursive_predict_bootstrapping_output_with_residuals_zero():
    """
    Test _recursive_predict_bootstrapping output when all residuals are zero.
    """
    forecaster = ForecasterRecursive(LinearRegression(), lags=3)
    forecaster.fit(y=pd.Series(np.arange(50)))

    last_window_values, exog_values, _, _, _, _ = (
        forecaster._create_predict_inputs(steps=5)
    )
    # Create 2D array with sampled residuals: (steps, n_boot)
    n_boot = 1
    sampled_residuals = np.zeros((5, n_boot))
    predictions = forecaster._recursive_predict_bootstrapping(
                      steps                = 5,
                      last_window_values   = last_window_values,
                      exog_values          = exog_values,
                      sampled_residuals    = sampled_residuals,
                      use_binned_residuals = False,
                      n_boot               = n_boot
                  )
    
    expected = np.array([50., 51., 52., 53., 54.])

    np.testing.assert_array_almost_equal(predictions.ravel(), expected)


def test_recursive_predict_bootstrapping_output_with_residuals_last_step():
    """
    Test _recursive_predict_bootstrapping output when all residuals are zero 
    except the last step.
    """
    forecaster = ForecasterRecursive(LinearRegression(), lags=3)
    forecaster.fit(y=pd.Series(np.arange(50)))

    last_window_values, exog_values, _, _, _, _ = (
        forecaster._create_predict_inputs(steps=5)
    )
    # Create 2D array with sampled residuals: (steps, n_boot)
    n_boot = 1
    sampled_residuals = np.array([[0], [0], [0], [0], [100]])
    predictions = forecaster._recursive_predict_bootstrapping(
                      steps                = 5,
                      last_window_values   = last_window_values,
                      exog_values          = exog_values,
                      sampled_residuals    = sampled_residuals,
                      use_binned_residuals = False,
                      n_boot               = n_boot
                  )
    
    expected = np.array([50., 51., 52., 53., 154.])
    
    np.testing.assert_array_almost_equal(predictions.ravel(), expected)


def test_recursive_predict_bootstrapping_output_with_residuals():
    """
    Test _recursive_predict_bootstrapping output with residuals.
    """
    forecaster = ForecasterRecursive(LinearRegression(), lags=3)
    forecaster.fit(y=pd.Series(np.arange(50)))

    last_window_values, exog_values, _, _, _, _ = (
        forecaster._create_predict_inputs(steps=5)
    )
    # Create 2D array with sampled residuals: (steps, n_boot)
    n_boot = 1
    sampled_residuals = np.array([[10], [20], [30], [40], [50]])
    predictions = forecaster._recursive_predict_bootstrapping(
                      steps                = 5,
                      last_window_values   = last_window_values,
                      exog_values          = exog_values,
                      sampled_residuals    = sampled_residuals,
                      use_binned_residuals = False,
                      n_boot               = n_boot
                  )
    
    expected = np.array([60., 74.333333, 93.111111, 117.814815, 147.08642])
    
    np.testing.assert_array_almost_equal(predictions.ravel(), expected)


def test_recursive_predict_bootstrapping_output_with_binned_residuals():
    """
    Test _recursive_predict_bootstrapping output with binned residuals.
    """
    rng = np.random.default_rng(12345)
    steps = 10
    n_boot = 1
    forecaster = ForecasterRecursive(LGBMRegressor(verbose=-1), lags=3)
    forecaster.fit(y=y, exog=exog, store_in_sample_residuals=True)
    last_window_values, exog_values, _, _, _, _ = (
        forecaster._create_predict_inputs(steps=steps, exog=exog_predict)
    )

    # Create 3D array with sampled residuals: (n_bins, steps, n_boot)
    n_bins = len(forecaster.in_sample_residuals_by_bin_)
    sampled_residuals = np.stack(
        [
            forecaster.in_sample_residuals_by_bin_[k][
                rng.integers(
                    low=0,
                    high=len(forecaster.in_sample_residuals_by_bin_[k]),
                    size=(steps, n_boot),
                )
            ]
            for k in range(n_bins)
        ],
        axis=0,
    )

    predictions = forecaster._recursive_predict_bootstrapping(
                      steps                = steps,
                      last_window_values   = last_window_values,
                      exog_values          = exog_values,
                      sampled_residuals    = sampled_residuals,
                      use_binned_residuals = True,
                      n_boot               = n_boot
                  )

    expected = np.array(
        [
            0.722443,
            0.849432,
            0.611024,
            0.893993,
            0.612895,
            0.223093,
            0.642686,
            0.68483,
            0.321592,
            0.499459,
        ]
    )

    np.testing.assert_array_almost_equal(predictions.ravel(), expected)


def test_recursive_predict_bootstrapping_output_with_binned_residuals_XGBRegressor():
    """
    Test _recursive_predict_bootstrapping output with binned residuals.
    """
    rng = np.random.default_rng(12345)
    steps = 10
    n_boot = 3
    forecaster = ForecasterRecursive(
        XGBRegressor(n_estimators=10, max_depth=2, random_state=123, verbosity=0),
        lags=3
    )
    forecaster.fit(y=y, exog=exog, store_in_sample_residuals=True)
    last_window_values, exog_values, _, _, _, _ = (
        forecaster._create_predict_inputs(steps=steps, exog=exog_predict)
    )

    # Create 3D array with sampled residuals: (n_bins, steps, n_boot)
    n_bins = len(forecaster.in_sample_residuals_by_bin_)
    sampled_residuals = np.stack(
        [
            forecaster.in_sample_residuals_by_bin_[k][
                rng.integers(
                    low=0,
                    high=len(forecaster.in_sample_residuals_by_bin_[k]),
                    size=(steps, n_boot),
                )
            ]
            for k in range(n_bins)
        ],
        axis=0,
    )

    predictions = forecaster._recursive_predict_bootstrapping(
                      steps                = steps,
                      last_window_values   = last_window_values,
                      exog_values          = exog_values,
                      sampled_residuals    = sampled_residuals,
                      use_binned_residuals = True,
                      n_boot               = n_boot
                  )

    expected = np.array(
        [0.66978341, 0.55520248, 0.66978341, 0.84943181, 0.84943181,
         0.48093191, 0.7244553, 0.7244553, 0.64109832, 0.53204411,
         0.53204411, 0.71968549, 0.96983099, 0.54515606, 0.71968549,
         0.6256327, 0.56592965, 0.56592965, 0.71968549, 0.71968549,
         0.61289454, 0.18080658, 0.09296149, 0.52879775, 0.61211884,
         0.42444551, 0.6465078, 0.43086275, 0.97138166, 0.71968549]
    )

    np.testing.assert_array_almost_equal(predictions.ravel(), expected)


def test_recursive_predict_bootstrapping_output_with_multiple_boots():
    """
    Test _recursive_predict_bootstrapping output with multiple bootstrap iterations.
    Check actual predicted values using LinearRegression for reproducibility.
    """
    forecaster = ForecasterRecursive(LinearRegression(), lags=3)
    forecaster.fit(y=pd.Series(np.arange(50)))

    last_window_values, exog_values, _, _, _, _ = (
        forecaster._create_predict_inputs(steps=5)
    )
    n_boot = 3
    rng = np.random.default_rng(123)
    sampled_residuals = rng.normal(loc=0, scale=5, size=(5, n_boot))
    
    predictions = forecaster._recursive_predict_bootstrapping(
                      steps                = 5,
                      last_window_values   = last_window_values,
                      exog_values          = exog_values,
                      sampled_residuals    = sampled_residuals,
                      use_binned_residuals = False,
                      n_boot               = n_boot
                  )
    
    expected = np.array([
        [45.05439325, 48.16106674, 56.43962631],
        [50.32133651, 54.98817675, 56.03206106],
        [46.94292502, 55.4261756,  54.24091853],
        [47.82760601, 55.34430962, 49.9412166],
        [56.32478637, 53.89743895, 60.40607916]
    ])
    
    assert predictions.shape == (5, n_boot)
    np.testing.assert_array_almost_equal(predictions, expected)


def test_recursive_predict_bootstrapping_output_with_window_features():
    """
    Test _recursive_predict_bootstrapping output with window features.
    Check actual predicted values using LinearRegression for reproducibility.
    """
    from skforecast.preprocessing import RollingFeatures
    
    rolling = RollingFeatures(
        stats=['mean', 'std'],
        window_sizes=[3, 3]
    )
    
    forecaster = ForecasterRecursive(
        estimator=LinearRegression(),
        lags=3,
        window_features=rolling
    )
    forecaster.fit(y=pd.Series(np.arange(50)))

    last_window_values, exog_values, _, _, _, _ = (
        forecaster._create_predict_inputs(steps=5)
    )
    n_boot = 2
    rng = np.random.default_rng(456)
    sampled_residuals = rng.normal(loc=0, scale=3, size=(5, n_boot))
    
    predictions = forecaster._recursive_predict_bootstrapping(
                      steps                = 5,
                      last_window_values   = last_window_values,
                      exog_values          = exog_values,
                      sampled_residuals    = sampled_residuals,
                      use_binned_residuals = False,
                      n_boot               = n_boot
                  )
    
    expected = np.array([
        [52.68811986, 43.62815438],
        [56.81665138, 48.77012927],
        [47.02662812, 48.56256546],
        [52.18480309, 47.74284148],
        [53.1320252,  56.1935267]
    ])
    
    assert predictions.shape == (5, n_boot)
    np.testing.assert_array_almost_equal(predictions, expected)


def test_recursive_predict_bootstrapping_output_with_different_lags():
    """
    Test _recursive_predict_bootstrapping output with different lag configurations.
    Check actual predicted values using LinearRegression for reproducibility.
    """
    forecaster = ForecasterRecursive(LinearRegression(), lags=5)
    forecaster.fit(y=pd.Series(np.arange(50)))

    last_window_values, exog_values, _, _, _, _ = (
        forecaster._create_predict_inputs(steps=3)
    )
    n_boot = 2
    rng = np.random.default_rng(789)
    sampled_residuals = rng.normal(loc=0, scale=2, size=(3, n_boot))
    
    predictions = forecaster._recursive_predict_bootstrapping(
                      steps                = 3,
                      last_window_values   = last_window_values,
                      exog_values          = exog_values,
                      sampled_residuals    = sampled_residuals,
                      use_binned_residuals = False,
                      n_boot               = n_boot
                  )
    
    expected = np.array([
        [51.32042224, 46.46825658],
        [51.10328569, 51.14123342],
        [52.20587016, 55.04185412]
    ])
    
    assert predictions.shape == (3, n_boot)
    np.testing.assert_array_almost_equal(predictions, expected)


def test_recursive_predict_bootstrapping_output_with_exog():
    """
    Test _recursive_predict_bootstrapping output with exogenous variables.
    Check actual predicted values using LinearRegression for reproducibility.
    """
    exog_data = pd.Series(np.arange(100, 150), index=range(50), name='exog_1')
    exog_pred = pd.Series(np.arange(150, 157), index=range(50, 57), name='exog_1')
    
    forecaster = ForecasterRecursive(LinearRegression(), lags=3)
    forecaster.fit(y=pd.Series(np.arange(50)), exog=exog_data)

    last_window_values, exog_values, _, _, _, _ = (
        forecaster._create_predict_inputs(steps=7, exog=exog_pred)
    )
    n_boot = 3
    rng = np.random.default_rng(321)
    sampled_residuals = rng.normal(loc=0, scale=4, size=(7, n_boot))
    
    predictions = forecaster._recursive_predict_bootstrapping(
                      steps                = 7,
                      last_window_values   = last_window_values,
                      exog_values          = exog_values,
                      sampled_residuals    = sampled_residuals,
                      use_binned_residuals = False,
                      n_boot               = n_boot
                  )
    
    expected = np.array([
        [47.32443518, 51.6873766,  44.16660538],
        [44.37393249, 49.71736736, 49.01239056],
        [51.47513879, 48.59828704, 56.7180888],
        [47.05777305, 54.90394171, 51.95209034],
        [49.91496586, 54.53672891, 54.85925442],
        [53.79830813, 56.11653652, 54.09907472],
        [52.54511391, 55.52356279, 62.4301072]
    ])
    
    assert predictions.shape == (7, n_boot)
    np.testing.assert_array_almost_equal(predictions, expected)


def test_recursive_predict_bootstrapping_values_consistency():
    """
    Test _recursive_predict_bootstrapping output consistency: verify that with 
    identical residuals across boots, all bootstrap predictions are the same.
    Check actual predicted values using LinearRegression for reproducibility.
    """
    forecaster = ForecasterRecursive(LinearRegression(), lags=3)
    forecaster.fit(y=pd.Series(np.arange(50)))

    last_window_values, exog_values, _, _, _, _ = (
        forecaster._create_predict_inputs(steps=4)
    )
    n_boot = 4
    residuals_single = np.array([5.0, 10.0, -3.0, 8.0])
    sampled_residuals = np.tile(residuals_single[:, np.newaxis], (1, n_boot))
    
    predictions = forecaster._recursive_predict_bootstrapping(
                      steps                = 4,
                      last_window_values   = last_window_values,
                      exog_values          = exog_values,
                      sampled_residuals    = sampled_residuals,
                      use_binned_residuals = False,
                      n_boot               = n_boot
                  )
    
    expected_single_boot = np.array([55., 62.66666667, 54.55555556, 67.40740741])
    
    assert predictions.shape == (4, n_boot)
    for boot in range(n_boot):
        np.testing.assert_array_almost_equal(predictions[:, boot], expected_single_boot)


def test_recursive_predict_bootstrapping_fast_path_RandomForestRegressor_matches_generic_path():
    """
    Test that the fast prediction path for RandomForestRegressor in
    _recursive_predict_bootstrapping produces the same results as the generic
    sklearn predict path (forced via a subclass that bypasses the fast-path
    branch).
    """
    n_boot = 10
    forecaster_fast = ForecasterRecursive(
        RandomForestRegressor(n_estimators=10, random_state=123), lags=3
    )
    forecaster_fast.fit(y=y)

    forecaster_slow = ForecasterRecursive(
        _SlowRF(n_estimators=10, random_state=123), lags=3
    )
    forecaster_slow.fit(y=y)

    last_window_values_fast, exog_values_fast, _, _, _, _ = (
        forecaster_fast._create_predict_inputs(steps=10)
    )
    last_window_values_slow, exog_values_slow, _, _, _, _ = (
        forecaster_slow._create_predict_inputs(steps=10)
    )
    sampled_residuals = np.zeros((10, n_boot))

    predictions_fast = forecaster_fast._recursive_predict_bootstrapping(
                           steps                = 10,
                           last_window_values   = last_window_values_fast,
                           exog_values          = exog_values_fast,
                           sampled_residuals    = sampled_residuals,
                           use_binned_residuals = False,
                           n_boot               = n_boot
                       )
    predictions_slow = forecaster_slow._recursive_predict_bootstrapping(
                           steps                = 10,
                           last_window_values   = last_window_values_slow,
                           exog_values          = exog_values_slow,
                           sampled_residuals    = sampled_residuals,
                           use_binned_residuals = False,
                           n_boot               = n_boot
                       )

    np.testing.assert_array_almost_equal(predictions_fast, predictions_slow)


def test_recursive_predict_bootstrapping_fast_path_RandomForestRegressor_with_exog_and_window_features():
    """
    Test that the fast prediction path for RandomForestRegressor in
    _recursive_predict_bootstrapping matches the generic sklearn path when exog
    and window features are used.
    """
    n_boot = 10
    rolling = RollingFeatures(stats=['mean', 'std'], window_sizes=4)

    forecaster_fast = ForecasterRecursive(
        RandomForestRegressor(n_estimators=10, random_state=123),
        lags=3,
        window_features=rolling
    )
    forecaster_fast.fit(y=y, exog=exog)

    forecaster_slow = ForecasterRecursive(
        _SlowRF(n_estimators=10, random_state=123),
        lags=3,
        window_features=rolling
    )
    forecaster_slow.fit(y=y, exog=exog)

    last_window_values_fast, exog_values_fast, _, _, _, _ = (
        forecaster_fast._create_predict_inputs(steps=10, exog=exog_predict)
    )
    last_window_values_slow, exog_values_slow, _, _, _, _ = (
        forecaster_slow._create_predict_inputs(steps=10, exog=exog_predict)
    )
    sampled_residuals = np.zeros((10, n_boot))

    predictions_fast = forecaster_fast._recursive_predict_bootstrapping(
                           steps                = 10,
                           last_window_values   = last_window_values_fast,
                           exog_values          = exog_values_fast,
                           sampled_residuals    = sampled_residuals,
                           use_binned_residuals = False,
                           n_boot               = n_boot
                       )
    predictions_slow = forecaster_slow._recursive_predict_bootstrapping(
                           steps                = 10,
                           last_window_values   = last_window_values_slow,
                           exog_values          = exog_values_slow,
                           sampled_residuals    = sampled_residuals,
                           use_binned_residuals = False,
                           n_boot               = n_boot
                       )

    np.testing.assert_array_almost_equal(predictions_fast, predictions_slow)


def test_recursive_predict_bootstrapping_fast_path_DecisionTreeRegressor_matches_generic_path():
    """
    Test that the fast prediction path for DecisionTreeRegressor in
    _recursive_predict_bootstrapping produces the same results as the generic
    sklearn predict path (forced via a subclass that bypasses the fast-path
    branch).
    """
    n_boot = 10
    forecaster_fast = ForecasterRecursive(
        DecisionTreeRegressor(random_state=123), lags=3
    )
    forecaster_fast.fit(y=y)

    forecaster_slow = ForecasterRecursive(
        _SlowDT(random_state=123), lags=3
    )
    forecaster_slow.fit(y=y)

    last_window_values_fast, exog_values_fast, _, _, _, _ = (
        forecaster_fast._create_predict_inputs(steps=10)
    )
    last_window_values_slow, exog_values_slow, _, _, _, _ = (
        forecaster_slow._create_predict_inputs(steps=10)
    )
    sampled_residuals = np.zeros((10, n_boot))

    predictions_fast = forecaster_fast._recursive_predict_bootstrapping(
                           steps                = 10,
                           last_window_values   = last_window_values_fast,
                           exog_values          = exog_values_fast,
                           sampled_residuals    = sampled_residuals,
                           use_binned_residuals = False,
                           n_boot               = n_boot
                       )
    predictions_slow = forecaster_slow._recursive_predict_bootstrapping(
                           steps                = 10,
                           last_window_values   = last_window_values_slow,
                           exog_values          = exog_values_slow,
                           sampled_residuals    = sampled_residuals,
                           use_binned_residuals = False,
                           n_boot               = n_boot
                       )

    np.testing.assert_array_almost_equal(predictions_fast, predictions_slow)


def test_recursive_predict_bootstrapping_fast_path_DecisionTreeRegressor_with_exog_and_window_features():
    """
    Test that the fast prediction path for DecisionTreeRegressor in
    _recursive_predict_bootstrapping matches the generic sklearn path when exog
    and window features are used.
    """
    n_boot = 10
    rolling = RollingFeatures(stats=['mean', 'std'], window_sizes=4)

    forecaster_fast = ForecasterRecursive(
        DecisionTreeRegressor(random_state=123),
        lags=3,
        window_features=rolling
    )
    forecaster_fast.fit(y=y, exog=exog)

    forecaster_slow = ForecasterRecursive(
        _SlowDT(random_state=123),
        lags=3,
        window_features=rolling
    )
    forecaster_slow.fit(y=y, exog=exog)

    last_window_values_fast, exog_values_fast, _, _, _, _ = (
        forecaster_fast._create_predict_inputs(steps=10, exog=exog_predict)
    )
    last_window_values_slow, exog_values_slow, _, _, _, _ = (
        forecaster_slow._create_predict_inputs(steps=10, exog=exog_predict)
    )
    sampled_residuals = np.zeros((10, n_boot))

    predictions_fast = forecaster_fast._recursive_predict_bootstrapping(
                           steps                = 10,
                           last_window_values   = last_window_values_fast,
                           exog_values          = exog_values_fast,
                           sampled_residuals    = sampled_residuals,
                           use_binned_residuals = False,
                           n_boot               = n_boot
                       )
    predictions_slow = forecaster_slow._recursive_predict_bootstrapping(
                           steps                = 10,
                           last_window_values   = last_window_values_slow,
                           exog_values          = exog_values_slow,
                           sampled_residuals    = sampled_residuals,
                           use_binned_residuals = False,
                           n_boot               = n_boot
                       )

    np.testing.assert_array_almost_equal(predictions_fast, predictions_slow)


def test_recursive_predict_bootstrapping_fast_path_RandomForestRegressor_with_binned_residuals():
    """
    Test that the fast prediction path for RandomForestRegressor in
    _recursive_predict_bootstrapping produces the same results as the generic
    sklearn predict path when use_binned_residuals=True.
    """
    rng = np.random.default_rng(12345)
    steps = 10
    n_boot = 5

    y_datetime = y.copy()
    y_datetime.index = pd.date_range(start='2020-01-01', periods=len(y), freq='D')
    exog_datetime = exog.copy()
    exog_datetime.index = y_datetime.index
    exog_predict_datetime = exog_predict.copy()
    exog_predict_datetime.index = pd.date_range(
        start=y_datetime.index[-1] + pd.Timedelta(days=1), periods=len(exog_predict), freq='D'
    )

    exog_calendar = exog_datetime.to_frame()
    exog_calendar['day_of_month'] = exog_calendar.index.day
    exog_predict_calendar = exog_predict_datetime.to_frame()
    exog_predict_calendar['day_of_month'] = exog_predict_calendar.index.day

    calendar = CalendarFeatures(features=['day_of_month'], encoding=None)
    forecaster_fast = ForecasterRecursive(
        RandomForestRegressor(n_estimators=10, random_state=123), 
        lags=3,
        calendar_features=calendar
    )
    forecaster_fast.fit(y=y_datetime, exog=exog_datetime, store_in_sample_residuals=True)

    forecaster_slow = ForecasterRecursive(
        _SlowRF(n_estimators=10, random_state=123), lags=3
    )
    forecaster_slow.fit(y=y_datetime, exog=exog_calendar, store_in_sample_residuals=True)

    last_window_values_fast, exog_values_fast, calendar_values_fast, _, _, _ = (
        forecaster_fast._create_predict_inputs(steps=steps, exog=exog_predict_datetime)
    )
    last_window_values_slow, exog_values_slow, calendar_values_slow, _, _, _ = (
        forecaster_slow._create_predict_inputs(steps=steps, exog=exog_predict_calendar)
    )

    # Create 3D array with sampled residuals: (n_bins, steps, n_boot)
    n_bins = len(forecaster_fast.in_sample_residuals_by_bin_)
    sampled_residuals = np.stack(
        [
            forecaster_fast.in_sample_residuals_by_bin_[k][
                rng.integers(
                    low=0,
                    high=len(forecaster_fast.in_sample_residuals_by_bin_[k]),
                    size=(steps, n_boot),
                )
            ]
            for k in range(n_bins)
        ],
        axis=0,
    )

    predictions_fast = forecaster_fast._recursive_predict_bootstrapping(
                           steps                = steps,
                           last_window_values   = last_window_values_fast,
                           exog_values          = exog_values_fast,
                           calendar_values      = calendar_values_fast,
                           sampled_residuals    = sampled_residuals,
                           use_binned_residuals = True,
                           n_boot               = n_boot
                       )
    predictions_slow = forecaster_slow._recursive_predict_bootstrapping(
                           steps                = steps,
                           last_window_values   = last_window_values_slow,
                           exog_values          = exog_values_slow,
                           calendar_values      = calendar_values_slow,
                           sampled_residuals    = sampled_residuals,
                           use_binned_residuals = True,
                           n_boot               = n_boot
                       )

    np.testing.assert_array_almost_equal(predictions_fast, predictions_slow)


def test_recursive_predict_bootstrapping_fast_path_DecisionTreeRegressor_with_binned_residuals():
    """
    Test that the fast prediction path for DecisionTreeRegressor in
    _recursive_predict_bootstrapping produces the same results as the generic
    sklearn predict path when use_binned_residuals=True.
    """
    rng = np.random.default_rng(12345)
    steps = 10
    n_boot = 5

    forecaster_fast = ForecasterRecursive(
        DecisionTreeRegressor(random_state=123), lags=3
    )
    forecaster_fast.fit(y=y, exog=exog, store_in_sample_residuals=True)

    forecaster_slow = ForecasterRecursive(
        _SlowDT(random_state=123), lags=3
    )
    forecaster_slow.fit(y=y, exog=exog, store_in_sample_residuals=True)

    last_window_values_fast, exog_values_fast, _, _, _, _ = (
        forecaster_fast._create_predict_inputs(steps=steps, exog=exog_predict)
    )
    last_window_values_slow, exog_values_slow, _, _, _, _ = (
        forecaster_slow._create_predict_inputs(steps=steps, exog=exog_predict)
    )

    # Create 3D array with sampled residuals: (n_bins, steps, n_boot)
    n_bins = len(forecaster_fast.in_sample_residuals_by_bin_)
    sampled_residuals = np.stack(
        [
            forecaster_fast.in_sample_residuals_by_bin_[k][
                rng.integers(
                    low=0,
                    high=len(forecaster_fast.in_sample_residuals_by_bin_[k]),
                    size=(steps, n_boot),
                )
            ]
            for k in range(n_bins)
        ],
        axis=0,
    )

    predictions_fast = forecaster_fast._recursive_predict_bootstrapping(
                           steps                = steps,
                           last_window_values   = last_window_values_fast,
                           exog_values          = exog_values_fast,
                           sampled_residuals    = sampled_residuals,
                           use_binned_residuals = True,
                           n_boot               = n_boot
                       )
    predictions_slow = forecaster_slow._recursive_predict_bootstrapping(
                           steps                = steps,
                           last_window_values   = last_window_values_slow,
                           exog_values          = exog_values_slow,
                           sampled_residuals    = sampled_residuals,
                           use_binned_residuals = True,
                           n_boot               = n_boot
                       )

    np.testing.assert_array_almost_equal(predictions_fast, predictions_slow)


class _LastMinusFirstNoSlice:
    """
    Custom window feature whose `transform` uses the first row of its input
    without slicing it to `window_sizes`. It records the number of rows that
    `transform` receives.
    """

    def __init__(self, window_sizes):
        self.window_sizes = window_sizes
        self.features_names = [f'last_minus_first_{window_sizes}']
        self.n_rows_transform = []

    def transform_batch(self, y):
        out = y.shift(1) - y.shift(self.window_sizes)
        return out.iloc[self.window_sizes:].to_frame(name=self.features_names[0])

    def transform(self, X):
        self.n_rows_transform.append(X.shape[0])
        if X.ndim == 1:
            return np.array([X[-1] - X[0]])
        return (X[-1, :] - X[0, :]).reshape(-1, 1)


def test_recursive_predict_bootstrapping_custom_window_features_window_size_rows_and_residuals_zero_equal_predict():
    """
    Test that `transform` of a custom window feature receives `window_size`
    rows in every step, and that _recursive_predict_bootstrapping with all
    residuals equal to zero returns the same values as `predict` when the
    window feature does not slice its input.
    """
    steps = 10
    n_boot = 4
    wf = _LastMinusFirstNoSlice(window_sizes=6)
    forecaster = ForecasterRecursive(
        estimator=LinearRegression(), lags=3, window_features=wf
    )
    forecaster.fit(y=y)
    expected = forecaster.predict(steps=steps).to_numpy()

    last_window_values, exog_values, _, _, _, _ = (
        forecaster._create_predict_inputs(steps=steps)
    )
    wf.n_rows_transform = []
    predictions = forecaster._recursive_predict_bootstrapping(
                      steps                = steps,
                      last_window_values   = last_window_values,
                      exog_values          = exog_values,
                      sampled_residuals    = np.zeros((steps, n_boot)),
                      use_binned_residuals = False,
                      n_boot               = n_boot
                  )

    assert forecaster.window_size == 6
    assert wf.n_rows_transform == [forecaster.window_size] * steps
    assert predictions.shape == (steps, n_boot)
    np.testing.assert_array_almost_equal(
        predictions, np.tile(expected[:, np.newaxis], (1, n_boot))
    )
