# Unit test __init__ ForecasterDirectMultiVariate
# ==============================================================================
import re
from unittest.mock import patch
import pytest
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import OrdinalEncoder
from skforecast.preprocessing import RollingFeatures, CalendarFeatures
from skforecast.direct import ForecasterDirectMultiVariate


def test_init_TypeError_when_level_is_not_a_str():
    """
    Test TypeError is raised when level is not a str.
    """
    level = 5
    err_msg = re.escape(f"`level` argument must be a str. Got {type(level)}.")
    with pytest.raises(TypeError, match = err_msg):
        ForecasterDirectMultiVariate(
            estimator=LinearRegression(), level=level, lags=2, steps=3
        )


def test_init_TypeError_when_steps_is_not_int():
    """
    Test TypeError is raised when steps is not an int.
    """
    steps = 'not_valid_type'
    err_msg = re.escape(
        f"`steps` argument must be an int greater than or equal to 1. "
        f"Got {type(steps)}."
    )
    with pytest.raises(TypeError, match = err_msg):
        ForecasterDirectMultiVariate(
            estimator=LinearRegression(), level='l1', lags=2, steps=steps
        )


def test_init_ValueError_when_steps_is_less_than_1():
    """
    Test ValueError is raised when steps is less than 1.
    """
    steps = 0
    err_msg = re.escape(f"`steps` argument must be greater than or equal to 1. Got {steps}.")
    with pytest.raises(ValueError, match = err_msg):
        ForecasterDirectMultiVariate(
            estimator=LinearRegression(), level='l1', lags=2, steps=steps
        )



@pytest.mark.parametrize("steps",
                         [np.int64(3), np.int32(3)],
                         ids = lambda steps: f'steps: {type(steps).__name__}')
def test_init_steps_accepts_numpy_integer(steps):
    """
    Test a numpy integer `steps` gives the same forecaster as a Python int.
    """
    forecaster = ForecasterDirectMultiVariate(
        estimator=LinearRegression(), level='l1', lags=2, steps=steps
    )
    expected = ForecasterDirectMultiVariate(
        estimator=LinearRegression(), level='l1', lags=2, steps=3
    )

    np.testing.assert_array_equal(forecaster.steps, expected.steps)
    assert forecaster.max_step == expected.max_step
    assert isinstance(forecaster.max_step, int)


def test_init_TypeError_when_steps_is_numpy_bool():
    """
    Test TypeError is still raised when steps is a numpy bool.
    """
    steps = np.bool_(True)
    err_msg = re.escape(
        f"`steps` argument must be an int greater than or equal to 1. "
        f"Got {type(steps)}."
    )
    with pytest.raises(TypeError, match = err_msg):
        ForecasterDirectMultiVariate(
            estimator=LinearRegression(), level='l1', lags=2, steps=steps
        )


@pytest.mark.parametrize("lags", 
                         [None, {'l1': None, 'l2': None}, {'l1': [], 'l2': []}], 
                         ids = lambda lags: f'lags: {lags}')
def test_init_ValueError_when_no_lags_or_window_features(lags):
    """
    Test ValueError is raised when no lags or window_features are passed.
    """
    err_msg = re.escape(
        "At least one of the arguments `lags` or `window_features` "
        "must be different from None. This is required to create the "
        "predictors used in training the forecaster."
    )
    with pytest.raises(ValueError, match = err_msg):
        ForecasterDirectMultiVariate(
            estimator       = LinearRegression(),
            level           = 'l1',
            steps           = 3,
            lags            = lags,
            window_features = None
        )


@pytest.mark.parametrize("lags, window_features, expected", 
                         [(5, None, 5), 
                          (None, True, 6),
                          ([], True, 6),
                          (5, True, 6)], 
                         ids = lambda dt: f'lags, window_features, expected: {dt}')
def test_init_window_size_correctly_stored(lags, window_features, expected):
    """
    Test window_size is correctly stored when lags or window_features are passed.
    """
    if window_features:
        window_features = RollingFeatures(
            stats=['ratio_min_max', 'median'], window_sizes=[5, 6]
        )

    forecaster = ForecasterDirectMultiVariate(
                     estimator       = LinearRegression(),
                     level           = 'l1',
                     steps           = 3,
                     lags            = lags,
                     window_features = window_features
                 )
    
    assert forecaster.window_size == expected
    if lags:
        np.testing.assert_array_almost_equal(forecaster.lags, np.array([1, 2, 3, 4, 5]))
        assert forecaster.lags_names == [f'lag_{i}' for i in range(1, lags + 1)]
        assert forecaster.max_lag == lags
    else:
        assert forecaster.lags is None
        assert forecaster.lags_names is None
        assert forecaster.max_lag is None
    if window_features:
        assert forecaster.window_features_names == ['roll_ratio_min_max_5', 'roll_median_6']
        assert forecaster.window_features_class_names == ['RollingFeatures']
    else:
        assert forecaster.window_features_names is None
        assert forecaster.window_features_class_names is None


@pytest.mark.parametrize("include_calendar", 
                         [True, False], 
                         ids = lambda cf: f'include_calendar: {cf}')
def test_init_calendar_features_correctly_stored(include_calendar):
    """
    Test calendar_features is correctly stored when passed.
    """
    if include_calendar:
        calendar_features = CalendarFeatures(features=None)
    else:
        calendar_features = None

    forecaster = ForecasterDirectMultiVariate(
                     estimator         = LinearRegression(),
                     level             = 'l1',
                     steps             = 3,
                     lags              = 5,
                     calendar_features = calendar_features
                 )
    
    if calendar_features:
        assert isinstance(forecaster.calendar_features, CalendarFeatures)
        assert forecaster.calendar_features_names == [
            "year", "month", "week", "day_of_week", "day_of_month",
            "day_of_year", "weekend", "hour", "minute", "second", "quarter",
        ]
    else:
        assert forecaster.calendar_features is None
        assert forecaster.calendar_features_names is None


@pytest.mark.parametrize("lags, expected",
    [({'l1': 3, 'l2': 5}, {'l1': np.array([1, 2, 3]), 'l2': np.array([1, 2, 3, 4, 5])}), 
     ({'l1': None, 'l2': 5}, {'l1': None, 'l2': np.array([1, 2, 3, 4, 5])}),
     ({'l1': [], 'l2': 5}, {'l1': None, 'l2': np.array([1, 2, 3, 4, 5])})],
    ids = lambda value: f'lags: {value}')
def test_init_max_lag_stored_when_dict(lags, expected):
    """
    Test lags are correctly stored when passed as a dictionary.
    """

    forecaster = ForecasterDirectMultiVariate(
        estimator=LinearRegression(), level='l1', lags=lags, steps=2
    )
    
    for k in forecaster.lags:
        if forecaster.lags[k] is None:
            assert forecaster.lags[k] is None
            assert forecaster.lags_names[k] is None
        else:
            np.testing.assert_array_almost_equal(forecaster.lags[k], expected[k])
            assert forecaster.lags_names[k] == [f'{k}_lag_{i}' for i in range(1, lags[k] + 1)]
    assert forecaster.max_lag == 5
    assert forecaster.window_size == 5


@pytest.mark.parametrize("lags", 
                         [{'l1': None, 'l2': None}, {'l1': [], 'l2': []}],
                         ids = lambda lags: f'lags: {lags}')
def test_init_when_lags_dict_with_all_None(lags):
    """
    Test lags dict are correctly stored when all values are None.
    """
    window_features = RollingFeatures(
        stats=['ratio_min_max', 'median'], window_sizes=[5, 6]
    )

    forecaster = ForecasterDirectMultiVariate(
                     estimator       = LinearRegression(),
                     level           = 'l1',
                     steps           = 3,
                     lags            = lags,
                     window_features = window_features
                 )
    
    assert forecaster.window_size == 6
    assert forecaster.lags == {'l1': None, 'l2': None}
    assert forecaster.lags_names == {'l1': None, 'l2': None}
    assert forecaster.max_lag is None
    assert forecaster.window_features_names == ['roll_ratio_min_max_5', 'roll_median_6']
    assert forecaster.window_features_class_names == ['RollingFeatures']


@pytest.mark.parametrize("dif", 
                         [0, 0.5, 1.5, 'not_int'], 
                         ids = lambda dif: f'differentiation: {dif}')
def test_init_ValueError_when_differentiation_is_not_int_or_greater_than_0(dif):
    """
    Test ValueError is raised when differentiation is not an int or greater than 0.
    """
    err_msg = re.escape(
        (f"Argument `differentiation` must be an integer equal to or "
         f"greater than 1. Got {dif}.")
    )
    with pytest.raises(ValueError, match = err_msg):
        ForecasterDirectMultiVariate(
            estimator       = LinearRegression(),
            level           = 'l1',
            steps           = 3,
            lags            = 5,
            differentiation = dif
        )


@pytest.mark.parametrize("dif", 
                         [1, 2], 
                         ids = lambda dif: f'differentiation: {dif}')
def test_init_window_size_is_increased_when_differentiation(dif):
    """
    Test window_size is increased when including differentiation.
    """
    forecaster = ForecasterDirectMultiVariate(
                     estimator       = LinearRegression(),
                     level           = 'l1',
                     steps           = 3,
                     lags            = 5,
                     differentiation = dif
                 )
    
    assert forecaster.differentiation == dif
    assert forecaster.differentiation_max == dif
    assert forecaster.window_size == 5 + dif


@pytest.mark.parametrize("n_jobs", 
                         [1.0, 'not_int_auto'], 
                         ids = lambda value: f'n_jobs: {value}')
def test_init_TypeError_when_n_jobs_not_int_or_auto(n_jobs):
    """
    Test TypeError is raised in when n_jobs is not an integer or 'auto'.
    """
    err_msg = re.escape(f"`n_jobs` must be an integer or `'auto'`. Got {type(n_jobs)}.")
    with pytest.raises(TypeError, match = err_msg):
        ForecasterDirectMultiVariate(
            estimator=LinearRegression(), level='l1', steps=2, lags=2, n_jobs=n_jobs
        )


def test_init_ValueError_when_n_jobs_is_0():
    """
    Test ValueError is raised when `n_jobs` is 0, which joblib does not allow.
    """
    err_msg = re.escape("`n_jobs` must be a non-zero integer or 'auto'. Got 0.")
    with pytest.raises(ValueError, match = err_msg):
        ForecasterDirectMultiVariate(
            estimator=LinearRegression(), level='l1', steps=2, lags=2, n_jobs=0
        )


@pytest.mark.parametrize("n_jobs, expected",
                         [(3, 3), (-1, 4), (-2, 3), (-10, 1)],
                         ids = ['3', '-1', '-2', '-10'])
def test_init_n_jobs_correctly_stored(n_jobs, expected):
    """
    Test that an integer `n_jobs` is stored as the number of jobs, with 4 CPUs
    (`joblib.cpu_count` patched): a negative value follows the rule of joblib
    (`-1` all the CPUs, `-2` all but one, at least 1).
    """
    with patch("joblib.cpu_count", return_value=4):
        forecaster = ForecasterDirectMultiVariate(
                         estimator=LinearRegression(), level='l1', steps=2, lags=2, n_jobs=n_jobs
                     )

    assert forecaster.n_jobs == expected


@pytest.mark.parametrize("categorical_features", 
                         [True, 5, 'not_auto'], 
                         ids = lambda cf: f'categorical_features: {cf}')
def test_init_ValueError_when_categorical_features_is_not_auto_list_or_None(categorical_features):
    """
    Test ValueError is raised when categorical_features is not 'auto', list, or None.
    """
    err_msg = re.escape(
        f"Argument `categorical_features` must be `'auto'`, a list of "
        f"column names, or `None`. Got {categorical_features}."
    )
    with pytest.raises(ValueError, match = err_msg):
        ForecasterDirectMultiVariate(
            estimator            = LinearRegression(),
            level                = 'l1',
            steps                = 3,
            lags                 = 5,
            categorical_features = categorical_features
        )


def test_init_ValueError_when_categorical_features_is_empty_list():
    """
    Test ValueError is raised when categorical_features is an empty list.
    """
    err_msg = re.escape(
        "Argument `categorical_features` must not be an empty list. "
        "Use `None` to disable categorical encoding."
    )
    with pytest.raises(ValueError, match = err_msg):
        ForecasterDirectMultiVariate(
            estimator            = LinearRegression(),
            level                = 'l1',
            steps                = 3,
            lags                 = 5,
            categorical_features = []
        )


@pytest.mark.parametrize("categorical_features", 
                         ['auto', ['col_1', 'col_2'], None], 
                         ids = lambda cf: f'categorical_features: {cf}')
def test_init_categorical_features_correctly_stored(categorical_features):
    """
    Test categorical_features is correctly stored when 'auto', list, or None.
    """
    forecaster = ForecasterDirectMultiVariate(
                     estimator            = LinearRegression(),
                     level                = 'l1',
                     steps                = 3,
                     lags                 = 5,
                     categorical_features = categorical_features
                 )
    
    assert forecaster.categorical_features == categorical_features
    assert forecaster.categorical_features_names_in_ is None
    assert isinstance(forecaster.categorical_encoder, OrdinalEncoder)


@pytest.mark.parametrize(
    'dropna_from_series',
    [True, False],
    ids=lambda d: f'dropna_from_series: {d}'
)
def test_init_dropna_from_series_attribute_correctly_stored(dropna_from_series):
    """
    Test dropna_from_series is correctly stored when True or False.
    """
    forecaster = ForecasterDirectMultiVariate(
        estimator=LinearRegression(),
        level='l1',
        steps=3,
        lags=5,
        dropna_from_series=dropna_from_series
    )
    assert forecaster.dropna_from_series == dropna_from_series
