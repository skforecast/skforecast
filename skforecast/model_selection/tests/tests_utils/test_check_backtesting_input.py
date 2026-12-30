# Unit test check_backtesting_input
# ==============================================================================
import re
import pytest
from functools import partial
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.exceptions import NotFittedError
from sklearn.metrics import mean_absolute_error
from skforecast.stats import Sarimax
from skforecast.recursive import ForecasterRecursive
from skforecast.recursive import ForecasterRecursiveClassifier
from skforecast.direct import ForecasterDirect
from skforecast.recursive import ForecasterStats
from skforecast.recursive import ForecasterEquivalentDate
from skforecast.recursive import ForecasterRecursiveMultiSeries
from skforecast.direct import ForecasterDirectMultiVariate
from skforecast.model_selection._split import TimeSeriesFold
from skforecast.model_selection._utils import check_backtesting_input
from skforecast.metrics import create_mean_pinball_loss

# Fixtures
from skforecast.model_selection.tests.fixtures_model_selection import y
from skforecast.model_selection.tests.fixtures_model_selection_multiseries import (
    series_wide_range,
    series_dict_range,
    series_dict_dt,
    series_dict_dt_different_periods
)
from skforecast.foundation.tests.tests_forecaster_foundation.fixtures_forecaster_foundation import (
    make_forecaster,
    y as y_foundation,
)


def test_check_backtesting_input_TypeError_when_cv_not_TimeSeriesFold():
    """
    Test TypeError is raised in check_backtesting_input if `cv` is not a
    TimeSeriesFold object.
    """
    forecaster = ForecasterRecursive(estimator=Ridge(), lags=2)
    y = pd.Series(np.arange(50))
    y.index = pd.date_range(start='2000-01-01', periods=len(y), freq='D')
    
    class BadCv():
        pass

    err_msg = re.escape("`cv` must be a 'TimeSeriesFold' object. Got 'BadCv'.")
    with pytest.raises(TypeError, match = err_msg):
        check_backtesting_input(
            forecaster              = forecaster,
            cv                      = BadCv(),
            metric                  = 'mean_absolute_error',
            y                       = y,
            series                  = None,
            interval                = None,
            alpha                   = None,
            n_boot                  = 500,
            random_state            = 123,
            use_in_sample_residuals = True,
            show_progress           = False,
            suppress_warnings       = False
        )


@pytest.mark.parametrize("forecaster", 
                         [ForecasterRecursive(estimator=Ridge(), lags=2),
                          ForecasterDirect(estimator=Ridge(), lags=2, steps=3),
                          ForecasterStats(estimator=Sarimax(order=(1, 1, 1)))], 
                         ids = lambda fr: f'forecaster: {type(fr).__name__}')
def test_check_backtesting_input_TypeError_when_y_is_not_pandas_Series(forecaster):
    """
    Test TypeError is raised in check_backtesting_input if `y` is not a 
    pandas Series in forecasters uni-series.
    """
    bad_y = np.arange(50)
    
    cv = TimeSeriesFold(
             steps                 = 3,
             initial_train_size    = len(bad_y) - 12,
             refit                 = False,
             fixed_train_size      = False,
             gap                   = 0,
             allow_incomplete_fold = True,
             verbose               = False
         )

    err_msg = re.escape("`y` must be a pandas Series.")
    with pytest.raises(TypeError, match = err_msg):
        check_backtesting_input(
            forecaster              = forecaster,
            cv                      = cv,
            metric                  = 'mean_absolute_error',
            y                       = bad_y,
            series                  = None,
            interval                = None,
            alpha                   = None,
            n_boot                  = 500,
            random_state            = 123,
            use_in_sample_residuals = True,
            show_progress           = False,
            suppress_warnings       = False
        )


@pytest.mark.parametrize("forecaster", 
                         [ForecasterDirectMultiVariate(estimator=Ridge(), lags=2, 
                                                        steps=3, level='l1')], 
                         ids = lambda fr: f'forecaster: {type(fr).__name__}')
def test_check_backtesting_input_TypeError_when_series_not_pandas_DataFrame(forecaster):
    """
    Test TypeError is raised in check_backtesting_input if `series` is not a 
    pandas DataFrame in forecasters multiseries.
    """
    bad_series = pd.Series(np.arange(50))
    
    cv = TimeSeriesFold(
             steps                 = 3,
             initial_train_size    = len(bad_series) - 12,
             refit                 = False,
             fixed_train_size      = False,
             gap                   = 0,
             allow_incomplete_fold = True,
             verbose               = False
         )

    err_msg = re.escape("`series` must be a pandas DataFrame.")
    with pytest.raises(TypeError, match = err_msg):
        check_backtesting_input(
            forecaster              = forecaster,
            cv                      = cv,
            metric                  = 'mean_absolute_error',
            series                  = bad_series,
            interval                = None,
            alpha                   = None,
            n_boot                  = 500,
            random_state            = 123,
            use_in_sample_residuals = True,
            show_progress           = False,
            suppress_warnings       = False
        )


def test_check_backtesting_input_TypeError_when_not_valid_exog_type():
    """
    Test TypeError is raised in check_backtesting_input if `exog` is not a
    pandas Series, DataFrame or None.
    """
    y = pd.Series(np.arange(50))
    y.index = pd.date_range(start='2000-01-01', periods=len(y), freq='D')

    forecaster = ForecasterRecursive(estimator=Ridge(), lags=2)

    bad_exog = np.arange(50)
    
    cv = TimeSeriesFold(
             steps                 = 3,
             initial_train_size    = len(y[:-12]),
             refit                 = False,
             fixed_train_size      = False,
             gap                   = 0,
             allow_incomplete_fold = True,
             verbose               = False
         )

    err_msg = re.escape(
        f"`exog` must be a pandas Series, DataFrame or None. Got {type(bad_exog)}."
    )
    with pytest.raises(TypeError, match = err_msg):
        check_backtesting_input(
            forecaster              = forecaster,
            cv                      = cv,
            metric                  = 'mean_absolute_error',
            y                       = y,
            exog                    = bad_exog,
            interval                = None,
            alpha                   = None,
            n_boot                  = 500,
            random_state            = 123,
            use_in_sample_residuals = True,
            show_progress           = False,
            suppress_warnings       = False
        )


def test_check_backtesting_input_TypeError_when_metric_not_correct_type():
    """
    Test TypeError is raised in check_backtesting_input if `metric` is not string, 
    a callable function, or a list containing multiple strings and/or callables.
    """
    forecaster = ForecasterRecursive(
                     estimator = Ridge(random_state=123),
                     lags      = 2
                 )
    
    cv = TimeSeriesFold(
             steps                 = 5,
             initial_train_size    = len(y[:-12]),
             refit                 = False,
             fixed_train_size      = False,
             gap                   = 0,
             allow_incomplete_fold = True
         )
    
    metric = 5
    
    err_msg = re.escape(
        f"`metric` must be a string, a callable function, or a list containing "
        f"multiple strings and/or callables. Got {type(metric)}."
    )
    with pytest.raises(TypeError, match = err_msg):
        check_backtesting_input(
            forecaster              = forecaster,
            cv                      = cv,
            metric                  = metric,
            y                       = y,
            interval                = None,
            n_boot                  = 500,
            random_state            = 123,
            use_in_sample_residuals = True,
            show_progress           = False,
            suppress_warnings       = False
        )


def coverage(y_true, y_pred):  # pragma: no cover
    """
    Custom metric whose name is reserved for the interval metrics.
    """
    return 0.0


@pytest.mark.parametrize(
    "kwargs_interval",
    [{'interval': 0.8}, {'interval': np.float32(0.8)}, {'interval': [0.1, 0.9]},
     {'interval': (0.1, 0.9)}, {'interval': [0.1, 0.5, 0.9]}, {'alpha': 0.2}],
    ids = lambda kwargs: f'{kwargs}'
)
def test_check_backtesting_input_ValueError_when_metric_name_is_reserved_for_interval_metrics(kwargs_interval):
    """
    Test ValueError is raised in check_backtesting_input if a metric is named
    as one of the interval metrics (`coverage`, `interval_width`) and `interval`
    has a lower and an upper bound (2 quantiles, optionally with the median),
    or `alpha` is used.
    """
    forecaster = ForecasterRecursive(
                     estimator = Ridge(random_state=123),
                     lags      = 2
                 )
    cv = TimeSeriesFold(
             steps              = 5,
             initial_train_size = len(y[:-12]),
             refit              = False
         )

    err_msg = re.escape(
        "When `interval` has a lower and an upper bound, or `alpha` is used, "
        "the backtesting metrics include ['coverage', 'interval_width']. Rename "
        "the metric(s) ['coverage', 'interval_width'] passed in `metric`."
    )
    with pytest.raises(ValueError, match = err_msg):
        check_backtesting_input(
            forecaster    = forecaster,
            cv            = cv,
            metric        = ['mean_absolute_error', coverage, 'interval_width'],
            y             = y,
            show_progress = False,
            **kwargs_interval
        )


@pytest.mark.parametrize(
    'kwargs_interval',
    [{'interval': 0.8}, {'interval': [0.1, 0.9]}, {'quantiles': [0.1, 0.9]},
     {'quantiles': [0.1, 0.5, 0.9]}],
    ids = lambda kwargs: f'{kwargs}'
)
def test_check_backtesting_input_ValueError_when_metric_name_is_reserved_ForecasterFoundation(kwargs_interval):
    """
    Test ValueError is raised in check_backtesting_input if a metric is named
    as one of the interval metrics and `interval` or `quantiles` of
    ForecasterFoundation define a lower and an upper bound.
    """
    cv = TimeSeriesFold(steps=3, initial_train_size=38)

    err_msg = re.escape(
        "the backtesting metrics include ['coverage', 'interval_width']. Rename "
        "the metric(s) ['coverage'] passed in `metric`."
    )
    with pytest.raises(ValueError, match = err_msg):
        check_backtesting_input(
            forecaster    = make_forecaster(),
            cv            = cv,
            metric        = ['mean_absolute_error', coverage],
            series        = {'y': y_foundation},
            show_progress = False,
            **kwargs_interval
        )


@pytest.mark.parametrize(
    'kwargs_interval, error, err_msg',
    [({'interval': [0.1, 0.5, 0.9]}, ValueError,
      "`interval` must contain exactly 2 values"),
     ({'interval': [0.9, 0.1]}, ValueError,
      "Lower interval bound (0.9) must be less than the upper interval bound (0.1)."),
     ({'interval': 1.5}, ValueError,
      "`interval` must have a value between 0 and 1. Got 1.5."),
     ({'interval': 1}, TypeError, "`interval` must be a `float`."),
     ({'interval': 'bootstrapping'}, TypeError, "`interval` must be a `float`."),
     ({'quantiles': [0.1, 1.5]}, ValueError,
      "All elements in `quantiles` must be >= 0 and <= 1."),
     ({'quantiles': 0.8}, TypeError, "`quantiles` must be a `list` or `tuple`.")],
    ids = lambda dt: f'{dt}'
)
def test_check_backtesting_input_error_when_interval_or_quantiles_not_valid_ForecasterFoundation(
    kwargs_interval, error, err_msg
):
    """
    Test the error raised in check_backtesting_input when `interval` or
    `quantiles` are not valid for ForecasterFoundation.
    """
    cv = TimeSeriesFold(steps=3, initial_train_size=38)

    with pytest.raises(error, match = re.escape(err_msg)):
        check_backtesting_input(
            forecaster    = make_forecaster(),
            cv            = cv,
            metric        = 'mean_absolute_error',
            series        = {'y': y_foundation},
            show_progress = False,
            **kwargs_interval
        )


def n_evaluated(y_true, y_pred):  # pragma: no cover
    """
    Custom metric whose name is reserved for the number of points evaluated.
    """
    return 0.0


def absolute_error_quantile(y_true, y_pred, quantile):  # pragma: no cover
    """
    Custom metric with an extra argument, to create partials.
    """
    return 0.0


@pytest.mark.parametrize(
    "metric, duplicated_names",
    [
        (['mean_absolute_error', mean_absolute_error], ['mean_absolute_error']),
        ([lambda y_true, y_pred: 0.0, lambda y_true, y_pred: 1.0], ['<lambda>']),
        ([partial(absolute_error_quantile, quantile=0.1),
          partial(absolute_error_quantile, quantile=0.9)], ['wrapper']),
        (['mean_squared_error', 'mean_squared_error', 'mean_absolute_error',
          'mean_absolute_error'], ['mean_squared_error', 'mean_absolute_error']),
    ],
    ids = ['string and callable', 'lambdas', 'partials', 'strings']
)
def test_check_backtesting_input_ValueError_when_metric_names_are_duplicated(
    metric, duplicated_names
):
    """
    Test ValueError is raised in check_backtesting_input if two metrics have
    the same name, the column of the metrics table: a string and the function
    it names, two lambdas, or two partials (named after the wrapper of
    `add_y_train_argument`).
    """
    forecaster = ForecasterRecursive(
                     estimator = Ridge(random_state=123),
                     lags      = 2
                 )
    cv = TimeSeriesFold(
             steps              = 5,
             initial_train_size = len(y[:-12]),
             refit              = False
         )

    err_msg = re.escape(
        f"Each metric name must be unique, they are the columns of the "
        f"metrics table. Duplicated names: {duplicated_names}."
    )
    with pytest.raises(ValueError, match = err_msg):
        check_backtesting_input(
            forecaster    = forecaster,
            cv            = cv,
            metric        = metric,
            y             = y,
            show_progress = False
        )


def test_check_backtesting_input_no_error_when_pinball_losses_of_different_quantiles():
    """
    Test no error is raised in check_backtesting_input with the pinball losses
    of several quantiles: their names include the quantile.
    """
    forecaster = ForecasterRecursive(
                     estimator = Ridge(random_state=123),
                     lags      = 2
                 )
    cv = TimeSeriesFold(
             steps              = 5,
             initial_train_size = len(y[:-12]),
             refit              = False
         )

    check_backtesting_input(
        forecaster    = forecaster,
        cv            = cv,
        metric        = [create_mean_pinball_loss(0.1), create_mean_pinball_loss(0.9)],
        y             = y,
        show_progress = False
    )


@pytest.mark.parametrize(
    "interval",
    [None, [0.1, 0.9]],
    ids = lambda interval: f'interval: {interval}'
)
def test_check_backtesting_input_ValueError_when_metric_name_is_n_evaluated(interval):
    """
    Test ValueError is raised in check_backtesting_input if a metric is named
    `n_evaluated`, the column with the number of points evaluated, with or
    without `interval`.
    """
    forecaster = ForecasterRecursive(
                     estimator = Ridge(random_state=123),
                     lags      = 2
                 )
    cv = TimeSeriesFold(
             steps              = 5,
             initial_train_size = len(y[:-12]),
             refit              = False
         )

    err_msg = re.escape(
        "The backtesting metrics include the column 'n_evaluated' with the "
        "number of points evaluated. Rename the metric 'n_evaluated' passed "
        "in `metric`."
    )
    with pytest.raises(ValueError, match = err_msg):
        check_backtesting_input(
            forecaster    = forecaster,
            cv            = cv,
            metric        = ['mean_absolute_error', n_evaluated],
            y             = y,
            interval      = interval,
            show_progress = False
        )


@pytest.mark.parametrize(
    "interval",
    [None, [0.1, 0.3, 0.9], [0.05, 0.1, 0.9, 0.95], 'bootstrapping'],
    ids = lambda interval: f'interval: {interval}'
)
def test_check_backtesting_input_no_error_when_metric_name_is_reserved_and_interval_has_not_two_bounds(interval):
    """
    Test no error is raised in check_backtesting_input if a metric is named
    as one of the interval metrics but `interval` does not have a lower and
    an upper bound, so the interval metrics are not calculated.
    """
    forecaster = ForecasterRecursive(
                     estimator = Ridge(random_state=123),
                     lags      = 2
                 )
    cv = TimeSeriesFold(
             steps              = 5,
             initial_train_size = len(y[:-12]),
             refit              = False
         )

    check_backtesting_input(
        forecaster    = forecaster,
        cv            = cv,
        metric        = coverage,
        y             = y,
        interval      = interval,
        show_progress = False
    )


def test_check_backtesting_input_ValueError_when_initial_train_size_is_None_ForecasterEquivalentDate():
    """
    Test ValueError is raised in check_backtesting_input when initial_train_size
    is None with a ForecasterEquivalentDate with a offset of type pd.DateOffset.
    """

    data_length = len(y)
    data_name = 'y'

    forecaster = ForecasterEquivalentDate(
                     offset    = pd.DateOffset(days=10),
                     n_offsets = 2 
                 )
    
    cv = TimeSeriesFold(
             steps                 = 3,
             initial_train_size    = None,
             refit                 = False,
             fixed_train_size      = False,
             gap                   = 0,
             allow_incomplete_fold = True
         )
    
    err_msg = re.escape(
        f"`initial_train_size` must be an integer greater than "
        f"the `window_size` of the forecaster ({forecaster.window_size}) "
        f"and smaller than the length of `{data_name}` ({data_length}) or "
        f"a date within this range of the index."
    )
    with pytest.raises(ValueError, match = err_msg):
        check_backtesting_input(
            forecaster              = forecaster,
            cv                      = cv,
            metric                  = 'mean_absolute_error',
            y                       = y,
            interval                = None,
            n_boot                  = 500,
            random_state            = 123,
            use_in_sample_residuals = True,
            show_progress           = False,
            suppress_warnings       = False
        )


@pytest.mark.parametrize("initial_train_size", 
                         ['greater', 'smaller', 'equal', 'date'], 
                         ids = lambda initial: f'initial_train_size: {initial}')
@pytest.mark.parametrize("forecaster", 
                         [ForecasterRecursive(estimator=Ridge(), lags=3),
                          ForecasterRecursiveMultiSeries(estimator=Ridge(), lags=3)], 
                         ids = lambda fr: f'{type(fr).__name__}')
def test_check_backtesting_input_ValueError_when_initial_train_size_not_correct_value(initial_train_size, forecaster):
    """
    Test ValueError is raised in check_backtesting_input when 
    initial_train_size >= length `y` or span of `series` or initial_train_size
    <= window_size. The error gives the limit not met and the value received.
    """
    y_datetime = y.copy()
    y_datetime.index = pd.date_range(start='2020-01-01', periods=len(y), freq='D')

    if type(forecaster).__name__ == 'ForecasterRecursive':
        data_length = len(y_datetime)
        data_length_name = 'the length of `y`'
    else:
        data_length = len(series_dict_dt['l1'])
        data_length_name = 'the length of the span of `series`'

    lower_msg = (
        "`initial_train_size` must be greater than the `window_size` of the "
        "forecaster (3), so that the first training set has data to train with. "
    )
    if initial_train_size == 'greater':
        initial_train_size = data_length
        err_msg = (
            f"`initial_train_size` must be smaller than {data_length_name} "
            f"({data_length}), so that there is data left to evaluate. "
            f"Got {data_length}."
        )
    elif initial_train_size == 'smaller':
        initial_train_size = forecaster.window_size - 1
        err_msg = lower_msg + "Got 2."
    elif initial_train_size == 'equal':
        initial_train_size = forecaster.window_size
        err_msg = lower_msg + "Got 3."
    else:
        initial_train_size = '2020-01-02'  # Smaller than window_size
        err_msg = lower_msg + "Got '2020-01-02', 2 observations in the training set."
    
    cv = TimeSeriesFold(
             steps                 = 3,
             initial_train_size    = initial_train_size,
             refit                 = False,
             fixed_train_size      = False,
             gap                   = 0,
             allow_incomplete_fold = True
         )
    
    err_msg = re.escape(err_msg)
    with pytest.raises(ValueError, match = err_msg):
        check_backtesting_input(
            forecaster              = forecaster,
            cv                      = cv,
            metric                  = 'mean_absolute_error',
            y                       = y_datetime,
            series                  = series_dict_dt,
            interval                = None,
            alpha                   = None,
            n_boot                  = 500,
            random_state            = 123,
            use_in_sample_residuals = True,
            show_progress           = False,
            suppress_warnings       = False
        )


@pytest.mark.parametrize("initial_train_size", 
                         ['int', 'date'], 
                         ids = lambda initial: f'initial_train_size: {initial}')
@pytest.mark.parametrize("forecaster", 
                         [ForecasterRecursive(estimator=Ridge(), lags=2),
                          ForecasterRecursiveMultiSeries(estimator=Ridge(), lags=2)], 
                         ids = lambda fr: f'{type(fr).__name__}')
def test_check_backtesting_input_ValueError_when_not_enough_data_to_create_a_fold_allow_incomplete_fold(initial_train_size, forecaster):
    """
    Test ValueError is raised in check_backtesting_input when there is not enough 
    data to evaluate even single fold because `allow_incomplete_fold` = `True`.
    """
    y_datetime = y.copy()
    y_datetime.index = pd.date_range(start='2000-01-01', periods=len(y), freq='D')

    if type(forecaster).__name__ == 'ForecasterRecursive':
        data_length = len(y_datetime)
        data_name = 'y'
    else:
        data_length = len(series_dict_dt['l1'])
        data_name = 'series'

    if initial_train_size == 'int':
        initial_train_size = data_length - 1
    else:
        initial_train_size = '2000-02-19'
    
    cv = TimeSeriesFold(
             steps                 = 3,
             initial_train_size    = data_length - 1,
             refit                 = False,
             fixed_train_size      = False,
             gap                   = 2,
             allow_incomplete_fold = True
         )
    
    err_msg = re.escape(
        f"`{data_name}` must have more than `initial_train_size + gap` "
        f"observations to create at least one fold.\n"
        f"    Time series length: {data_length}\n"
        f"    Required > {cv.initial_train_size + cv.gap}\n"
        f"    initial_train_size: {cv.initial_train_size}\n"
        f"    gap: {cv.gap}\n"
    )
    with pytest.raises(ValueError, match = err_msg):
        check_backtesting_input(
            forecaster              = forecaster,
            cv                      = cv,
            metric                  = 'mean_absolute_error',
            y                       = y,
            series                  = series_dict_range,
            interval                = None,
            alpha                   = None,
            n_boot                  = 500,
            random_state            = 123,
            use_in_sample_residuals = True,
            show_progress           = False,
            suppress_warnings       = False
        )


@pytest.mark.parametrize("initial_train_size", 
                         ['int', 'date'], 
                         ids = lambda initial: f'initial_train_size: {initial}')
@pytest.mark.parametrize("forecaster", 
                         [ForecasterRecursive(estimator=Ridge(), lags=2),
                          ForecasterRecursiveMultiSeries(estimator=Ridge(), lags=2)], 
                         ids = lambda fr: f'{type(fr).__name__}')
def test_check_backtesting_input_ValueError_when_not_enough_data_to_create_a_fold_allow_incomplete_fold_False(initial_train_size, forecaster):
    """
    Test ValueError is raised in check_backtesting_input when there is not enough 
    data to evaluate even single fold because `allow_incomplete_fold` = `False`.
    """
    y_datetime = y.copy()
    y_datetime.index = pd.date_range(start='2000-01-01', periods=len(y), freq='D')

    if type(forecaster).__name__ == 'ForecasterRecursive':
        data_length = len(y_datetime)
        data_name = 'y'
    else:
        data_length = len(series_dict_dt['l1'])
        data_name = 'series'

    if initial_train_size == 'int':
        initial_train_size = data_length - 1
    else:
        initial_train_size = '2000-02-19'
    
    cv = TimeSeriesFold(
             steps                 = 3,
             initial_train_size    = data_length - 1,
             refit                 = False,
             fixed_train_size      = False,
             gap                   = 2,
             allow_incomplete_fold = False
         )
    
    err_msg = re.escape(
        f"`{data_name}` must have at least `initial_train_size + gap + steps` "
        f"observations to create a minimum of one complete fold "
        f"(allow_incomplete_fold=False).\n"
        f"    Time series length: {data_length}\n"
        f"    Required >= {cv.initial_train_size + cv.gap + cv.steps}\n"
        f"    initial_train_size: {cv.initial_train_size}\n"
        f"    gap: {cv.gap}\n"
        f"    steps: {cv.steps}\n"
    )
    with pytest.raises(ValueError, match = err_msg):
        check_backtesting_input(
            forecaster              = forecaster,
            cv                      = cv,
            metric                  = 'mean_absolute_error',
            y                       = y,
            series                  = series_dict_range,
            interval                = None,
            alpha                   = None,
            n_boot                  = 500,
            random_state            = 123,
            use_in_sample_residuals = True,
            show_progress           = False,
            suppress_warnings       = False
        )


@pytest.mark.parametrize("initial_train_size",
                         [50, '2020-02-19'],
                         ids = lambda initial: f'initial_train_size: {initial}')
@pytest.mark.parametrize("forecaster_name",
                         ['ForecasterRecursiveMultiSeries', 'ForecasterFoundation'],
                         ids = lambda fr: f'{fr}')
def test_check_backtesting_input_ValueError_when_initial_train_size_not_smaller_than_span_of_series_dict(initial_train_size, forecaster_name):
    """
    Test ValueError is raised in check_backtesting_input when `series` is a
    dict of series that do not cover the same period and `initial_train_size`
    is not smaller than the length of the span of the series (50), which is
    longer than any of them (30).
    """
    if forecaster_name == 'ForecasterRecursiveMultiSeries':
        forecaster = ForecasterRecursiveMultiSeries(estimator=Ridge(), lags=3)
    else:
        forecaster = make_forecaster(context_length=2048)

    cv = TimeSeriesFold(
             steps                 = 3,
             initial_train_size    = initial_train_size,
             refit                 = False,
             fixed_train_size      = False,
             gap                   = 0,
             allow_incomplete_fold = True
         )

    err_msg = re.escape(
        "`initial_train_size` must be smaller than the length of the span of "
        "`series` (50), so that there is data left to evaluate. Got "
    )
    with pytest.raises(ValueError, match = err_msg):
        check_backtesting_input(
            forecaster        = forecaster,
            cv                = cv,
            metric            = 'mean_absolute_error',
            series            = series_dict_dt_different_periods,
            show_progress     = False,
            suppress_warnings = False
        )


def test_check_backtesting_input_ValueError_when_initial_train_size_is_None_ForecasterFoundation_series_dict():
    """
    Test ValueError is raised in check_backtesting_input when initial_train_size
    is None with a ForecasterFoundation. The message reports the length of the
    span of the series (50), not the length of the longest one (30).
    """
    forecaster = make_forecaster(context_length=2048)
    cv = TimeSeriesFold(
             steps                 = 3,
             initial_train_size    = None,
             refit                 = False,
             fixed_train_size      = False,
             gap                   = 0,
             allow_incomplete_fold = True
         )

    err_msg = re.escape(
        "When using ForecasterFoundation, `initial_train_size` must be an "
        "integer smaller than the length of the span of `series` (50)."
    )
    with pytest.raises(ValueError, match = err_msg):
        check_backtesting_input(
            forecaster        = forecaster,
            cv                = cv,
            metric            = 'mean_absolute_error',
            series            = series_dict_dt_different_periods,
            show_progress     = False,
            suppress_warnings = False
        )


@pytest.mark.parametrize("forecaster",
                         [ForecasterStats(estimator=Sarimax(order=(1, 1, 1))),
                          ForecasterEquivalentDate(offset=1, n_offsets=1)],
                         ids = lambda fr: f'{type(fr).__name__}')
def test_check_backtesting_input_ValueError_Sarimax_Equivalent_when_initial_train_size_is_None(forecaster):
    """
    Test ValueError is raised in check_backtesting_input when initial_train_size 
    is None with a ForecasterStats or ForecasterEquivalentDate.
    """
    
    cv = TimeSeriesFold(
             steps                 = 3,
             initial_train_size    = None,
             refit                 = False,
             fixed_train_size      = False,
             gap                   = 0,
             allow_incomplete_fold = True
         )
    
    err_msg = re.escape(
        f"When using {type(forecaster).__name__}, `initial_train_size` must be an "
        f"integer smaller than the length of `y` ({len(y)})."
    )
    with pytest.raises(ValueError, match = err_msg):
        check_backtesting_input(
            forecaster              = forecaster,
            cv                      = cv,
            metric                  = 'mean_absolute_error',
            y                       = y,
            interval                = None,
            alpha                   = None,
            n_boot                  = 500,
            random_state            = 123,
            use_in_sample_residuals = True,
            show_progress           = False,
            suppress_warnings       = False
        )


def test_check_backtesting_input_NotFittedError_when_initial_train_size_None_and_forecaster_not_fitted():
    """
    Test NotFittedError is raised in check_backtesting_input when 
    initial_train_size is None and forecaster is not fitted.
    """
    forecaster = ForecasterRecursive(
                     estimator = Ridge(random_state=123),
                     lags      = 2
                 )
    
    cv = TimeSeriesFold(
             steps                 = 3,
             initial_train_size    = None,
             refit                 = False,
             fixed_train_size      = False,
             gap                   = 0,
             allow_incomplete_fold = True
         )
    
    err_msg = re.escape(
        "`forecaster` must be already trained if no `initial_train_size` "
        "is provided."
    )
    with pytest.raises(NotFittedError, match = err_msg):
        check_backtesting_input(
            forecaster              = forecaster,
            cv                      = cv,
            metric                  = 'mean_absolute_error',
            y                       = y,
            interval                = None,
            alpha                   = None,
            n_boot                  = 500,
            random_state            = 123,
            use_in_sample_residuals = True,
            show_progress           = False,
            suppress_warnings       = False
        )


def test_check_backtesting_input_ValueError_when_initial_train_size_None_and_refit_True():
    """
    Test ValueError is raised in check_backtesting_input when initial_train_size 
    is None and refit is True.
    """
    forecaster = ForecasterRecursive(
                     estimator = Ridge(random_state=123),
                     lags      = 2
                 )
    forecaster.is_fitted = True
    
    cv = TimeSeriesFold(
             steps                 = 3,
             initial_train_size    = None,
             refit                 = True,
             fixed_train_size      = False,
             gap                   = 0,
             allow_incomplete_fold = True
         )
    
    err_msg = re.escape(
        "`refit` is only allowed when `initial_train_size` is not `None`."
    )
    with pytest.raises(ValueError, match = err_msg):
        check_backtesting_input(
            forecaster              = forecaster,
            cv                      = cv,
            metric                  = 'mean_absolute_error',
            y                       = y,
            interval                = None,
            alpha                   = None,
            n_boot                  = 500,
            random_state            = 123,
            use_in_sample_residuals = True,
            show_progress           = False,
            suppress_warnings       = False
        )


def test_check_backtesting_input_ValueError_when_skip_folds_in_ForecasterStats():
    """
    Test ValueError is raised in check_backtesting_input if `skip_folds` is
    used in ForecasterStats.
    """
    forecaster = ForecasterStats(
                     estimator = Sarimax(order=(3, 2, 0), maxiter=1000, method='cg', disp=False)
                 )
    
    cv = TimeSeriesFold(
             steps                 = 3,
             initial_train_size    = len(y) - 12,
             refit                 = False,
             fixed_train_size      = False,
             gap                   = 0,
             allow_incomplete_fold = True,
             skip_folds            = 2,
         )
    
    err_msg = re.escape(
        "`skip_folds` is not allowed for ForecasterStats. Set it to `None`."
    )
    with pytest.raises(ValueError, match = err_msg):
        check_backtesting_input(
            forecaster              = forecaster,
            cv                      = cv,
            metric                  = 'mean_absolute_error',
            y                       = y,
            interval                = None,
            n_boot                  = 500,
            random_state            = 123,
            use_in_sample_residuals = True,
            show_progress           = False,
            suppress_warnings       = False
        )


@pytest.mark.parametrize("boolean_argument", 
                         ['add_aggregated_metric', 'use_in_sample_residuals', 
                          'use_binned_residuals', 'return_predictors', 'freeze_params', 
                          'show_progress', 'suppress_warnings'], 
                         ids = lambda argument: f'{argument}')
def test_check_backtesting_input_TypeError_when_boolean_arguments_not_bool(boolean_argument):
    """
    Test TypeError is raised in check_backtesting_input when boolean arguments 
    are not boolean.
    """
    forecaster = ForecasterRecursive(
                    estimator = Ridge(random_state=123),
                    lags      = 2
                 )
    
    cv = TimeSeriesFold(
             steps                 = 3,
             initial_train_size    = len(y) - 12,
             refit                 = False,
             fixed_train_size      = False,
             gap                   = 0,
             allow_incomplete_fold = True
         )
    
    boolean_arguments = {
        'add_aggregated_metric': False,
        'use_in_sample_residuals': False,
        'use_binned_residuals': False,
        'return_predictors': False,
        'freeze_params': False,
        'show_progress': False,
        'suppress_warnings': False
    }
    boolean_arguments[boolean_argument] = 'not_bool'
    
    err_msg = re.escape(f"`{boolean_argument}` must be a boolean: `True`, `False`.")
    with pytest.raises(TypeError, match = err_msg):
        check_backtesting_input(
            forecaster   = forecaster,
            cv           = cv,
            metric       = 'mean_absolute_error',
            y            = y,
            interval     = None,
            alpha        = None,
            n_boot       = 500,
            random_state = 123,
            **boolean_arguments
        )


@pytest.mark.parametrize("int_argument, value",
                         [('n_boot', 2.2), 
                          ('n_boot', -2),
                          ('random_state', 'not_int'),  
                          ('random_state', -3)], 
                         ids = lambda argument: f'{argument}')
def test_check_backtesting_input_TypeError_when_integer_args_not_int_or_greater_than_0(int_argument, value):
    """
    Test TypeError is raised in check_backtesting_input when integer arguments 
    are not int or are greater than 0.
    """
    forecaster = ForecasterRecursive(
                     estimator = Ridge(random_state=123),
                     lags      = 2
                 )
    
    cv = TimeSeriesFold(
             steps                 = 3,
             initial_train_size    = len(y) - 12,
             refit                 = False,
             fixed_train_size      = False,
             gap                   = 0,
             allow_incomplete_fold = True
         )
    
    integer_arguments = {'n_boot': 500, 'random_state': 123}
    integer_arguments[int_argument] = value
    
    err_msg = re.escape(f"`{int_argument}` must be an integer greater than 0. Got {value}.")
    with pytest.raises(TypeError, match = err_msg):
        check_backtesting_input(
            forecaster              = forecaster,
            cv                      = cv,
            metric                  = 'mean_absolute_error',
            y                       = y,
            interval                = None,
            alpha                   = None,
            use_in_sample_residuals = True,
            show_progress           = False,
            suppress_warnings       = False,
            **integer_arguments
        )


@pytest.mark.parametrize("n_jobs", 
                         [1.0, 'not_int_auto'], 
                         ids = lambda value: f'n_jobs: {value}')
def test_check_backtesting_input_TypeError_when_n_jobs_not_int_or_auto(n_jobs):
    """
    Test TypeError is raised in check_backtesting_input when n_jobs  
    is not an integer or 'auto'.
    """
    forecaster = ForecasterRecursive(
                     estimator = Ridge(random_state=123),
                     lags      = 2
                 )
    
    cv = TimeSeriesFold(
             steps                 = 3,
             initial_train_size    = len(y) - 12,
             refit                 = False,
             fixed_train_size      = False,
             gap                   = 0,
             allow_incomplete_fold = True
         )
    
    err_msg = re.escape(f"`n_jobs` must be an integer or `'auto'`. Got {n_jobs}.")
    with pytest.raises(TypeError, match = err_msg):
        check_backtesting_input(
            forecaster              = forecaster,
            cv                      = cv,
            metric                  = 'mean_absolute_error',
            y                       = y,
            interval                = None,
            n_boot                  = 500,
            random_state            = 123,
            use_in_sample_residuals = True,
            n_jobs                  = n_jobs,
            show_progress           = False,
            suppress_warnings       = False
        )


def test_check_backtesting_input_raises_when_interval_not_None_and_interval_method():
    """
    Test raises errors in check_backtesting_input when interval is not None
    and the forecaster uses bootstrapping or conformal.
    """
    forecaster = ForecasterRecursive(estimator=Ridge(), lags=2)
    cv = TimeSeriesFold(steps=3, initial_train_size=len(y) - 12)
    
    kwargs = {
        'forecaster': forecaster,
        'cv': cv,
        'metric': 'mean_absolute_error',
        'y': y,
        'interval': [0.1, 0.9],
        'interval_method': 'bootstrapping',
        'n_boot': 500,
        'use_in_sample_residuals': True,
        'use_binned_residuals': False,
        'random_state': 123,
        'show_progress': False,
        'suppress_warnings': False
    }

    kwargs['interval'] = {'10': 0.1, '90': 0.9}
    kwargs['interval_method'] = 'conformal'
    err_msg = re.escape(
        f"When `interval_method` is 'conformal', `interval` must "
        f"be a float or a list/tuple defining a symmetric interval. "
        f"Got {type(kwargs['interval'])}."
    )
    with pytest.raises(TypeError, match = err_msg):
        check_backtesting_input(**kwargs)

    kwargs['interval'] = [0.1, 0.5, 0.9]
    kwargs['interval_method'] = 'conformal'
    err_msg = re.escape(
        "When `interval_method` is 'conformal', `interval` must be "
        "a float or a list/tuple of exactly 2 values (lower and "
        "upper quantile) defining a symmetric interval. Multiple "
        "quantiles (e.g. `interval=[0.1, 0.5, 0.9]`) are only "
        "supported when `interval_method='bootstrapping'`. "
        "Got [0.1, 0.5, 0.9]."
    )
    with pytest.raises(ValueError, match = err_msg):
        check_backtesting_input(**kwargs)

    kwargs['interval'] = {'10': 0.1, '90': 0.9}
    kwargs['interval_method'] = 'bootstrapping'
    err_msg = re.escape(
        f"When `interval_method` is 'bootstrapping', `interval` "
        f"must be a float, a list or tuple of floats, a "
        f"scipy.stats distribution object (with methods `_pdf` and "
        f"`fit`) or the string 'bootstrapping'. Got {type(kwargs['interval'])}."
    )
    with pytest.raises(TypeError, match = err_msg):
        check_backtesting_input(**kwargs)

    class CustomObject:  # pragma: no cover
        pass
    
    kwargs['interval'] = CustomObject()
    err_msg = re.escape(
        f"When `interval_method` is 'bootstrapping', `interval` "
        f"must be a float, a list or tuple of floats, a "
        f"scipy.stats distribution object (with methods `_pdf` and "
        f"`fit`) or the string 'bootstrapping'. Got {type(kwargs['interval'])}."
    )
    with pytest.raises(TypeError, match = err_msg):
        check_backtesting_input(**kwargs)

    kwargs['interval'] = [0, 1, 1.1]
    err_msg = re.escape(
        "When `interval` is a list or tuple, all values must be "
        "between 0 and 1 inclusive. Got 1.1 in [0, 1, 1.1]."
    )
    with pytest.raises(ValueError, match = err_msg):
        check_backtesting_input(**kwargs)

    kwargs['interval'] = 0.
    err_msg = re.escape(
        "When `interval` is a float, it must be between 0 and 1 "
        "exclusive. Got 0.0."
    )
    with pytest.raises(ValueError, match = err_msg):
        check_backtesting_input(**kwargs)

    kwargs['interval'] = 1.
    err_msg = re.escape(
        "When `interval` is a float, it must be between 0 and 1 "
        "exclusive. Got 1.0."
    )
    with pytest.raises(ValueError, match = err_msg):
        check_backtesting_input(**kwargs)

    kwargs['interval'] = np.float32(1.)
    with pytest.raises(ValueError, match = err_msg):
        check_backtesting_input(**kwargs)

    kwargs['interval'] = 'not_bootstrapping'
    err_msg = re.escape(
        f"When `interval` is a string, it must be 'bootstrapping'."
        f"Got {kwargs['interval']}."
    )
    with pytest.raises(ValueError, match = err_msg):
        check_backtesting_input(**kwargs)

    kwargs['interval_method'] = 'not_bootstrapping_or_conformal'
    err_msg = re.escape(
        f"`interval_method` must be 'bootstrapping' or 'conformal'. "
        f"Got {kwargs['interval_method']}."
    )
    with pytest.raises(ValueError, match = err_msg):
        check_backtesting_input(**kwargs)


def test_check_backtesting_input_ValueError_when_interval_and_ForecasterRecursiveClassifier():
    """
    Test ValueError is raised in check_backtesting_input when `interval` is not None
    and the forecaster is a ForecasterRecursiveClassifier.
    """
    forecaster = ForecasterRecursiveClassifier(
        estimator=LogisticRegression(), lags=2
    )
    
    cv = TimeSeriesFold(
             steps              = 3,
             initial_train_size = len(y) - 12,
         )
    
    err_msg = re.escape(
        "`interval` is not supported for ForecasterRecursiveClassifier. Class "
        "probabilities are returned by default during backtesting, "
        "set `interval=None`."
    )
    with pytest.raises(ValueError, match = err_msg):
        check_backtesting_input(
            forecaster        = forecaster,
            cv                = cv,
            metric            = 'mean_absolute_error',
            y                 = y,
            interval         = [0.1, 0.9],
            show_progress     = False,
            suppress_warnings = False
        )


def test_check_backtesting_input_ValueError_when_return_predictors_and_forecaster_not_return_predictors():
    """
    Test ValueError is raised in check_backtesting_input when `return_predictors` is True
    and the forecaster is not an allowed type.
    """
    forecaster = ForecasterStats(
        estimator = Sarimax(order=(3, 2, 0), maxiter=1000, method='cg', disp=False)
    )
    
    cv = TimeSeriesFold(
             steps              = 3,
             initial_train_size = len(y) - 12,
         )
    
    forecaster_name = type(forecaster).__name__
    forecasters_return_predictors = [
        "ForecasterRecursive",
        "ForecasterDirect",
        "ForecasterRecursiveMultiSeries",
        "ForecasterDirectMultiVariate",
        "ForecasterRecursiveClassifier"
    ]
    
    err_msg = re.escape(
        f"`return_predictors` is only allowed for forecasters of type "
        f"{forecasters_return_predictors}. Got {forecaster_name}."
    )
    with pytest.raises(ValueError, match = err_msg):
        check_backtesting_input(
            forecaster        = forecaster,
            cv                = cv,
            metric            = 'mean_absolute_error',
            y                 = y,
            return_predictors = True,
            show_progress     = False,
            suppress_warnings = False
        )


@pytest.mark.parametrize("forecaster", 
                         [ForecasterDirect(estimator=Ridge(), lags=5, steps=5),
                          ForecasterDirectMultiVariate(estimator=Ridge(), level='l1', lags=5, steps=5)], 
                         ids = lambda fr: f'{type(fr).__name__}')
def test_check_backtesting_input_ValueError_when_Direct_forecaster_not_enough_steps(forecaster):
    """
    Test ValueError is raised in check_backtesting_input when there is not enough 
    steps to predict steps + gap in a Direct forecaster.
    """
    
    cv = TimeSeriesFold(
             steps                 = 1,
             initial_train_size    = len(y[:-12]),
             window_size           = None,
             refit                 = False,
             fixed_train_size      = True,
             gap                   = 5,
             skip_folds            = None,
             allow_incomplete_fold = True,
             return_all_indexes    = False,
         )
    
    err_msg = re.escape(
        f"When using a {type(forecaster).__name__}, the combination of steps "
        f"+ gap ({cv.steps + cv.gap}) cannot be greater than the `steps` parameter "
        f"declared when the forecaster is initialized ({forecaster.max_step})."
    )
    with pytest.raises(ValueError, match = err_msg):
        check_backtesting_input(
            forecaster        = forecaster,
            cv                = cv,
            metric            = 'mean_absolute_error',
            y                 = y,
            series            = series_wide_range,
            show_progress     = False,
            suppress_warnings = False
        )


def test_check_backtesting_input_ForecasterFoundation_no_error_when_initial_train_size_smaller_than_window_size():
    """
    Test that check_backtesting_input does NOT raise an error for
    ForecasterFoundation when initial_train_size is smaller than window_size
    (context_length). Unlike ML forecasters, context_length is an upper bound,
    not a minimum required training size.
    """
    # context_length=2048 >> len(y_foundation)=50, initial_train_size=38
    forecaster = make_forecaster(context_length=2048)
    forecaster.fit(series=y_foundation)

    cv = TimeSeriesFold(
             steps                 = 3,
             initial_train_size    = 38,  # 38 < window_size=2048, but valid
             refit                 = False,
             fixed_train_size      = False,
             gap                   = 0,
             allow_incomplete_fold = True,
             verbose               = False,
         )

    check_backtesting_input(
        forecaster        = forecaster,
        cv                = cv,
        metric            = 'mean_absolute_error',
        series            = {'y': y_foundation},
        show_progress     = False,
        suppress_warnings = False,
    )


def test_check_backtesting_input_ForecasterFoundation_ValueError_when_initial_train_size_not_correct_value():
    """
    Test ValueError is raised in check_backtesting_input for
    ForecasterFoundation when initial_train_size >= data_length, although it
    is smaller than the `window_size` (context_length), which is not a lower
    bound for ForecasterFoundation.
    """
    forecaster = make_forecaster(context_length=2048)
    forecaster.fit(series=y_foundation)

    data_length = len(y_foundation)

    cv = TimeSeriesFold(
             steps                 = 3,
             initial_train_size    = data_length,
             refit                 = False,
             fixed_train_size      = False,
             gap                   = 0,
             allow_incomplete_fold = True,
             verbose               = False,
         )

    err_msg = re.escape(
        f"`initial_train_size` must be smaller than the length of the span of "
        f"`series` ({data_length}), so that there is data left to evaluate. "
        f"Got {data_length}."
    )
    with pytest.raises(ValueError, match=err_msg):
        check_backtesting_input(
            forecaster        = forecaster,
            cv                = cv,
            metric            = 'mean_absolute_error',
            series            = {'y': y_foundation},
            show_progress     = False,
            suppress_warnings = False,
        )



@pytest.mark.parametrize("initial_train_size, gap, allow_incomplete_fold", 
                         [(40, 0, False),
                          ('2020-02-04', 5, False),
                          (45, 4, True)], 
                         ids = lambda params: f'{params}')
@pytest.mark.parametrize("forecaster_name", 
                         ['ForecasterRecursiveMultiSeries', 'ForecasterFoundation'], 
                         ids = lambda fr: f'{fr}')
def test_check_backtesting_input_no_error_when_initial_train_size_greater_than_longest_series_but_smaller_than_span(initial_train_size, gap, allow_incomplete_fold, forecaster_name):
    """
    Test no error is raised in check_backtesting_input when `series` is a dict 
    of series that do not cover the same period and `initial_train_size` (and 
    `gap` and `steps`) is greater than the length of the longest series (30) 
    but fits in the span of the series (50), over which the folds are built.
    """
    if forecaster_name == 'ForecasterRecursiveMultiSeries':
        forecaster = ForecasterRecursiveMultiSeries(estimator=Ridge(), lags=3)
    else:
        forecaster = make_forecaster(context_length=2048)

    cv = TimeSeriesFold(
             steps                 = 10,
             initial_train_size    = initial_train_size,
             refit                 = False,
             fixed_train_size      = False,
             gap                   = gap,
             allow_incomplete_fold = allow_incomplete_fold
         )

    check_backtesting_input(
        forecaster        = forecaster,
        cv                = cv,
        metric            = 'mean_absolute_error',
        series            = series_dict_dt_different_periods,
        show_progress     = False,
        suppress_warnings = False
    )
