# Unit test check_preprocess_series
# ==============================================================================
import re
import pytest
import datetime
import numpy as np
import pandas as pd
from skforecast.exceptions import IgnoredArgumentWarning, InputTypeWarning
from skforecast.preprocessing import reshape_series_wide_to_long
from skforecast.utils import check_preprocess_series
from skforecast.utils._pandas_compat import PANDAS_GE_3
from skforecast.recursive.tests.tests_forecaster_recursive_multiseries.fixtures_forecaster_recursive_multiseries import (
    series_wide_range,
    series_wide_dt,
    series_long_dt,
    series_dict_range,
    series_dict_dt
) 


def test_TypeError_check_preprocess_series_when_series_is_not_pandas_DataFrame_or_dict():
    """
    Test TypeError is raised when series is not a pandas DataFrame or dict.
    """
    series = np.array([1, 2, 3])

    err_msg = re.escape(
        f"`series` must be a pandas DataFrame or a dict of DataFrames or Series. "
        f"Got {type(series)}."
    )
    with pytest.raises(TypeError, match = err_msg):
        check_preprocess_series(series = series)


def test_TypeError_check_preprocess_series_when_series_is_pandas_DataFrame_MultiIndex_without_datetime():
    """
    Test check_preprocess_series when `series` is a pandas DataFrame with 
    a MultiIndex without datetime in the second level.
    """
    series = pd.DataFrame({
        '1': pd.Series(np.arange(6), index=pd.MultiIndex.from_product([['a', 'b'], range(3)])),
    })

    err_msg = re.escape(
        "The second level of the MultiIndex in `series` must be a pandas "
        "DatetimeIndex with the same frequency for each series. "
        f"Found {type(series.index.levels[1])}."
    )
    with pytest.raises(TypeError, match = err_msg):
        check_preprocess_series(series=series)


def test_TypeError_check_preprocess_series_when_series_is_dict_with_no_pandas_Series_or_DataFrame():
    """
    Test TypeError is raised when series is dict not containing 
    a pandas Series or DataFrame.
    """
    series_dict = {'l1': np.array([1, 2, 3]), 'l2': pd.Series([1, 2, 3])}
    err_msg = re.escape(
        "If `series` is a dictionary, all series must be a named pandas Series "
        "or a pandas DataFrame with a single column. Review series: ['l1']"
    )
    with pytest.raises(TypeError, match = err_msg):
        check_preprocess_series(series = series_dict)


def test_ValueError_check_preprocess_series_when_series_is_dict_with_a_DataFrame_with_2_columns():
    """
    Test ValueError is raised when series is dict containing a pandas DataFrame 
    with 2 columns.
    """
    series_dict = {'l1': series_wide_dt, 'l2': series_wide_dt}
    err_msg = re.escape(
        "If `series` is a dictionary, all series must be a named pandas Series "
        "or a pandas DataFrame with a single column. Review series: 'l1'"
    )
    with pytest.raises(ValueError, match = err_msg):
        check_preprocess_series(series = series_dict)


def test_TypeError_check_preprocess_series_when_series_is_dict_with_no_DatetimeIndex_RangeIndex():
    """
    Test TypeError is raised when series is dict containing series with no
    DatetimeIndex.
    """
    series_dict = {
        'l1': pd.Series(np.arange(3), index=pd.Index([0, 1, 2])),
        'l2': pd.Series(np.arange(3), index=pd.RangeIndex(start=0, stop=3, step=1))
    }

    err_msg = re.escape(
        "If `series` is a dictionary, all series must have a Pandas "
        "RangeIndex or DatetimeIndex with the same step/frequency. "
        "Review series: ['l1']"
    )
    with pytest.raises(TypeError, match = err_msg):
        check_preprocess_series(series = series_dict)


def test_ValueError_check_preprocess_series_when_series_is_dict_with_different_freqs_or_None():
    """
    Test ValueError is raised when series is dict containing series withou frequency 
    or with DatetimeIndex but different frequencies.
    """
    series_dict = {
        'l1': pd.Series(np.arange(10)),
        'l2': pd.Series(np.arange(10))
    }
    series_dict['l1'].index = pd.date_range(start='2000-01-01', periods=10, freq='D')
    series_dict['l2'].index = pd.date_range(start='2000-01-01', periods=10, freq='D')
    series_dict['l1'].index.freq = None

    err_msg = re.escape(
        "If `series` is a dictionary, all series must have a Pandas "
        "RangeIndex or DatetimeIndex with the same step/frequency. "
        "Found series with no frequency or step."
    )
    with pytest.raises(ValueError, match = err_msg):
        check_preprocess_series(series = series_dict)
    
    series_dict = {
        'l1': pd.Series(np.arange(10)),
        'l2': pd.Series(np.arange(10))
    }
    series_dict['l1'].index = pd.date_range(start='2000-01-01', periods=10, freq='D')
    series_dict['l2'].index = pd.date_range(start='2000-01-01', periods=10, freq='2D')

    err_msg = re.escape(
        "If `series` is a dictionary, all series must have a Pandas "
        "RangeIndex or DatetimeIndex with the same step/frequency. "
        "If it is a MultiIndex DataFrame, the second level must be a DatetimeIndex "
        "with the same frequency for each series. "
        "Found frequencies: [<2 * Days>, <Day>]"
    )
    with pytest.raises(ValueError, match = err_msg):
        check_preprocess_series(series = series_dict)


@pytest.mark.parametrize("tz", [None, "Europe/Madrid"], ids=lambda tz: f"tz: {tz}")
def test_ValueError_check_preprocess_series_message_when_series_without_freq_is_tz_aware(tz):
    """
    Test the error message of a series without frequency explains how to keep
    the frequency of a timezone-aware index with pandas 3 (its `tz_convert`
    drops 'D'), and only then. The same applies to the message of a
    long-format DataFrame.
    """
    index = pd.date_range(start='2000-01-01', periods=10, freq='D', tz=tz)
    series_dict = {
        'l1': pd.Series(np.arange(10), index=index),
        'l2': pd.Series(np.arange(10), index=pd.DatetimeIndex(index.to_list()))
    }

    with pytest.raises(ValueError, match="Found series with no frequency or step") as exc_info:
        check_preprocess_series(series = series_dict)
    assert ("freq='24h'" in str(exc_info.value)) == (tz is not None and PANDAS_GE_3)

    series_long = pd.DataFrame(
        {'series_id': 'l1', 'datetime': index, 'value': np.arange(10)}
    ).set_index(['series_id', 'datetime'])

    with pytest.raises(ValueError, match="cannot be determined") as exc_info:
        check_preprocess_series(series = series_long)
    assert ("freq='24h'" in str(exc_info.value)) == (tz is not None and PANDAS_GE_3)


@pytest.mark.parametrize("index_l2, expected_freqs",
                         [(pd.date_range(start='2000-01-01', periods=10, freq='MS'), "[<Day>, <MonthBegin>]"),
                          (pd.RangeIndex(start=0, stop=10, step=1), "[1, <Day>]")], 
                         ids = ['Day and MonthBegin', 'Day and step'])
def test_ValueError_check_preprocess_series_when_series_is_dict_with_freqs_that_cannot_be_compared(index_l2, expected_freqs):
    """
    Test ValueError is raised when series is a dict with frequencies that cannot
    be compared (Day and MonthBegin, or a frequency and a step). Before, sorting
    the frequencies for the message raised a TypeError.
    """
    series_dict = {
        'l1': pd.Series(np.arange(10), index=pd.date_range(start='2000-01-01', periods=10, freq='D')),
        'l2': pd.Series(np.arange(10), index=index_l2)
    }

    err_msg = re.escape(
        f"If `series` is a dictionary, all series must have a Pandas "
        f"RangeIndex or DatetimeIndex with the same step/frequency. "
        f"If it is a MultiIndex DataFrame, the second level must be a DatetimeIndex "
        f"with the same frequency for each series. "
        f"Found frequencies: {expected_freqs}"
    )
    with pytest.raises(ValueError, match = err_msg):
        check_preprocess_series(series = series_dict)


@pytest.mark.parametrize("tz_l2, expected_tz", 
                         [('Europe/Madrid', "['Europe/Madrid', 'UTC']"),
                          (None, "[None, 'UTC']")], 
                         ids = ['UTC and Europe/Madrid', 'UTC and no time zone'])
def test_ValueError_check_preprocess_series_when_series_is_dict_with_different_time_zones(tz_l2, expected_tz):
    """
    Test ValueError is raised when series is a dict with series in different 
    time zones. Before, `fit` raised a TypeError when comparing timestamps 
    with and without time zone, and `predict` only returned the series in one 
    of the time zones.
    """
    series_dict = {
        'l1': pd.Series(np.arange(10), index=pd.date_range(start='2000-01-01', periods=10, freq='D', tz='UTC')),
        'l2': pd.Series(np.arange(10), index=pd.date_range(start='2000-01-01', periods=10, freq='D', tz=tz_l2))
    }

    err_msg = re.escape(
        f"If `series` is a dictionary, all series must have the same time "
        f"zone. Found time zones: {expected_tz}"
    )
    with pytest.raises(ValueError, match = err_msg):
        check_preprocess_series(series = series_dict)


def test_check_preprocess_series_when_series_is_dict_with_same_time_zone_from_different_objects():
    """
    Test check_preprocess_series accepts a dict of series with the same time 
    zone defined with different objects.
    """
    series_dict = {
        'l1': pd.Series(np.arange(10), index=pd.date_range(start='2000-01-01', periods=10, freq='D', tz='UTC')),
        'l2': pd.Series(np.arange(10), index=pd.date_range(start='2000-01-01', periods=10, freq='D', tz=datetime.timezone.utc))
    }

    series_dict, series_indexes = check_preprocess_series(series = series_dict)

    assert list(series_dict.keys()) == ['l1', 'l2']
    assert str(series_indexes['l1'].tz) == 'UTC'
    assert str(series_indexes['l2'].tz) == 'UTC'


dates_4 = pd.date_range(start='2000-01-01', periods=4, freq='D')
series_long_gap = pd.DataFrame(
    {'value': np.arange(8, dtype=float)},
    index=pd.MultiIndex.from_product(
        [['1', '2'], dates_4], names=['series_id', 'datetime']
    )
).drop(index=('1', '2000-01-03'))
series_long_set_index = pd.DataFrame(
    {
        'series_id': np.repeat(['a', 'b'], 4),
        'datetime': np.tile(dates_4, 2),
        'value': np.arange(8, dtype=float)
    }
).set_index(['series_id', 'datetime'])
series_long_set_index_7_series = pd.DataFrame(
    {
        'series_id': np.repeat(['a', 'b', 'c', 'd', 'e', 'f', 'g'], 4),
        'datetime': np.tile(dates_4, 7),
        'value': np.arange(28, dtype=float)
    }
).set_index(['series_id', 'datetime'])


@pytest.mark.parametrize(
    "series, series_repr",
    [
        (series_long_gap, "['1']"),
        (series_long_set_index, "['a', 'b']"),
        (series_long_set_index_7_series, "['a', 'b', 'c', 'd', 'e'] and 2 more"),
    ],
    ids=['missing date in one series', 'set_index', 'set_index, 7 series']
)
def test_ValueError_check_preprocess_series_when_series_is_DataFrame_MultiIndex_without_freq(
    series, series_repr
):
    """
    Test ValueError is raised when series is a pandas DataFrame with a MultiIndex
    and the frequency of a series cannot be determined: a date is missing in a
    series, or the dates level has no frequency because the MultiIndex was
    created with `set_index`. The message names the series (only the first 5)
    and explains how to set the frequency.
    """
    err_msg = re.escape(
        f"The frequency of series {series_repr} cannot be determined. "
        f"In a long-format `series`, each series takes its frequency "
        f"from the dates level of the MultiIndex, which has none when "
        f"the index is created with `set_index`, and its dates must be "
        f"consecutive and in ascending order. If the rows of each series "
        f"are sorted by date, no series has missing dates and the dates "
        f"of all the series together are regularly spaced, set the "
        f"frequency of the level (replace 'D' with the frequency of the "
        f"data): `series.index = series.index.set_levels("
        f"pd.DatetimeIndex(series.index.levels[1], freq='D'), level=1)`. "
        f"Otherwise, use `reshape_series_long_to_dict(series, freq='D')` "
        f"to get a dictionary of series with the frequency set (the dates "
        f"are sorted and the missing ones are added as NaN)."
    )
    with pytest.raises(ValueError, match = err_msg):
        check_preprocess_series(series=series)


def test_ValueError_check_preprocess_series_when_series_is_DataFrame_MultiIndex_different_freqs():
    """
    Test ValueError is raised when series is a pandas DataFrame with a MultiIndex
    containing series with different frequencies.
    """
    series_wide = pd.DataFrame({
            'series_id': ['1', '1', '1', '1', '2', '2', '2', '2'],
            'datetime': pd.date_range(start='2000-01-01', periods=8, freq='D'),
            'value': np.random.rand(8)
        }
    )
    series = series_wide.groupby("series_id", sort=False).apply(
        lambda x: x.set_index("datetime").asfreq("D"), include_groups=False
    )
    series = series.drop(index=('1', '2000-01-02'))
    series = series.drop(index=('1', '2000-01-03'))

    err_msg = re.escape(
        "If `series` is a dictionary, all series must have a Pandas "
        "RangeIndex or DatetimeIndex with the same step/frequency. "
        "If it is a MultiIndex DataFrame, the second level must be a DatetimeIndex "
        "with the same frequency for each series. "
        "Found frequencies: [<3 * Days>, <Day>]"
    )
    with pytest.raises(ValueError, match = err_msg):
        check_preprocess_series(series=series)


def test_ValueError_check_preprocess_series_when_all_values_in_series_dict_are_nan():
    """
    Test ValueError is raised when all values in a series dict are NaN.
    """
    series = {
        '1': pd.Series(np.arange(7), index = pd.date_range(start='2022-01-01', periods=7, freq='D')),
        '2': pd.Series([np.nan] * 7, index = pd.date_range(start='2022-01-01', periods=7, freq='D'))
    }

    err_msg = re.escape("All values of series '2' are NaN.")
    with pytest.raises(ValueError, match = err_msg):
        check_preprocess_series(series=series)
    

def test_ValueError_check_preprocess_series_when_all_series_values_are_missing_DataFrame_MultiIndex():
    """
    Test ValueError is raised when all series values are missing when series
    is a dict.
    """
    series_nan = pd.DataFrame(
        {'l1': pd.Series(np.arange(7)), 
         'l2': pd.Series([np.nan] * 7)}
    )
    series_nan.index = pd.date_range(start='2022-01-01', periods=7, freq='D')
    series_long_nan = reshape_series_wide_to_long(series_nan)

    err_msg = re.escape("All values of series 'l2' are NaN.")
    with pytest.raises(ValueError, match = err_msg):
        check_preprocess_series(series=series_long_nan)


@pytest.mark.parametrize("series", 
                         [series_wide_dt, series_long_dt],
                         ids = lambda series: f'series index type: {type(series.index)}')
def test_check_preprocess_series_when_series_is_pandas_DataFrame_wide_or_MultiIndex_datetime(series):
    """
    Test check_preprocess_series when `series` is a pandas DataFrame wide or 
    long format.
    """
    warn_msg = re.escape(
        "Passing a DataFrame (either wide or long format) as `series` requires "
        "additional internal transformations, which can increase computational "
        "time. It is recommended to use a dictionary of pandas Series instead. "
        "For more details, see: "
        "https://skforecast.org/latest/user_guides/independent-multi-time-series-forecasting.html#input-data"
    )
    with pytest.warns(InputTypeWarning, match=warn_msg):
        series_dict, series_indexes = check_preprocess_series(series=series)

    expected_series_dict = {
        '1': pd.Series(
                 data  = series_dict_dt['l1'].to_numpy(),
                 index = pd.date_range(start='2000-01-01', periods=50, freq='D'),
                 name  ='1'
             ),
        '2': pd.Series(
                 data  = series_dict_dt['l2'].to_numpy(),
                 index = pd.date_range(start='2000-01-01', periods=50, freq='D'),
                 name  ='2'
             ),
    }

    expected_series_indexes = {
        col: pd.date_range(start='2000-01-01', periods=len(series_long_dt.loc[col]), freq='D')
        for col in series_long_dt.index.levels[0]
    }

    assert isinstance(series_dict, dict)
    assert list(series_dict.keys()) == ['1', '2']
    for k, v in series_dict.items():
        pd.testing.assert_series_equal(series_dict[k], expected_series_dict[k])
        assert k == v.name

    assert isinstance(series_indexes, dict)
    assert list(series_indexes.keys()) == ['1', '2']
    for k in series_indexes:
        pd.testing.assert_index_equal(series_indexes[k], expected_series_indexes[k])
        assert series_indexes[k].freq == expected_series_indexes[k].freq


def test_check_preprocess_series_when_series_is_pandas_DataFrame_MultiIndex_datetime_with_two_columns():
    """
    Test check_preprocess_series when `series` is a pandas DataFrame with a MultiIndex
    containing two columns.
    """
    series_long_dt_two_columns = series_long_dt.copy()
    series_long_dt_two_columns['value_2'] = series_long_dt_two_columns['value']

    warn_msg = re.escape(
        "`series` DataFrame has multiple columns. Only the values of "
        "first column, 'value', will be used as series values. "
        "All other columns will be ignored."
    )
    with pytest.warns(IgnoredArgumentWarning, match=warn_msg):
        series_dict, series_indexes = check_preprocess_series(series=series_long_dt_two_columns)

    expected_series_dict = {
        '1': pd.Series(
                 data  = series_dict_dt['l1'].to_numpy(),
                 index = pd.date_range(start='2000-01-01', periods=50, freq='D'),
                 name  ='1'
             ),
        '2': pd.Series(
                 data  = series_dict_dt['l2'].to_numpy(),
                 index = pd.date_range(start='2000-01-01', periods=50, freq='D'),
                 name  ='2'
             ),
    }

    expected_series_indexes = {
        col: pd.date_range(start='2000-01-01', periods=len(series_long_dt_two_columns.loc[col]), freq='D')
        for col in series_long_dt_two_columns.index.levels[0]
    }

    assert isinstance(series_dict, dict)
    assert list(series_dict.keys()) == ['1', '2']
    for k, v in series_dict.items():
        pd.testing.assert_series_equal(series_dict[k], expected_series_dict[k])
        assert k == v.name

    assert isinstance(series_indexes, dict)
    assert list(series_indexes.keys()) == ['1', '2']
    for k in series_indexes:
        pd.testing.assert_index_equal(series_indexes[k], expected_series_indexes[k])
        assert series_indexes[k].freq == expected_series_indexes[k].freq


@pytest.mark.parametrize("series", 
                         [series_wide_range, series_dict_range],
                         ids = lambda series: f'series type: {type(series)}')
def test_check_preprocess_series_when_series_is_DataFrame_or_dict_with_RangeIndex(series):
    """
    Test check_preprocess_series when `series` is a dict or a pandas DataFrame with
    a RangeIndex.
    """
    if isinstance(series, pd.DataFrame):
        series = series.rename(columns={'1': 'l1', '2': 'l2'})
    
    series_dict, series_indexes = check_preprocess_series(series=series)

    expected_series_dict = {
        'l1': pd.Series(
                  data  = series_dict_range['l1'].to_numpy(),
                  index = pd.RangeIndex(start=0, stop=len(series_dict_range['l1']), step=1),
                  name  ='l1'
              ),
        'l2': pd.Series(
                  data  = series_dict_range['l2'].to_numpy(),
                  index = pd.RangeIndex(start=0, stop=len(series_dict_range['l2']), step=1),
                  name  ='l2'
              ),
    }

    expected_series_indexes = {
        k: v.index
        for k, v in expected_series_dict.items()
    }
    
    assert isinstance(series_dict, dict)
    assert list(series_dict.keys()) == ['l1', 'l2']
    for k in series_dict:
        pd.testing.assert_series_equal(series_dict[k], expected_series_dict[k])
        assert k == series_dict[k].name

    indexes_step = [f'{v.index.step}' for v in series_dict.values()]
    assert len(set(indexes_step)) == 1

    assert isinstance(series_indexes, dict)
    assert list(series_indexes.keys()) == ['l1', 'l2']
    for k in series_indexes:
        pd.testing.assert_index_equal(series_indexes[k], expected_series_indexes[k])
        assert series_indexes[k].step == expected_series_indexes[k].step


def test_check_preprocess_series_when_series_is_dict_with_a_pandas_Series_and_a_DataFrame():
    """
    Test check_preprocess_series when `series` is a dict containing a pandas Series
    and a pandas DataFrame with a single column.
    """
    series_dict = series_dict_dt.copy()
    series_dict['l2'] = series_dict['l2'].to_frame()

    series_dict, series_indexes = check_preprocess_series(series=series_dict)

    expected_series_dict = {
        'l1': pd.Series(
                  data  = series_dict['l1'].to_numpy(),
                  index = pd.date_range(start='2000-01-01', periods=len(series_dict['l1']), freq='D'),
                  name  ='l1'
              ),
        'l2': pd.Series(
                  data  = series_dict['l2'].to_numpy(),
                  index = pd.date_range(start='2000-01-01', periods=len(series_dict['l2']), freq='D'),
                  name  ='l2'
              ),
    }

    expected_series_indexes = {
        k: v.index
        for k, v in expected_series_dict.items()
    }
    
    assert isinstance(series_dict, dict)
    assert list(series_dict.keys()) == ['l1', 'l2']
    for k in series_dict:
        pd.testing.assert_series_equal(series_dict[k], expected_series_dict[k])
        assert k == series_dict[k].name

    indexes_freq = [f'{v.index.freq}' for v in series_dict.values()]
    assert len(set(indexes_freq)) == 1

    assert isinstance(series_indexes, dict)
    assert list(series_indexes.keys()) == ['l1', 'l2']
    for k in series_indexes:
        pd.testing.assert_index_equal(series_indexes[k], expected_series_indexes[k])
        assert series_indexes[k].freq == expected_series_indexes[k].freq


dates_3 = pd.date_range(start='2020-01-01', periods=3, freq='D')
series_long_ids_not_sorted = pd.DataFrame(
    {'value': [1., 2., 3., 4., 5., 6.]},
    index=pd.MultiIndex.from_product(
        [['b', 'a'], dates_3], names=['series_id', 'datetime']
    )
)
series_long_levels_not_sorted = pd.concat(
    {
        'b': pd.DataFrame({'value': [1., 2., 3.]}, index=dates_3),
        'a': pd.DataFrame({'value': [4., 5., 6.]}, index=dates_3)
    },
    names=['series_id', 'datetime']
)
series_long_unused_ids = pd.DataFrame(
    {'value': [1., 2., 3., 4., 5., 6., 7., 8., 9.]},
    index=pd.MultiIndex.from_product(
        [['b', 'a', 'c'], dates_3], names=['series_id', 'datetime']
    )
).loc[['b', 'a']]
series_long_categorical_ids = pd.DataFrame(
    {'value': [1., 2., 3., 4., 5., 6.]},
    index=pd.MultiIndex.from_product(
        [pd.CategoricalIndex(['b', 'a'], categories=['b', 'a', 'z']), dates_3],
        names=['series_id', 'datetime']
    )
)
series_long_Float64 = series_long_ids_not_sorted.astype({'value': 'Float64'})
series_long_freq_set_in_level = pd.DataFrame(
    {
        'series_id': np.repeat(['b', 'a'], 3),
        'datetime': np.tile(dates_3, 2),
        'value': [1., 2., 3., 4., 5., 6.]
    }
).set_index(['series_id', 'datetime'])
series_long_freq_set_in_level.index = series_long_freq_set_in_level.index.set_levels(
    pd.DatetimeIndex(series_long_freq_set_in_level.index.levels[1], freq='D'), level=1
)


@pytest.mark.parametrize(
    "series, expected_keys, expected_dtype",
    [
        (series_long_ids_not_sorted, ['a', 'b'], 'float64'),
        (series_long_levels_not_sorted, ['a', 'b'], 'float64'),
        (series_long_unused_ids, ['a', 'b'], 'float64'),
        (series_long_categorical_ids, ['b', 'a'], 'float64'),
        (series_long_Float64, ['a', 'b'], 'Float64'),
        (series_long_freq_set_in_level, ['a', 'b'], 'float64'),
    ],
    ids=[
        'rows not sorted by ID', 'levels not sorted', 'unused ids',
        'categorical ids', 'Float64 values', 'set_index and freq set in the level'
    ]
)
def test_check_preprocess_series_when_series_is_DataFrame_MultiIndex_edge_cases(
    series, expected_keys, expected_dtype
):
    """
    Test check_preprocess_series with a long-format DataFrame whose IDs are not
    sorted (in the rows, or in the levels of the MultiIndex as `pd.concat` of a
    dict leaves them), have unused levels or are categorical (with unused
    categories), whose values have an extension dtype, or whose MultiIndex was
    created with `set_index` and got the frequency set in the dates level
    afterwards, as the error message for a level without one explains. The
    series are returned in the order of the IDs (the order of the categories
    when they are categorical), only for the IDs with rows, with the dtype of
    the values and the frequency of the dates. The output shares no memory with
    the input, which is not modified.
    """
    series_copy = series.copy()
    with pytest.warns(InputTypeWarning):
        series_dict, series_indexes = check_preprocess_series(series=series)

    expected_series_dict = {
        'a': pd.Series(
                 data  = pd.array([4., 5., 6.], dtype=expected_dtype),
                 index = pd.date_range(start='2020-01-01', periods=3, freq='D'),
                 name  = 'a'
             ),
        'b': pd.Series(
                 data  = pd.array([1., 2., 3.], dtype=expected_dtype),
                 index = pd.date_range(start='2020-01-01', periods=3, freq='D'),
                 name  = 'b'
             ),
    }

    assert list(series_dict.keys()) == expected_keys
    assert list(series_indexes.keys()) == expected_keys
    for k in expected_keys:
        pd.testing.assert_series_equal(series_dict[k], expected_series_dict[k])
        assert series_dict[k].index.freq == expected_series_dict[k].index.freq
        pd.testing.assert_index_equal(series_indexes[k], expected_series_dict[k].index)
        assert not np.shares_memory(series_dict[k].to_numpy(), series['value'].to_numpy())
    pd.testing.assert_frame_equal(series, series_copy)


def test_check_preprocess_series_when_series_is_DataFrame_MultiIndex_with_duplicated_first_column():
    """
    Test check_preprocess_series with a long-format DataFrame whose first column
    name is duplicated: only the values of the first column are used.
    """
    series = series_long_ids_not_sorted.assign(other=0.)
    series.columns = ['value', 'value']

    with pytest.warns(IgnoredArgumentWarning):
        series_dict, _ = check_preprocess_series(series=series)

    expected_series_dict = {
        'a': pd.Series([4., 5., 6.], index=dates_3, name='a'),
        'b': pd.Series([1., 2., 3.], index=dates_3, name='b'),
    }

    assert list(series_dict.keys()) == ['a', 'b']
    for k in ['a', 'b']:
        pd.testing.assert_series_equal(series_dict[k], expected_series_dict[k])
        assert series_dict[k].index.freq == expected_series_dict[k].index.freq
