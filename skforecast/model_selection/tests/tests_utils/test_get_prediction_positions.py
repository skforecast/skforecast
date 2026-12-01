# Unit test _get_prediction_positions
# ==============================================================================
import warnings
import pytest
import numpy as np
import pandas as pd
from skforecast.exceptions import MissingValuesWarning
from skforecast.model_selection._utils import _get_prediction_positions


def test_get_prediction_positions_output_when_all_dates_in_index():
    """
    Test that the positions in the index of the series of the predicted dates
    are returned, repeated dates included, with no date missing and no warning.
    """
    index = pd.date_range('2020-01-01', periods=10, freq='D')
    prediction_index = index[[5, 6, 6, 7, 9]]

    with warnings.catch_warnings():
        warnings.simplefilter('error')
        positions, is_missing = _get_prediction_positions(
                                    index            = index,
                                    prediction_index = prediction_index
                                )

    np.testing.assert_array_equal(positions, np.array([5, 6, 6, 7, 9]))
    np.testing.assert_array_equal(is_missing, np.array([False] * 5))


@pytest.mark.parametrize(
    'tz',
    [None, 'UTC'],
    ids=lambda tz: f'tz: {tz}'
)
def test_get_prediction_positions_MissingValuesWarning_when_dates_not_in_index(tz):
    """
    Test that the predicted dates that are not in the index of the series are
    returned as missing (position -1) with a MissingValuesWarning that counts
    each date once, also when it is repeated (several series or overlapping
    folds). Without a time zone, or in UTC, the warning points to the
    frequency of the index.
    """
    index = pd.date_range('2020-01-01', periods=10, freq='D', tz=tz)
    prediction_index = pd.DatetimeIndex(
        ['2020-01-08', '2020-01-09 01:00', '2020-01-09 01:00', '2020-01-10 01:00']
    ).tz_localize(tz)

    with pytest.warns(MissingValuesWarning) as record:
        positions, is_missing = _get_prediction_positions(
                                    index            = index,
                                    prediction_index = prediction_index
                                )

    first_date = pd.Timestamp('2020-01-09 01:00', tz=tz)
    expected_message = (
        f"The index of the series does not contain 2 of the predicted dates "
        f"(the first is {first_date}): their true values are unknown, so their "
        f"`y_true` and `step` are NaN and they are left out of the metrics. The "
        f"predicted dates are generated from the frequency of the index: check "
        f"that it describes how the index advances."
    )

    assert len(record) == 1
    assert record[0].message.message == expected_message
    np.testing.assert_array_equal(positions, np.array([7, -1, -1, -1]))
    np.testing.assert_array_equal(is_missing, np.array([False, True, True, True]))


def test_get_prediction_positions_MissingValuesWarning_with_time_zone():
    """
    Test that, with a time zone that has daylight saving time changes, the
    warning says that the usual cause is a daylight saving time change and how
    to avoid it.
    """
    index = pd.date_range(
        '2021-03-25 01:00', periods=5, freq='D', tz='Europe/Madrid'
    )
    prediction_index = pd.DatetimeIndex(
        [index[2], index[3] + np.timedelta64(1, 'h')]
    )

    with pytest.warns(MissingValuesWarning) as record:
        positions, is_missing = _get_prediction_positions(
                                    index            = index,
                                    prediction_index = prediction_index
                                )

    expected_message = (
        "The index of the series does not contain 1 of the predicted dates "
        "(the first is 2021-03-28 03:00:00+02:00): their true values are "
        "unknown, so their `y_true` and `step` are NaN and they are left out of "
        "the metrics. With a time zone, this usually happens when a fold "
        "crosses a daylight saving time change. If the dates advance in fixed "
        "UTC steps, set the frequency with `index.freq = '24h'` (daily) or "
        "`'168h'` (weekly), not with `asfreq`, which keeps 'D' with pandas 2; "
        "if they follow the local calendar, remove the time zone "
        "(`tz_localize(None)`) and set the frequency again."
    )

    assert len(record) == 1
    assert record[0].message.message == expected_message
    np.testing.assert_array_equal(positions, np.array([2, -1]))
    np.testing.assert_array_equal(is_missing, np.array([False, True]))
