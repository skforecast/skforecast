# Unit test integer overflow in metrics
# ==============================================================================
import pytest
import numpy as np
import pandas as pd
from skforecast.metrics import (
    crps_from_predictions,
    crps_from_quantiles,
    mean_absolute_scaled_error,
    root_mean_squared_scaled_error,
    symmetric_mean_absolute_percentage_error,
)


INTEGER_DTYPES = [
    np.int8, np.int16, np.int32, np.int64, np.uint8, np.uint16, np.uint32, np.uint64
]


@pytest.mark.parametrize("dtype", INTEGER_DTYPES)
@pytest.mark.parametrize("container", [np.array, pd.Series])
def test_smape_integer_inputs_match_float_inputs(container, dtype):
    """
    Test that subtraction, absolute values and addition do not overflow.
    """
    limits = np.iinfo(dtype)
    y_true = container([1, limits.max, limits.min, 0], dtype=dtype)
    y_pred = container([2, limits.max // 2, 1, 0], dtype=dtype)

    smape = symmetric_mean_absolute_percentage_error
    expected = smape(y_true.astype(float), y_pred.astype(float))

    assert np.isclose(smape(y_true, y_pred), expected)
    assert np.isclose(smape(y_pred, y_true), expected)


@pytest.mark.parametrize(
    "metric", [mean_absolute_scaled_error, root_mean_squared_scaled_error]
)
@pytest.mark.parametrize("dtype", INTEGER_DTYPES)
@pytest.mark.parametrize("container", [np.array, pd.Series])
def test_scaled_metrics_integer_errors_match_float_errors(metric, dtype, container):
    """
    Test that the forecast errors do not overflow before scaling.
    """
    limits = np.iinfo(dtype)
    y_true = container([limits.min], dtype=dtype)
    y_pred = container([limits.max], dtype=dtype)
    y_train = container([0, 1], dtype=dtype)

    result = metric(y_true, y_pred, y_train)
    expected = metric(y_true.astype(float), y_pred.astype(float), y_train.astype(float))

    assert np.isclose(result, expected)


@pytest.mark.parametrize("as_list", [False, True])
@pytest.mark.parametrize("container", [np.array, pd.Series])
@pytest.mark.parametrize(
    "metric, dtype, train, true, pred, expected",
    [
        (
            mean_absolute_scaled_error, np.uint16, [100, 110, 95, 105],
            [102, 98], [100.0, 101.0], 0.21428571428571427
        ),
        (
            root_mean_squared_scaled_error, np.int32,
            [200_000, 260_000, 190_000, 250_000],
            [210_000, 240_000], [220_000.0, 230_000.0], 0.15745916432444337
        ),
    ],
)
def test_scaled_metrics_integer_y_train_with_float_predictions(
    as_list, container, metric, dtype, train, true, pred, expected
):
    """
    Test that differences and their squares do not overflow within each series.
    """
    y_true = container(true, dtype=dtype)
    y_pred = container(pred)
    y_train = container(train, dtype=dtype)

    if as_list:
        # Split at a shared observation to keep the same three differences.
        y_train = [y_train[:2], y_train[1:]]
        train_float = [x.astype(float) for x in y_train]
    else:
        train_float = y_train.astype(float)

    assert np.isclose(metric(y_true, y_pred, y_train), expected)
    assert np.isclose(metric(y_true, y_pred, train_float), expected)


@pytest.mark.parametrize("dtype", INTEGER_DTYPES)
def test_crps_from_predictions_integer_inputs_match_float_inputs(dtype):
    """
    Test that differences between consecutive values in the grid do not overflow.
    """
    limits = np.iinfo(dtype)
    y_true = dtype(limits.min)
    y_pred = np.array([limits.max // 2, limits.max], dtype=dtype)

    result = crps_from_predictions(y_true, y_pred)
    expected = crps_from_predictions(float(y_true), y_pred.astype(float))

    assert np.isclose(result, expected)


@pytest.mark.parametrize("dtype", INTEGER_DTYPES)
def test_crps_from_quantiles_integer_inputs_match_float_inputs(dtype):
    """
    Test that subtracting the observation from the quantiles does not overflow.
    """
    limits = np.iinfo(dtype)
    y_true = dtype(limits.min)
    pred_quantiles = np.array([limits.max // 4, limits.max // 2], dtype=dtype)
    quantile_levels = np.array([0, 1], dtype=dtype)

    result = crps_from_quantiles(y_true, pred_quantiles, quantile_levels)
    expected = crps_from_quantiles(
        float(y_true), pred_quantiles.astype(float), quantile_levels.astype(float)
    )

    assert np.isclose(result, expected)


def test_metrics_preserve_series_alignment_and_nan_handling():
    """
    Test that Series align by index and only the scaled metrics skip missing errors.
    """
    y_true = pd.Series([1, 3], index=["a", "b"])
    y_pred = pd.Series([3, 1], index=["b", "a"])
    y_train = pd.Series([1.0, 2.0, np.nan])

    assert symmetric_mean_absolute_percentage_error(y_true, y_pred) == 0.0

    y_pred = pd.Series([3.0, np.nan], index=["b", "a"])
    assert np.isnan(symmetric_mean_absolute_percentage_error(y_true, y_pred))
    assert mean_absolute_scaled_error(y_true, y_pred, y_train) == 0.0
    assert root_mean_squared_scaled_error(y_true, y_pred, y_train) == 0.0
