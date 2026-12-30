# Unit test root_mean_squared_scaled_error
# ==============================================================================
import re
import pytest
import numpy as np
import pandas as pd
from skforecast.metrics import root_mean_squared_scaled_error


def test_root_mean_squared_scaled_error_input_types():
    """
    Test input types of root_mean_squared_scaled_error.
    """
    y_true = np.array([1.0, 2.0, 3.0, 4.0])
    y_pred = np.array([1.1, 1.9, 3.2, 3.8])
    y_train = np.array([0.5, 1.5, 2.5, 3.5, 4.5])

    err_msg = re.escape("`y_true` must be a pandas Series or numpy ndarray")
    with pytest.raises(TypeError, match = err_msg):
        root_mean_squared_scaled_error([1, 2, 3], y_pred, y_train)
    
    err_msg = re.escape("`y_pred` must be a pandas Series or numpy ndarray")
    with pytest.raises(TypeError, match = err_msg):
        root_mean_squared_scaled_error(y_true, [1, 2, 3], y_train)
    
    err_msg = re.escape("`y_train` must be a list, pandas Series or numpy ndarray")
    with pytest.raises(TypeError, match = err_msg):
        root_mean_squared_scaled_error(y_true, y_pred, 'not_valid_input')
    
    err_msg = re.escape(
        ("When `y_train` is a list, each element must be a pandas Series "
         "or numpy ndarray")
    )
    with pytest.raises(TypeError, match = err_msg):
        root_mean_squared_scaled_error(y_true, y_pred, [1, 2, 3])


def test_root_mean_squared_scaled_error_input_length():
    """
    Test input lengths of root_mean_squared_scaled_error.
    """
    y_true = np.array([1.0, 2.0, 3.0, 4.0])
    y_pred = np.array([1.1, 1.9, 3.2])
    y_train = np.array([0.5, 1.5, 2.5, 3.5, 4.5])

    err_msg = re.escape("`y_true` and `y_pred` must have the same length")
    with pytest.raises(ValueError, match = err_msg):
        root_mean_squared_scaled_error(y_true, y_pred, y_train)

    err_msg = re.escape("`y_true` and `y_pred` must have the same length")
    with pytest.raises(ValueError, match = err_msg):
        root_mean_squared_scaled_error(y_true, y_pred, y_train)


def test_root_mean_squared_scaled_error_empty_input():
    """
    Test empty input of root_mean_squared_scaled_error.
    """
    y_true = np.array([1.0, 2.0, 3.0, 4.0])
    y_pred = np.array([1.1, 1.9, 3.2, 3.8])
    y_train = np.array([0.5, 1.5, 2.5, 3.5, 4.5])

    err_msg = re.escape("`y_true` and `y_pred` must have at least one element")
    with pytest.raises(ValueError, match = err_msg):
        root_mean_squared_scaled_error(np.array([]), np.array([]), y_train)


def test_root_mean_squared_scaled_error_output():
    """
    Test input types of root_mean_squared_scaled_error.
    """
    y_true = np.array([1.0, 2.0, 3.0, 4.0])
    y_pred = np.array([1.1, 1.9, 3.2, 3.8])
    y_train = np.array([0.5, 1.5, 2.5, 3.5, 4.5])

    expected_rmsse = np.sqrt(np.mean((y_true - y_pred) ** 2)) / np.sqrt(np.mean(np.diff(y_train) ** 2))
    
    assert np.isclose(root_mean_squared_scaled_error(y_true, y_pred, y_train), expected_rmsse)
    

def test_pandas_series_input():
    """
    Test pandas Series input of root_mean_squared_scaled_error.
    """
    y_true = np.array([1.0, 2.0, 3.0, 4.0])
    y_pred = np.array([1.1, 1.9, 3.2, 3.8])
    y_train = np.array([0.5, 1.5, 2.5, 3.5, 4.5])
    y_true_series = pd.Series(y_true)
    y_pred_series = pd.Series(y_pred)
    y_train_series = pd.Series(y_train)
    
    expected_rmsse = np.sqrt(np.mean((y_true - y_pred) ** 2)) / np.sqrt(np.mean(np.diff(y_train) ** 2))
    
    assert np.isclose(root_mean_squared_scaled_error(y_true_series, y_pred_series, y_train_series), expected_rmsse)


@pytest.mark.parametrize(
    "container", [np.array, pd.Series], ids=lambda x: f"container: {x.__name__}"
)
@pytest.mark.parametrize(
    "y_train_as_list", [False, True], ids=lambda x: f"y_train_as_list: {x}"
)
def test_root_mean_squared_scaled_error_output_when_integer_y_train(
    y_train_as_list, container
):
    """
    Test the output with float predictions and an integer `y_train` whose
    differences, or their squares, do not fit in its dtype. As a list, the
    two series share an observation to keep the same differences.
    """
    y_true = container([210_000, 240_000], dtype="int32")
    y_pred = container([220_000.0, 230_000.0])
    y_train = container([200_000, 260_000, 190_000, 250_000], dtype="int32")
    if y_train_as_list:
        y_train = [y_train[:2], y_train[1:]]

    result = root_mean_squared_scaled_error(y_true, y_pred, y_train)

    assert np.isclose(result, 0.15745916432444337)


def test_root_mean_squared_scaled_error_output_when_integer_predictions():
    """
    Test the output when `y_true` and `y_pred` are integers and their
    difference does not fit in their dtype.
    """
    y_true = np.array([100], dtype="int8")
    y_pred = np.array([-100], dtype="int8")
    y_train = np.array([0.0, 1.0])

    result = root_mean_squared_scaled_error(y_true, y_pred, y_train)

    assert np.isclose(result, 200.0)


def test_root_mean_squared_scaled_error_aligns_series_by_index():
    """
    Test that two pandas Series are compared by index, not by position.
    """
    y_true = pd.Series([1, 3], index=["a", "b"])
    y_pred = pd.Series([3, 1], index=["b", "a"])
    y_train = pd.Series([1, 2, 4])

    assert root_mean_squared_scaled_error(y_true, y_pred, y_train) == 0.0
