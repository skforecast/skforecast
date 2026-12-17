# Unit test backtesting_gif_creator
# ==============================================================================
import os
import re
import pytest
import numpy as np
import pandas as pd
from pathlib import Path
from skforecast.model_selection import TimeSeriesFold
from ... import backtesting_gif_creator


def test_backtesting_gif_creator_raise_error_invalid_arguments():
    """
    Test that backtesting_gif_creator raises an error when invalid 
    arguments are passed.
    """

    # Don't use interactive backends during testing

    data = pd.Series([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
    cv = TimeSeriesFold(
             initial_train_size=5,
             steps=2,
         )

    wrong_data = np.arange(10)
    err_msg = re.escape(
        f"`data` must be a pandas Series or DataFrame. Got {type(wrong_data)}."
    )
    with pytest.raises(TypeError, match=err_msg):
        backtesting_gif_creator(data=wrong_data, cv=cv)

    wrong_data = pd.DataFrame(np.arange(10))
    wrong_data.index = pd.Index(np.arange(10))
    err_msg = re.escape(
        f"`data` must have a pandas RangeIndex or DatetimeIndex. Got {type(wrong_data.index)}."
    )
    with pytest.raises(TypeError, match=err_msg):
        backtesting_gif_creator(data=wrong_data, cv=cv)

    wrong_cv = object()
    err_msg = re.escape(
        f"`cv` must be a 'TimeSeriesFold' object. Got '{type(wrong_cv).__name__}'."
    )
    with pytest.raises(TypeError, match=err_msg):
        backtesting_gif_creator(data=data, cv=wrong_cv)

    fps = -1
    err_msg = re.escape(f"`fps` must be a positive integer. Got {fps}.")
    with pytest.raises(TypeError, match=err_msg):
        backtesting_gif_creator(data=data, cv=cv, fps=fps)

    dpi = -1
    err_msg = re.escape(f"`dpi` must be a positive integer. Got {dpi}.")
    with pytest.raises(TypeError, match=err_msg):
        backtesting_gif_creator(data=data, cv=cv, dpi=dpi)

    series_to_plot = "x"
    err_msg = re.escape(
        f"`series_to_plot` must be a list of column names. Got {type(series_to_plot)}."
    )
    with pytest.raises(TypeError, match=err_msg):
        backtesting_gif_creator(data=data, cv=cv, series_to_plot=series_to_plot)

    series_to_plot = ["x"]
    err_msg = re.escape("Columns not found in `data`: ['x']")
    with pytest.raises(ValueError, match=err_msg):
        backtesting_gif_creator(data=data, cv=cv, series_to_plot=series_to_plot)

    wrong_colors = {
        "train": "#329239",
        "test": "#0d579b",
    }
    err_msg = re.escape(
        f"`colors` must contain the following keys: "
        f"{['train', 'last_window', 'gap', 'test', 'v_lines']}"
    )
    with pytest.raises(ValueError, match=err_msg):
        backtesting_gif_creator(data=data, cv=cv, colors=wrong_colors)


@pytest.mark.parametrize(
    "cv_kwargs", 
    [
        {'steps': 10, 'initial_train_size': 70},
        {'steps': 10, 'initial_train_size': 70, 'refit': True},
        {'steps': 10, 'initial_train_size': 70, 'refit': True, 'fixed_train_size': False},
        {'steps': 10, 'initial_train_size': 70, 'gap': 5},
        {'steps': 8, 'initial_train_size': 70, 'gap': 5, 'allow_incomplete_fold': False, 'refit': 2},
        {'steps': 8, 'initial_train_size': 70, 'skip_folds': 2, 'allow_incomplete_fold': False},
        {'steps': 8, 'initial_train_size': 70, 'fold_stride': 5},
        {'steps': 8, 'initial_train_size': 70, 'refit': True, 'fold_stride': 3, 'return_all_indexes': True}
    ], 
    ids=lambda cv_kwargs: f'cv_kwargs: {cv_kwargs}'
)
def test_backtesting_gif_creator_output(cv_kwargs):
    """
    Check that backtesting_gif_creator returns the expected output.
    """
    data = pd.DataFrame({
        'y': np.arange(0, 100),
        'exog': np.arange(100, 200)
    })
    cv = TimeSeriesFold(**cv_kwargs, verbose=False)
    cv_window_size = TimeSeriesFold(**cv_kwargs, window_size=5, verbose=False)

    backtesting_gif_creator(data=data['y'], cv=cv, filename="backtesting.gif", dpi=50)
    backtesting_gif_creator(data=data, cv=cv_window_size, filename="backtesting.gif", dpi=50)
    os.remove("backtesting.gif")


@pytest.mark.parametrize(
    "filename", 
    ["test_output.gif", "test_output", "test_output.png"], 
    ids=lambda filename: f'filename: {filename}'
)
def test_backtesting_gif_creator_output_returns_path_and_file(tmp_path, filename):
    """
    Test that backtesting_gif_creator returns the Path of the file it saves,
    ending in '.gif' also when `filename` has no extension or a different one.
    """
    data = pd.Series(np.arange(0, 100))
    cv = TimeSeriesFold(steps=10, initial_train_size=70, verbose=False)
    gif_file = str(tmp_path / filename)

    result = backtesting_gif_creator(data=data, cv=cv, filename=gif_file, dpi=50)

    assert isinstance(result, Path)
    assert result == tmp_path / "test_output.gif"
    assert result.exists()


@pytest.mark.parametrize(
    "index, steps", 
    [
        (pd.RangeIndex(start=0, stop=20, step=1), 1),
        (pd.RangeIndex(start=0, stop=20, step=1), 3),
        (pd.date_range(start="2020-01-01", periods=20, freq="MS"), 1),
        (pd.date_range(start="2020-01-01", periods=20, freq="MS"), 3),
        (pd.DatetimeIndex(pd.date_range("2020-01-01", periods=20, freq="D"), freq=None), 3),
    ], 
    ids=[
        'RangeIndex, steps: 1', 
        'RangeIndex, steps: 3', 
        'DatetimeIndex MS, steps: 1', 
        'DatetimeIndex MS, steps: 3', 
        'DatetimeIndex without freq, steps: 3'
    ]
)
def test_backtesting_gif_creator_test_window_covers_all_its_steps(tmp_path, monkeypatch, index, steps):
    """
    Test that the test window of each fold goes from its first observation to
    the first observation after it (one step after the series in the last
    fold), so that a test of one step is visible and all frames share the
    same x-axis limits.
    """
    from matplotlib.axes import Axes

    spans = []
    x_limits = []
    original_axvspan = Axes.axvspan
    original_set_title = Axes.set_title

    def record_axvspan(self, xmin, xmax, *args, **kwargs):
        if kwargs.get("label") == "Test":
            spans.append((xmin, xmax))
        return original_axvspan(self, xmin, xmax, *args, **kwargs)

    def record_x_limits(self, *args, **kwargs):
        x_limits.append(self.get_xlim())
        return original_set_title(self, *args, **kwargs)

    monkeypatch.setattr(Axes, "axvspan", record_axvspan)
    monkeypatch.setattr(Axes, "set_title", record_x_limits)

    data = pd.Series(np.arange(20, dtype=float), index=index)
    initial_train_size = 14
    cv = TimeSeriesFold(steps=steps, initial_train_size=initial_train_size, verbose=False)
    backtesting_gif_creator(
        data=data, cv=cv, filename=str(tmp_path / "test_window.gif"), dpi=50
    )

    if getattr(index, "freq", None) is not None:
        after_last = index[-1] + index.freq
    else:
        after_last = index[-1] + (index[-1] - index[-2])
    expected = [
        (index[start], index[start + steps] if start + steps < 20 else after_last)
        for start in range(initial_train_size, 20, steps)
    ]

    assert list(dict.fromkeys(spans)) == expected
    assert all(xmax > xmin for xmin, xmax in spans)
    assert len(set(x_limits)) == 1


def test_backtesting_gif_creator_output_custom_colors(tmp_path):
    """
    Test that backtesting_gif_creator runs without error when a valid full
    colors dict is passed.
    """
    data = pd.Series(np.arange(0, 100))
    cv = TimeSeriesFold(steps=10, initial_train_size=70, verbose=False)
    colors = {
        "train": "#00aa00",
        "last_window": "#ff9900",
        "gap": "#888888",
        "test": "#0055cc",
        "v_lines": "#111111",
    }
    gif_file = str(tmp_path / "test_colors.gif")

    result = backtesting_gif_creator(
        data=data, cv=cv, colors=colors, filename=gif_file, dpi=50
    )

    assert isinstance(result, Path)


def test_backtesting_gif_creator_output_plot_last_window(tmp_path):
    """
    Test that backtesting_gif_creator runs without error when plot_last_window
    is True and cv has a window_size set.
    """
    data = pd.Series(np.arange(0, 100))
    cv = TimeSeriesFold(steps=10, initial_train_size=70, window_size=10, verbose=False)
    gif_file = str(tmp_path / "test_last_window.gif")

    result = backtesting_gif_creator(
        data=data, cv=cv, plot_last_window=True, filename=gif_file, dpi=50
    )

    assert isinstance(result, Path)
