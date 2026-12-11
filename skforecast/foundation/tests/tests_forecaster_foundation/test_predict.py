# Unit test predict ForecasterFoundation
# ==============================================================================
import re
import warnings
import pytest
import numpy as np
import pandas as pd
from sklearn.exceptions import NotFittedError
from skforecast.exceptions import MissingExogWarning, MissingValuesWarning

# Fixtures
from .fixtures_forecaster_foundation import (
    make_forecaster,
    y,
    y_lw,
    exog,
    exog_lw,
    exog_predict,
    exog_predict_lw,
    df_exog,
    df_exog_predict,
    series_df,
    lw_df,
    lw_dict,
)


# Tests predict — errors
# ==============================================================================

def test_predict_NotFittedError_when_not_fitted_and_no_context():
    """
    Raise NotFittedError when forecaster is not fitted and no context is
    provided.
    """
    forecaster = make_forecaster()

    err_msg = re.escape(
        "This forecaster is not fitted yet. Call `fit` with appropriate "
        "arguments before using `predict()`, or pass `context`."
    )
    with pytest.raises(NotFittedError, match=err_msg):
        forecaster.predict(steps=5)


# Tests predict — single series basic output
# ==============================================================================

def test_predict_output_when_single_series():
    """
    predict() returns a DataFrame with correct columns, length, values,
    and index continuation from the training series.
    """
    forecaster = make_forecaster()
    forecaster.fit(series=y)
    predictions = forecaster.predict(steps=5)

    assert isinstance(predictions, pd.DataFrame)
    assert list(predictions.columns) == ["level", "pred"]
    assert len(predictions) == 5
    # FakePipeline returns quantile level as value; median = 0.5
    np.testing.assert_array_almost_equal(
        predictions["pred"].values, [0.5] * 5
    )
    expected_index = pd.date_range(
        start=y.index[-1] + y.index.freq,
        periods=5,
        freq=y.index.freq,
    )
    pd.testing.assert_index_equal(predictions.index, expected_index)


# Tests predict — multi-series basic output
# ==============================================================================

def test_predict_output_when_multiseries():
    """
    predict() with a multi-series fit returns a DataFrame with n_steps × n_series
    rows, correct columns, and level values tiling series names.
    """
    forecaster = make_forecaster()
    forecaster.fit(series=series_df)
    result = forecaster.predict(steps=5)

    assert isinstance(result, pd.DataFrame)
    assert list(result.columns) == ["level", "pred"]
    assert len(result) == 5 * 2
    expected_levels = np.tile(["s1", "s2"], 5)
    np.testing.assert_array_equal(result["level"].values, expected_levels)


@pytest.mark.parametrize(
    "levels, expected_levels, expected_len",
    [
        (["s1"], {"s1"}, 5),
        ("s2", {"s2"}, 5),
    ],
    ids=["levels_list", "levels_str"],
)
def test_predict_with_levels_filter(levels, expected_levels, expected_len):
    """
    predict() with `levels` filters the output to the specified series.
    """
    forecaster = make_forecaster()
    forecaster.fit(series=series_df)
    result = forecaster.predict(steps=5, levels=levels)
    assert set(result["level"].unique()) == expected_levels
    assert len(result) == expected_len


# Tests predict — context
# ==============================================================================

def test_predict_output_when_context_provided():
    """
    When context is provided, predict() uses it as context. The forecast
    index starts from context.index[-1] + freq. context_length trimming
    must not affect the output index or values.
    """
    forecaster = make_forecaster()
    forecaster.fit(series=y)
    predictions = forecaster.predict(steps=4, context=y_lw)

    expected_index = pd.date_range(
        start=y_lw.index[-1] + y_lw.index.freq,
        periods=4,
        freq=y_lw.index.freq,
    )
    pd.testing.assert_index_equal(predictions.index, expected_index)
    np.testing.assert_array_almost_equal(
        predictions["pred"].values, [0.5] * 4
    )

    # context_length trimming must not change output
    forecaster_short = make_forecaster(context_length=10)
    forecaster_short.fit(series=y)
    predictions_short = forecaster_short.predict(steps=4, context=y_lw)
    pd.testing.assert_index_equal(predictions_short.index, expected_index)
    np.testing.assert_array_almost_equal(
        predictions_short["pred"].values, [0.5] * 4
    )


@pytest.mark.parametrize(
    "context",
    [lw_df, lw_dict],
    ids=["DataFrame", "dict"],
)
def test_predict_with_context_multiseries(context):
    """
    predict() with multi-series context (DataFrame or dict) returns
    a DataFrame with correct columns.
    """
    forecaster = make_forecaster()
    forecaster.fit(series=series_df)
    result = forecaster.predict(steps=5, context=context)
    assert isinstance(result, pd.DataFrame)
    assert list(result.columns) == ["level", "pred"]


def test_predict_zero_shot_with_context_unfitted():
    """
    predict() works in zero-shot mode when context is provided and the
    forecaster has not been fitted.
    """
    forecaster = make_forecaster()
    predictions = forecaster.predict(steps=3, context=y)
    assert isinstance(predictions, pd.DataFrame)
    assert list(predictions.columns) == ["level", "pred"]
    assert len(predictions) == 3


# Tests predict — exog
# ==============================================================================

def test_predict_with_exog_and_context_exog():
    """
    predict() accepts exog and context_exog, returning the correct output.
    Exog longer than steps is trimmed automatically.
    """
    forecaster = make_forecaster()
    forecaster.fit(series=y, exog=exog)

    # Basic exog
    predictions = forecaster.predict(steps=5, exog=exog_predict)
    assert len(predictions) == 5

    # With context + context_exog
    predictions_lw = forecaster.predict(
        steps=3,
        exog=exog_predict_lw.iloc[:3],
        context=y_lw,
        context_exog=exog_lw,
    )
    assert len(predictions_lw) == 3
    assert isinstance(predictions_lw, pd.DataFrame)

    # Exog trimmed to steps
    long_exog = pd.DataFrame(
        {"feat_a": np.arange(70, 80, dtype=float)},
        index=pd.date_range("2024-03-31", periods=10, freq="ME"),
    )
    result = forecaster.predict(steps=5, exog=long_exog)
    assert len(result) == 5


# Tests predict — does not modify input
# ==============================================================================

def test_predict_does_not_modify_input():
    """
    predict() must not modify the training series or the future exog.
    """
    forecaster = make_forecaster()
    y_copy = y.copy()
    exog_copy = exog_predict.copy()
    forecaster.fit(series=y, exog=exog)
    forecaster.predict(steps=5, exog=exog_predict)
    pd.testing.assert_series_equal(y, y_copy)
    pd.testing.assert_frame_equal(exog_predict, exog_copy)


# Tests predict with columns declared in past_only_exog
# ==============================================================================
@pytest.mark.parametrize(
    "method, kwargs",
    [
        ("predict", {}),
        ("predict_interval", {"interval": [0.1, 0.9]}),
        ("predict_quantiles", {"quantiles": [0.1, 0.5, 0.9]}),
    ],
    ids=lambda value: f"{value}",
)
def test_predict_methods_drop_future_values_of_past_only_exog(method, kwargs):
    """
    Test that, in every predict method, a column declared in `past_only_exog`
    reaches the backend as a past-only covariate when the future exog has
    all the columns, without a warning.
    """
    forecaster = make_forecaster(past_only_exog="feat_b")
    forecaster.fit(series=y, exog=df_exog)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        predictions = getattr(forecaster, method)(
            steps=5, exog=df_exog_predict, **kwargs
        )

    inputs = forecaster.estimator.adapter._pipeline.last_inputs[0]
    assert sorted(inputs["past_covariates"]) == ["feat_a", "feat_b"]
    assert sorted(inputs["future_covariates"]) == ["feat_a"]
    assert len(predictions) == 5


def test_predict_MissingExogWarning_when_exog_column_not_declared_and_not_passed():
    """
    Test that predicting without the future values of a column that is not
    declared in `past_only_exog` issues a MissingExogWarning that names it,
    and not the declared column.
    """
    forecaster = make_forecaster(past_only_exog="feat_b")
    forecaster.fit(series=y, exog=df_exog)

    warn_msg = re.escape(
        "`exog` has no future values for historical exog columns of series "
        "{'y': ['feat_a']}. They are treated as past-only covariates. Pass "
        "their future values in `exog` or, if they are not known in advance, "
        "declare the columns in `past_only_exog`."
    )
    with pytest.warns(MissingExogWarning, match=warn_msg):
        forecaster.predict(steps=5)


# Tests predict with a series without observed values in its context
# ==============================================================================
@pytest.mark.parametrize(
    "method, kwargs",
    [
        ("predict", {}),
        ("predict_interval", {"interval": [0.1, 0.9]}),
        ("predict_quantiles", {"quantiles": [0.1, 0.5, 0.9]}),
    ],
    ids=lambda value: f"{value}",
)
def test_predict_methods_output_NaN_and_MissingValuesWarning_when_context_has_no_observations(
    method, kwargs
):
    """
    Test that, in every predict method, a series whose last `context_length`
    observations are all NaN is not sent to the backend, its rows are
    returned with NaN in every prediction column, and a MissingValuesWarning
    that points to the line of the user's call names it.
    """
    series = series_df.copy()
    series.loc[series.index[-10:], "s2"] = np.nan
    forecaster = make_forecaster(context_length=10)
    forecaster.fit(series=series)

    warn_msg = re.escape(
        "Series ['s2'] have no observed values in their context: the "
        "observations used as context (the last `context_length`=10 at most) "
        "are all NaN. They are not sent to the model and their predictions "
        "are NaN."
    )
    with pytest.warns(MissingValuesWarning, match=warn_msg) as record:
        predictions = getattr(forecaster, method)(steps=5, **kwargs)

    assert len(record) == 1
    assert record[0].filename == __file__
    assert len(forecaster.estimator.adapter._pipeline.last_inputs) == 1
    value_columns = [col for col in predictions.columns if col != "level"]
    assert predictions["level"].tolist() == ["s1", "s2"] * 5
    is_s2 = predictions["level"] == "s2"
    assert predictions.loc[is_s2, value_columns].isna().all(axis=None)
    assert predictions.loc[~is_s2, value_columns].notna().all(axis=None)
