# Unit test predict_bootstrapping ForecasterRecursive
# ==============================================================================
import re
import pytest
import numpy as np
import pandas as pd
from sklearn.exceptions import NotFittedError
from sklearn.compose import TransformedTargetRegressor
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer
from sklearn.preprocessing import StandardScaler
from lightgbm import LGBMRegressor
from catboost import CatBoostRegressor

from skforecast.preprocessing import RollingFeatures
from skforecast.preprocessing import TimeSeriesDifferentiator
from skforecast.recursive import ForecasterRecursive

# Fixtures
from .fixtures_forecaster_recursive import y
from .fixtures_forecaster_recursive import exog
from .fixtures_forecaster_recursive import exog_predict
from .fixtures_forecaster_recursive import data  # to test results when using differentiation


def test_predict_bootstrapping_NotFittedError_when_fitted_is_False():
    """
    Test NotFittedError is raised when fitted is False.
    """
    forecaster = ForecasterRecursive(LinearRegression(), lags=3)

    err_msg = re.escape(
        "This Forecaster instance is not fitted yet. Call `fit` with "
        "appropriate arguments before using predict."
    )
    with pytest.raises(NotFittedError, match = err_msg):
        forecaster.predict_bootstrapping(steps=1)


@pytest.mark.parametrize("use_binned_residuals", [True, False], 
                         ids=lambda binned: f'use_binned_residuals: {binned}')
def test_predict_bootstrapping_ValueError_when_out_sample_residuals_is_None(use_binned_residuals):
    """
    Test ValueError is raised when use_in_sample_residuals=False and
    out sample residuals is None.
    """
    forecaster = ForecasterRecursive(LinearRegression(), lags=3)
    forecaster.fit(y=pd.Series(np.arange(10)))

    if use_binned_residuals:
        literal = "out_sample_residuals_by_bin_"
    else:
        literal = "out_sample_residuals_"

    err_msg = re.escape(
        f"`forecaster.{literal}` is either None or empty. Use "
        f"`use_in_sample_residuals = True` or the "
        f"`set_out_sample_residuals()` method before predicting."
    )
    with pytest.raises(ValueError, match = err_msg):
        forecaster.predict_bootstrapping(
            steps=1, use_in_sample_residuals=False, use_binned_residuals=use_binned_residuals
        )


def test_predict_bootstrapping_output_when_forecaster_is_LinearRegression_exog_steps_is_1_in_sample_residuals_is_True():
    """
    Test output of predict_bootstrapping when estimator is LinearRegression and
    1 step ahead is predicted with exog using in-sample residuals.
    """
    forecaster = ForecasterRecursive(LinearRegression(), lags=3)
    forecaster.fit(y=y, exog=exog, store_in_sample_residuals=True)
    results = forecaster.predict_bootstrapping(
        steps=1, n_boot=4, exog=exog_predict, use_in_sample_residuals=True, use_binned_residuals=False
    )

    expected = pd.DataFrame(
                   data    = np.array([[0.73973959, 0.58492661, 0.20772943, 0.54529631]]),
                   columns = [f"pred_boot_{i}" for i in range(4)],
                   index   = pd.RangeIndex(start=50, stop=51)
               )

    pd.testing.assert_frame_equal(expected, results)


def test_predict_bootstrapping_output_when_forecaster_is_LinearRegression_exog_steps_is_2_in_sample_residuals_is_True():
    """
    Test output of predict_bootstrapping when estimator is LinearRegression and
    2 steps ahead are predicted with exog using in-sample residuals.
    """
    forecaster = ForecasterRecursive(LinearRegression(), lags=3)
    forecaster.fit(y=y, exog=exog, store_in_sample_residuals=True)
    results = forecaster.predict_bootstrapping(
        steps=2, n_boot=4, exog=exog_predict, use_in_sample_residuals=True, use_binned_residuals=False
    )

    expected = pd.DataFrame(
                   data    = np.array(
                                 [[0.73973959, 0.58492661, 0.20772943, 0.54529631],
                                  [0.19861311, 0.09020108, 0.38592691, 0.69637052]]
                             ),
                   columns = [f"pred_boot_{i}" for i in range(4)],
                   index   = pd.RangeIndex(start=50, stop=52)
               )

    pd.testing.assert_frame_equal(expected, results)


def test_predict_bootstrapping_output_when_forecaster_is_LinearRegression_exog_steps_is_1_in_sample_residuals_is_False():
    """
    Test output of predict_bootstrapping when estimator is LinearRegression and
    1 step ahead is predicted with exog using out-sample residuals.
    """
    forecaster = ForecasterRecursive(LinearRegression(), lags=3)
    forecaster.fit(y=y, exog=exog, store_in_sample_residuals=True)
    forecaster.out_sample_residuals_ = forecaster.in_sample_residuals_
    results = forecaster.predict_bootstrapping(
        steps=1, n_boot=4, exog=exog_predict, use_in_sample_residuals=False, use_binned_residuals=False
    )

    expected = pd.DataFrame(
                   data    = np.array([[0.73973959, 0.58492661, 0.20772943, 0.54529631]]),
                   columns = [f"pred_boot_{i}" for i in range(4)],
                   index   = pd.RangeIndex(start=50, stop=51)
               )

    pd.testing.assert_frame_equal(expected, results)


def test_predict_bootstrapping_output_when_forecaster_is_LinearRegression_exog_steps_is_2_in_sample_residuals_is_False():
    """
    Test output of predict_bootstrapping when estimator is LinearRegression and
    2 steps ahead are predicted with exog using out-sample residuals.
    """
    forecaster = ForecasterRecursive(LinearRegression(), lags=3)
    forecaster.fit(y=y, exog=exog, store_in_sample_residuals=True)
    forecaster.out_sample_residuals_ = forecaster.in_sample_residuals_
    results = forecaster.predict_bootstrapping(
        steps=2, n_boot=4, exog=exog_predict, use_in_sample_residuals=False, use_binned_residuals=False
    )
    
    expected = pd.DataFrame(
                   data    = np.array(
                                 [[0.73973959, 0.58492661, 0.20772943, 0.54529631],
                                  [0.19861311, 0.09020108, 0.38592691, 0.69637052]]
                             ),
                   columns = [f"pred_boot_{i}" for i in range(4)],
                   index   = pd.RangeIndex(start=50, stop=52)
               )

    pd.testing.assert_frame_equal(expected, results)


def test_predict_bootstrapping_output_when_forecaster_is_LinearRegression_steps_is_2_in_sample_residuals_True_exog_and_transformer_fixed_to_zero():
    """
    Test output of predict_bootstrapping when estimator is LinearRegression,
    2 steps are predicted, using in-sample residuals, exog is included, both
    inputs are transformed and in-sample residuals are fixed to 0.
    """
    forecaster = ForecasterRecursive(
                     estimator        = LinearRegression(),
                     lags             = 3,
                     transformer_y    = StandardScaler(),
                     transformer_exog = StandardScaler(),
                 )
    forecaster.fit(y=y, exog=exog, store_in_sample_residuals=True)
    forecaster.in_sample_residuals_ = np.full_like(forecaster.in_sample_residuals_, fill_value=0)
    results = forecaster.predict_bootstrapping(
        steps=2, exog=exog_predict, n_boot=4, use_in_sample_residuals=True, use_binned_residuals=False
    )
    
    expected = pd.DataFrame(
                   data = np.array([[0.67998879, 0.67998879, 0.67998879, 0.67998879],
                                    [0.46135022, 0.46135022, 0.46135022, 0.46135022]]),
                   columns = [f"pred_boot_{i}" for i in range(4)],
                   index   = pd.RangeIndex(start=50, stop=52)
               )
    
    pd.testing.assert_frame_equal(expected, results)


def test_predict_bootstrapping_output_when_forecaster_is_LinearRegression_steps_is_2_in_sample_residuals_True_exog_and_transformer():
    """
    Test output of predict_bootstrapping when estimator is LinearRegression,
    2 steps are predicted, using in-sample residuals, exog is included and both
    inputs are transformed.
    """
    forecaster = ForecasterRecursive(
                     estimator        = LinearRegression(),
                     lags             = 3,
                     transformer_y    = StandardScaler(),
                     transformer_exog = StandardScaler()
                 )
    forecaster.fit(y=y, exog=exog, store_in_sample_residuals=True)
    results = forecaster.predict_bootstrapping(
        steps=2, exog=exog_predict, n_boot=4, use_in_sample_residuals=True, use_binned_residuals=False
    )
    
    expected = pd.DataFrame(
                   data    = np.array(
                                 [[0.73973959, 0.58492661, 0.20772943, 0.54529631],
                                  [0.19861311, 0.09020108, 0.38592691, 0.69637052]]
                             ),
                   columns = [f"pred_boot_{i}" for i in range(4)],
                   index   = pd.RangeIndex(start=50, stop=52)
                )

    pd.testing.assert_frame_equal(expected, results)


def test_predict_bootstrapping_output_when_forecaster_is_LinearRegression_and_differentiation_is_1():
    """
    Test output of predict_bootstrapping when estimator is LinearRegression and
    differentiation is 1.
    """
    # Data differentiated
    differentiator = TimeSeriesDifferentiator(order=1)
    data_diff = differentiator.fit_transform(data.to_numpy())
    data_diff = pd.Series(data_diff, index=data.index).dropna()

    # Simulated exogenous variable
    rng = np.random.default_rng(9876)
    exog = pd.Series(
        rng.normal(loc=0, scale=1, size=len(data)), index=data.index, name='exog'
    )
    exog_diff = exog.iloc[1:]
    end_train = '2003-03-01 23:59:00'
    steps = len(data.loc[end_train:])

    forecaster_1 = ForecasterRecursive(estimator=LinearRegression(), lags=15)
    forecaster_1.fit(
        y=data_diff.loc[:end_train], exog=exog_diff.loc[:end_train], store_in_sample_residuals=True
    )
    boot_predictions_diff = forecaster_1.predict_bootstrapping(
                                steps=steps,
                                exog=exog_diff.loc[end_train:],
                                n_boot=10,
                                use_in_sample_residuals=True,
                                use_binned_residuals=False
                            )
    last_value_train = data.loc[:end_train].iloc[[-1]]
    boot_predictions_1 = boot_predictions_diff.copy()
    boot_predictions_1.loc[last_value_train.index[0]] = last_value_train.values[0]
    boot_predictions_1 = boot_predictions_1.sort_index()
    boot_predictions_1 = boot_predictions_1.cumsum(axis=0).iloc[1:,]
    boot_predictions_1 = boot_predictions_1.asfreq('MS')

    forecaster_2 = ForecasterRecursive(estimator=LinearRegression(), lags=15, differentiation=1)
    forecaster_2.fit(
        y=data.loc[:end_train], exog=exog.loc[:end_train], store_in_sample_residuals=True
    )
    boot_predictions_2 = forecaster_2.predict_bootstrapping(
                            steps  = steps,
                            exog   = exog_diff.loc[end_train:],
                            n_boot = 10,
                            use_in_sample_residuals=True,
                            use_binned_residuals=False
                        )

    pd.testing.assert_frame_equal(boot_predictions_1, boot_predictions_2)


def test_predict_bootstrapping_output_when_window_features():
    """
    Test output of predict_bootstrapping when estimator is LGBMRegressor and
    4 steps ahead are predicted with exog and window features using in-sample residuals.
    """
    y_datetime = y.copy()
    y_datetime.index = pd.date_range(start="2001-01-01", periods=len(y), freq="D")
    exog_datetime = exog.copy()
    exog_datetime.index = pd.date_range(start="2001-01-01", periods=len(exog), freq="D")
    exog_predict_datetime = exog_predict.copy()
    exog_predict_datetime.index = pd.date_range(
        start="2001-02-20", periods=len(exog_predict), freq="D"
    )
    rolling = RollingFeatures(stats=["mean", "sum"], window_sizes=[3, 5])
    forecaster = ForecasterRecursive(
        LGBMRegressor(verbose=-1, random_state=123), lags=3, window_features=rolling
    )
    forecaster.fit(y=y_datetime, exog=exog_datetime, store_in_sample_residuals=True)
    results = forecaster.predict_bootstrapping(
        steps=4, n_boot=10, exog=exog_predict_datetime, 
        use_in_sample_residuals=True, use_binned_residuals=False
    )

    expected = pd.DataFrame(
        {
            "pred_boot_0": [
                0.6186600380569245,
                0.6900186013644649,
                0.8408282633075403,
                0.8032924564243346,
            ],
            "pred_boot_1": [
                0.42315363705470854,
                0.11561840000000001,
                0.19541731499950848,
                0.4660477121548786,
            ],
            "pred_boot_2": [
                0.5445935870547085,
                0.32295891,
                0.07715502499950788,
                0.7328617945778811,
            ],
            "pred_boot_3": [
                0.6327954979044996,
                0.38473752499950825,
                0.3507077105230617,
                0.31049477857517366,
            ],
            "pred_boot_4": [
                0.2923943620032269,
                0.16904453363504296,
                0.5980594733075406,
                0.8749068046372593,
            ],
            "pred_boot_5": [
                0.46729747536274086,
                0.2310694013644649,
                0.2896480921548781,
                0.7103580221548781,
            ],
            "pred_boot_6": [
                0.3783450983681834,
                0.62395295,
                0.703624579940622,
                0.40192326682786755,
            ],
            "pred_boot_7": [
                0.18128852194384876,
                -0.03829597636495702,
                0.47771588994062203,
                0.6203695507310355,
            ],
            "pred_boot_8": [
                0.7176559892095866,
                0.48906895642433457,
                0.61102351,
                0.43966008751761915,
            ],
            "pred_boot_9": [
                0.5820915759614239,
                0.2647569741581052,
                0.7245758275412668,
                0.3493316913644651,
            ],
        },
        index=pd.date_range(start="2001-02-20", periods=4, freq="D"),
    )

    pd.testing.assert_frame_equal(expected, results)


def test_predict_bootstrapping_catboost_readonly_array_does_not_raise():
    """
    Regression test: CatBoost marks the F-contiguous prediction matrix
    read-only after predict. `_recursive_predict_bootstrapping` must restore
    the writeable flag so multi-step bootstrapping does not raise
    `ValueError: assignment destination is read-only`.
    """
    forecaster = ForecasterRecursive(
        CatBoostRegressor(
            iterations=10, random_seed=123, verbose=0, allow_writing_files=False
        ),
        lags=3,
    )
    forecaster.fit(y=y, exog=exog, store_in_sample_residuals=True)

    for use_binned in (False, True):
        results = forecaster.predict_bootstrapping(
            steps=5, n_boot=10, exog=exog_predict,
            use_in_sample_residuals=True, use_binned_residuals=use_binned,
        )
        assert results.shape == (5, 10)
        assert list(results.columns) == [f"pred_boot_{i}" for i in range(10)]
        assert not results.isna().to_numpy().any()


@pytest.mark.parametrize(
    "use_binned_residuals",
    [False, True],
    ids=lambda binned: f"use_binned_residuals: {binned}"
)
@pytest.mark.parametrize(
    "wrapper",
    [
        make_pipeline,
        lambda estimator: make_pipeline(FunctionTransformer(), estimator),
        lambda estimator: TransformedTargetRegressor(regressor=estimator),
    ],
    ids=["Pipeline", "Pipeline with identity transformer", "TransformedTargetRegressor"]
)
def test_predict_bootstrapping_output_when_catboost_in_wrapper_that_does_not_copy_X(
    wrapper, use_binned_residuals
):
    """
    Test that predict_bootstrapping with a CatBoostRegressor inside a wrapper
    that passes the prediction matrix to it without a copy (a Pipeline without
    a transformer that copies, TransformedTargetRegressor) returns the output
    of the same forecaster with the CatBoostRegressor alone. CatBoost leaves
    the matrix read-only and it is filled in place at each step, which raised
    `ValueError: assignment destination is read-only`.
    """
    results = {}
    for name in ("wrapper", "alone"):
        estimator = CatBoostRegressor(
            iterations=10, random_seed=123, verbose=0, thread_count=1,
            allow_writing_files=False
        )
        if name == "wrapper":
            estimator = wrapper(estimator)
        forecaster = ForecasterRecursive(
                         estimator = estimator,
                         lags      = 3
                     )
        forecaster.fit(y=y, exog=exog, store_in_sample_residuals=True)
        results[name] = forecaster.predict_bootstrapping(
                            steps                   = 5,
                            n_boot                  = 10,
                            exog                    = exog_predict,
                            use_in_sample_residuals = True,
                            use_binned_residuals    = use_binned_residuals
                        )

    assert results["wrapper"].shape == (5, 10)
    pd.testing.assert_frame_equal(results["wrapper"], results["alone"])
