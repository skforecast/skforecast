# Unit test predict ForecasterDirectMultiVariate
# ==============================================================================
import re
import pytest
import numpy as np
import pandas as pd
from sklearn.exceptions import NotFittedError
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import MinMaxScaler
from sklearn.preprocessing import OneHotEncoder
from sklearn.preprocessing import OrdinalEncoder
from sklearn.preprocessing import FunctionTransformer
from sklearn.compose import make_column_transformer
from sklearn.compose import make_column_selector
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import HistGradientBoostingRegressor
from lightgbm import LGBMRegressor

from skforecast.preprocessing import RollingFeatures, TimeSeriesDifferentiator, CalendarFeatures
from skforecast.direct import ForecasterDirectMultiVariate
from skforecast.exceptions import MissingValuesWarning

# Fixtures
from .fixtures_forecaster_direct_multivariate import series
from .fixtures_forecaster_direct_multivariate import exog
from .fixtures_forecaster_direct_multivariate import exog_predict
from .fixtures_forecaster_direct_multivariate import data  # to test results when using differentiation
from ....recursive.tests.tests_forecaster_recursive_multiseries.fixtures_forecaster_recursive_multiseries import expected_df_to_long_format

transformer_exog = ColumnTransformer(
                       [('scale', StandardScaler(), ['exog_1']),
                        ('onehot', OneHotEncoder(), ['exog_2'])],
                       remainder = 'passthrough',
                       verbose_feature_names_out = False
                   )


@pytest.mark.parametrize(
    "forecaster_kwargs",
    [
        {"estimator": LinearRegression(), "level": "l1", "lags": 3, "steps": 2},
        {"estimator": LinearRegression(), "level": "l1", "lags": 3, "steps": 2,
         "window_features": RollingFeatures(stats=['mean'], window_sizes=3)},
        {"estimator": LinearRegression(), "level": "l1", "lags": 3, "steps": 2,
         "window_features": RollingFeatures(stats=['mean'], window_sizes=3),
         "transformer_series": StandardScaler(), "transformer_exog": StandardScaler()},
        {"estimator": LinearRegression(), "level": "l1", "lags": 3, "steps": 2,
         "window_features": RollingFeatures(stats=['mean'], window_sizes=3),
         "transformer_series": StandardScaler(), "transformer_exog": StandardScaler(),
         "differentiation": 1},
        {"estimator": LinearRegression(), "level": "l1", "lags": 3, "steps": 2,
         "transformer_series": StandardScaler(copy=False),
         "transformer_exog": make_pipeline(StandardScaler(copy=False))},
    ],
    ids=["base", "window_features", "transformers", "differentiation",
         "in_place_transformers"]
)
def test_predict_does_not_modify_series_exog(forecaster_kwargs):
    """
    Test forecaster.predict does not modify series, exog, exog_predict or
    last_window.
    """
    series_local = series.copy()
    exog_local = exog[['exog_1']].copy()
    exog_predict_local = exog_predict[['exog_1']].copy()
    last_window_local = series_local.iloc[-4:].copy()

    series_copy = series_local.copy()
    exog_copy = exog_local.copy()
    exog_predict_copy = exog_predict_local.copy()
    last_window_copy = last_window_local.copy()

    forecaster = ForecasterDirectMultiVariate(**forecaster_kwargs)
    forecaster.fit(series=series_local, exog=exog_local)
    _ = forecaster.predict(steps=2, exog=exog_predict_local, last_window=last_window_local)

    pd.testing.assert_frame_equal(series_local, series_copy)
    pd.testing.assert_frame_equal(exog_local, exog_copy)
    pd.testing.assert_frame_equal(last_window_local, last_window_copy)
    pd.testing.assert_frame_equal(exog_predict_local, exog_predict_copy)


@pytest.mark.parametrize(
    "transformer_exog",
    [None, FunctionTransformer()],
    ids=["no_transformer_exog", "identity_transformer_exog"]
)
@pytest.mark.parametrize(
    "categorical_features",
    ["auto", ["exog_1", "exog_2", "exog_3"]],
    ids=["auto", "list_with_float_column"]
)
def test_predict_does_not_modify_exog_with_categorical_features(
    categorical_features, transformer_exog
):
    """
    Test forecaster.fit and forecaster.predict do not modify exog and
    exog_predict when the categorical features are encoded without
    `transformer_exog` or with one that returns its input (identity
    `FunctionTransformer`). With the list, the float column `exog_1` is also
    encoded, with codes of its same dtype, while `exog_4`, which pandas
    stores in the same array, is not.
    """
    series_local = pd.DataFrame({
        'l1': np.arange(20, dtype=float),
        'l2': np.arange(20, 40, dtype=float)
    })
    exog_local = pd.DataFrame({
        'exog_1': np.tile([1., 2., 3., 4.], 5),
        'exog_2': pd.Categorical(np.tile(['a', 'b', 'c', 'd'], 5)),
        'exog_3': np.tile(['u', 'v'], 10),
        'exog_4': np.arange(20, dtype=float)
    })
    exog_predict_local = pd.DataFrame(
        {
            'exog_1': [1., 2.],
            'exog_2': pd.Categorical(['a', 'b'], categories=['a', 'b', 'c', 'd']),
            'exog_3': ['u', 'v'],
            'exog_4': [20., 21.]
        },
        index=pd.RangeIndex(20, 22)
    )
    exog_copy = exog_local.copy()
    exog_predict_copy = exog_predict_local.copy()

    forecaster = ForecasterDirectMultiVariate(
                     estimator            = LinearRegression(),
                     level                = 'l1',
                     steps                = 2,
                     lags                 = 3,
                     transformer_exog     = transformer_exog,
                     categorical_features = categorical_features
                 )
    forecaster.fit(series=series_local, exog=exog_local)
    _ = forecaster.predict(steps=2, exog=exog_predict_local)

    pd.testing.assert_frame_equal(exog_local, exog_copy)
    pd.testing.assert_frame_equal(exog_predict_local, exog_predict_copy)


@pytest.mark.parametrize("steps", [[1, 2.0, 3], [1, 4.]], 
                         ids=lambda steps: f'steps: {steps}')
def test_predict_TypeError_when_steps_list_contain_floats(steps):
    """
    Test predict TypeError when steps is a list with floats.
    """
    forecaster = ForecasterDirectMultiVariate(
        estimator=LinearRegression(), level='l1', lags=3, steps=3
    )
    forecaster.fit(series=series)

    err_msg = re.escape(
        f"`steps` argument must be an int, a list of ints or `None`. "
        f"Got {type(steps)}."
    )
    with pytest.raises(TypeError, match = err_msg):
        forecaster.predict(steps=steps)


def test_predict_NotFittedError_when_fitted_is_False():
    """
    Test NotFittedError is raised when fitted is False.
    """
    forecaster = ForecasterDirectMultiVariate(
        estimator=LinearRegression(), level='l1', lags=3, steps=3
    )

    err_msg = re.escape(
        "This Forecaster instance is not fitted yet. Call `fit` with "
        "appropriate arguments before using predict."
    )
    with pytest.raises(NotFittedError, match = err_msg):
        forecaster.predict(steps=5)


@pytest.mark.parametrize("steps", [3, [1, 2, 3], None], 
                         ids=lambda steps: f'steps: {steps}')
def test_predict_output_when_estimator_is_LinearRegression(steps):
    """
    Test predict output when using LinearRegression as estimator.
    """
    forecaster = ForecasterDirectMultiVariate(
        estimator=LinearRegression(), level='l1', lags=3, steps=3
    )
    forecaster.fit(series=series)
    results = forecaster.predict(steps=steps)
    expected = pd.DataFrame(
                   data    = np.array([0.63114259, 0.3800417, 0.33255977]),
                   index   = pd.RangeIndex(start=50, stop=53, step=1),
                   columns = ['l1']
               )
    expected = expected_df_to_long_format(expected)
    
    pd.testing.assert_frame_equal(results, expected)


@pytest.mark.parametrize("steps",
                         [np.int64(3), np.int32(3)],
                         ids=lambda steps: f'steps: {type(steps).__name__}')
def test_predict_output_when_forecaster_steps_is_numpy_integer(steps):
    """
    Test predict output, with `steps=None`, when the forecaster is created
    with a numpy integer `steps`.
    """
    forecaster = ForecasterDirectMultiVariate(
        estimator=LinearRegression(), level='l1', lags=3, steps=steps
    )
    forecaster.fit(series=series)
    results = forecaster.predict()
    expected = pd.DataFrame(
                   data    = np.array([0.63114259, 0.3800417, 0.33255977]),
                   index   = pd.RangeIndex(start=50, stop=53, step=1),
                   columns = ['l1']
               )
    expected = expected_df_to_long_format(expected)

    pd.testing.assert_frame_equal(results, expected)


def test_predict_output_when_with_list_interspersed():
    """
    Test predict output when using LinearRegression as estimator and steps is
    a list with interspersed steps.
    """
    forecaster = ForecasterDirectMultiVariate(
        estimator=LinearRegression(), level='l2', lags=3, steps=5
    )
    forecaster.fit(series=series)
    results = forecaster.predict(steps=[1, 4])
    expected = pd.DataFrame(
                   data    = np.array([0.61048324, 0.53962565]),
                   index   = pd.RangeIndex(start=50, stop=55, step=1)[[0, 3]],
                   columns = ['l2']
               )
    expected = expected_df_to_long_format(expected)
    
    pd.testing.assert_frame_equal(results, expected)


def test_predict_output_when_with_different_lags():
    """
    Test predict output when using LinearRegression as estimator and different
    lags configuration for each series.
    """
    forecaster = ForecasterDirectMultiVariate(
        estimator=LinearRegression(), level='l2', lags={'l1': 5, 'l2': [1, 7]}, steps=3
    )
    forecaster.fit(series=series)
    results = forecaster.predict(steps=3)
    expected = pd.DataFrame(
                   data    = np.array([0.58053278, 0.43052971, 0.60582844]),
                   index   = pd.RangeIndex(start=50, stop=53, step=1),
                   columns = ['l2']
               )
    expected = expected_df_to_long_format(expected)
    
    pd.testing.assert_frame_equal(results, expected)


def test_predict_output_when_with_lags_dict_with_None_in_level_lags():
    """
    Test predict output when using LinearRegression as estimator when lags is a 
    dict and level has None lags configuration.
    """
    forecaster = ForecasterDirectMultiVariate(
        estimator=LinearRegression(), level='l2', lags={'l1': 5, 'l2': None}, steps=3
    )
    forecaster.fit(series=series)
    results = forecaster.predict(steps=3)
    expected = pd.DataFrame(
                   data    = np.array([0.59695170, 0.49497765, 0.51970720]),
                   index   = pd.RangeIndex(start=50, stop=53, step=1),
                   columns = ['l2']
               )
    expected = expected_df_to_long_format(expected)
    
    pd.testing.assert_frame_equal(results, expected)


def test_predict_output_when_with_lags_dict_with_None_but_no_in_level():
    """
    Test predict output when using LinearRegression as estimator when lags is a 
    dict with None values.
    """
    forecaster = ForecasterDirectMultiVariate(
        estimator=LinearRegression(), level='l1', lags={'l1': 5, 'l2': None}, steps=3
    )
    forecaster.fit(series=series)
    results = forecaster.predict(steps=3)
    expected = pd.DataFrame(
                   data    = np.array([0.61119488, 0.48858659, 0.46753222]),
                   index   = pd.RangeIndex(start=50, stop=53, step=1),
                   columns = ['l1']
               )
    expected = expected_df_to_long_format(expected)
    
    pd.testing.assert_frame_equal(results, expected)


@pytest.mark.parametrize(
    'level, expected_pred',
    [('l1', [0.5361020955937803, 0.4189347723917283, 0.484907134726177]),
     ('l2', [0.6287462495766253, 0.562411296266466, 0.8079448047448731])],
    ids=['level: l1', 'level: l2']
)
def test_predict_output_when_lags_dict_with_None_window_features_and_exog(
    level, expected_pred
):
    """
    Test predict output when `lags` is a dict with None for one series and
    `window_features` are used, so the series without lags only contributes its
    window features. The series without lags is another series ('l1' as level)
    or the level ('l2'). The prediction of each step is also computed by hand
    with the coefficients of its estimator and the predictors ordered as in
    `X_train_features_names_out_`.
    """
    forecaster = ForecasterDirectMultiVariate(
                     estimator          = LinearRegression(),
                     level              = level,
                     steps              = 3,
                     lags               = {'l1': 3, 'l2': None},
                     window_features    = RollingFeatures(stats=['mean'], window_sizes=4),
                     transformer_series = None
                 )
    forecaster.fit(series=series, exog=exog['exog_1'])
    results = forecaster.predict(exog=exog_predict['exog_1'])

    expected = pd.DataFrame(
                   data    = np.array(expected_pred),
                   index   = pd.RangeIndex(start=50, stop=53, step=1),
                   columns = [level]
               )
    expected = expected_df_to_long_format(expected)

    pd.testing.assert_frame_equal(results, expected)

    # Last values of the training series: l1 = [..., 0.48303426, 0.98555979,
    # 0.51948512, 0.61289453] and l2 = [..., 0.15112745, 0.39887629,
    # 0.2408559, 0.34345601].
    assert forecaster.X_train_features_names_out_ == [
        'l1_lag_1', 'l1_lag_2', 'l1_lag_3', 'l1_roll_mean_4', 'l2_roll_mean_4', 'exog_1'
    ]
    X_autoreg = np.array([
        0.61289453, 0.51948512, 0.98555979,
        (0.48303426 + 0.98555979 + 0.51948512 + 0.61289453) / 4,
        (0.15112745 + 0.39887629 + 0.2408559 + 0.34345601) / 4
    ])
    exog_values = [0.51312815, 0.66662455, 0.10590849]
    for i, step in enumerate(forecaster.steps):
        estimator = forecaster.estimators_[step]
        x = np.append(X_autoreg, exog_values[i])
        pred_by_hand = estimator.intercept_ + x @ estimator.coef_
        np.testing.assert_array_almost_equal(results['pred'].iloc[i], pred_by_hand)


@pytest.mark.parametrize(
    'level, expected_pred',
    [('l1', [0.6619298745614666, 0.5352906993674771, 0.7166367368923373]),
     ('l2', [0.47151815496115, 0.3812936011299843, 0.5587480721132464])],
    ids=['level: l1', 'level: l2']
)
def test_predict_output_when_lags_dict_with_None_window_features_and_differentiation(
    level, expected_pred
):
    """
    Test predict output when `lags` is a dict with None for one series,
    `window_features` are used and `differentiation=1`. The series without lags
    is another series ('l1' as level) or the level ('l2'). The predictions are
    also computed by hand: the predictors are created from the differenced last
    window, ordered as in `X_train_features_names_out_`, and the differentiation
    is reverted with the cumulative sum of the predictions of each step.
    """
    forecaster = ForecasterDirectMultiVariate(
                     estimator          = LinearRegression(),
                     level              = level,
                     steps              = 3,
                     lags               = {'l1': 3, 'l2': None},
                     window_features    = RollingFeatures(stats=['mean'], window_sizes=4),
                     transformer_series = None,
                     differentiation    = 1
                 )
    forecaster.fit(series=series, exog=exog['exog_1'])
    results = forecaster.predict(exog=exog_predict['exog_1'])

    expected = pd.DataFrame(
                   data    = np.array(expected_pred),
                   index   = pd.RangeIndex(start=50, stop=53, step=1),
                   columns = [level]
               )
    expected = expected_df_to_long_format(expected)

    pd.testing.assert_frame_equal(results, expected)

    # Last 5 values (window_size) of the training series.
    l1 = np.array([0.25045537, 0.48303426, 0.98555979, 0.51948512, 0.61289453])
    l2 = np.array([0.6917018, 0.15112745, 0.39887629, 0.2408559, 0.34345601])
    l1_diff = np.diff(l1)
    l2_diff = np.diff(l2)
    assert forecaster.X_train_features_names_out_ == [
        'l1_lag_1', 'l1_lag_2', 'l1_lag_3', 'l1_roll_mean_4', 'l2_roll_mean_4', 'exog_1'
    ]
    X_autoreg = np.array([
        l1_diff[-1], l1_diff[-2], l1_diff[-3], l1_diff.mean(), l2_diff.mean()
    ])
    exog_values = [0.51312815, 0.66662455, 0.10590849]
    pred_diff_by_hand = []
    for i, step in enumerate(forecaster.steps):
        estimator = forecaster.estimators_[step]
        x = np.append(X_autoreg, exog_values[i])
        pred_diff_by_hand.append(estimator.intercept_ + x @ estimator.coef_)
    last_value = l1[-1] if level == 'l1' else l2[-1]
    pred_by_hand = last_value + np.cumsum(pred_diff_by_hand)
    np.testing.assert_array_almost_equal(results['pred'].to_numpy(), pred_by_hand)


def test_predict_output_when_using_last_window():
    """
    Test predict output when using LinearRegression as estimator and last_window.
    """
    forecaster = ForecasterDirectMultiVariate(
        estimator=LinearRegression(), level='l1', lags=3, steps=3
    )
    forecaster.fit(series=series)
    last_window = pd.DataFrame(
                      data    = np.array([[0.98555979, 0.39887629],
                                          [0.51948512, 0.2408559 ],
                                          [0.61289453, 0.34345601]]),
                      index   = pd.RangeIndex(start=47, stop=50, step=1),
                      columns = ['l1', 'l2']
                  )
    results = forecaster.predict(steps=[1, 2], last_window=last_window)
    expected = pd.DataFrame(
                   data    = np.array([0.63114259, 0.3800417]),
                   index   = pd.RangeIndex(start=50, stop=52, step=1),
                   columns = ['l1']
               )
    expected = expected_df_to_long_format(expected)
    
    pd.testing.assert_frame_equal(results, expected)


def test_predict_output_when_using_exog():
    """
    Test predict output when using LinearRegression as estimator and exog.
    """
    forecaster = ForecasterDirectMultiVariate(
        estimator=LinearRegression(), level='l1', lags=3, steps=3
    )
    forecaster.fit(series=series.iloc[:40,], exog=exog.iloc[:40, 0])
    results = forecaster.predict(steps=None, exog=exog.iloc[40:43, 0])
    expected = pd.DataFrame(
                   data    = np.array([0.57243323, 0.56121924, 0.38879785]),
                   index   = pd.RangeIndex(start=40, stop=43, step=1),
                   columns = ['l1']
               )
    expected = expected_df_to_long_format(expected)
    
    pd.testing.assert_frame_equal(results, expected)


def test_predict_output_when_with_transform_series():
    """
    Test predict output when using LinearRegression as estimator and StandardScaler.
    """
    forecaster = ForecasterDirectMultiVariate(
                     estimator          = LinearRegression(),
                     level              = 'l1',
                     lags               = 5,
                     steps              = 5,
                     transformer_series = StandardScaler()
                 )
    forecaster.fit(series=series)
    results = forecaster.predict()
    expected = pd.DataFrame(
                   data    = np.array([0.60056539, 0.42924504, 0.34173573, 0.44231236, 0.40133213]),
                   index   = pd.RangeIndex(start=50, stop=55, step=1),
                   columns = ['l1']
               )
    expected = expected_df_to_long_format(expected)
    
    pd.testing.assert_frame_equal(results, expected)


def test_predict_output_when_with_transform_series_as_dict():
    """
    Test predict output when using LinearRegression as estimator and transformer_series
    is a dict with 2 different transformers.
    """
    forecaster = ForecasterDirectMultiVariate(
                     estimator          = LinearRegression(),
                     level              = 'l2',
                     lags               = 5,
                     steps              = 5,
                     transformer_series = {'l1': StandardScaler(), 'l2': MinMaxScaler()}
                 )
    forecaster.fit(series=series)
    results = forecaster.predict()
    expected = pd.DataFrame(
                   data    = np.array([0.65049981, 0.57548048, 0.64278726, 0.54421867, 0.7851753]),
                   index   = pd.RangeIndex(start=50, stop=55, step=1),
                   columns = ['l2']
               )
    expected = expected_df_to_long_format(expected)
    
    pd.testing.assert_frame_equal(results, expected)


@pytest.mark.parametrize("n_jobs", [1, -1, 'auto'], 
                         ids=lambda n_jobs: f'n_jobs: {n_jobs}')
def test_predict_output_when_transform_series_and_transform_exog(n_jobs):
    """
    Test predict output when using LinearRegression as estimator, StandardScaler
    as transformer_series and transformer_exog as transformer_exog.
    """
    forecaster = ForecasterDirectMultiVariate(
                     estimator          = LinearRegression(),
                     level              = 'l1',
                     lags               = 5,
                     steps              = 5,
                     transformer_series = StandardScaler(),
                     transformer_exog   = transformer_exog,
                     n_jobs             = n_jobs
                 )
    forecaster.fit(series=series, exog=exog)
    results = forecaster.predict(steps=[1, 2, 3, 4, 5], exog=exog_predict)
    expected = pd.DataFrame(
                   data    = np.array([0.61043227, 0.46658137, 0.54994519, 0.52561227, 0.46596527]),
                   index   = pd.RangeIndex(start=50, stop=55, step=1),
                   columns = ['l1']
               )
    expected = expected_df_to_long_format(expected)
    
    pd.testing.assert_frame_equal(results, expected)


def test_predict_output_when_and_weight_func():
    """
    Test predict output when using LinearRegression as estimator and custom_weights.
    """
    def custom_weights(index):
        """
        Return 1 for all elements in index
        """
        weights = np.ones_like(index)

        return weights
    
    forecaster = ForecasterDirectMultiVariate(
        estimator=LinearRegression(), level='l1', lags=3, steps=3, weight_func=custom_weights
    )
    forecaster.fit(series=series)
    results = forecaster.predict(steps=3)
    expected = pd.DataFrame(
                   data    = np.array([0.63114259, 0.3800417, 0.33255977]),
                   index   = pd.RangeIndex(start=50, stop=53, step=1),
                   columns = ['l1']
               )
    expected = expected_df_to_long_format(expected)
    
    pd.testing.assert_frame_equal(results, expected)


@pytest.mark.parametrize(
    'categorical_features',
    ['auto', ['exog_2', 'exog_3']],
    ids=lambda cf: f'categorical_features: {cf}'
)
def test_predict_output_when_categorical_features_HistGradientBoostingRegressor(categorical_features):
    """
    Test predict output when using HistGradientBoostingRegressor and categorical variables.
    Native implementation of categorical features in HistGradientBoostingRegressor
    should return the same predictions as the one obtained when using the Forecaster 
    to encode the categorical features.
    """
    df_exog = pd.DataFrame({'exog_1': exog['exog_1'],
                            'exog_2': ['a', 'b', 'c', 'd', 'e'] * 10,
                            'exog_3': pd.Categorical(['F', 'G', 'H', 'I', 'J'] * 10)})
    
    exog_predict = df_exog.copy()
    exog_predict.index = pd.RangeIndex(start=50, stop=100)

    cat_features = df_exog.select_dtypes(exclude=[np.number]).columns.tolist()
    transformer_exog = make_column_transformer(
                           (
                               OrdinalEncoder(
                                   dtype=int,
                                   handle_unknown="use_encoded_value",
                                   unknown_value=-1,
                                   encoded_missing_value=-1
                               ),
                               cat_features
                           ),
                           remainder="passthrough",
                           verbose_feature_names_out=False,
                       ).set_output(transform="pandas")
    
    # No categorical features managed by the forecaster.
    # make_column_transformer reorders columns to ['exog_2', 'exog_3', 'exog_1']
    # so categorical indices in X_train_step (10 lags + 3 exog) are [10, 11].
    # HistGradientBoostingRegressor requires integer indices when X is numpy.
    forecaster = ForecasterDirectMultiVariate(
                     estimator             = HistGradientBoostingRegressor(
                                                 categorical_features = [10, 11],
                                                 random_state         = 123
                                             ),
                     level                 = 'l1',
                     lags                  = 5,
                     steps                 = 10,
                     transformer_series    = None,
                     transformer_exog      = transformer_exog,
                     categorical_features  = None
                 )
    forecaster.fit(series=series, exog=df_exog)
    assert forecaster.X_train_features_names_out_ == [
        'l1_lag_1', 'l1_lag_2', 'l1_lag_3', 'l1_lag_4', 'l1_lag_5',
        'l2_lag_1', 'l2_lag_2', 'l2_lag_3', 'l2_lag_4', 'l2_lag_5',
        'exog_2', 'exog_3', 'exog_1'
    ]
    predictions = forecaster.predict(steps=10, exog=exog_predict)
    
    # Categorical features managed by the forecaster
    forecaster_2 = ForecasterDirectMultiVariate(
                       estimator             = HistGradientBoostingRegressor(
                                                   random_state = 123
                                               ),
                       level                 = 'l1',
                       lags                  = 5,
                       steps                 = 10,
                       transformer_series    = None,
                       transformer_exog      = None,
                       categorical_features  = categorical_features
                   )
    forecaster_2.fit(series=series, exog=df_exog)
    assert forecaster_2.X_train_features_names_out_ == [
        'l1_lag_1', 'l1_lag_2', 'l1_lag_3', 'l1_lag_4', 'l1_lag_5',
        'l2_lag_1', 'l2_lag_2', 'l2_lag_3', 'l2_lag_4', 'l2_lag_5',
        'exog_1', 'exog_2', 'exog_3'
    ]
    predictions_2 = forecaster_2.predict(steps=10, exog=exog_predict)

    expected = pd.DataFrame(
                   data = np.array([0.50131059, 0.49276926, 0.47433929, 0.4668392 , 
                                    0.47754412, 0.47360906, 0.47749396, 0.48461923, 
                                    0.48686681, 0.50223394]),
                   index   = pd.RangeIndex(start=50, stop=60, step=1),
                   columns = ['l1']
               )
    expected = expected_df_to_long_format(expected)
    
    pd.testing.assert_frame_equal(predictions, expected)
    pd.testing.assert_frame_equal(predictions_2, expected)


@pytest.mark.parametrize(
    'categorical_features',
    ['auto', ['exog_2', 'exog_3']],
    ids=lambda cf: f'categorical_features: {cf}'
)
def test_predict_output_when_categorical_features_LGBMRegressor(categorical_features):
    """
    Test predict output when using LGBMRegressor and categorical variables.
    Native implementation of categorical features in LGBMRegressor
    should return the same predictions as the one obtained when using the Forecaster 
    to encode the categorical features.
    """
    df_exog = pd.DataFrame(
        {'exog_1': exog['exog_1'],
         'exog_2': ['a', 'b', 'c', 'd', 'e'] * 10,
         'exog_3': pd.Categorical(['F', 'G', 'H', 'I', 'J'] * 10)}
    )
    
    exog_predict = df_exog.copy()
    exog_predict.index = pd.RangeIndex(start=50, stop=100)

    cat_features = df_exog.select_dtypes(exclude=[np.number]).columns.tolist()
    transformer_exog = make_column_transformer(
                           (
                               OrdinalEncoder(
                                   dtype=int,
                                   handle_unknown="use_encoded_value",
                                   unknown_value=-1,
                                   encoded_missing_value=-1
                               ),
                               cat_features
                           ),
                           remainder="passthrough",
                           verbose_feature_names_out=False,
                       ).set_output(transform="pandas")
    
    # make_column_transformer reorders columns to ['exog_2', 'exog_3', 'exog_1']
    # so categorical indices in X_train_step (10 lags + 3 exog) are [10, 11].
    # LGBMRegressor requires integer indices when X is numpy.
    forecaster = ForecasterDirectMultiVariate(
                     estimator            = LGBMRegressor(random_state=123, verbose=-1),
                     level                = 'l1',
                     lags                 = 5,
                     steps                = 10,
                     transformer_series   = None,
                     transformer_exog     = transformer_exog,
                     categorical_features = None,
                     fit_kwargs           = {'categorical_feature': [10, 11]}
                 )
    forecaster.fit(series=series, exog=df_exog)
    assert forecaster.X_train_features_names_out_ == [
        'l1_lag_1', 'l1_lag_2', 'l1_lag_3', 'l1_lag_4', 'l1_lag_5',
        'l2_lag_1', 'l2_lag_2', 'l2_lag_3', 'l2_lag_4', 'l2_lag_5',
        'exog_2', 'exog_3', 'exog_1'
    ]
    predictions = forecaster.predict(steps=10, exog=exog_predict)
    
    forecaster_2 = ForecasterDirectMultiVariate(
                       estimator            = LGBMRegressor(random_state=123, verbose=-1),
                       level                = 'l1',
                       lags                 = 5,
                       steps                = 10,
                       transformer_series   = None,
                       transformer_exog     = None,
                       categorical_features = categorical_features
                   )
    forecaster_2.fit(series=series, exog=df_exog)
    assert forecaster_2.X_train_features_names_out_ == [
        'l1_lag_1', 'l1_lag_2', 'l1_lag_3', 'l1_lag_4', 'l1_lag_5',
        'l2_lag_1', 'l2_lag_2', 'l2_lag_3', 'l2_lag_4', 'l2_lag_5',
        'exog_1', 'exog_2', 'exog_3'
    ]
    predictions_2 = forecaster_2.predict(steps=10, exog=exog_predict)

    expected = pd.DataFrame(
                   data = np.array([0.50131059, 0.49276926, 0.47433929, 0.46683919, 
                                    0.47754412, 0.47360906, 0.47749395, 0.48461923, 
                                    0.48686681, 0.50223394]),
                   index   = pd.RangeIndex(start=50, stop=60, step=1),
                   columns = ['l1']
               )
    expected = expected_df_to_long_format(expected)
    
    pd.testing.assert_frame_equal(predictions, expected)
    pd.testing.assert_frame_equal(predictions_2, expected)


@pytest.mark.parametrize(
    'categorical_features',
    ['auto', ['exog_2', 'exog_3']],
    ids=lambda cf: f'categorical_features: {cf}'
)
def test_predict_output_when_categorical_features_LGBMRegressor_auto(categorical_features):
    """
    Test predict output when using LGBMRegressor and categorical variables with 
    categorical_features='auto'.
    Native implementation of categorical features in LGBMRegressor
    should return the same predictions as the one obtained when using the Forecaster 
    to encode the categorical features.
    """
    df_exog = pd.DataFrame({'exog_1': exog['exog_1'],
                            'exog_2': ['a', 'b', 'c', 'd', 'e'] * 10,
                            'exog_3': pd.Categorical(['F', 'G', 'H', 'I', 'J'] * 10)})
    
    exog_predict = df_exog.copy()
    exog_predict.index = pd.RangeIndex(start=50, stop=100)

    pipeline_categorical = make_pipeline(
                               OrdinalEncoder(
                                   dtype=int,
                                   handle_unknown="use_encoded_value",
                                   unknown_value=-1,
                                   encoded_missing_value=-1
                               ),
                               FunctionTransformer(
                                   func=lambda x: x.astype('category'),
                                   feature_names_out= 'one-to-one'
                               )
                           )
    transformer_exog = make_column_transformer(
                            (
                                pipeline_categorical,
                                make_column_selector(dtype_exclude=np.number)
                            ),
                            remainder="passthrough",
                            verbose_feature_names_out=False,
                       ).set_output(transform="pandas")
    
    forecaster = ForecasterDirectMultiVariate(
                     estimator            = LGBMRegressor(random_state=123, verbose=-1),
                     level                = 'l1',
                     lags                 = 5,
                     steps                = 10, 
                     transformer_series   = None,
                     transformer_exog     = transformer_exog,
                     categorical_features = None,
                     fit_kwargs           = {'categorical_feature': 'auto'}
                 )
    forecaster.fit(series=series, exog=df_exog)
    predictions = forecaster.predict(steps=10, exog=exog_predict)
    
    forecaster_2 = ForecasterDirectMultiVariate(
                       estimator            = LGBMRegressor(random_state=123, verbose=-1),
                       level                = 'l1',
                       lags                 = 5,
                       steps                = 10,
                       transformer_series   = None,
                       transformer_exog     = None,
                       categorical_features = categorical_features
                   )
    forecaster_2.fit(series=series, exog=df_exog)
    predictions_2 = forecaster_2.predict(steps=10, exog=exog_predict)

    expected = pd.DataFrame(
                   data = np.array([0.50131059, 0.49276926, 0.47433929, 0.46683919,
                                    0.47754412, 0.47360906, 0.47749395, 0.48461923, 
                                    0.48686681, 0.50223394]),
                   index   = pd.RangeIndex(start=50, stop=60, step=1),
                   columns = ['l1']
               )
    expected = expected_df_to_long_format(expected)
    
    pd.testing.assert_frame_equal(predictions, expected)
    pd.testing.assert_frame_equal(predictions_2, expected)


@pytest.mark.parametrize(
    'categorical_features',
    ['auto', ['exog_2', 'exog_3']],
    ids=lambda cf: f'categorical_features: {cf}'
)
def test_predict_output_when_categorical_features_and_estimator_is_Pipeline(categorical_features):
    """
    Test predict output when the estimator is a Pipeline whose last step is
    LGBMRegressor and there are categorical variables. Native categorical
    features are not configured inside a Pipeline, so the predictions are the
    same as the ones obtained when the categorical variables are passed already
    encoded as numeric columns.
    """
    df_exog = pd.DataFrame(
        {'exog_1': exog['exog_1'],
         'exog_2': ['a', 'b', 'c', 'd', 'e'] * 10,
         'exog_3': pd.Categorical(['F', 'G', 'H', 'I', 'J'] * 10)}
    )
    df_exog_encoded = pd.DataFrame(
        {'exog_1': exog['exog_1'],
         'exog_2': [0., 1., 2., 3., 4.] * 10,
         'exog_3': [0., 1., 2., 3., 4.] * 10}
    )

    exog_predict = df_exog.copy()
    exog_predict.index = pd.RangeIndex(start=50, stop=100)
    exog_predict_encoded = df_exog_encoded.copy()
    exog_predict_encoded.index = pd.RangeIndex(start=50, stop=100)

    forecaster = ForecasterDirectMultiVariate(
                     estimator            = make_pipeline(
                                                StandardScaler(),
                                                LGBMRegressor(random_state=123, verbose=-1)
                                            ),
                     level                = 'l1',
                     lags                 = 5,
                     steps                = 10,
                     transformer_series   = None,
                     categorical_features = None
                 )
    forecaster.fit(series=series, exog=df_exog_encoded)
    predictions = forecaster.predict(steps=10, exog=exog_predict_encoded)

    forecaster_2 = ForecasterDirectMultiVariate(
                       estimator            = make_pipeline(
                                                  StandardScaler(),
                                                  LGBMRegressor(random_state=123, verbose=-1)
                                              ),
                       level                = 'l1',
                       lags                 = 5,
                       steps                = 10,
                       transformer_series   = None,
                       categorical_features = categorical_features
                   )
    forecaster_2.fit(series=series, exog=df_exog)
    predictions_2 = forecaster_2.predict(steps=10, exog=exog_predict)

    expected = pd.DataFrame(
                   data = np.array([0.5013105907, 0.4927692556, 0.4743392908, 0.4668391937,
                                    0.4775441175, 0.4736090578, 0.4774939528, 0.4846192327,
                                    0.4868668129, 0.5022339417]),
                   index   = pd.RangeIndex(start=50, stop=60, step=1),
                   columns = ['l1']
               )
    expected = expected_df_to_long_format(expected)

    pd.testing.assert_frame_equal(predictions, expected)
    pd.testing.assert_frame_equal(predictions_2, expected)


def test_predict_output_when_with_exog_and_differentiation_is_1_steps_1():
    """
    Test predict output when using LinearRegression as estimator and 
    differentiation=1 and steps=1.
    """

    arr = data.to_numpy(copy=True)
    series_2 = pd.DataFrame(
        {'l1': arr,
         'l2': arr * 1.6},
        index=data.index
    )

    # Data differentiated
    differentiator = TimeSeriesDifferentiator(order=1)
    series_diff = pd.DataFrame(
        {'l1': differentiator.fit_transform(arr),
         'l2': differentiator.fit_transform(arr * 1.6)},
        index=data.index
    ).dropna()

    # Simulated exogenous variable
    rng = np.random.default_rng(9876)
    exog = pd.Series(
        rng.normal(loc=0, scale=1, size=len(data)), index=data.index, name='exog'
    )
    exog_diff = exog.iloc[1:]
    end_train = '2003-03-01 23:59:00'

    forecaster_1 = ForecasterDirectMultiVariate(
        estimator=LinearRegression(), level='l1', steps=1, lags=15, transformer_series=None
    )
    forecaster_1.fit(series=series_diff.loc[:end_train], exog=exog_diff.loc[:end_train])
    predictions_diff = forecaster_1.predict(exog=exog_diff.loc[end_train:])
    # Revert the differentiation
    predictions_diff = pd.pivot_table(
        predictions_diff, index=predictions_diff.index, columns="level", values="pred"
    )
    last_value_train = series_2[['l1']].loc[:end_train].iloc[[-1]]
    predictions_1 = pd.concat([last_value_train, predictions_diff]).cumsum()[1:]
    predictions_1 = expected_df_to_long_format(predictions_1)

    forecaster_2 = ForecasterDirectMultiVariate(
        estimator=LinearRegression(), level='l1', steps=1, lags=15, transformer_series=None, differentiation=1
    )
    forecaster_2.fit(series=series_2.loc[:end_train], exog=exog.loc[:end_train])
    predictions_2 = forecaster_2.predict(exog=exog.loc[end_train:])

    pd.testing.assert_frame_equal(predictions_1.asfreq('MS'), predictions_2)


def test_predict_output_when_with_exog_and_differentiation_is_1_steps_10():
    """
    Test predict output when using LinearRegression as estimator and 
    differentiation=1 and steps=10.
    """

    arr = data.to_numpy(copy=True)
    series_dt = pd.DataFrame(
        {'l1': arr,
         'l2': arr * 1.6},
        index=data.index
    )

    # Data differentiated
    differentiator = TimeSeriesDifferentiator(order=1)
    series_diff = pd.DataFrame(
        {'l1': differentiator.fit_transform(arr),
         'l2': differentiator.fit_transform(arr * 1.6)},
        index=data.index
    ).dropna()

    # Simulated exogenous variable
    rng = np.random.default_rng(9876)
    exog_dt = pd.Series(
        rng.normal(loc=0, scale=1, size=len(data)), index=data.index, name='exog'
    )
    exog_diff = exog_dt.iloc[1:]
    end_train = '2003-03-01 23:59:00'

    forecaster_1 = ForecasterDirectMultiVariate(
        estimator=LinearRegression(), level='l1', steps=10, lags=15, transformer_series=None
    )
    forecaster_1.fit(series=series_diff.loc[:end_train], exog=exog_diff.loc[:end_train])
    predictions_diff = forecaster_1.predict(exog=exog_diff.loc[end_train:])
    # Revert the differentiation
    predictions_diff = pd.pivot_table(
        predictions_diff, index=predictions_diff.index, columns="level", values="pred"
    )
    last_value_train = series_dt[['l1']].loc[:end_train].iloc[[-1]]
    predictions_1 = pd.concat([last_value_train, predictions_diff]).cumsum()[1:]
    predictions_1 = expected_df_to_long_format(predictions_1)

    forecaster_2 = ForecasterDirectMultiVariate(
        estimator=LinearRegression(), level='l1', steps=10, lags=15, transformer_series=None, differentiation=1
    )
    forecaster_2.fit(series=series_dt.loc[:end_train], exog=exog_dt.loc[:end_train])
    predictions_2 = forecaster_2.predict(exog=exog_dt.loc[end_train:])

    pd.testing.assert_frame_equal(predictions_1.asfreq('MS'), predictions_2)


def test_predict_output_when_with_exog_and_differentiation_is_2():
    """
    Test predict output when using LinearRegression as estimator and differentiation=2.
    """

    arr = data.to_numpy(copy=True)
    series_dt = pd.DataFrame(
        {'l1': arr,
         'l2': arr * 1.6},
        index=data.index
    )

    # Data differentiated
    df_diff_1 = pd.DataFrame()
    df_diff_2 = pd.DataFrame()
    for col in series_dt.columns:

        differentiator_1 = TimeSeriesDifferentiator(order=1)
        differentiator_2 = TimeSeriesDifferentiator(order=2)

        data_diff_1 = differentiator_1.fit_transform(series_dt[col].to_numpy())
        data_diff_1 = pd.Series(data_diff_1).dropna()
        df_diff_1[col] = data_diff_1

        data_diff_2 = differentiator_2.fit_transform(series_dt[col].to_numpy())
        data_diff_2 = pd.Series(data_diff_2).dropna()
        df_diff_2[col] = data_diff_2

    df_diff_1.index = series_dt.index[1:]
    df_diff_2.index = series_dt.index[2:]

    # Simulated exogenous variable
    rng = np.random.default_rng(9876)
    exog = pd.Series(
        rng.normal(loc=0, scale=1, size=len(data)), index=data.index, name='exog'
    )
    exog_diff_2 = exog.iloc[2:]
    end_train = '2003-03-01 23:59:00'

    forecaster_1 = ForecasterDirectMultiVariate(
        estimator=LinearRegression(), level='l1', steps=1, lags=15, transformer_series=None
    )
    forecaster_1.fit(series=df_diff_2.loc[:end_train], exog=exog_diff_2.loc[:end_train])
    predictions_diff_2 = forecaster_1.predict(exog=exog_diff_2.loc[end_train:])
    
    # Revert the differentiation
    predictions_diff_2 = pd.pivot_table(
        predictions_diff_2, index=predictions_diff_2.index, columns="level", values="pred"
    )
    last_value_train_diff = df_diff_1[['l1']].loc[:end_train].iloc[[-1]]
    predictions_diff_1 = pd.concat([last_value_train_diff, predictions_diff_2]).cumsum()[1:]
    last_value_train = series_dt[['l1']].loc[:end_train].iloc[[-1]]
    predictions_1 = pd.concat([last_value_train, predictions_diff_1]).cumsum()[1:]
    predictions_1 = expected_df_to_long_format(predictions_1)

    forecaster_2 = ForecasterDirectMultiVariate(
        estimator=LinearRegression(), level='l1', steps=1, lags=15, 
        transformer_series=None, differentiation=2
    )
    forecaster_2.fit(series=series_dt.loc[:end_train], exog=exog.loc[:end_train])
    predictions_2 = forecaster_2.predict(exog=exog.loc[end_train:])

    pd.testing.assert_frame_equal(predictions_1.asfreq('MS'), predictions_2, check_names=False)


def test_predict_output_when_with_exog_and_differentiation_is_2_steps_10():
    """
    Test predict output when using LinearRegression as estimator and 
    differentiation=2 and steps=10.
    """

    arr = data.to_numpy(copy=True)
    series_dt = pd.DataFrame(
        {'l1': arr,
         'l2': arr * 1.6},
        index=data.index
    )

    # Data differentiated
    df_diff_1 = pd.DataFrame()
    df_diff_2 = pd.DataFrame()
    for col in series_dt.columns:

        differentiator_1 = TimeSeriesDifferentiator(order=1)
        differentiator_2 = TimeSeriesDifferentiator(order=2)

        data_diff_1 = differentiator_1.fit_transform(series_dt[col].to_numpy())
        data_diff_1 = pd.Series(data_diff_1).dropna()
        df_diff_1[col] = data_diff_1

        data_diff_2 = differentiator_2.fit_transform(series_dt[col].to_numpy())
        data_diff_2 = pd.Series(data_diff_2).dropna()
        df_diff_2[col] = data_diff_2

    df_diff_1.index = series_dt.index[1:]
    df_diff_2.index = series_dt.index[2:]

    # Simulated exogenous variable
    rng = np.random.default_rng(9876)
    exog = pd.Series(
        rng.normal(loc=0, scale=1, size=len(data)), index=data.index, name='exog'
    )
    exog_diff_2 = exog.iloc[2:]
    end_train = '2003-03-01 23:59:00'

    forecaster_1 = ForecasterDirectMultiVariate(
        estimator=LinearRegression(), level='l1', steps=10, lags=15, transformer_series=None
    )
    forecaster_1.fit(series=df_diff_2.loc[:end_train], exog=exog_diff_2.loc[:end_train])
    predictions_diff_2 = forecaster_1.predict(exog=exog_diff_2.loc[end_train:])

    # Revert the differentiation
    predictions_diff_2 = pd.pivot_table(
        predictions_diff_2, index=predictions_diff_2.index, columns="level", values="pred"
    )
    last_value_train_diff = df_diff_1[['l1']].loc[:end_train].iloc[[-1]]
    predictions_diff_1 = pd.concat([last_value_train_diff, predictions_diff_2]).cumsum()[1:]
    last_value_train = series_dt[['l1']].loc[:end_train].iloc[[-1]]
    predictions_1 = pd.concat([last_value_train, predictions_diff_1]).cumsum()[1:]
    predictions_1 = expected_df_to_long_format(predictions_1)

    forecaster_2 = ForecasterDirectMultiVariate(
        estimator=LinearRegression(), level='l1', steps=10, lags=15, 
        transformer_series=None, differentiation=2
    )
    forecaster_2.fit(series=series_dt.loc[:end_train], exog=exog.loc[:end_train])
    predictions_2 = forecaster_2.predict(exog=exog.loc[end_train:])

    pd.testing.assert_frame_equal(predictions_1.asfreq('MS'), predictions_2)


@pytest.mark.parametrize(
    "differentiation, steps, expected_pred, expected_index",
    [
        (
            1,
            [3, 4, 5],
            np.array([0.53344188, 0.54610373, 0.54291434]),
            pd.date_range(start='2004-05-01', periods=3, freq='MS')
        ),
        (
            1,
            [1, 3, 5],
            np.array([0.65791959, 0.53344188, 0.54291434]),
            pd.DatetimeIndex(['2004-03-01', '2004-05-01', '2004-07-01'])
        ),
        (
            1,
            [4, 2],
            np.array([0.54610373, 0.55928131]),
            pd.DatetimeIndex(['2004-06-01', '2004-04-01'])
        ),
        (
            2,
            [3, 4, 5],
            np.array([0.27819509, 0.14121506, -0.11939548]),
            pd.date_range(start='2004-05-01', periods=3, freq='MS')
        ),
    ],
    ids=['diff_1_steps_3_4_5', 'diff_1_steps_1_3_5', 'diff_1_steps_4_2',
         'diff_2_steps_3_4_5']
)
def test_predict_output_when_differentiation_and_steps_not_consecutive_from_1(
    differentiation, steps, expected_pred, expected_index
):
    """
    Test predict output with differentiation when `steps` are not consecutive
    from 1 (e.g. backtesting with `gap`) or not sorted. The differentiation is
    reverted with the predictions of all the steps from 1 to `max(steps)`, so
    the predictions are the same as those of `predict(steps=max(steps))` for the
    requested steps. Exog and calendar features check that each step uses its
    own predictors.
    """
    series_dt = series.copy()
    series_dt.index = pd.date_range(start='2000-01-01', periods=len(series), freq='MS')

    # Simulated exogenous variable
    rng = np.random.default_rng(9876)
    exog = pd.Series(
        rng.normal(loc=0, scale=1, size=len(series) + 5),
        index=pd.date_range(start='2000-01-01', periods=len(series) + 5, freq='MS'),
        name='exog'
    )
    calendar = CalendarFeatures(features=['month'], encoding=None)

    forecaster = ForecasterDirectMultiVariate(
                     estimator          = LinearRegression(),
                     level              = 'l1',
                     steps              = 5,
                     lags               = 3,
                     calendar_features  = calendar,
                     transformer_series = None,
                     differentiation    = differentiation
                 )
    forecaster.fit(series=series_dt, exog=exog.iloc[:len(series)])
    results = forecaster.predict(steps=steps, exog=exog.iloc[len(series):])
    predictions_all_steps = forecaster.predict(steps=5, exog=exog.iloc[len(series):])

    expected = pd.DataFrame(
                   data  = {'level': ['l1'] * len(steps), 'pred': expected_pred},
                   index = expected_index
               )

    pd.testing.assert_frame_equal(results, expected)
    np.testing.assert_array_almost_equal(
        results['pred'].to_numpy(),
        predictions_all_steps['pred'].to_numpy()[np.array(steps) - 1]
    )


def test_predict_same_output_when_differentiation_steps_not_consecutive_from_1_and_level_without_lags():
    """
    Test predict with differentiation and `steps` not consecutive from 1 when
    the level series has no lags (it is not in `X_train_series_names_in_`). The
    predictions are the same as those of `predict(steps=max(steps))` for the
    requested steps: each step uses its own predictors (exog).
    """
    rng = np.random.default_rng(9876)
    exog = pd.Series(
        rng.normal(loc=0, scale=1, size=len(series) + 5),
        index=pd.RangeIndex(start=0, stop=len(series) + 5),
        name='exog'
    )

    forecaster = ForecasterDirectMultiVariate(
                     estimator          = LinearRegression(),
                     level              = 'l1',
                     steps              = 5,
                     lags               = {'l1': None, 'l2': 3},
                     transformer_series = None,
                     differentiation    = 1
                 )
    forecaster.fit(series=series, exog=exog.iloc[:len(series)])
    results = forecaster.predict(steps=[3, 4, 5], exog=exog.iloc[len(series):])
    predictions_all_steps = forecaster.predict(steps=5, exog=exog.iloc[len(series):])

    pd.testing.assert_frame_equal(results, predictions_all_steps.iloc[2:])


def test_predict_output_when_window_features_steps_1():
    """
    Test output of predict when estimator is LGBMRegressor and window features
    with steps=1.
    """

    rolling = RollingFeatures(stats=['mean', 'sum'], window_sizes=[3, 5])
    forecaster = ForecasterDirectMultiVariate(
        estimator=LGBMRegressor(verbose=-1, random_state=123), level='l1', 
        steps=1, lags=5, window_features=rolling
    )
    forecaster.fit(series=series, exog=exog['exog_1'])
    predictions = forecaster.predict(exog=exog_predict['exog_1'])

    expected = pd.DataFrame(
                   data = np.array([0.6005080563629931]),
                   index   = pd.RangeIndex(start=50, stop=51, step=1),
                   columns = ['l1']
               )
    expected = expected_df_to_long_format(expected)
    
    pd.testing.assert_frame_equal(predictions, expected)


def test_predict_output_when_window_features_steps_10():
    """
    Test output of predict when estimator is LGBMRegressor and window features
    with steps=10.
    """

    rolling = RollingFeatures(stats=['mean', 'sum'], window_sizes=[3, 5])
    forecaster = ForecasterDirectMultiVariate(
        estimator=LGBMRegressor(verbose=-1, random_state=123), level='l1', 
        steps=10, lags=15, window_features=rolling
    )
    forecaster.fit(series=series, exog=exog['exog_1'])
    predictions = forecaster.predict(exog=exog_predict['exog_1'])

    expected = pd.DataFrame(
                   data = np.array([[0.50449652],
                                    [0.48055894],
                                    [0.48574331],
                                    [0.49495002],
                                    [0.50782532],
                                    [0.49700331],
                                    [0.49118152],
                                    [0.49641721],
                                    [0.48853374],
                                    [0.4886057 ]]),
                   index   = pd.RangeIndex(start=50, stop=60, step=1),
                   columns = ['l1']
               )
    expected = expected_df_to_long_format(expected)
    
    pd.testing.assert_frame_equal(predictions, expected)


def test_predict_output_when_last_window_stored_has_NaN():
    """
    Test predict output when the stored last_window_ contains NaN values
    because the original series had NaN near the end. Estimator:
    HistGradientBoostingRegressor (supports NaN natively).
    """
    series_nan = pd.DataFrame(
        {'l1': [1., 2., 3., 4., 5., 6., 7., np.nan, 9., 10.],
         'l2': np.arange(50, 60, dtype=float)},
        index=pd.RangeIndex(start=0, stop=10),
    )
    forecaster = ForecasterDirectMultiVariate(
                     estimator          = HistGradientBoostingRegressor(random_state=123),
                     level              = 'l1',
                     lags               = 3,
                     steps              = 2,
                     transformer_series = None,
                     dropna_from_series = True
                 )

    warn_msg = re.escape(
        "Some rows of the training matrix have missing values. 2 of 6 rows "
        "are dropped per step: 1 with a NaN target and 1 with NaN "
        "predictors (lags, window features or exog). They come from "
        "interspersed NaNs in `series` or `exog`. To keep the rows with NaN "
        "predictors, set `forecaster.dropna_from_series = False` (the "
        "estimator must support NaN)."
    )
    with pytest.warns(MissingValuesWarning, match=warn_msg):
        forecaster.fit(series=series_nan)

    assert forecaster.last_window_.isna().any().any()

    warn_msg = re.escape(
        "`last_window` has missing values."
    )
    with pytest.warns(MissingValuesWarning, match=warn_msg):
        predictions = forecaster.predict(steps=2)

    expected = pd.DataFrame(
                   data    = {'level': ['l1', 'l1'],
                              'pred': np.array([5.5, 6.75])},
                   index   = pd.RangeIndex(start=10, stop=12, step=1),
               )

    pd.testing.assert_frame_equal(predictions, expected)


def test_predict_output_when_last_window_argument_has_NaN():
    """
    Test predict output when a custom last_window with NaN values is passed
    to the predict method. Estimator: HistGradientBoostingRegressor.
    """
    series_clean = pd.DataFrame(
        {'l1': np.arange(1., 21.),
         'l2': np.arange(50., 70.)},
        index=pd.RangeIndex(start=0, stop=20),
    )
    forecaster = ForecasterDirectMultiVariate(
                     estimator          = HistGradientBoostingRegressor(random_state=123),
                     level              = 'l1',
                     lags               = 3,
                     steps              = 2,
                     transformer_series = None,
                     dropna_from_series = False
                 )
    forecaster.fit(series=series_clean)

    last_window_nan = pd.DataFrame(
        {'l1': [np.nan, 19., 20.],
         'l2': [67., 68., 69.]},
        index=pd.RangeIndex(start=17, stop=20),
    )

    warn_msg = re.escape(
        "`last_window` has missing values."
    )
    with pytest.warns(MissingValuesWarning, match=warn_msg):
        predictions = forecaster.predict(steps=2, last_window=last_window_nan)

    expected = pd.DataFrame(
                   data    = {'level': ['l1', 'l1'],
                              'pred': np.array([11.5, 12.5])},
                   index   = pd.RangeIndex(start=20, stop=22, step=1),
               )

    pd.testing.assert_frame_equal(predictions, expected)


def test_predict_with_exog_window_features_and_calendar():
    """
    Test predict output with exogenous, window features and calendar features
    is the same as when not using calendar_features argument and including
    calendar features in the exogenous dataframe.
    """
    series_dt = pd.DataFrame(
        {'l1': series['l1'].values,
         'l2': series['l2'].values},
        index=pd.date_range(start='2020-01-01', periods=len(series), freq='D')
    )
    exog_dt = pd.Series(
        exog['exog_1'].values, index=series_dt.index, name='exog_1'
    )
    exog_predict_dt = pd.Series(
        exog_predict['exog_1'].values[:10],
        index=pd.date_range(start='2020-02-20', periods=10, freq='D'),
        name='exog_1'
    )

    exog_calendar = exog_dt.to_frame()
    exog_calendar['day_of_week'] = exog_calendar.index.day_of_week
    exog_calendar['weekend'] = exog_calendar['day_of_week'].isin([5, 6]).astype(int)
    exog_predict_calendar = exog_predict_dt.to_frame()
    exog_predict_calendar['day_of_week'] = exog_predict_calendar.index.day_of_week
    exog_predict_calendar['weekend'] = (
        exog_predict_calendar['day_of_week'].isin([5, 6]).astype(int)
    )

    rolling = RollingFeatures(stats=['mean', 'std'], window_sizes=4)
    calendar = CalendarFeatures(features=['day_of_week', 'weekend'], encoding=None)

    forecaster = ForecasterDirectMultiVariate(
        LGBMRegressor(verbose=-1, random_state=123),
        level='l1',
        steps=10,
        lags=3,
        window_features=rolling,
        calendar_features=calendar
    )
    forecaster.fit(series=series_dt, exog=exog_dt)
    predictions = forecaster.predict(steps=10, exog=exog_predict_dt)

    forecaster_no_cal = ForecasterDirectMultiVariate(
        LGBMRegressor(verbose=-1, random_state=123),
        level='l1',
        steps=10,
        lags=3,
        window_features=rolling
    )
    forecaster_no_cal.fit(series=series_dt, exog=exog_calendar)
    predictions_no_cal = forecaster_no_cal.predict(steps=10, exog=exog_predict_calendar)

    pd.testing.assert_frame_equal(predictions, predictions_no_cal)


@pytest.mark.parametrize(
    "method",
    ["predict", "predict_bootstrapping"],
    ids=lambda method: f"method: {method}"
)
def test_predict_ValueError_when_exog_has_NaN_and_estimator_is_linear_model(method):
    """
    Test predict and predict_bootstrapping raise a ValueError naming the
    predictor and the step when `exog` has a missing value and the estimator
    is a linear model, which does not accept them (as its `predict` method).
    Before, the fast path of linear models returned a NaN prediction.
    """
    series = pd.DataFrame({
        'l1': np.arange(50, dtype=float), 'l2': np.arange(50, 100, dtype=float)
    })
    exog = pd.Series(np.arange(50, dtype=float), name='exog')
    exog_pred = pd.Series(
        [50., np.nan, 52.], index=pd.RangeIndex(50, 53), name='exog'
    )
    forecaster = ForecasterDirectMultiVariate(
        LinearRegression(), level='l1', lags=3, steps=3
    )
    forecaster.fit(series=series, exog=exog, store_in_sample_residuals=True)

    err_msg = re.escape(
        "Input X contains NaN in the predictors ['exog'] at step 2 (51). "
        "LinearRegression does not accept missing values encoded as NaN, so "
        "its predictions would be NaN."
    )
    with pytest.raises(ValueError, match=err_msg):
        getattr(forecaster, method)(steps=3, exog=exog_pred, suppress_warnings=True)


@pytest.mark.parametrize(
    "estimator",
    [HistGradientBoostingRegressor(max_iter=10, random_state=123),
     LGBMRegressor(n_estimators=10, random_state=123, verbose=-1)],
    ids=lambda estimator: f"estimator: {type(estimator).__name__}"
)
def test_predict_output_when_exog_has_NaN_and_estimator_accepts_NaN(estimator):
    """
    Test predict output when `exog` has a missing value and the estimator
    accepts them: the predictions are not NaN and are the same as those of the
    estimator of each step with the predictors of `create_predict_X`.
    """
    rng = np.random.default_rng(123)
    series = pd.DataFrame({'l1': rng.normal(size=50), 'l2': rng.normal(size=50)})
    exog = pd.Series(np.arange(50, dtype=float), name='exog')
    exog_pred = pd.Series(
        [50., np.nan, 52.], index=pd.RangeIndex(50, 53), name='exog'
    )
    forecaster = ForecasterDirectMultiVariate(
        estimator, level='l1', lags=3, steps=3, transformer_series=None
    )
    forecaster.fit(series=series, exog=exog)
    predictions = forecaster.predict(steps=3, exog=exog_pred, suppress_warnings=True)
    X_predict = forecaster.create_predict_X(
        steps=3, exog=exog_pred, suppress_warnings=True
    ).drop(columns='level')
    expected = np.array([
        forecaster.estimators_[step].predict(X_predict.iloc[[step - 1]]).item()
        for step in [1, 2, 3]
    ])

    assert not predictions['pred'].isna().any()
    np.testing.assert_array_almost_equal(predictions['pred'].to_numpy(), expected)


def test_predict_output_when_allow_nan_predictions_and_exog_has_NaN():
    """
    Test predict output when `_allow_nan_predictions=True` (set only by
    multi-series backtesting) and `exog` has a missing value: the linear
    model returns a NaN prediction for that step, instead of raising, and the
    other steps are predicted.
    """
    series = pd.DataFrame({
        'l1': np.arange(50, dtype=float), 'l2': np.arange(50, 100, dtype=float)
    })
    exog = pd.Series(np.arange(50, dtype=float), name='exog')
    exog_pred = pd.Series(
        [50., np.nan, 52.], index=pd.RangeIndex(50, 53), name='exog'
    )
    forecaster = ForecasterDirectMultiVariate(
        LinearRegression(), level='l1', lags=3, steps=3
    )
    forecaster.fit(series=series, exog=exog)
    forecaster._allow_nan_predictions = True
    predictions = forecaster.predict(steps=3, exog=exog_pred, suppress_warnings=True)

    np.testing.assert_array_equal(
        predictions['pred'].isna().to_numpy(), [False, True, False]
    )


@pytest.mark.parametrize(
    "steps",
    [[3], [2, 1, 3], [3, 1, 2]],
    ids=lambda steps: f"steps: {steps}"
)
def test_predict_ValueError_with_date_when_exog_has_NaN_and_differentiation_with_steps_not_consecutive(
    steps
):
    """
    Test predict raises a ValueError naming the step and its date when the
    forecaster uses differentiation, `exog` has a missing value in step 2 and
    the steps are not consecutive from 1 or not ordered. The predictors of
    every step up to `max(steps)` are needed to revert the differentiation,
    so the date comes from their index, not from the prediction index of the
    requested steps. Before, the date was missing or was the one of another
    step.
    """
    series = pd.DataFrame({
        'l1': np.arange(50, dtype=float) ** 1.5, 'l2': np.arange(50, dtype=float)
    })
    exog = pd.Series(np.arange(50, dtype=float), name='exog')
    exog_pred = pd.Series(
        [50., np.nan, 52.], index=pd.RangeIndex(50, 53), name='exog'
    )
    forecaster = ForecasterDirectMultiVariate(
        LinearRegression(), level='l1', lags=3, steps=3, differentiation=1
    )
    forecaster.fit(series=series, exog=exog)

    err_msg = re.escape(
        "Input X contains NaN in the predictors ['exog'] at step 2 (51). "
        "LinearRegression does not accept missing values encoded as NaN"
    )
    with pytest.raises(ValueError, match=err_msg):
        forecaster.predict(steps=steps, exog=exog_pred, suppress_warnings=True)


# Series with a trend, so that the differentiation is needed, and a daily
# index, so that the error names the date of the missing value.
series_diff = pd.DataFrame(
    {
        'l1': np.arange(30, dtype=float) + np.random.default_rng(123).normal(size=30),
        'l2': np.arange(30, dtype=float) + np.random.default_rng(456).normal(size=30)
    },
    index=pd.date_range("2020-01-01", periods=30, freq="D")
)


@pytest.mark.parametrize(
    "method",
    ["predict", "predict_interval", "predict_quantiles"],
    ids=lambda method: f"method: {method}"
)
@pytest.mark.parametrize(
    "estimator",
    [LinearRegression(), HistGradientBoostingRegressor(max_iter=10, random_state=123)],
    ids=lambda estimator: f"estimator: {type(estimator).__name__}"
)
def test_predict_ValueError_when_last_value_of_level_is_NaN_and_differentiation(
    estimator, method
):
    """
    Test predict methods raise a ValueError naming the series and the date
    when the last value of the series predicted (`level`) is NaN and
    `differentiation=1`. No predictor reads it (`lags=[3]`), but the
    differentiation is reverted from it, so all the predictions were NaN,
    with any estimator, without error.
    """
    series = series_diff.copy()
    series.iloc[-1, 0] = np.nan
    forecaster = ForecasterDirectMultiVariate(
                     estimator=estimator, level='l1', lags=[3], steps=2,
                     differentiation=1, dropna_from_series=True
                 )
    forecaster.fit(series=series, store_in_sample_residuals=True)

    err_msg = re.escape(
        "The series 'l1' (or `last_window`) has missing values (NaN) at "
        "['2020-01-30 00:00:00']. With `differentiation`, the predictions are "
        "reverted to the original scale from the last value of the series, so "
        "all of them would be NaN, with any estimator. Fill the missing values "
        "of the series (or `last_window`)."
    )
    with pytest.raises(ValueError, match=err_msg):
        getattr(forecaster, method)(steps=2, suppress_warnings=True)


def test_predict_output_when_last_value_of_other_series_is_NaN_and_differentiation():
    """
    Test predict output when the last value of a series that is not the
    `level` is NaN and `differentiation=1`: only the differentiation of the
    level is reverted, so no error is raised and, with an estimator that
    accepts NaN, the predictions are not NaN.
    """
    series = series_diff.copy()
    series.iloc[-1, 1] = np.nan
    forecaster = ForecasterDirectMultiVariate(
                     estimator=HistGradientBoostingRegressor(max_iter=10, random_state=123),
                     level='l1', lags=[3], steps=2, differentiation=1,
                     dropna_from_series=True
                 )
    forecaster.fit(series=series)
    predictions = forecaster.predict(steps=2, suppress_warnings=True)

    assert not predictions['pred'].isna().any()


class WindowFeatureWriteableFlag:
    """
    Window feature (mean of the last 3 values) that stores whether the array
    received by `transform` is writeable.
    """

    def __init__(self):
        self.window_sizes = 3
        self.features_names = ['mean_3']
        self.writeable = []

    def transform_batch(self, X):
        return X.rolling(3).mean().shift(1).to_frame('mean_3').iloc[3:]

    def transform(self, X):
        self.writeable.append(X.flags.writeable)
        return np.array([X[-3:].mean()])


def test_predict_window_features_receive_writeable_array_when_transformer_series_is_None():
    """
    Test that, without `transformer_series`, the window features receive a
    writeable array in predict, as in the rest of forecasters. With pandas 3,
    the values of a DataFrame column are a read-only view, which compiled
    functions that require a writeable buffer do not accept.
    """
    forecaster = ForecasterDirectMultiVariate(
                     estimator          = LinearRegression(),
                     level              = 'l1',
                     steps              = 2,
                     lags               = 3,
                     window_features    = WindowFeatureWriteableFlag(),
                     transformer_series = None
                 )
    forecaster.fit(series=series)
    predictions = forecaster.predict()

    expected = pd.DataFrame(
                   data    = {
                       'level': ['l1', 'l1'],
                       'pred': [0.6280351308606609, 0.3868732879236068]
                   },
                   index   = pd.RangeIndex(start=50, stop=52, step=1)
               )

    assert forecaster.window_features[0].writeable == [True, True]
    pd.testing.assert_frame_equal(predictions, expected)


@pytest.mark.parametrize(
    'dtype',
    ['bool', 'Int64', 'double[pyarrow]'],
    ids=lambda dtype: f'dtype: {dtype}'
)
def test_predict_output_when_exog_has_bool_nullable_or_pyarrow_column(dtype):
    """
    Test predict output when exog has a bool, nullable or pyarrow column next
    to a float column. The predictions are the same for all the dtypes.
    """
    if 'pyarrow' in dtype:
        pytest.importorskip('pyarrow')
    exog_2 = [1, 0, 0, 1, 1] * 10
    if dtype == 'bool':
        exog_2 = [bool(value) for value in exog_2]
    df_exog = pd.DataFrame({
        'exog_1': exog['exog_1'].to_numpy(),
        'exog_2': pd.array(exog_2, dtype=dtype)
    })
    exog_predict = df_exog.iloc[:5].copy()
    exog_predict.index = pd.RangeIndex(start=50, stop=55)

    forecaster = ForecasterDirectMultiVariate(
        LinearRegression(), level='l1', lags=3, steps=3
    )
    forecaster.fit(series=series, exog=df_exog)
    predictions = forecaster.predict(exog=exog_predict)

    expected = pd.DataFrame(
                   data  = {'level': ['l1'] * 3, 'pred': [0.57535814, 0.36334958, 0.39976174]},
                   index = pd.RangeIndex(start=50, stop=53, step=1)
               )

    pd.testing.assert_frame_equal(predictions, expected)


@pytest.mark.parametrize(
    'categorical_features',
    ['auto', ['exog_2']],
    ids=lambda cf: f'categorical_features: {cf}'
)
def test_predict_output_when_HistGradientBoostingRegressor_and_exog_has_category_and_bool(categorical_features):
    """
    Test predict output when using HistGradientBoostingRegressor and exog has
    a categorical column and a bool column. With a list of categorical
    features, exog also has a category with integer categories that is not in
    the list and is used as a numeric column.
    """
    df_exog = pd.DataFrame({
        'exog_1': exog['exog_1'].to_numpy(),
        'exog_2': pd.Categorical(['a', 'b', 'c', 'd', 'e'] * 10),
        'exog_3': [True, False, False, True, True] * 10
    })
    if categorical_features != 'auto':
        df_exog['exog_4'] = pd.Categorical([10, 20, 30, 40, 50] * 10)
    exog_predict = df_exog.iloc[:5].copy()
    exog_predict.index = pd.RangeIndex(start=50, stop=55)

    forecaster = ForecasterDirectMultiVariate(
                     estimator            = HistGradientBoostingRegressor(random_state=123),
                     level                = 'l1',
                     lags                 = 3,
                     steps                = 3,
                     categorical_features = categorical_features
                 )
    forecaster.fit(series=series, exog=df_exog)
    predictions = forecaster.predict(exog=exog_predict)

    expected = pd.DataFrame(
                   data  = {'level': ['l1'] * 3, 'pred': [0.67538035, 0.41742086, 0.50842918]},
                   index = pd.RangeIndex(start=50, stop=53, step=1)
               )

    pd.testing.assert_frame_equal(predictions, expected)


@pytest.mark.parametrize(
    'dtype',
    ['Int64', 'Float64', 'boolean'],
    ids=lambda dtype: f'dtype: {dtype}'
)
def test_predict_MissingValuesWarning_and_ValueError_when_nullable_exog_has_missing_values(dtype):
    """
    Test predict issues a MissingValuesWarning and raises the ValueError of
    NaN in the predictors, not a TypeError, when a nullable column of exog
    has a missing value and the estimator does not accept NaN.
    """
    exog_2 = [1, 0, 0, 1, 1] * 10
    if dtype == 'boolean':
        exog_2 = [bool(value) for value in exog_2]
    df_exog = pd.DataFrame({
        'exog_1': exog['exog_1'].to_numpy(),
        'exog_2': pd.array(exog_2, dtype=dtype)
    })
    exog_predict = df_exog.iloc[:5].copy()
    exog_predict.index = pd.RangeIndex(start=50, stop=55)
    exog_predict.loc[51, 'exog_2'] = pd.NA

    forecaster = ForecasterDirectMultiVariate(
        LinearRegression(), level='l1', lags=3, steps=3
    )
    forecaster.fit(series=series, exog=df_exog)

    warn_msg = re.escape("`exog` has missing values.")
    err_msg = re.escape(
        "Input X contains NaN in the predictors ['exog_2'] at step 2 (51)."
    )
    with pytest.warns(MissingValuesWarning, match=warn_msg):
        with pytest.raises(ValueError, match=err_msg):
            forecaster.predict(exog=exog_predict)
