# Unit test predict ForecasterDirect
# ==============================================================================
import re
import pytest
import numpy as np
import pandas as pd
from sklearn.exceptions import NotFittedError
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler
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
from skforecast.direct import ForecasterDirect
from skforecast.exceptions import MissingValuesWarning
from skforecast.utils._pandas_compat import PANDAS_GE_3

# Fixtures
from .fixtures_forecaster_direct import y as y_categorical
from .fixtures_forecaster_direct import exog as exog_categorical
from .fixtures_forecaster_direct import exog_predict as exog_predict_categorical
from .fixtures_forecaster_direct import data  # to test results when using differentiation


@pytest.mark.parametrize(
    "forecaster_kwargs",
    [
        {"estimator": LinearRegression(), "lags": 5, "steps": 2},
        {"estimator": LinearRegression(), "lags": 5, "steps": 2,
         "window_features": RollingFeatures(stats=['mean'], window_sizes=3)},
        {"estimator": LinearRegression(), "lags": 5, "steps": 2,
         "window_features": RollingFeatures(stats=['mean'], window_sizes=3),
         "transformer_y": StandardScaler(), "transformer_exog": StandardScaler()},
        {"estimator": LinearRegression(), "lags": 5, "steps": 2,
         "window_features": RollingFeatures(stats=['mean'], window_sizes=3),
         "transformer_y": StandardScaler(), "transformer_exog": StandardScaler(),
         "differentiation": 1},
        {"estimator": LinearRegression(), "lags": 5, "steps": 2,
         "transformer_y": StandardScaler(copy=False),
         "transformer_exog": make_pipeline(StandardScaler(copy=False))},
    ],
    ids=["base", "window_features", "transformers", "differentiation",
         "in_place_transformers"]
)
def test_predict_does_not_modify_y_exog(forecaster_kwargs):
    """
    Test forecaster.predict does not modify y, exog, exog_predict or last_window.
    """
    y_local = y_categorical.copy()
    exog_local = exog_categorical.copy()
    exog_predict_local = exog_predict_categorical.copy()
    last_window_local = y_local.iloc[-6:].copy()

    y_copy = y_local.copy()
    exog_copy = exog_local.copy()
    exog_predict_copy = exog_predict_local.copy()
    last_window_copy = last_window_local.copy()

    forecaster = ForecasterDirect(**forecaster_kwargs)
    forecaster.fit(y=y_local, exog=exog_local)
    _ = forecaster.predict(steps=2, exog=exog_predict_local, last_window=last_window_local)

    pd.testing.assert_series_equal(y_local, y_copy)
    pd.testing.assert_series_equal(exog_local, exog_copy)
    pd.testing.assert_series_equal(last_window_local, last_window_copy)
    pd.testing.assert_series_equal(exog_predict_local, exog_predict_copy)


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
    y_local = pd.Series(np.arange(20, dtype=float), name='y')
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

    forecaster = ForecasterDirect(
                     estimator            = LinearRegression(),
                     steps                = 2,
                     lags                 = 3,
                     transformer_exog     = transformer_exog,
                     categorical_features = categorical_features
                 )
    forecaster.fit(y=y_local, exog=exog_local)
    _ = forecaster.predict(steps=2, exog=exog_predict_local)

    pd.testing.assert_frame_equal(exog_local, exog_copy)
    pd.testing.assert_frame_equal(exog_predict_local, exog_predict_copy)


@pytest.mark.parametrize("steps", [[1, 2.0, 3], [1, 4.]], 
                         ids=lambda steps: f'steps: {steps}')
def test_predict_TypeError_when_steps_list_contain_floats(steps):
    """
    Test predict TypeError when steps is a list with floats.
    """
    forecaster = ForecasterDirect(
        estimator=LinearRegression(), lags=3, steps=5
    )
    forecaster.fit(y=pd.Series(np.arange(10)))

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
    forecaster = ForecasterDirect(
        estimator=LinearRegression(), lags=3, steps=5
    )

    err_msg = re.escape(
        "This Forecaster instance is not fitted yet. Call `fit` with "
        "appropriate arguments before using predict."
    )
    with pytest.raises(NotFittedError, match = err_msg):
        forecaster.predict(steps=5)


def test_predict_ValueError_when_exog_index_does_not_follow_freq():
    """
    Test ValueError is raised when `exog` starts one step ahead of
    `last_window`, but it has gaps (one value every two days with a daily
    series), and the steps predicted are not consecutive from 1. `exog` is
    used by position up to the last step, so the predictions would use the
    values of other dates.
    """
    index = pd.date_range(start='2020-01-01', periods=50, freq='D')
    y = pd.Series(np.arange(50, dtype=float) * 2, index=index, name='y')
    exog = pd.Series(np.arange(50, dtype=float), index=index, name='exog')
    exog_pred = pd.Series(
        data  = np.arange(50, 60, 2, dtype=float),
        index = pd.DatetimeIndex(['2020-02-20', '2020-02-22', '2020-02-24',
                                  '2020-02-26', '2020-02-28']),
        name  = 'exog'
    )

    forecaster = ForecasterDirect(LinearRegression(), steps=5, lags=3)
    forecaster.fit(y=y, exog=exog)

    err_msg = re.escape(
        "`exog` must have consecutive values following the frequency of "
        "`last_window` for the 5 steps predicted.\n"
        "    Expected index at position 1 : 2020-02-21 00:00:00.\n"
        "    `exog` index at position 1 : 2020-02-22 00:00:00.\n"
    )
    with pytest.raises(ValueError, match = err_msg):
        forecaster.predict(steps=[3, 4, 5], exog=exog_pred)


@pytest.mark.parametrize("steps", [3, [1, 2, 3], None], 
                         ids=lambda steps: f'steps: {steps}')
def test_predict_output_when_estimator_is_LinearRegression(steps):
    """
    Test predict output when using LinearRegression as estimator.
    """
    forecaster = ForecasterDirect(
        estimator=LinearRegression(), lags=3, steps=3
    )
    forecaster.fit(
        y=pd.Series(np.arange(50), index=pd.date_range(start='2020-01-01', periods=50, freq='D'))
    )
    results = forecaster.predict(steps=steps)

    expected = pd.Series(
                   data  = np.array([50., 51., 52.]),
                   index = pd.date_range(start='2020-02-20', periods=3, freq='D'),
                   name  = 'pred'
               )
    
    pd.testing.assert_series_equal(results, expected)


@pytest.mark.parametrize("steps",
                         [np.int64(3), np.int32(3)],
                         ids=lambda steps: f'steps: {type(steps).__name__}')
def test_predict_output_when_forecaster_steps_is_numpy_integer(steps):
    """
    Test predict output, with `steps=None`, when the forecaster is created
    with a numpy integer `steps`.
    """
    forecaster = ForecasterDirect(
        estimator=LinearRegression(), lags=3, steps=steps
    )
    forecaster.fit(
        y=pd.Series(np.arange(50), index=pd.date_range(start='2020-01-01', periods=50, freq='D'))
    )
    results = forecaster.predict()

    expected = pd.Series(
                   data  = np.array([50., 51., 52.]),
                   index = pd.date_range(start='2020-02-20', periods=3, freq='D'),
                   name  = 'pred'
               )

    pd.testing.assert_series_equal(results, expected)


def test_predict_output_when_with_list_interspersed():
    """
    Test predict output when using LinearRegression as estimator and steps is
    a list with interspersed steps.
    """
    forecaster = ForecasterDirect(
        estimator=LinearRegression(), lags=3, steps=5
    )
    forecaster.fit(y=pd.Series(np.arange(50)))
    results = forecaster.predict(steps=[1, 4])
    
    expected = pd.Series(
                   data  = np.array([50., 53.]),
                   index = pd.RangeIndex(start=50, stop=54, step=1)[[0, 3]],
                   name  = 'pred'
               )
    
    pd.testing.assert_series_equal(results, expected)


def test_predict_output_when_using_last_window():
    """
    Test predict output when using LinearRegression as estimator and last_window.
    """
    forecaster = ForecasterDirect(
        estimator=LinearRegression(), lags=3, steps=5
    )
    forecaster.fit(y=pd.Series(np.arange(50)))
    last_window = pd.Series(data  = [47, 48, 49], 
                            index = pd.RangeIndex(start=47, stop=50, step=1))
    results = forecaster.predict(steps=[1, 2, 3, 4], last_window=last_window)

    expected = pd.Series(
                   data  = np.array([50., 51., 52., 53.]),
                   index = pd.RangeIndex(start=50, stop=54, step=1),
                   name  = 'pred'
               )
    
    pd.testing.assert_series_equal(results, expected)


def test_predict_output_when_using_exog():
    """
    Test predict output when using LinearRegression as estimator and exog.
    """
    forecaster = ForecasterDirect(
        estimator=LinearRegression(), lags=3, steps=5
    )
    forecaster.fit(
        y=pd.Series(np.arange(50)),
        exog=pd.Series(np.arange(start=100, stop=150, step=1), name="exog")
    )
    results = forecaster.predict(
                  steps = 5, 
                  exog  = pd.Series(np.arange(start=25, stop=50, step=0.5),
                                    index=pd.RangeIndex(start=50, stop=100),
                                    name="exog")
              )
    
    expected = pd.Series(
                   data  = np.array([18.750, 19.625, 20.500, 21.375, 22.250]),
                   index = pd.RangeIndex(start=50, stop=55, step=1),
                   name  = 'pred'
               )

    pd.testing.assert_series_equal(results, expected)


def test_predict_output_when_with_transform_y():
    """
    Test predict output when using LinearRegression as estimator and StandardScaler.
    """
    y = pd.Series(
            np.array([-0.59,  0.02, -0.9 ,  1.09, -3.61,  0.72, -0.11, -0.4 ,  0.49,
                       0.67,  0.54, -0.17,  0.54,  1.49, -2.26, -0.41, -0.64, -0.8 ,
                      -0.61, -0.88])
        )
    transformer_y = StandardScaler()

    forecaster = ForecasterDirect(
                     estimator     = LinearRegression(),
                     lags          = 5,
                     steps         = 5,
                     transformer_y = transformer_y,
                 )
    forecaster.fit(y=y)
    predictions = forecaster.predict()

    expected = pd.Series(
                   data  = np.array([0.27498792, 0.1134674 , 0.3824246 , 0.62852197, 0.44001725]),
                   index = pd.RangeIndex(start=20, stop=25, step=1),
                   name  = 'pred'
               )
    
    pd.testing.assert_series_equal(predictions, expected)


@pytest.mark.parametrize("n_jobs", [1, -1, 'auto'], 
                         ids=lambda n_jobs: f'n_jobs: {n_jobs}')
def test_predict_output_when_transform_y_and_transform_exog(n_jobs):
    """
    Test predict output when using LinearRegression as estimator, StandardScaler
    as transformer_y and transformer_exog as transformer_exog.
    """
    y = pd.Series(
            np.array([-0.59,  0.02, -0.9 ,  1.09, -3.61,  0.72, -0.11, -0.4 ,  0.49,
                       0.67,  0.54, -0.17,  0.54,  1.49, -2.26, -0.41, -0.64, -0.8 ,
                      -0.61, -0.88])
        )
    exog = pd.DataFrame({
                'col_1': [7.5, 24.4, 60.3, 57.3, 50.7, 41.4, 87.2, 47.4, 60.3, 87.2,
                          7.5, 60.4, 50.3, 57.3, 24.7, 87.4, 87.2, 60.4, 50.7, 7.5],
                'col_2': ['a'] * 10 + ['b'] * 10}
           )
    exog_predict = exog.copy()
    exog_predict.index = pd.RangeIndex(start=20, stop=40)

    transformer_y = StandardScaler()
    transformer_exog = ColumnTransformer(
                           [('scale', StandardScaler(), ['col_1']),
                            ('onehot', OneHotEncoder(), ['col_2'])],
                           remainder = 'passthrough',
                           verbose_feature_names_out = False
                       )
    
    forecaster = ForecasterDirect(
                     estimator        = LinearRegression(),
                     lags             = 5,
                     steps            = 5,
                     transformer_y    = transformer_y,
                     transformer_exog = transformer_exog,
                     n_jobs           = n_jobs
                 )
    forecaster.fit(y=y, exog=exog)
    predictions = forecaster.predict(steps=[1, 2, 3, 4, 5], exog=exog_predict)

    expected = pd.Series(
                   data  = np.array([1.10855119, -0.83442443, 0.9434436 , 0.6676508 , 0.58666266]),
                   index = pd.RangeIndex(start=20, stop=25, step=1),
                   name  = 'pred'
               )
    
    pd.testing.assert_series_equal(predictions, expected)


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
    
    forecaster = ForecasterDirect(
                     estimator   = LinearRegression(), 
                     lags        = 3, 
                     steps       = 3, 
                     weight_func = custom_weights
                 )
    forecaster.fit(y=pd.Series(np.arange(50)))
    results = forecaster.predict(steps=3)

    expected = pd.Series(
                   data  = np.array([50., 51., 52.]),
                   index = pd.RangeIndex(start=50, stop=53, step=1),
                   name  = 'pred'
               )
    
    pd.testing.assert_series_equal(results, expected)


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
    df_exog = pd.DataFrame({'exog_1': exog_categorical,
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
    # so categorical indices in X_train_step (5 lags + 3 exog) are [5, 6].
    # HistGradientBoostingRegressor requires integer indices when X is numpy.
    forecaster = ForecasterDirect(
                     estimator             = HistGradientBoostingRegressor(
                                                 categorical_features = [5, 6],
                                                 random_state         = 123
                                             ),
                     lags                  = 5,
                     steps                 = 10, 
                     transformer_y         = None,
                     transformer_exog      = transformer_exog,
                     categorical_features  = None
                 )
    forecaster.fit(y=y_categorical, exog=df_exog)
    assert forecaster.X_train_features_names_out_ == [
        'lag_1', 'lag_2', 'lag_3', 'lag_4', 'lag_5', 'exog_2', 'exog_3', 'exog_1'
    ]
    predictions = forecaster.predict(steps=10, exog=exog_predict)
    
    # Categorical features managed by the forecaster
    forecaster_2 = ForecasterDirect(
                       estimator             = HistGradientBoostingRegressor(
                                                   random_state = 123
                                               ),
                       lags                  = 5,
                       steps                 = 10,
                       transformer_y         = None,
                       transformer_exog      = None,
                       categorical_features  = categorical_features
                   )
    forecaster_2.fit(y=y_categorical, exog=df_exog)
    assert forecaster_2.X_train_features_names_out_ == [
        'lag_1', 'lag_2', 'lag_3', 'lag_4', 'lag_5', 'exog_1', 'exog_2', 'exog_3'
    ]
    predictions_2 = forecaster_2.predict(steps=10, exog=exog_predict)

    expected = pd.Series(
                   data = np.array([0.50131059, 0.49276926, 0.47433929, 0.4668392 , 
                                    0.47754412, 0.47360906, 0.47749396, 0.48461923, 
                                    0.48686681, 0.50223394]),
                   index = pd.RangeIndex(start=50, stop=60, step=1),
                   name = 'pred'
               )
    
    pd.testing.assert_series_equal(predictions, expected)
    pd.testing.assert_series_equal(predictions_2, expected)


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
        {'exog_1': exog_categorical,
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
    # so categorical indices in X_train_step (5 lags + 3 exog) are [5, 6].
    # LGBMRegressor requires integer indices when X is numpy.
    forecaster = ForecasterDirect(
                     estimator            = LGBMRegressor(random_state=123, verbose=-1),
                     lags                 = 5,
                     steps                = 10,
                     transformer_y        = None,
                     transformer_exog     = transformer_exog,
                     categorical_features = None,
                     fit_kwargs           = {'categorical_feature': [5, 6]}
                 )
    forecaster.fit(y=y_categorical, exog=df_exog)
    assert forecaster.X_train_features_names_out_ == [
        'lag_1', 'lag_2', 'lag_3', 'lag_4', 'lag_5', 'exog_2', 'exog_3', 'exog_1'
    ]
    predictions = forecaster.predict(steps=10, exog=exog_predict)
    
    forecaster_2 = ForecasterDirect(
                       estimator            = LGBMRegressor(random_state=123, verbose=-1),
                       lags                 = 5,
                       steps                = 10,
                       transformer_y        = None,
                       transformer_exog     = None,
                       categorical_features = categorical_features
                   )
    forecaster_2.fit(y=y_categorical, exog=df_exog)
    assert forecaster_2.X_train_features_names_out_ == [
        'lag_1', 'lag_2', 'lag_3', 'lag_4', 'lag_5', 'exog_1', 'exog_2', 'exog_3'
    ]
    predictions_2 = forecaster_2.predict(steps=10, exog=exog_predict)

    expected = pd.Series(
                   data = np.array([0.50131059, 0.49276926, 0.47433929, 0.46683919, 
                                    0.47754412, 0.47360906, 0.47749395, 0.48461923, 
                                    0.48686681, 0.50223394]),
                   index = pd.RangeIndex(start=50, stop=60, step=1),
                   name = 'pred'
               )
    
    pd.testing.assert_series_equal(predictions, expected)
    pd.testing.assert_series_equal(predictions_2, expected)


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
    df_exog = pd.DataFrame({'exog_1': exog_categorical,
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
    
    forecaster = ForecasterDirect(
                     estimator            = LGBMRegressor(random_state=123, verbose=-1),
                     lags                 = 5,
                     steps                = 10, 
                     transformer_y        = None,
                     transformer_exog     = transformer_exog,
                     categorical_features = None,
                     fit_kwargs           = {'categorical_feature': 'auto'}
                 )
    forecaster.fit(y=y_categorical, exog=df_exog)
    predictions = forecaster.predict(steps=10, exog=exog_predict)
    
    forecaster_2 = ForecasterDirect(
                       estimator            = LGBMRegressor(random_state=123, verbose=-1),
                       lags                 = 5,
                       steps                = 10,
                       transformer_y        = None,
                       transformer_exog     = None,
                       categorical_features = categorical_features
                   )
    forecaster_2.fit(y=y_categorical, exog=df_exog)
    predictions_2 = forecaster_2.predict(steps=10, exog=exog_predict)

    expected = pd.Series(
                   data = np.array([0.50131059, 0.49276926, 0.47433929, 0.46683919, 
                                    0.47754412, 0.47360906, 0.47749395, 0.48461923, 
                                    0.48686681, 0.50223394]),
                   index = pd.RangeIndex(start=50, stop=60, step=1),
                   name = 'pred'
               )
    
    pd.testing.assert_series_equal(predictions, expected)
    pd.testing.assert_series_equal(predictions_2, expected)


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
        {'exog_1': exog_categorical,
         'exog_2': ['a', 'b', 'c', 'd', 'e'] * 10,
         'exog_3': pd.Categorical(['F', 'G', 'H', 'I', 'J'] * 10)}
    )
    df_exog_encoded = pd.DataFrame(
        {'exog_1': exog_categorical,
         'exog_2': [0., 1., 2., 3., 4.] * 10,
         'exog_3': [0., 1., 2., 3., 4.] * 10}
    )

    exog_predict = df_exog.copy()
    exog_predict.index = pd.RangeIndex(start=50, stop=100)
    exog_predict_encoded = df_exog_encoded.copy()
    exog_predict_encoded.index = pd.RangeIndex(start=50, stop=100)

    forecaster = ForecasterDirect(
                     estimator            = make_pipeline(
                                                StandardScaler(),
                                                LGBMRegressor(random_state=123, verbose=-1)
                                            ),
                     lags                 = 5,
                     steps                = 10,
                     categorical_features = None
                 )
    forecaster.fit(y=y_categorical, exog=df_exog_encoded)
    predictions = forecaster.predict(steps=10, exog=exog_predict_encoded)

    forecaster_2 = ForecasterDirect(
                       estimator            = make_pipeline(
                                                  StandardScaler(),
                                                  LGBMRegressor(random_state=123, verbose=-1)
                                              ),
                       lags                 = 5,
                       steps                = 10,
                       categorical_features = categorical_features
                   )
    forecaster_2.fit(y=y_categorical, exog=df_exog)
    predictions_2 = forecaster_2.predict(steps=10, exog=exog_predict)

    expected = pd.Series(
                   data = np.array([0.5013105907, 0.4927692556, 0.4743392908, 0.4668391937,
                                    0.4775441175, 0.4736090578, 0.4774939528, 0.4846192327,
                                    0.4868668129, 0.5022339417]),
                   index = pd.RangeIndex(start=50, stop=60, step=1),
                   name = 'pred'
               )

    pd.testing.assert_series_equal(predictions, expected)
    pd.testing.assert_series_equal(predictions_2, expected)


def test_predict_output_when_with_exog_and_differentiation_is_1_steps_1():
    """
    Test predict output when using LinearRegression as estimator and 
    differentiation=1 and steps=1.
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

    forecaster_1 = ForecasterDirect(estimator=LinearRegression(), steps=1, lags=15)
    forecaster_1.fit(y=data_diff.loc[:end_train], exog=exog_diff.loc[:end_train])
    predictions_diff = forecaster_1.predict(exog=exog_diff.loc[end_train:])
    # Revert the differentiation
    last_value_train = data.loc[:end_train].iloc[[-1]]
    predictions_1 = pd.concat([last_value_train, predictions_diff]).cumsum()[1:]

    forecaster_2 = ForecasterDirect(estimator=LinearRegression(), steps=1, lags=15, differentiation=1)
    forecaster_2.fit(y=data.loc[:end_train], exog=exog.loc[:end_train])
    predictions_2 = forecaster_2.predict(exog=exog.loc[end_train:])

    pd.testing.assert_series_equal(predictions_1.asfreq('MS'), predictions_2, check_names=False)


def test_predict_output_when_with_exog_and_differentiation_is_1_steps_10():
    """
    Test predict output when using LinearRegression as estimator and 
    differentiation=1 and steps=10.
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

    forecaster_1 = ForecasterDirect(estimator=LinearRegression(), steps=10, lags=15)
    forecaster_1.fit(y=data_diff.loc[:end_train], exog=exog_diff.loc[:end_train])
    predictions_diff = forecaster_1.predict(exog=exog_diff.loc[end_train:])
    # Revert the differentiation
    last_value_train = data.loc[:end_train].iloc[[-1]]
    predictions_1 = pd.concat([last_value_train, predictions_diff]).cumsum()[1:]

    forecaster_2 = ForecasterDirect(
        estimator=LinearRegression(), steps=10, lags=15, differentiation=1
    )
    forecaster_2.fit(y=data.loc[:end_train], exog=exog.loc[:end_train])
    predictions_2 = forecaster_2.predict(exog=exog.loc[end_train:])

    pd.testing.assert_series_equal(predictions_1.asfreq('MS'), predictions_2, check_names=False)


def test_predict_output_when_with_exog_and_differentiation_is_2():
    """
    Test predict output when using LinearRegression as estimator and differentiation=2.
    """

    # Data differentiated
    differentiator_1 = TimeSeriesDifferentiator(order=1)
    differentiator_2 = TimeSeriesDifferentiator(order=2)
    data_diff_1 = differentiator_1.fit_transform(data.to_numpy())
    data_diff_1 = pd.Series(data_diff_1, index=data.index).dropna()
    data_diff_2 = differentiator_2.fit_transform(data.to_numpy())
    data_diff_2 = pd.Series(data_diff_2, index=data.index).dropna()

    # Simulated exogenous variable
    rng = np.random.default_rng(9876)
    exog = pd.Series(
        rng.normal(loc=0, scale=1, size=len(data)), index=data.index, name='exog'
    )
    exog_diff_2 = exog.iloc[2:]
    end_train = '2003-03-01 23:59:00'

    forecaster_1 = ForecasterDirect(estimator=LinearRegression(), steps=1, lags=15)
    forecaster_1.fit(y=data_diff_2.loc[:end_train], exog=exog_diff_2.loc[:end_train])
    predictions_diff_2 = forecaster_1.predict(exog=exog_diff_2.loc[end_train:])
    
    # Revert the differentiation
    last_value_train_diff = data_diff_1.loc[:end_train].iloc[[-1]]
    predictions_diff_1 = pd.concat([last_value_train_diff, predictions_diff_2]).cumsum()[1:]
    last_value_train = data.loc[:end_train].iloc[[-1]]
    predictions_1 = pd.concat([last_value_train, predictions_diff_1]).cumsum()[1:]

    forecaster_2 = ForecasterDirect(
        estimator=LinearRegression(), steps=1, lags=15, differentiation=2
    )
    forecaster_2.fit(y=data.loc[:end_train], exog=exog.loc[:end_train])
    predictions_2 = forecaster_2.predict(exog=exog.loc[end_train:])

    pd.testing.assert_series_equal(predictions_1.asfreq('MS'), predictions_2, check_names=False)


def test_predict_output_when_with_exog_and_differentiation_is_2_steps_10():
    """
    Test predict output when using LinearRegression as estimator and 
    differentiation=2 and steps=10.
    """

    # Data differentiated
    differentiator_1 = TimeSeriesDifferentiator(order=1)
    differentiator_2 = TimeSeriesDifferentiator(order=2)
    data_diff_1 = differentiator_1.fit_transform(data.to_numpy())
    data_diff_1 = pd.Series(data_diff_1, index=data.index).dropna()
    data_diff_2 = differentiator_2.fit_transform(data.to_numpy())
    data_diff_2 = pd.Series(data_diff_2, index=data.index).dropna()

    # Simulated exogenous variable
    rng = np.random.default_rng(9876)
    exog = pd.Series(
        rng.normal(loc=0, scale=1, size=len(data)), index=data.index, name='exog'
    )
    exog_diff_2 = exog.iloc[2:]
    end_train = '2003-03-01 23:59:00'
    
    forecaster_1 = ForecasterDirect(estimator=LinearRegression(), steps=10, lags=15)
    forecaster_1.fit(y=data_diff_2.loc[:end_train], exog=exog_diff_2.loc[:end_train])
    predictions_diff_2 = forecaster_1.predict(exog=exog_diff_2.loc[end_train:])
    
    # Revert the differentiation
    last_value_train_diff = data_diff_1.loc[:end_train].iloc[[-1]]
    predictions_diff_1 = pd.concat([last_value_train_diff, predictions_diff_2]).cumsum()[1:]
    last_value_train = data.loc[:end_train].iloc[[-1]]
    predictions_1 = pd.concat([last_value_train, predictions_diff_1]).cumsum()[1:]

    forecaster_2 = ForecasterDirect(estimator=LinearRegression(), steps=10, lags=15, differentiation=2)
    forecaster_2.fit(y=data.loc[:end_train], exog=exog.loc[:end_train])
    predictions_2 = forecaster_2.predict(exog=exog.loc[end_train:])

    pd.testing.assert_series_equal(predictions_1.asfreq('MS'), predictions_2, check_names=False)


@pytest.mark.parametrize(
    "differentiation, steps, expected_pred, expected_index",
    [
        (
            1,
            [3, 4, 5],
            np.array([2.18981727, 2.33891198, 2.36338658]),
            pd.date_range(start='2003-06-01', periods=3, freq='MS')
        ),
        (
            1,
            [1, 3, 5],
            np.array([2.05562694, 2.18981727, 2.36338658]),
            pd.DatetimeIndex(['2003-04-01', '2003-06-01', '2003-08-01'])
        ),
        (
            1,
            [4, 2],
            np.array([2.33891198, 2.21299169]),
            pd.DatetimeIndex(['2003-07-01', '2003-05-01'])
        ),
        (
            2,
            [3, 4, 5],
            np.array([2.1398422, 2.26119262, 2.22563129]),
            pd.date_range(start='2003-06-01', periods=3, freq='MS')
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
    end_train = '2003-03-01 23:59:00'

    # Simulated exogenous variable
    rng = np.random.default_rng(9876)
    exog = pd.Series(
        rng.normal(loc=0, scale=1, size=len(data)), index=data.index, name='exog'
    )
    calendar = CalendarFeatures(features=['month'], encoding=None)

    forecaster = ForecasterDirect(
                     estimator         = LinearRegression(),
                     steps             = 5,
                     lags              = 15,
                     calendar_features = calendar,
                     differentiation   = differentiation
                 )
    forecaster.fit(y=data.loc[:end_train], exog=exog.loc[:end_train])
    results = forecaster.predict(steps=steps, exog=exog.loc[end_train:])
    predictions_all_steps = forecaster.predict(steps=5, exog=exog.loc[end_train:])

    expected = pd.Series(data=expected_pred, index=expected_index, name='pred')

    pd.testing.assert_series_equal(results, expected)
    np.testing.assert_array_almost_equal(
        results.to_numpy(), predictions_all_steps.to_numpy()[np.array(steps) - 1]
    )


def test_predict_output_when_window_features_steps_1():
    """
    Test output of predict when estimator is LGBMRegressor and window features
    with steps=1.
    """
    y_datetime = y_categorical.copy()
    y_datetime.index = pd.date_range(start='2001-01-01', periods=len(y_datetime), freq='D')
    exog_datetime = exog_categorical.copy()
    exog_datetime.index = pd.date_range(start='2001-01-01', periods=len(exog_datetime), freq='D')
    exog_predict_datetime = exog_predict_categorical.copy()
    exog_predict_datetime.index = pd.date_range(start='2001-02-20', periods=len(exog_predict_datetime), freq='D')
    
    rolling = RollingFeatures(stats=['mean', 'sum'], window_sizes=[3, 5])
    forecaster = ForecasterDirect(
        estimator=LGBMRegressor(verbose=-1, random_state=123), steps=1, lags=3, window_features=rolling
    )
    forecaster.fit(y=y_datetime, exog=exog_datetime)
    predictions = forecaster.predict(exog=exog_predict_datetime)

    expected = pd.Series(
                   data = np.array([0.5326654111553376]),
                   index = pd.date_range(start='2001-02-20', periods=1, freq='D'),
                   name = 'pred'
               )
    
    pd.testing.assert_series_equal(predictions, expected)


def test_predict_output_when_window_features_steps_10():
    """
    Test output of predict when estimator is LGBMRegressor and window features
    with steps=10.
    """
    y_datetime = y_categorical.copy()
    y_datetime.index = pd.date_range(start='2001-01-01', periods=len(y_datetime), freq='D')
    exog_datetime = exog_categorical.copy()
    exog_datetime.index = pd.date_range(start='2001-01-01', periods=len(exog_datetime), freq='D')
    exog_predict_datetime = exog_predict_categorical.copy()
    exog_predict_datetime.index = pd.date_range(start='2001-02-20', periods=len(exog_predict_datetime), freq='D')
    
    rolling = RollingFeatures(stats=['mean', 'sum'], window_sizes=[3, 5])
    forecaster = ForecasterDirect(
        estimator=LGBMRegressor(verbose=-1, random_state=123), steps=10, lags=3, window_features=rolling
    )
    forecaster.fit(y=y_datetime, exog=exog_datetime)
    predictions = forecaster.predict(exog=exog_predict_datetime)

    expected = pd.Series(
                   data = np.array([0.5013105906546116, 0.49276925561328727, 
                                    0.4743392908324798, 0.4668391936769088, 
                                    0.47754411751197445, 0.47360905777249074, 
                                    0.47749395275281536, 0.4846192327224546, 
                                    0.48686681294606793, 0.50223394172887]),
                   index = pd.date_range(start='2001-02-20', periods=10, freq='D'),
                   name = 'pred'
               )
    
    pd.testing.assert_series_equal(predictions, expected)


def test_predict_output_when_last_window_stored_has_NaN():
    """
    Test predict output when the stored last_window_ contains NaN values
    because the original y had NaN near the end. Estimator:
    HistGradientBoostingRegressor (supports NaN natively).
    """
    y_nan = pd.Series(
        data  = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, np.nan, 9.0, 10.0],
        index = pd.RangeIndex(start=0, stop=10),
        name  = 'y'
    )
    forecaster = ForecasterDirect(
                     estimator          = HistGradientBoostingRegressor(random_state=123),
                     lags               = 3,
                     steps              = 2,
                     dropna_from_series = True
                 )

    warn_msg = re.escape(
        "Some rows of the training matrix have missing values. 2 of 6 rows "
        "are dropped per step: 1 with a NaN target and 1 with NaN "
        "predictors (lags, window features or exog). They come from "
        "interspersed NaNs in `y` or `exog`. To keep the rows with NaN "
        "predictors, set `forecaster.dropna_from_series = False` (the "
        "estimator must support NaN)."
    )
    with pytest.warns(MissingValuesWarning, match=warn_msg):
        forecaster.fit(y=y_nan)

    assert forecaster.last_window_.isna().any().any()

    warn_msg = re.escape(
        "`last_window` has missing values."
    )
    with pytest.warns(MissingValuesWarning, match=warn_msg):
        predictions = forecaster.predict(steps=2)

    expected = pd.Series(
                   data  = np.array([5.5, 6.75]),
                   index = pd.RangeIndex(start=10, stop=12, step=1),
                   name  = 'pred'
               )

    pd.testing.assert_series_equal(predictions, expected)


def test_predict_output_when_last_window_argument_has_NaN():
    """
    Test predict output when a custom last_window with NaN values is passed
    to the predict method. Estimator: HistGradientBoostingRegressor.
    """
    y = pd.Series(
        data  = np.arange(1.0, 21.0),
        index = pd.RangeIndex(start=0, stop=20),
        name  = 'y'
    )
    forecaster = ForecasterDirect(
                     estimator          = HistGradientBoostingRegressor(random_state=123),
                     lags               = 3,
                     steps              = 2,
                     dropna_from_series = False
                 )
    forecaster.fit(y=y)

    last_window_nan = pd.Series(
        data  = [np.nan, 19.0, 20.0],
        index = pd.RangeIndex(start=17, stop=20),
        name  = 'y'
    )

    warn_msg = re.escape(
        "`last_window` has missing values."
    )
    with pytest.warns(MissingValuesWarning, match=warn_msg):
        predictions = forecaster.predict(steps=2, last_window=last_window_nan)

    expected = pd.Series(
                   data  = np.array([11.5, 12.5]),
                   index = pd.RangeIndex(start=20, stop=22, step=1),
                   name  = 'pred'
               )

    pd.testing.assert_series_equal(predictions, expected)


def test_predict_with_exog_window_features_and_calendar():
    """
    Test predict output with exogenous, window features and calendar features
    is the same as when not using calendar_features argument and including
    calendar features in the exogenous dataframe.
    """
    y_datetime = y_categorical.copy()
    y_datetime.index = pd.date_range(
        start='2020-01-01', periods=len(y_categorical), freq='D'
    )
    exog_datetime = exog_categorical.copy()
    exog_datetime.index = y_datetime.index
    exog_predict_datetime = exog_predict_categorical.copy()
    exog_predict_datetime.index = pd.date_range(
        start='2020-02-20', periods=len(exog_predict_categorical), freq='D'
    )

    exog_calendar = exog_datetime.to_frame()
    exog_calendar['day_of_week'] = exog_calendar.index.day_of_week
    exog_calendar['weekend'] = exog_calendar['day_of_week'].isin([5, 6]).astype(int)
    exog_predict_calendar = exog_predict_datetime.to_frame()
    exog_predict_calendar['day_of_week'] = exog_predict_calendar.index.day_of_week
    exog_predict_calendar['weekend'] = (
        exog_predict_calendar['day_of_week'].isin([5, 6]).astype(int)
    )

    rolling = RollingFeatures(stats=['mean', 'std'], window_sizes=4)
    calendar = CalendarFeatures(features=['day_of_week', 'weekend'], encoding=None)

    forecaster = ForecasterDirect(
        LGBMRegressor(verbose=-1, random_state=123),
        steps=10,
        lags=3,
        window_features=rolling,
        calendar_features=calendar
    )
    forecaster.fit(y=y_datetime, exog=exog_datetime)
    predictions = forecaster.predict(steps=10, exog=exog_predict_datetime)

    forecaster_no_cal = ForecasterDirect(
        LGBMRegressor(verbose=-1, random_state=123),
        steps=10,
        lags=3,
        window_features=rolling
    )
    forecaster_no_cal.fit(y=y_datetime, exog=exog_calendar)
    predictions_no_cal = forecaster_no_cal.predict(steps=10, exog=exog_predict_calendar)

    pd.testing.assert_series_equal(predictions, predictions_no_cal)


@pytest.mark.parametrize(
    "freq",
    [
        pytest.param(
            "D",
            marks=pytest.mark.skipif(
                PANDAS_GE_3, reason="Since pandas 3, `tz_convert` drops 'D'."
            ),
        ),
        "24h",
    ],
    ids=lambda freq: f"freq: {freq}"
)
@pytest.mark.parametrize(
    "steps", [None, [1, 5, 10]], ids=lambda steps: f"steps: {steps}"
)
def test_predict_output_index_when_index_is_tz_aware_and_utc_anchored(steps, freq):
    """
    Test the index of the predictions when the series has a timezone-aware
    index that advances in fixed UTC steps (created in UTC and converted to a
    local timezone) and the forecast horizon crosses a daylight saving change.
    With 'D' the index keeps its frequency only in pandas 2; '24h' is the
    frequency that keeps it in both versions.
    """
    index = pd.date_range(
        start="2025-09-01", periods=60, freq=freq, tz="UTC"
    ).tz_convert("Europe/Madrid")
    y_tz = pd.Series(np.arange(60, dtype=float), index=index, name="y")

    forecaster = ForecasterDirect(LinearRegression(), steps=10, lags=3)
    forecaster.fit(y=y_tz.iloc[:50])
    predictions = forecaster.predict(steps=steps)

    expected_index = index[50:] if steps is None else index[50:][[0, 4, 9]]

    pd.testing.assert_index_equal(predictions.index, expected_index)
    assert predictions.index.freq == expected_index.freq


def test_predict_output_when_steps_is_numpy_integer():
    """
    Test predict output when `steps` is a numpy integer, which must give the
    same predictions as a Python int.
    """
    forecaster = ForecasterDirect(LinearRegression(), lags=3, steps=5)
    forecaster.fit(y=pd.Series(np.arange(50, dtype=float)))

    predictions = forecaster.predict(steps=np.int64(3))
    expected = forecaster.predict(steps=3)

    assert not expected.isna().any()
    pd.testing.assert_series_equal(predictions, expected)


@pytest.mark.parametrize(
    "steps, err_msg",
    [(0, "`steps` must be an integer greater than or equal to 1. Got 0."),
     ([], "`steps` cannot be an empty list.")],
    ids=['zero', 'empty_list']
)
def test_predict_ValueError_when_steps_is_zero_or_empty_list(steps, err_msg):
    """
    Test ValueError is raised when `steps` is 0 or an empty list.
    """
    forecaster = ForecasterDirect(LinearRegression(), lags=3, steps=5)
    forecaster.fit(y=pd.Series(np.arange(50, dtype=float)))

    with pytest.raises(ValueError, match=re.escape(err_msg)):
        forecaster.predict(steps=steps)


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
    y = pd.Series(np.arange(50, dtype=float))
    exog = pd.Series(np.arange(50, dtype=float), name='exog')
    exog_pred = pd.Series(
        [50., np.nan, 52.], index=pd.RangeIndex(50, 53), name='exog'
    )
    forecaster = ForecasterDirect(LinearRegression(), lags=3, steps=3)
    forecaster.fit(y=y, exog=exog, store_in_sample_residuals=True)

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
    y = pd.Series(np.random.default_rng(123).normal(size=50))
    exog = pd.Series(np.arange(50, dtype=float), name='exog')
    exog_pred = pd.Series(
        [50., np.nan, 52.], index=pd.RangeIndex(50, 53), name='exog'
    )
    forecaster = ForecasterDirect(estimator, lags=3, steps=3)
    forecaster.fit(y=y, exog=exog)
    predictions = forecaster.predict(steps=3, exog=exog_pred, suppress_warnings=True)
    X_predict = forecaster.create_predict_X(
        steps=3, exog=exog_pred, suppress_warnings=True
    )
    expected = np.array([
        forecaster.estimators_[step].predict(X_predict.iloc[[step - 1]]).item()
        for step in [1, 2, 3]
    ])

    assert not predictions.isna().any()
    np.testing.assert_array_almost_equal(predictions.to_numpy(), expected)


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
    y = pd.Series(np.arange(50, dtype=float) ** 1.5)
    exog = pd.Series(np.arange(50, dtype=float), name='exog')
    exog_pred = pd.Series(
        [50., np.nan, 52.], index=pd.RangeIndex(50, 53), name='exog'
    )
    forecaster = ForecasterDirect(
        LinearRegression(), lags=3, steps=3, differentiation=1
    )
    forecaster.fit(y=y, exog=exog)

    err_msg = re.escape(
        "Input X contains NaN in the predictors ['exog'] at step 2 (51). "
        "LinearRegression does not accept missing values encoded as NaN"
    )
    with pytest.raises(ValueError, match=err_msg):
        forecaster.predict(steps=steps, exog=exog_pred, suppress_warnings=True)


def test_predict_output_when_allow_nan_predictions_and_exog_has_NaN():
    """
    Test predict output when `_allow_nan_predictions=True` (set only by
    backtesting) and `exog` has a missing value: the linear model returns a
    NaN prediction for that step, instead of raising, and the other steps are
    predicted.
    """
    y = pd.Series(np.arange(50, dtype=float))
    exog = pd.Series(np.arange(50, dtype=float), name='exog')
    exog_pred = pd.Series(
        [50., np.nan, 52.], index=pd.RangeIndex(50, 53), name='exog'
    )
    forecaster = ForecasterDirect(LinearRegression(), lags=3, steps=3)
    forecaster.fit(y=y, exog=exog)
    forecaster._allow_nan_predictions = True
    predictions = forecaster.predict(steps=3, exog=exog_pred, suppress_warnings=True)

    np.testing.assert_array_equal(
        predictions.isna().to_numpy(), [False, True, False]
    )


# Series with a trend, so that the differentiation is needed, and a daily
# index, so that the error names the date of the missing value.
y_diff = pd.Series(
    np.arange(30, dtype=float) + np.random.default_rng(123).normal(size=30),
    index=pd.date_range("2020-01-01", periods=30, freq="D"),
    name="y"
)


def differentiation_last_values_msg(dates, last_values="last value"):
    return re.escape(
        f"The series (or `last_window`) has missing values (NaN) at {dates}. "
        f"With `differentiation`, the predictions are reverted to the original "
        f"scale from the {last_values} of the series, so all of them would be "
        f"NaN, with any estimator. Fill the missing values of the series (or "
        f"`last_window`)."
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
def test_predict_ValueError_when_last_value_of_series_is_NaN_and_differentiation(
    estimator, method
):
    """
    Test predict methods raise a ValueError naming the date when the last
    value of the series is NaN and `differentiation=1`. No predictor of the 2
    steps reads it (`lags=[3]`), but the differentiation is reverted from it,
    so all the predictions were NaN, with any estimator, without error.
    """
    y = y_diff.copy()
    y.iloc[-1] = np.nan
    forecaster = ForecasterDirect(
                     estimator=estimator, lags=[3], steps=3, differentiation=1,
                     dropna_from_series=True
                 )
    forecaster.fit(y=y, store_in_sample_residuals=True)

    err_msg = differentiation_last_values_msg(["2020-01-30 00:00:00"])
    with pytest.raises(ValueError, match=err_msg):
        getattr(forecaster, method)(steps=2, suppress_warnings=True)


@pytest.mark.parametrize(
    "estimator",
    [LinearRegression(), HistGradientBoostingRegressor(max_iter=10, random_state=123)],
    ids=lambda estimator: f"estimator: {type(estimator).__name__}"
)
def test_predict_ValueError_when_second_last_value_of_series_is_NaN_and_differentiation_2(
    estimator
):
    """
    Test predict raises a ValueError naming the date when the second last
    value of the series is NaN and `differentiation=2`, which reverts the
    predictions from the last 2 values. No predictor of the step reads it
    (`lags=[3]`).
    """
    y = y_diff.copy()
    y.iloc[-2] = np.nan
    forecaster = ForecasterDirect(
                     estimator=estimator, lags=[3], steps=3, differentiation=2,
                     dropna_from_series=True
                 )
    forecaster.fit(y=y)

    err_msg = differentiation_last_values_msg(
        ["2020-01-29 00:00:00"], last_values="last 2 values"
    )
    with pytest.raises(ValueError, match=err_msg):
        forecaster.predict(steps=1, suppress_warnings=True)


def test_predict_ValueError_when_last_window_last_value_is_NaN_and_differentiation():
    """
    Test predict raises a ValueError naming the date when the last value of
    `last_window` is NaN and `differentiation=1`.
    """
    forecaster = ForecasterDirect(
                     LinearRegression(), lags=[3], steps=3, differentiation=1
                 )
    forecaster.fit(y=y_diff.iloc[:20])
    last_window = y_diff.iloc[-6:].copy()
    last_window.iloc[-1] = np.nan

    err_msg = differentiation_last_values_msg(["2020-01-30 00:00:00"])
    with pytest.raises(ValueError, match=err_msg):
        forecaster.predict(steps=3, last_window=last_window, suppress_warnings=True)


def test_predict_output_when_last_value_of_series_is_NaN_and_differentiation_and_allow_nan_predictions():
    """
    Test predict output when `_allow_nan_predictions=True` (set only by
    backtesting), the last value of the series is NaN and `differentiation=1`:
    all the predictions are NaN, instead of raising.
    """
    y = y_diff.copy()
    y.iloc[-1] = np.nan
    forecaster = ForecasterDirect(
                     estimator=HistGradientBoostingRegressor(max_iter=10, random_state=123),
                     lags=[1], steps=3, differentiation=1, dropna_from_series=True
                 )
    forecaster.fit(y=y)
    forecaster._allow_nan_predictions = True
    predictions = forecaster.predict(steps=3, suppress_warnings=True)

    assert predictions.isna().all()


def test_predict_output_when_NaN_is_not_in_last_values_of_series_and_differentiation():
    """
    Test predict output when the series has a missing value before the last
    value and `differentiation=1`: the differentiation is reverted from the
    last value, so no error is raised and, with an estimator that accepts
    NaN, the predictions are not NaN.
    """
    y = y_diff.copy()
    y.iloc[-3] = np.nan
    forecaster = ForecasterDirect(
                     estimator=HistGradientBoostingRegressor(max_iter=10, random_state=123),
                     lags=[1], steps=3, differentiation=1, dropna_from_series=True
                 )
    forecaster.fit(y=y)
    predictions = forecaster.predict(steps=3, suppress_warnings=True)

    assert not predictions.isna().any()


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
        'exog_1': exog_categorical.to_numpy(),
        'exog_2': pd.array(exog_2, dtype=dtype)
    })
    exog_predict = df_exog.iloc[:5].copy()
    exog_predict.index = pd.RangeIndex(start=50, stop=55)

    forecaster = ForecasterDirect(LinearRegression(), lags=3, steps=3)
    forecaster.fit(y=y_categorical, exog=df_exog)
    predictions = forecaster.predict(exog=exog_predict)

    expected = pd.Series(
                   data  = np.array([0.66365835, 0.39878081, 0.42025715]),
                   index = pd.RangeIndex(start=50, stop=53, step=1),
                   name  = 'pred'
               )

    pd.testing.assert_series_equal(predictions, expected)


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
        'exog_1': exog_categorical.to_numpy(),
        'exog_2': pd.Categorical(['a', 'b', 'c', 'd', 'e'] * 10),
        'exog_3': [True, False, False, True, True] * 10
    })
    if categorical_features != 'auto':
        df_exog['exog_4'] = pd.Categorical([10, 20, 30, 40, 50] * 10)
    exog_predict = df_exog.iloc[:5].copy()
    exog_predict.index = pd.RangeIndex(start=50, stop=55)

    forecaster = ForecasterDirect(
                     estimator            = HistGradientBoostingRegressor(random_state=123),
                     lags                 = 3,
                     steps                = 3,
                     categorical_features = categorical_features
                 )
    forecaster.fit(y=y_categorical, exog=df_exog)
    predictions = forecaster.predict(exog=exog_predict)

    expected = pd.Series(
                   data  = np.array([0.58715913, 0.48103535, 0.48194267]),
                   index = pd.RangeIndex(start=50, stop=53, step=1),
                   name  = 'pred'
               )

    pd.testing.assert_series_equal(predictions, expected)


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
        'exog_1': exog_categorical.to_numpy(),
        'exog_2': pd.array(exog_2, dtype=dtype)
    })
    exog_predict = df_exog.iloc[:5].copy()
    exog_predict.index = pd.RangeIndex(start=50, stop=55)
    exog_predict.loc[51, 'exog_2'] = pd.NA

    forecaster = ForecasterDirect(LinearRegression(), lags=3, steps=3)
    forecaster.fit(y=y_categorical, exog=df_exog)

    warn_msg = re.escape("`exog` has missing values.")
    err_msg = re.escape(
        "Input X contains NaN in the predictors ['exog_2'] at step 2 (51)."
    )
    with pytest.warns(MissingValuesWarning, match=warn_msg):
        with pytest.raises(ValueError, match=err_msg):
            forecaster.predict(exog=exog_predict)
